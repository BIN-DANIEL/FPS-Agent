"""Validate fpssim/obs.py against the public recordings.

usage (server, from sim/):
  python3 validate/obs.py views   [--jobs N] [--timing prev|cur]   event `views` reproduction per event type
  python3 validate/obs.py state   [--jobs N] [--stride K]          bomb_views / world_item_visible reproduction
  python3 validate/obs.py schema  [--frames N]                      generated observations vs the JSON schema
  python3 validate/obs.py agent   [--frames N]                      feed observations to kit/agent/agent.py act()
  python3 validate/obs.py audio   [--jobs N]                        AudioEmitter vs recorded audio_events
  python3 validate/obs.py all
Needs tools/obs_extract.py sidecars in tmp/obs/ (state/audio/schema/agent read raw frames from them + frames.jsonl.gz).
Every sub-command prints a readable table and a final JSON line `RESULT {...}`.
"""
import gzip, json, math, os, sys, glob, collections, time, importlib.util, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from fpssim import obs as O                                        # noqa: E402

ROOT = './fps_data'
REC = ROOT + '/data/rec'
SIDE = ROOT + '/tmp/obs'
SCHEMA = ROOT + '/fps_platform/raw/docs_schema_fps.observation.schema.json'
AGENT = ROOT + '/fps_platform/kit/agent/agent.py'
ASSETS = ROOT + '/ref/assets'
KIT = ROOT + '/fps_platform/kit/data'
NPROC = int(os.environ.get('OBS_NPROC', '12'))


def jobs_with_frames():
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(REC + '/*/frames.npz')
                  if os.path.exists(os.path.join(SIDE, os.path.basename(os.path.dirname(p)) + '.obsx.jsonl.gz')))


def load_static(job):
    return json.loads(open(os.path.join(REC, job, 'static.json')).readline())['map']


_GEOM = {}


def los_fn(static):
    """static-world LOS callable: Dust2 exact triangle mesh, whitebox analytic boxes, Mirage voxel approximation."""
    mid = static['id']
    if mid in _GEOM:
        return _GEOM[mid]
    if mid.startswith('dust2'):
        from fpssim.trimesh import TriMesh
        col = static['collision'][0]
        g = TriMesh(os.path.join(ASSETS, 'map_positions.f32'), col['basis'], col['offset'])
    else:
        from fpssim.geometry import MapGeom
        g = MapGeom.from_static(static, kit_dir=KIT)
    _GEOM[mid] = g.los
    return g.los


class Frames:
    """frames.npz (players numeric) + sidecar rows; player dicts with the keys obs.py needs."""

    def __init__(self, job, side=True):
        z = np.load(os.path.join(REC, job, 'frames.npz'))
        self.cols = list(z['cols']); self.P = z['P']; self.G = z['G']; self.vis = z['vis']
        self.ci = {c: i for i, c in enumerate(self.cols)}
        self.mt = self.G[:, 1]
        self.side = None
        if side:
            self.side = [json.loads(l) for l in gzip.open(os.path.join(SIDE, job + '.obsx.jsonl.gz'), 'rt')]

    def pl(self, f, s):
        P, ci = self.P, self.ci
        g = lambda k: float(P[f, s, ci[k]])
        return dict(x=g('x'), y=g('y'), z=g('z'), yaw=g('yaw'), pitch=g('pitch'), crouch=g('crouch') > 0,
                    alive=g('alive') > 0, vx=g('vx'), vy=g('vy'), vz=g('vz'), grounded=g('grounded') > 0,
                    walk=g('walk') > 0, step_distance=g('step_distance'))

    def fprev(self, tick):
        """last frame strictly before `tick` (state at the start of the event tick)."""
        return int(np.clip(np.searchsorted(self.mt, tick, 'left') - 1, 0, len(self.mt) - 1))

    def fcur(self, tick):
        return int(np.clip(np.searchsorted(self.mt, tick, 'left'), 0, len(self.mt) - 1))


def vcat(v):
    if v is None:
        return '-'
    if v is True:
        return 'T'
    return 'D:' + ','.join(sorted(k for k in v if k not in O.BASE_KEYS))


# ============================================================================ views
def _views_job(args):
    job, timing = args
    static = load_static(job)
    los = los_fn(static)
    F = Frames(job, side=True)
    per = collections.defaultdict(lambda: [0, 0, 0, 0])      # type -> [seat_ok, seat_n, event_ok, event_n, stable_ok, stable_n]
    conf = collections.Counter()                             # (type, actual, pred) -> n   (mismatches only)
    stab = collections.defaultdict(lambda: [0, 0])          # type -> [ok, n] over seats whose relevant vis is stable
    for l in open(os.path.join(REC, job, 'events.jsonl')):
        e = json.loads(l)
        tk = e['match_tick']
        fp, fc = F.fprev(tk), F.fcur(tk)
        f = fp if timing in ('prev', 'mix') else fc
        pls = [F.pl(f, s) for s in range(10)]
        vm = VMCache(los, pls, F.side[f] if F.side else None)
        prv = F.side[f]['prv'] if F.side and F.side[f].get('prv') else None
        f1 = min(f + 1, len(F.mt) - 1)
        prv1 = F.side[f1]['prv'] if F.side and F.side[f1].get('prv') else None

        def proj(seat, iid, p):
            if prv is not None and iid is not None and (iid in prv[seat] or (prv1 and iid in prv1[seat])):
                return True
            return vm.point(seat, p)
        post = [bool(F.P[fc, s, F.ci['alive']]) for s in range(10)]
        vp = [int(x) for x in F.vis[fp]]; vc = [int(x) for x in F.vis[fc]]
        if timing == 'mix':
            # tick-start visibility: decision-time state (cur frame) for living pairs, pre-death state for pairs where
            # somebody dies in this frame interval (a lethal hit still counts the victim as seen / seeing)
            vis = []
            for i in range(10):
                m = 1 << i
                for j in range(10):
                    src = vc if (post[i] and post[j]) else vp
                    m |= src[i] & (1 << j)
                vis.append(m)
        else:
            vis = vp if timing == 'prev' else vc
        w = O.EventWorld(vis, [p['alive'] for p in pls], vm.point, proj, post)
        pred = O.event_views(e, w)
        act = {int(k): v for k, v in e['views'].items()}
        t = e['type']
        rel = [x for x in (e.get('player'), e.get('target')) if isinstance(x, int)]
        allok = True
        for s in range(10):
            a, p = vcat(act.get(s)), vcat(pred.get(s))
            ok = a == p
            per[t][0] += ok; per[t][1] += 1
            if all(((vp[s] >> r) & 1) == ((vc[s] >> r) & 1) for r in rel):
                stab[t][0] += ok; stab[t][1] += 1
            if not ok:
                allok = False
                conf[(t, a, p)] += 1
        per[t][2] += allok; per[t][3] += 1
    for t, v in stab.items():
        per[t] = per[t] + v
    return dict(per), dict(conf)


class VMCache:
    def __init__(self, los, pls, side_row):
        smokes = []
        if side_row:
            for s in side_row.get('sm') or []:
                if s.get('pos'):
                    smokes.append((s['pos'][0], s['pos'][1], s['pos'][2], s.get('r') or 4.5))
        self.m = O.VisModel(los, smokes)
        self.pls = pls

    def point(self, seat, p):
        return self.m.point_visible(self.pls[seat], p)


def cmd_views(a):
    from multiprocessing import Pool
    jobs = jobs_with_frames()[:a.jobs]
    with Pool(min(NPROC, len(jobs))) as pool:
        res = pool.map(_views_job, [(j, a.timing) for j in jobs])
    per = collections.defaultdict(lambda: [0] * 6); conf = collections.Counter()
    for p, c in res:
        for t, v in p.items():
            v = list(v) + [0] * (6 - len(v))
            for i in range(6):
                per[t][i] += v[i]
        for k, n in c.items():
            conf[k] += n
    print(f'views reproduction over {len(jobs)} games (visibility timing: {a.timing})')
    print(f'{"type":24s} {"events":>7s} {"seat-agree":>10s} {"event-exact":>11s} {"stable-seat":>11s}')
    tot = [0] * 6
    out = {}
    for t in sorted(per, key=lambda t: -per[t][3]):
        v = per[t]
        for i in range(6):
            tot[i] += v[i]
        st = v[4] / max(1, v[5])
        out[t] = dict(events=v[3], seat_agree=round(v[0] / v[1], 4), event_exact=round(v[2] / v[3], 4),
                      stable_seat_agree=round(st, 4))
        print(f'{t:24s} {v[3]:7d} {v[0] / v[1]:10.4f} {v[2] / v[3]:11.4f} {st:11.4f}')
    print(f'{"ALL":24s} {tot[3]:7d} {tot[0] / tot[1]:10.4f} {tot[2] / tot[3]:11.4f} {tot[4] / max(1, tot[5]):11.4f}')
    print('\ntop mismatches (type, actual, predicted): n')
    for k, n in conf.most_common(40):
        print('  ', k, n)
    out['ALL'] = dict(events=tot[3], seat_agree=round(tot[0] / tot[1], 4), event_exact=round(tot[2] / tot[3], 4),
                      stable_seat_agree=round(tot[4] / max(1, tot[5]), 4))
    print('RESULT', json.dumps(dict(views=out, timing=a.timing)))
    return out


# ============================================================================ bomb / world items
def _state_job(args):
    job, stride = args
    static = load_static(job)
    los = los_fn(static)
    F = Frames(job, side=True)
    att = {}
    for l in open(os.path.join(REC, job, 'events.jsonl')):
        e = json.loads(l)
        if e['type'] == 'round_start':
            att[e['round_index']] = e['attack_team']
    c = collections.Counter()
    conf = collections.Counter()
    for f in range(0, min(len(F.side), len(F.mt)), stride):
        r = F.side[f]
        if r['ph'] not in ('live', 'post'):
            continue
        pls = [F.pl(f, s) for s in range(10)]
        vm = VMCache(los, pls, r)
        # attack team: seats whose bomb view is never unknown while held... use frame attack bit from bomb carrier side
        fz = F.G[f, 5]
        view = dict(bomb=r['bomb'], fuse_end_tick=None if fz < 0 else int(fz),
                    attack_team=att[int(F.G[f, 3])], players=pls,
                    world_items=[dict(id=w['id'], kind=w['kind'], position=w['pos']) for w in r['wi']])
        vis = [int(x) for x in F.vis[f]]
        for s in range(10):
            pb = O.bomb_view(view, s, vis, vm.point)
            ab = r['bv'][s]
            ok = _bomb_eq(pb, ab)
            c['bomb_ok'] += ok; c['bomb_n'] += 1
            if not ok:
                conf[('bomb', r['bomb']['state'], 'att' if s // 5 == view['attack_team'] else 'def',
                      ','.join(sorted(ab)), ','.join(sorted(pb)))] += 1
            if pls[s]['alive']:
                pw = {w['id'] for w in O.visible_world_items(view, s, vm.point)}
                aw = set(r['wiv'][s]) if r.get('wiv') else set()
                for w in r['wi']:
                    if w['pos'] is None:
                        continue
                    pi, ai = w['id'] in pw, w['id'] in aw
                    c['wi_ok'] += pi == ai; c['wi_n'] += 1
                    c['wi_tp'] += pi and ai; c['wi_fp'] += pi and not ai; c['wi_fn'] += ai and not pi
    return c, conf


def _bomb_eq(p, a):
    if set(p) != set(a):
        return False
    for k in a:
        x, y = p[k], a[k]
        if isinstance(y, list):
            if x is None or any(abs(u - v) > 1e-3 for u, v in zip(x, y)):
                return False
        elif isinstance(y, float):
            if x is None or abs(x - y) > 1e-3:
                return False
        elif x != y:
            return False
    return True


def cmd_state(a):
    from multiprocessing import Pool
    jobs = jobs_with_frames()[:a.jobs]
    with Pool(min(NPROC, len(jobs))) as pool:
        res = pool.map(_state_job, [(j, a.stride) for j in jobs])
    c = collections.Counter(); conf = collections.Counter()
    for x, y in res:
        c.update(x); conf.update(y)
    r = dict(bomb_agree=round(c['bomb_ok'] / max(1, c['bomb_n']), 4), bomb_n=c['bomb_n'],
             world_item_agree=round(c['wi_ok'] / max(1, c['wi_n']), 4), world_item_n=c['wi_n'],
             world_item_precision=round(c['wi_tp'] / max(1, c['wi_tp'] + c['wi_fp']), 4),
             world_item_recall=round(c['wi_tp'] / max(1, c['wi_tp'] + c['wi_fn']), 4))
    print(f'bomb_views / world_item_visible reproduction ({len(jobs)} games, live+post frames, stride {a.stride})')
    for k, v in r.items():
        print(f'  {k:22s} {v}')
    print('top bomb mismatches (state, side, actual keys, predicted keys):')
    for k, n in conf.most_common(15):
        print('  ', k, n)
    print('RESULT', json.dumps(dict(state=r)))
    return r


# ============================================================================ raw-frame observations
def raw_views(job, every=1, limit=None):
    """yield ArenaView dicts built from the raw frames (frames.jsonl.gz) of a game."""
    static = load_static(job)
    los = los_fn(static)
    n = 0
    with gzip.open(os.path.join(REC, job, 'frames.jsonl.gz')) as fh:
        for i, line in enumerate(fh):
            if i % every:
                continue
            d = json.loads(line)
            vis = [0] * 10
            for s, lst in enumerate(d.get('visible') or []):
                for q in lst:
                    vis[s] |= 1 << q
            d['vis'] = vis
            d['static'] = static
            d['los'] = los
            for p in d['players']:
                w = p.get('weapons') or []
            yield i, d
            n += 1
            if limit and n >= limit:
                return


# ---------------------------------------------------------------- minimal JSON-schema validator (draft 2020-12 subset)
def _type_ok(v, t):
    if t == 'object':
        return isinstance(v, dict)
    if t == 'array':
        return isinstance(v, list)
    if t == 'string':
        return isinstance(v, str)
    if t == 'boolean':
        return isinstance(v, bool)
    if t == 'null':
        return v is None
    if t == 'integer':
        return isinstance(v, int) and not isinstance(v, bool)
    if t == 'number':
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    return True


def validate(v, s, path='$', errs=None):
    errs = [] if errs is None else errs
    if not isinstance(s, dict):
        return errs
    t = s.get('type')
    if t is not None:
        ts = t if isinstance(t, list) else [t]
        if not any(_type_ok(v, x) for x in ts):
            errs.append((path, f'type {type(v).__name__} not {t}'))
            return errs
    if 'enum' in s and v not in s['enum']:
        errs.append((path, f'enum {v!r}'))
    if 'const' in s and v != s['const']:
        errs.append((path, 'const'))
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if 'minimum' in s and v < s['minimum']:
            errs.append((path, f'minimum {v} < {s["minimum"]}'))
        if 'maximum' in s and v > s['maximum']:
            errs.append((path, f'maximum {v} > {s["maximum"]}'))
    if isinstance(v, list):
        if 'minItems' in s and len(v) < s['minItems']:
            errs.append((path, f'minItems {len(v)}'))
        if 'maxItems' in s and len(v) > s['maxItems']:
            errs.append((path, f'maxItems {len(v)}'))
        if isinstance(s.get('items'), dict):
            for i, x in enumerate(v):
                validate(x, s['items'], f'{path}[]', errs)
    if isinstance(v, dict):
        props = s.get('properties', {})
        for k in s.get('required', []):
            if k not in v:
                errs.append((f'{path}.{k}', 'required'))
        ap = s.get('additionalProperties', True)
        for k, x in v.items():
            if k in props:
                validate(x, props[k], f'{path}.{k}', errs)
            elif ap is False:
                errs.append((f'{path}.{k}', 'additional property'))
            elif isinstance(ap, dict):
                validate(x, ap, f'{path}.{{*}}', errs)
    if 'oneOf' in s:
        n = sum(1 for sub in s['oneOf'] if not validate(v, sub, path, []))
        if n != 1:
            errs.append((path, f'oneOf matched {n}'))
    if 'anyOf' in s:
        if not any(not validate(v, sub, path, []) for sub in s['anyOf']):
            errs.append((path, 'anyOf'))
    if 'not' in s and not validate(v, s['not'], path, []):
        errs.append((path, 'not'))
    return errs


def current_contract_schema(legacy):
    """The published JSON schema predates rsi-fps-5.5 (16-round format, 2 weapon slots, whitebox-only map, no `sounds`).
    Patch exactly the fields the current guide (section 5) and the official agent contradict; everything else stays
    strict.  Each patch is listed in docs/obs.md."""
    s = json.loads(json.dumps(legacy))
    P = s['properties']
    P['round_index']['maximum'] = 29                        # MR12 (24) + MR3 overtime (implemented, disabled)
    P['round_wins']['items']['maximum'] = 16
    P['alive_by_team']['items']['maximum'] = 5
    for k, sch in dict(sounds={'type': 'array', 'items': {'type': 'object', 'additionalProperties': False,
                                                         'required': ['type', 'direction', 'distance_band'],
                                                         'properties': {'type': {'type': 'string'},
                                                                        'direction': {'enum': ['self', 'unknown', 'left', 'right', 'center']},
                                                                        'distance_band': {'enum': ['self', 'unknown', 'near', 'mid', 'far']}}}},
                       period={'type': 'string'}, overtime_number={'type': 'integer', 'minimum': 0},
                       win_target={'type': 'integer', 'minimum': 1}, buy_deadline_tick={'type': 'integer', 'minimum': 0},
                       loss_level={'type': 'integer', 'minimum': 0, 'maximum': 4}).items():
        P[k] = sch
    s['required'] = s['required'] + ['sounds']
    me = P['me']['properties']
    me['active_slot']['maximum'] = 2
    me['weapons']['minItems'] = me['weapons']['maxItems'] = 3
    wi = me['weapons']['items']['properties']
    wi['aim_punch'] = {'type': 'object'}; wi['inaccuracy'] = {'type': 'number'}
    wi['trigger_state'] = {'type': ['object', 'null']}; wi['reload_state'] = {'type': ['object', 'null']}
    for k, t in dict(walk='boolean', quiet='boolean', duck='boolean').items():
        me[k] = {'type': t}
    me['zoom_level'] = {'type': 'integer', 'minimum': 0, 'maximum': 2}
    me['shot_ready'] = {'type': 'integer'}
    P['map'] = {'type': 'object', 'required': ['id', 'nav', 'sites', 'spawn_pads_by_side', 'route_landmarks', 'ladders'],
                'properties': {'id': {'type': 'string'},
                               'nav': {'type': 'object', 'required': ['nodes', 'edges'],
                                       'properties': {'nodes': {'type': 'array', 'items': {'type': 'object', 'required': ['id', 'position']}},
                                                      'edges': {'type': 'array', 'items': {'type': 'object', 'required': ['from', 'to', 'kind']}}}},
                               'sites': {'type': 'array', 'items': {'type': 'object', 'required': ['id', 'center', 'radius']}},
                               'render': False}}
    P['map']['properties'].pop('render')
    return s


def _gen_obs(job, every, limit):
    out = []
    first = True
    for i, v in raw_views(job, every, limit):
        for s in range(10):
            o = O.build_observation(v, s, None, first=first)
            out.append((i, s, o))
        first = False
    return out


def cmd_schema(a):
    legacy = json.load(open(SCHEMA))
    cur = current_contract_schema(legacy)
    jobs = jobs_with_frames()
    picks = []
    seen = set()
    for j in jobs:                      # one game per map
        m = load_static(j)['id']
        if m not in seen:
            seen.add(m); picks.append(j)
    leg_err = collections.Counter(); cur_err = collections.Counter(); n = 0; leg_bad = 0; cur_bad = 0
    for j in picks:
        for i, s, o in _gen_obs(j, max(1, 40000 // a.frames), a.frames):
            n += 1
            e1 = validate(o, legacy); e2 = validate(o, cur)
            leg_bad += bool(e1); cur_bad += bool(e2)
            for p, m in e1:
                leg_err[(p, m.split(' ')[0])] += 1
            for p, m in e2:
                cur_err[(p, m)] += 1
    r = dict(observations=n, games=len(picks), legacy_schema_valid=round(1 - leg_bad / n, 4),
             current_contract_valid=round(1 - cur_bad / n, 4))
    print(f'schema check: {n} observations from {len(picks)} games (one per map), all seats')
    print(f'  legacy published schema: {r["legacy_schema_valid"]:.4f} valid; violations by path:')
    for k, c in sorted(leg_err.items(), key=lambda x: -x[1])[:30]:
        print('    ', k, c)
    print(f'  current-contract schema (legacy + documented 5.5 patches): {r["current_contract_valid"]:.4f} valid')
    for k, c in cur_err.most_common(20):
        print('    ', k, c)
    r['legacy_violation_paths'] = sorted({k[0] for k in leg_err})
    print('RESULT', json.dumps(dict(schema=r)))
    return r


# ============================================================================ official agent
ACT_NUM = ('move_forward', 'move_right', 'yaw_rate', 'pitch_rate', 'climb')
ACT_BOOL = ('jump', 'crouch', 'duck', 'walk', 'fire', 'fire_secondary', 'reload', 'sprint', 'ads')
ACT_ENUM = dict(ladder=('none', 'attach', 'detach'), use=('none', 'plant', 'defuse', 'pickup'),
                throw=('none', 'hegrenade', 'flashbang', 'smokegrenade', 'molotov', 'incgrenade', 'decoy'),
                throw_state=('idle', 'prime', 'release', 'cancel'), throw_mode=('full', 'lob', 'drop'))


def action_ok(a):
    if not isinstance(a, dict):
        return 'not a dict'
    keys = set(ACT_NUM) | set(ACT_BOOL) | set(ACT_ENUM) | {'weapon_slot', 'zoom_level', 'buy', 'refund_item_id', 'drop',
                                                           'pickup_id', 'signal', 'message'}
    for k, v in a.items():
        if k not in keys:
            return f'extra key {k}'
        if k in ACT_NUM and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 1):
            return f'bad {k}={v!r}'
        if k in ACT_BOOL and not isinstance(v, bool):
            return f'bad {k}={v!r}'
        if k in ACT_ENUM and v not in ACT_ENUM[k]:
            return f'bad {k}={v!r}'
        if k in ('weapon_slot', 'zoom_level') and (isinstance(v, bool) or v not in (0, 1, 2)):
            return f'bad {k}={v!r}'
        if k == 'signal' and (isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 15):
            return f'bad {k}'
        if k in ('buy', 'drop') and not isinstance(v, str):
            return f'bad {k}'
        if k in ('pickup_id', 'refund_item_id') and v is not None and not (isinstance(v, str) and 0 < len(v) <= 128):
            return f'bad {k}'
    return None


def cmd_agent(a):
    spec = importlib.util.spec_from_file_location('kit_agent', AGENT)
    jobs = jobs_with_frames()
    picks, seen = [], set()
    for j in jobs:
        m = load_static(j)['id']
        if m not in seen:
            seen.add(m); picks.append(j)
    calls = 0; errors = collections.Counter(); bad = collections.Counter(); nonempty = 0; tmax = 0.0; ttot = 0.0
    tfirst = []
    for j in picks:
        mods = []
        for s in range(10):
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            mod.init({'seat': s, 'weights_dir': '.'})
            mods.append(mod)
        first = True
        # decisions are every 3 ticks; frames are 24 Hz -> use every frame as a decision sample
        for i, v in raw_views(j, 1, a.frames):
            for s in range(10):
                o = O.build_observation(v, s, None, first=first)
                o = json.loads(json.dumps(o))            # wire round trip (as the platform sends JSON)
                t0 = time.process_time()
                try:
                    act = mods[s].act(o)
                    err = action_ok(act)
                    if err:
                        bad[err] += 1
                    elif act:
                        nonempty += 1
                except Exception as ex:                  # noqa: BLE001
                    errors[f'{type(ex).__name__}: {ex}'[:160]] += 1
                dt = time.process_time() - t0
                if first:
                    tfirst.append(dt)
                else:
                    tmax = max(tmax, dt); ttot += dt
                calls += 1
            first = False
    r = dict(calls=calls, games=len(picks), exceptions=sum(errors.values()), illegal_actions=sum(bad.values()),
             nonempty_actions=nonempty, max_cpu_ms_later_calls=round(tmax * 1000, 2),
             mean_cpu_ms=round(ttot / max(1, calls - len(tfirst)) * 1000, 3), max_cpu_ms_first=round(max(tfirst) * 1000, 2))
    print(f'official agent: {calls} act() calls over {len(picks)} games x 10 seats')
    for k, v in r.items():
        print(f'  {k:24s} {v}')
    for k, n in errors.most_common(10):
        print('  EXC', n, k)
    for k, n in bad.most_common(10):
        print('  BAD', n, k)
    print('RESULT', json.dumps(dict(agent=r)))
    return r


# ============================================================================ audio emission
def _audio_job(job):
    F = Frames(job, side=True)
    ev = collections.defaultdict(list)
    for l in open(os.path.join(REC, job, 'events.jsonl')):
        e = json.loads(l)
        ev[e['match_tick']].append(e)
    em = O.AudioEmitter()
    c = collections.defaultdict(lambda: [0, 0, 0])   # kind -> [tp, fp, fn]   per frame multiset (kind, source)
    n = min(len(F.side), len(F.mt))
    prev = [F.pl(0, s) for s in range(10)]
    for f in range(1, n):
        cur = [F.pl(f, s) for s in range(10)]
        t0, t1 = F.mt[f - 1], F.mt[f]
        evs = [e for t in range(int(t0) + 1, int(t1) + 1) for e in ev.get(t, [])]
        em.step(prev, cur, evs, int(t1))
        pred = collections.Counter((a['kind'], a['source'], bool(a.get('local_only'))) for a in em.flush())
        act = collections.Counter()
        seen = set()
        for a in F.side[f]['au']:
            key = (a['kind'], a['source'], tuple(a['position']) if a['position'] else None, a['local_only'])
            if key in seen:
                continue
            seen.add(key)
            act[(a['kind'], a['source'], bool(a['local_only']))] += 1
        for k in set(pred) | set(act):
            tp = min(pred[k], act[k])
            c[k[0]][0] += tp; c[k[0]][1] += pred[k] - tp; c[k[0]][2] += act[k] - tp
        prev = cur
    return {k: v for k, v in c.items()}


def cmd_audio(a):
    from multiprocessing import Pool
    jobs = jobs_with_frames()[:a.jobs]
    with Pool(min(NPROC, len(jobs))) as pool:
        res = pool.map(_audio_job, jobs)
    c = collections.defaultdict(lambda: [0, 0, 0])
    for r in res:
        for k, v in r.items():
            for i in range(3):
                c[k][i] += v[i]
    out = {}
    print(f'AudioEmitter vs recorded audio_events ({len(jobs)} games; per 24 Hz frame, (kind, source) multiset, banks merged)')
    print(f'{"kind":20s} {"recorded":>8s} {"precision":>9s} {"recall":>7s}')
    for k in sorted(c, key=lambda k: -(c[k][0] + c[k][2])):
        tp, fp, fn = c[k]
        out[k] = dict(recorded=tp + fn, precision=round(tp / max(1, tp + fp), 4), recall=round(tp / max(1, tp + fn), 4))
        print(f'{k:20s} {tp + fn:8d} {out[k]["precision"]:9.4f} {out[k]["recall"]:7.4f}')
    print('RESULT', json.dumps(dict(audio=out)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['views', 'state', 'schema', 'agent', 'audio', 'all'])
    ap.add_argument('--jobs', type=int, default=100)
    ap.add_argument('--timing', default='mix', choices=['prev', 'cur', 'mix'])
    ap.add_argument('--stride', type=int, default=6)
    ap.add_argument('--frames', type=int, default=400)
    a = ap.parse_args()
    cmds = ['views', 'state', 'schema', 'agent', 'audio'] if a.cmd == 'all' else [a.cmd]
    for c in cmds:
        globals()['cmd_' + c](a)


if __name__ == '__main__':
    main()
