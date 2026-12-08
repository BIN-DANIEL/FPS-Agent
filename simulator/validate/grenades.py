"""Grenade / utility alignment against the platform recordings.

usage: python3 -m validate.grenades --rec <rec_dir> --ext <extract_dir> --assets <dust2_assets_dir> [--out r.json]

<extract_dir> is produced by tools/grenade_extract.py (projectile world records with 120 Hz paths, smoke records
and compact player states).  Sections (each prints counts, exact fractions and error quantiles):

  throw     model spawn point / initial velocity from the thrower's recorded state at the throw tick vs the
            recorded projectile (exact when a 24 Hz frame falls on the throw tick, else linearly interpolated
            thrower state), throw_ready = T+24, throw tick phase.
  traj      teacher-forced: start from the first recorded projectile record (position, velocity) and simulate;
            compare every recorded 120 Hz path point, bounce events (tick, position) and detonation (tick, pos).
  e2e       end-to-end: model throw from the thrower state (exact frames only) -> bounces / detonation.
  smoke     smoke world record (created, centre, expiry) and bullet/explosion carves vs fire events.
  fire      fire cells recomputed from the recorded ignition point; per-tick fire damage (tick, target) vs hit
            events (players interpolated to the damage tick).
  he        HE damage per victim vs hit events.
  flash     affected set / duration / hold / fade / alpha vs flash events; blind_until/blind_start in frames.
"""
import argparse
import bisect
import collections
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim import grenades as G          # noqa: E402
from fpssim.trimesh import TriMesh        # noqa: E402


def q(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), p50=float(np.percentile(v, 50)), p90=float(np.percentile(v, 90)),
                p99=float(np.percentile(v, 99)), max=float(v.max()))


def frac(v, tol):
    v = [x for x in v if x is not None]
    return (sum(1 for x in v if abs(x) <= tol), len(v))


# ------------------------------------------------------------------------------------------------ data access
class Game:
    def __init__(self, rec, ext_file, assets, worlds):
        d = json.load(open(ext_file))
        self.job = d['job']
        self.pk = {k: i for i, k in enumerate(d['pkeys'])}
        self.traj = d['traj']; self.proj = d['proj']; self.smokes = d['smokes']
        self.frames = {int(t): v for t, v in d['frames'].items()}
        self.ticks = sorted(self.frames)
        self.events = [json.loads(l) for l in open(os.path.join(rec, self.job, 'events.jsonl'))]
        st = json.loads(open(os.path.join(rec, self.job, 'static.json')).readline())['map']
        self.map = st['id']
        if self.map not in worlds:
            if st.get('boxes'):
                worlds[self.map] = G.BoxContact(st)
            else:
                col = st['collision'][0]
                path = os.path.join(assets, col['positions']['path'])
                if not os.path.exists(path):
                    path = os.path.join(assets, 'map_positions.f32')
                worlds[self.map] = G.MeshContact(TriMesh(path, col['basis'], col['offset']))
        self.world = worlds[self.map]

    def row(self, t, seat):
        r = self.frames[t][seat]
        return {k: r[i] for k, i in self.pk.items()}

    def players_at(self, T, before=False):
        """Player dicts at the end of tick T (exact frame or linear interpolation between frames <=3 ticks apart).
        before=True: the latest frame strictly before T for discrete fields (armor / alive / hp)."""
        if T in self.frames and not before:
            return [self.row(T, s) for s in range(10)], True
        i = bisect.bisect_left(self.ticks, T)
        if i == 0 or i >= len(self.ticks):
            return None, False
        t0, t1 = self.ticks[i - 1], self.ticks[i]
        if t1 == T:
            t0 = t1 if not before else t0
        if t1 - t0 > 3:
            return None, False
        w = 0.0 if t1 == t0 else (T - t0) / (t1 - t0)
        out = []
        for s in range(10):
            a, b = self.row(t0, s), self.row(t1, s)
            r = dict(a)
            for k in ('x', 'y', 'z', 'vx', 'vy', 'vz', 'pitch'):
                if a[k] is not None and b[k] is not None:
                    r[k] = a[k] + (b[k] - a[k]) * w
            dy = (b['yaw'] - a['yaw'] + math.pi) % (2 * math.pi) - math.pi
            r['yaw'] = a['yaw'] + dy * w
            out.append(r)
        return out, False


def mk_player(r):
    return dict(seat=r['seat'], team=r['team'], alive=r['alive'], x=r['x'], y=r['y'], z=r['z'], yaw=r['yaw'],
                pitch=r['pitch'], vx=r['vx'], vy=r['vy'], vz=r['vz'], crouch=r['crouch'], armor=r['armor'] or 0.0,
                helmet=r['helmet'], hp=r['hp'])


def new_proj(gs, it, info, pos, vel, t0, resting=False):
    g = G.Projectile()
    g.id = it; g.kind = info['kind']; g.owner = info['owner']; g.team = info['team']
    g.x, g.y, g.z = pos; g.vx, g.vy, g.vz = vel
    g.mode = info.get('throw_mode', 'full'); g.strength = info.get('throw_strength', 1.0)
    g.born = info['born']; g.detonate = info['detonate']
    g.resting = bool(resting); g.ignite = False; g.bounces = 0
    g.last_bounce = info.get('last_bounce'); g.path = [(t0, tuple(pos))]
    gs.projectiles.append(g)
    return g


def run_proj(gs, g, t0, t_end):
    """step from t0+1 to t_end (or until gone); returns (path dict tick->pos, events)."""
    path = {t0: (g.x, g.y, g.z)}; evs = []
    for t in range(int(t0) + 1, int(t_end) + 1):
        if g not in gs.projectiles:
            break
        evs += gs.step(t, [])
        for tt, p in g.path[-3:]:
            path[tt] = p
    return path, evs


def compare_events(rec_b, sim_b):
    """ordered pairing of bounce lists [(tick,pos)] -> (count_equal, [dtick], [dpos])"""
    dt, dp = [], []
    for a, b in zip(rec_b, sim_b):
        dt.append(b[0] - a[0]); dp.append(math.dist(a[1], b[1]))
    return len(rec_b) == len(sim_b), dt, dp


# ------------------------------------------------------------------------------------------------ sections
def sec_throw(games, R):
    S = collections.defaultdict(list); C = collections.Counter()
    for gm in games:
        for e in gm.events:
            if e['type'] != 'throw':
                continue
            C['throws'] += 1
            C['tick_mod3_%d' % (e['match_tick'] % 3)] += 1
            T = e['match_tick']; it = e['item_id']
            i = bisect.bisect_left(gm.ticks, T)
            if i < len(gm.ticks) and gm.ticks[i] - T <= 3:
                tr = gm.row(gm.ticks[i], e['player'])['throw_ready']
                C['throw_ready_T+24'] += tr == T + 24; C['throw_ready_n'] += 1
            info = gm.proj.get(it, {}).get('info')
            if info is None:
                C['no_world_record'] += 1; continue
            ps, exact = gm.players_at(T)
            if ps is None:
                C['no_state'] += 1; continue
            p = mk_player(ps[e['player']]); p['nades'] = {e['kind']: 1}
            gs = G.GrenadeSystem(gm.world)
            ev = gs.throw(p, e['kind'], info['throw_mode'], T, item_id=it)
            g = gs.projectiles[0]
            tag = 'exact' if exact else 'interp'
            S['spawn_err_' + tag].append(math.dist(ev['position'], e['position']))
            gs.step(T, [])
            rows = {r[0]: r for r in gm.proj[it]['rows']}
            if T in rows:
                S['vel_err_' + tag].append(math.dist((g.vx, g.vy, g.vz), rows[T][2]))
                S['pos_T_err_' + tag].append(math.dist((g.x, g.y, g.z), rows[T][1]))
            C['mode_' + info['throw_mode']] += 1
    R['throw'] = dict(counts=dict(C), **{k: dict(q(v), exact_1e6=frac(v, 1e-6)) for k, v in S.items()})


def sec_traj(games, R):
    S = collections.defaultdict(list); C = collections.Counter(); bad = []
    for gm in games:
        evi = collections.defaultdict(list)
        for e in gm.events:
            if e.get('item_id') and e['type'] in ('bounce', 'detonate'):
                evi[e['item_id']].append(e)
        for it, pr in gm.proj.items():
            info = pr['info']; r0 = pr['rows'][0]
            t0, pos, vel, resting = r0[0], r0[1], r0[2], r0[3]
            tr = gm.traj.get(it, [])
            gs = G.GrenadeSystem(gm.world)
            g = new_proj(gs, it, info, pos, vel, t0, resting)
            rdet = [e for e in evi[it] if e['type'] == 'detonate' and e.get('effect') == 'detonate']
            t_end = rdet[0]['match_tick'] if rdet else int(tr[-1][0]) if tr else t0
            path, evs = run_proj(gs, g, t0, t_end + 2)
            errs = [math.dist(path[p[0]], p[1:]) for p in tr if p[0] > t0 and p[0] in path]
            mx = max(errs) if errs else 0.0
            C['n'] += 1; C['path_exact_1e-6'] += mx < 1e-6; C['path_within_1cm'] += mx < 0.01
            S['path_max_err'].append(mx)
            rb = [(e['match_tick'], e['position']) for e in evi[it] if e['type'] == 'bounce' and e['match_tick'] > t0]
            sb = [(e['match_tick'], e['position']) for e in evs if e['type'] == 'bounce']
            if not rdet:
                sb = [b for b in sb if b[0] <= t_end]
            ok, dt, dp = compare_events(rb, sb)
            C['bounce_count_equal'] += ok; C['bounces_rec'] += len(rb); C['bounces_sim'] += len(sb)
            S['bounce_dtick'] += dt; S['bounce_dpos'] += dp
            sdet = [e for e in evs if e['type'] == 'detonate' and e.get('effect') == 'detonate']
            if rdet:
                C['det_rec'] += 1
                if sdet:
                    C['det_both'] += 1
                    S['det_dtick'].append(sdet[0]['match_tick'] - rdet[0]['match_tick'])
                    S['det_dpos'].append(math.dist(sdet[0]['position'], rdet[0]['position']))
                    # recorded 36-tick detonation path
                    rp = rdet[0].get('path') or []
                    pe = [math.dist(path[p['tick']], p['position']) for p in rp if p['tick'] in path]
                    if pe:
                        S['det_path_max_err'].append(max(pe))
            else:
                C['no_rec_det(round_end)'] += 1
            if mx > 1e-3:
                bad.append(dict(map=gm.map, job=gm.job[:8], item=it, kind=info['kind'], max_err=mx,
                                first_bad=next((p[0] - t0 for p in tr if p[0] > t0 and p[0] in path
                                                and math.dist(path[p[0]], p[1:]) > 1e-3), None)))
    R['traj'] = dict(counts=dict(C), mismatches=bad,
                     **{k: dict(q(v), exact=frac(v, 1e-6 if 'pos' in k or 'err' in k else 0)) for k, v in S.items()})


def sec_e2e(games, R):
    S = collections.defaultdict(list); C = collections.Counter()
    for gm in games:
        evi = collections.defaultdict(list)
        for e in gm.events:
            if e.get('item_id') and e['type'] in ('bounce', 'detonate'):
                evi[e['item_id']].append(e)
        for e in gm.events:
            if e['type'] != 'throw' or e['item_id'] not in gm.proj:
                continue
            T = e['match_tick']
            if T not in gm.frames:
                continue
            info = gm.proj[e['item_id']]['info']
            ps, _ = gm.players_at(T)
            p = mk_player(ps[e['player']]); p['nades'] = {e['kind']: 1}
            gs = G.GrenadeSystem(gm.world)
            gs.throw(p, e['kind'], info['throw_mode'], T, item_id=e['item_id'])
            g = gs.projectiles[0]
            rdet = [x for x in evi[e['item_id']] if x['type'] == 'detonate' and x.get('effect') == 'detonate']
            if not rdet:
                continue
            evs = gs.step(T, [])
            path, ev2 = run_proj(gs, g, T, rdet[0]['match_tick'] + 2)
            evs += ev2
            C['n'] += 1
            rb = [(x['match_tick'], x['position']) for x in evi[e['item_id']] if x['type'] == 'bounce']
            sb = [(x['match_tick'], x['position']) for x in evs if x['type'] == 'bounce']
            ok, dt, dp = compare_events(rb, sb)
            C['bounce_count_equal'] += ok
            S['bounce_dtick'] += dt; S['bounce_dpos'] += dp
            sdet = [x for x in evs if x['type'] == 'detonate' and x.get('effect') == 'detonate']
            if sdet:
                S['det_dtick'].append(sdet[0]['match_tick'] - rdet[0]['match_tick'])
                S['det_dpos'].append(math.dist(sdet[0]['position'], rdet[0]['position']))
    R['e2e'] = dict(counts=dict(C), **{k: dict(q(v), exact=frac(v, 1e-6 if 'pos' in k else 0)) for k, v in S.items()})


def sec_smoke(games, R):
    S = collections.defaultdict(list); C = collections.Counter()
    for gm in games:
        dets = {e['item_id']: e for e in gm.events if e['type'] == 'detonate' and e.get('kind') == 'smokegrenade'}
        fires = [e for e in gm.events if e['type'] == 'fire' and e.get('weapon') != 'knife']
        rec_carves = set(); smokes = []
        for sid, lst in gm.smokes.items():
            s0 = lst[0][1]
            if s0.get('kind') != 'smokegrenade':
                continue
            smokes.append(s0)
            C['smokes'] += 1
            d = dets.get(s0['id'])
            if d:
                C['created_eq_det_tick'] += s0['created'] == d['match_tick']
                C['expires_eq_created+1080'] += s0['expires'] == s0['created'] + 1080
                S['centre_err'].append(math.dist(s0['position'], (d['position'][0], d['position'][1], d['position'][2] + 1.3)))
            for t, diff in lst:
                for c in diff.get('carves', []) or []:
                    key = (s0['id'], c['type'], c['created'], tuple(round(v, 6) for v in (c.get('start') or c.get('position') or [])))
                    rec_carves.add(key)
        # predicted bullet carves
        pred = set()
        for e in fires:
            t = e['match_tick']
            for s in smokes:
                if s['created'] < t < s['expires'] and \
                        G.point_segment_distance(s['position'], e['from'], e['to']) < s['radius'] + 0.24:
                    pred.add((s['id'], 'bullet', t, tuple(round(v, 6) for v in e['from'])))
        recb = {k for k in rec_carves if k[1] == 'bullet'}
        # world records are sampled at 24 Hz and carves expire after 0.7 s, so every carve is seen
        C['carves_rec'] += len(recb); C['carves_pred'] += len(pred); C['carves_match'] += len(recb & pred)
        C['explosion_carves_rec'] += sum(1 for k in rec_carves if k[1] == 'explosion')
    R['smoke'] = dict(counts=dict(C), **{k: dict(q(v), exact=frac(v, 1e-9)) for k, v in S.items()})


def sec_fire(games, R):
    S = collections.defaultdict(list); C = collections.Counter(); miss = []
    for gm in games:
        hits = collections.defaultdict(set)
        for e in gm.events:
            if e['type'] == 'hit' and e.get('kind') == 'fire':
                hits[(e['player'], e['match_tick'])].add(e['target'])
                S['fire_amount_err'].append(e['amount'] - 8.0)
                S['fire_hp_err'].append(e['hp_damage'] - 8.0)
        smokes = [lst[0][1] for lst in gm.smokes.values() if lst[0][1].get('kind') == 'smokegrenade']
        rend = sorted(e['match_tick'] for e in gm.events if e['type'] == 'round_end')
        for e in gm.events:
            if not (e['type'] == 'detonate' and e.get('effect') == 'fire_started'):
                continue
            j = bisect.bisect_left(rend, e['match_tick'])
            stop = min(e['expires'], rend[j] + 1 if j < len(rend) else e['expires'])   # utilities freeze after round end
            C['fires'] += 1
            gs = G.GrenadeSystem(gm.world)
            gs.tick = e['match_tick']
            gs.smokes = [dict(s, carves=[]) for s in smokes if s['created'] <= e['match_tick'] < s['expires']]
            g = G.Projectile(); g.id = e['item_id']; g.kind = e['kind']; g.owner = e['player']
            g.team = 0 if e['player'] < 5 else 1
            g.x, g.y, g.z = e['position']
            gs._ignite(g)
            f = gs.fires[0] if gs.fires else None
            rc = e['cells']
            if f is None:
                C['cells_none'] += 1; continue
            C['cells_count_eq'] += len(f['cells']) == len(rc)
            if len(f['cells']) == len(rc):
                S['cell_err'].append(max(math.dist(a, b) for a, b in zip(f['cells'], rc)))
            C['expires_eq'] += f['expires'] == e['expires']
            # damage schedule with the recorded cells (players interpolated to each damage tick)
            f['cells'] = [tuple(c) for c in rc]
            team = None
            for t in range(e['match_tick'] + 1, stop):
                if (t - e['match_tick'] - 1) % G.FIRE_DAMAGE_TICKS:
                    continue
                ps, exact = gm.players_at(t, before=False)
                if ps is None:
                    C['dmg_tick_no_state'] += 1; continue
                if team is None:
                    team = ps[e['player']]['team']
                f['team'] = team
                pls = [mk_player(r) for r in ps]
                prev, _ = gm.players_at(t, before=True)
                if prev:
                    for p, r in zip(pls, prev):
                        p['alive'] = r['alive']
                gs.players = pls; gs.events = []; gs.tick = t
                gs._extinguish()
                if not gs.fires:
                    break
                gs._burn(gs.fires[0])
                pred = {x['target'] for x in gs.events if x['type'] == 'hit'}
                rec = hits.get((e['player'], t), set())
                C['dmg_ticks'] += 1
                C['tp'] += len(pred & rec); C['fp'] += len(pred - rec); C['fn'] += len(rec - pred)
                C['tick_exact_state' if exact else 'tick_interp_state'] += 1
                if pred != rec:
                    miss.append(dict(job=gm.job[:8], tick=t, pred=sorted(pred), rec=sorted(rec), exact=exact))
            # recorded hits off-schedule
            for (pl, t), tg in hits.items():
                if pl == e['player'] and e['match_tick'] < t < e['expires'] and (t - e['match_tick'] - 1) % G.FIRE_DAMAGE_TICKS:
                    C['rec_hits_off_schedule'] += len(tg)
    R['fire'] = dict(counts=dict(C), mismatches=miss[:30],
                     **{k: dict(q(v), exact=frac(v, 1e-6)) for k, v in S.items()})


def sec_he(games, R):
    S = collections.defaultdict(list); C = collections.Counter(); rows = []
    for gm in games:
        hits = collections.defaultdict(list)
        for e in gm.events:
            if e['type'] == 'hit' and e.get('kind') == 'explosion':
                hits[e['match_tick']].append(e)
        for e in gm.events:
            if not (e['type'] == 'detonate' and e.get('kind') in ('hegrenade', 'decoy') and e.get('effect') == 'detonate'):
                continue
            T = e['match_tick']
            ps, exact = gm.players_at(T)
            if ps is None:
                C['no_state'] += 1; continue
            prev, _ = gm.players_at(T, before=True)
            pls = [mk_player(r) for r in ps]
            for p, r in zip(pls, prev or ps):
                p['armor'] = r['armor'] or 0.0; p['alive'] = r['alive']
            gs = G.GrenadeSystem(gm.world); gs.tick = T; gs.players = pls; gs.events = []
            gs._explode(e['position'], e['player'], pls[e['player']]['team'], e['kind'])
            pred = {x['target']: x for x in gs.events}
            rec = {x['target']: x for x in hits.get(T, []) if x['player'] == e['player']}
            C['he'] += 1; C['exact_state'] += exact
            C['tp'] += len(set(pred) & set(rec)); C['fp'] += len(set(pred) - set(rec)); C['fn'] += len(set(rec) - set(pred))
            for k in set(pred) & set(rec):
                S['amount_err_' + ('exact' if exact else 'interp')].append(pred[k]['amount'] - rec[k]['amount'])
                S['hp_err'].append(pred[k]['hp_damage'] - rec[k]['hp_damage'])
                S['armor_err'].append(pred[k]['armor_absorbed'] - rec[k]['armor_absorbed'])
            rows.append(dict(job=gm.job[:8], tick=T, exact=exact, pred={k: round(v['amount'], 4) for k, v in pred.items()},
                             rec={k: round(v['amount'], 4) for k, v in rec.items()}))
    R['he'] = dict(counts=dict(C), cases=rows, **{k: dict(q([abs(x) for x in v]), exact=frac(v, 1e-6)) for k, v in S.items()})


def sec_flash(games, R):
    S = collections.defaultdict(list); C = collections.Counter(); miss = []
    for gm in games:
        fl = collections.defaultdict(list)
        for e in gm.events:
            if e['type'] == 'flash':
                fl[e['match_tick']].append(e)
                C['flash_events'] += 1
                C['duration_eq_ceil(hold+fade)'] += e['duration'] == math.ceil((e['hold'] + e['fade']) * 60 - 1e-9)
                i = bisect.bisect_left(gm.ticks, e['match_tick'])
                if i < len(gm.ticks) and gm.ticks[i] - e['match_tick'] <= 3:
                    r = gm.row(gm.ticks[i], e['target'])
                    C['frames_checked'] += 1
                    C['blind_until_eq_T+dur'] += r['blind_until'] == e['match_tick'] + e['duration']
                    C['blind_start_eq_T'] += r['blind_start'] == e['match_tick']
        for e in gm.events:
            if not (e['type'] == 'detonate' and e.get('kind') == 'flashbang'):
                continue
            T = e['match_tick']
            ps, exact = gm.players_at(T)
            if ps is None:
                C['no_state'] += 1; continue
            prev, _ = gm.players_at(T, before=True)
            pls = [mk_player(r) for r in ps]
            for p, r in zip(pls, prev or ps):
                p['alive'] = r['alive']
            gs = G.GrenadeSystem(gm.world); gs.tick = T; gs.players = pls; gs.events = []
            g = G.Projectile(); g.x, g.y, g.z = e['position']; g.owner = e['player']; g.id = e['item_id']
            gs._flash(g)
            pred = {x['target']: x for x in gs.events}
            rec = {x['target']: x for x in fl.get(T, [])}
            tag = 'exact' if exact else 'interp'
            C['detonations_' + tag] += 1
            C['tp_' + tag] += len(set(pred) & set(rec)); C['fp_' + tag] += len(set(pred) - set(rec))
            C['fn_' + tag] += len(set(rec) - set(pred))
            for k in set(pred) & set(rec):
                a, b = pred[k], rec[k]
                S['dur_dtick_' + tag].append(a['duration'] - b['duration'])
                S['hold_err_' + tag].append(abs(a['hold'] - b['hold']))
                S['fade_err_' + tag].append(abs(a['fade'] - b['fade']))
                S['alpha_err_' + tag].append(abs(a['alpha'] - b['alpha']))
            if set(pred) != set(rec):
                miss.append(dict(job=gm.job[:8], tick=T, exact=exact, pred=sorted(pred), rec=sorted(rec)))
    R['flash'] = dict(counts=dict(C), mismatches=miss[:30],
                      **{k: dict(q([abs(x) for x in v]), exact=frac(v, 1e-6 if 'dtick' not in k else 0)) for k, v in S.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rec', required=True); ap.add_argument('--ext', required=True)
    ap.add_argument('--assets', required=True); ap.add_argument('--out')
    ap.add_argument('--sections', default='throw,traj,e2e,smoke,fire,he,flash')
    a = ap.parse_args()
    worlds = {}
    games = [Game(a.rec, f, a.assets, worlds) for f in sorted(glob.glob(os.path.join(a.ext, '*.json')))]
    R = dict(games=len(games), maps=dict(collections.Counter(g.map for g in games)))
    for s in a.sections.split(','):
        globals()['sec_' + s](games, R)
        print('== %s' % s, flush=True)
        print(json.dumps(R[s], indent=1, default=str)[:6000], flush=True)
    if a.out:
        json.dump(R, open(a.out, 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
