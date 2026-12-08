"""Full weapon-state replay vs recordings (all three slots, streamed from frames.jsonl.gz).

usage: python3 validate/weapons_full.py [--procs N] [--json out.json] <rec_dir> [<rec_dir> ...]

Two modes, both driven only by public events (fire pellet 0 -> do_fire, draw -> do_switch, reload_start -> do_reload;
passive per-tick advance does recoil decay, reload commit and finish on its own):
  step : start from the recorded state at frame f, replay ticks (t_f, t_{f+1}], compare every field at f+1.
  run  : start from a recorded frame and keep replaying without resync until an inventory change (buy / pickup / drop /
         round change / death / item ids differ); compare at every frame.  Shows the absence of drift.
Also checks that every recorded action was legal for our gates (fire: shot_ready / switch_until / reload / ammo;
reload: can_reload; draw: can_switch) and that our reload_commit / reload_finish / reload_cancel outputs coincide with
the recorded events (same tick).  Zoom: recorded zoom_level must be 0 while reloading, <= the weapon's zoom levels,
zoom_fov == zoomFovs[level], ads_progress == (level > 0).
"""
import sys, os, json, gzip, collections, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim.weapons import WeaponSystem, Weapon
from fpssim.common import WEAPONS

WFIELDS = ('ammo', 'reserve', 'shot_ready', 'reload_until', 'shots', 'last_shot', 'reload_commit', 'reload_committed',
           'trigger_last_tick', 'inaccuracy', 'ap', 'inaccuracy_1e-3', 'ap_1e-4')
INV_EVENTS = ('buy', 'pickup', 'drop', 'item_create', 'item_destroy', 'refund', 'consume')


def wview(w):
    """comparable dict from a frame weapon dict or our Weapon."""
    if w is None: return None
    if isinstance(w, Weapon):
        s = w.state(0)
    else:
        s = w
    rs = s.get('reload_state') or {}
    ap = s.get('aim_punch') or {}
    v = dict(id=s['id'], item=s.get('item_id'), ammo=s['ammo'], reserve=s['reserve'], shot_ready=s.get('shot_ready') or 0,
                reload_until=s.get('reload_until'), shots=s.get('shots') or 0, last_shot=s.get('last_shot'),
                reload_commit=rs.get('commit'), reload_committed=bool(rs.get('committed')),
                inaccuracy=float(s.get('inaccuracy') or 0.0), **{'inaccuracy_1e-3': float(s.get('inaccuracy') or 0.0)},
                ap=tuple(float(ap.get(k, 0.0) or 0.0) for k in ('pitch', 'yaw', 'velPitch', 'velYaw', 'index')))
    v['ap_1e-4'] = v['ap']
    v['trigger_last_tick'] = (s.get('trigger_state') or {}).get('last_tick')
    return v


def same(k, a, b):
    if k == 'inaccuracy': return abs(a - b) <= 1e-6 + 1e-4 * abs(b)
    if k == 'ap': return all(abs(x - y) <= 1e-6 + 1e-4 * abs(y) for x, y in zip(a, b))
    if k == 'inaccuracy_1e-3': return abs(a - b) <= 1e-3      # loose: recoil.py is owned elsewhere (validate/recoil.py)
    if k == 'ap_1e-4': return all(abs(x - y) <= 1e-4 for x, y in zip(a[:2], b[:2]))   # punch pitch/yaw within 1e-4 rad
    return a == b


def apply_events(ws, t, evs, chk, out_ev):
    """Apply this seat's recorded events at tick t to ws; record legality and our emitted outputs."""
    for e in evs:
        ty = e['type']
        if ty == 'draw':
            slot = next((i for i, w in enumerate(ws.slots) if w is not None and w.id == e['weapon']), None)
            if slot is None: chk['draw_unknown_weapon'] += 1; continue
            if slot == ws.active: chk['draw_same_slot'] += 1; continue
            chk['draw_ok' if ws.can_switch(t, slot) else 'draw_illegal'] += 1
            out_ev.extend((t, k, w.id) for k, w in ws.do_switch(t, slot))
        elif ty == 'reload_start':
            w = ws.weapon()
            if w is None or w.id != e['weapon']: chk['reload_wrong_weapon'] += 1; continue
            ok = ws.can_reload(t)
            chk['reload_ok' if ok else 'reload_illegal'] += 1
            if not ok: chk['reload_illegal_detail:%s' % ('reloading' if w.reload_until is not None else 'switch' if t < ws.switch_until else 'full/empty')] += 1
            if bool(e.get('empty')) != (w.ammo == 0): chk['reload_empty_flag_mismatch'] += 1
            out_ev.extend((t, k, ww.id) for k, ww in ws.do_reload(t))
        elif ty in ('plant_start', 'defuse_start'):          # objective start cancels a running reload
            out_ev.extend((t, k, w.id) for k, w in ws.cancel_reload(t))
        elif ty == 'fire':
            w = ws.weapon()
            if w is None or w.id != e['weapon']: chk['fire_wrong_weapon'] += 1; continue
            ok = ws.can_fire(t, edge=True)
            chk['fire_ok' if ok else 'fire_illegal'] += 1
            if not ok:
                why = 'shot_ready' if t < w.shot_ready else 'switch' if t < ws.switch_until else 'reloading' if w.reload_until is not None else 'ammo'
                chk['fire_illegal:' + why] += 1
            out_ev.extend((t, k, ww.id) for k, ww in ws.do_fire(t))


def check_zoom(p, stats):
    w = (p.get('weapons') or [None] * 3)[p.get('active_slot') or 0] if p.get('active_slot') is not None else None
    zl = p.get('zoom_level') or 0
    fovs = WEAPONS[w['id']].get('zoomFovs', [90]) if w else [90]
    ok = zl <= len(fovs) - 1 and (zl == 0 or w.get('reload_until') is None) and p.get('zoom_fov', 90) == fovs[min(zl, len(fovs) - 1)] \
        and float(p.get('ads_progress') or 0) == (1.0 if zl > 0 else 0.0)
    stats['zoom_consistent' if ok else 'zoom_inconsistent'] += 1
    if zl > 0: stats['zoom_frames_zoomed:%s' % w['id']] += 1


DEBUG = collections.Counter() if os.environ.get('WF_DEBUG') else None


def compare(ws, p, res, mode, perw, ctx=None):
    for i in range(3):
        rw = (p.get('weapons') or [None] * 3)[i]
        ow = ws.slots[i]
        a, b = wview(ow), wview(rw)
        if a is None or b is None:
            res[mode]['slot_none_mismatch' if (a is None) != (b is None) else 'slot_none_ok'] += 1
            continue
        for k in WFIELDS:
            ok = same(k, a[k], b[k])
            res[mode]['%s:%s' % (k, 'ok' if ok else 'bad')] += 1
            if not ok:
                perw[mode]['%s:%s' % (b['id'], k)] += 1
                if DEBUG is not None and k not in ('ap', 'ap_1e-4', 'inaccuracy', 'inaccuracy_1e-3') and DEBUG[mode, ctx[:2]] < 2 and DEBUG[mode] < 30:
                    DEBUG[mode] += 1; DEBUG[mode, ctx[:2]] += 1
                    print('DEBUG', mode, ctx, 'slot', i, k, 'ours', a[k], 'rec', b[k], 'ours_w', {x: a[x] for x in ('ammo', 'reserve', 'reload_until', 'reload_commit')},
                          'rec_w', {x: b[x] for x in ('ammo', 'reserve', 'reload_until', 'reload_commit')}, file=sys.stderr)
    for k, ov in (('active_slot', ws.active), ('switch_until', ws.switch_until)):
        ok = (p.get(k) or 0) == (ov or 0)
        res[mode]['%s:%s' % (k, 'ok' if ok else 'bad')] += 1


def run_rec(rec):
    evs_by = collections.defaultdict(lambda: collections.defaultdict(list))   # seat -> tick -> [events]
    inv_ticks = collections.defaultdict(set)
    rec_out = collections.defaultdict(set)                                     # (seat) -> {(t, kind, wid)}
    for line in open(os.path.join(rec, 'events.jsonl')):
        e = json.loads(line); ty = e['type']
        if ty == 'fire' and e.get('pellet', 0) != 0: continue
        if ty in ('fire', 'draw', 'reload_start', 'plant_start', 'defuse_start'):
            evs_by[e['player']][e['match_tick']].append(e)
        if ty in ('reload_commit', 'reload_finish', 'reload_cancel', 'reload_start', 'draw'):
            rec_out[e['player']].add((e['match_tick'], ty, e['weapon']))
        if ty in INV_EVENTS:
            s = e.get('seat', e.get('player'))
            if s is not None: inv_ticks[s].add(e['match_tick'])
    res = collections.defaultdict(collections.Counter); perw = collections.defaultdict(collections.Counter)
    run_ws = {}; our_out = collections.defaultdict(set); covered = collections.defaultdict(list)
    prev = None
    for line in gzip.open(os.path.join(rec, 'frames.jsonl.gz')):
        d = json.loads(line); tb = d['match_tick']
        for p in d['players']:
            if p.get('alive'): check_zoom(p, res['zoom'])
        if prev is not None and prev['round_index'] == d['round_index']:
            ta = prev['match_tick']
            for s, (pa, pb) in enumerate(zip(prev['players'], d['players'])):
                if not (pa.get('alive') and pb.get('alive')):
                    run_ws.pop(s, None); continue
                ids_a = [w and w.get('item_id') for w in pa.get('weapons') or []]
                ids_b = [w and w.get('item_id') for w in pb.get('weapons') or []]
                inv = ids_a != ids_b or any(ta < t <= tb for t in inv_ticks[s])
                if inv:
                    res['step']['skip_inventory'] += 1; run_ws.pop(s, None); continue
                crouch = bool(pb.get('crouch')); air = not pb.get('grounded', True)
                # step mode
                ws = WeaponSystem.from_frame(pa); out_ev = []
                for t in range(ta + 1, tb + 1):
                    out_ev.extend((t, k, w.id) for k, w in ws.advance(t, crouch, air))
                    apply_events(ws, t, evs_by[s].get(t, ()), res['legal'], out_ev)
                compare(ws, pb, res, 'step', perw, (os.path.basename(rec.rstrip('/')), s, ta, tb))
                our_out[s].update(x for x in out_ev if x[1] in ('reload_commit', 'reload_finish', 'reload_cancel'))
                covered[s].append((ta, tb))
                # run mode
                rw = run_ws.get(s)
                if rw is None:
                    run_ws[s] = WeaponSystem.from_frame(pb); res['run']['sync'] += 1
                else:
                    sink = []; dummy = collections.Counter()
                    for t in range(ta + 1, tb + 1):
                        rw.advance(t, crouch, air)
                        apply_events(rw, t, evs_by[s].get(t, ()), dummy, sink)
                    compare(rw, pb, res, 'run', perw, (os.path.basename(rec.rstrip('/')), s, ta, tb))
        else:
            run_ws = {}
        prev = d
    # reload event timing: recorded commit/finish/cancel inside covered windows vs ours
    for s, wins in covered.items():
        wins.sort()
        import bisect
        starts = [a for a, b in wins]
        def inside(t):
            i = bisect.bisect_right(starts, t - 1) - 1
            return i >= 0 and wins[i][0] < t <= wins[i][1]
        rset = {x for x in rec_out[s] if x[1] in ('reload_commit', 'reload_finish', 'reload_cancel') and inside(x[0])}
        oset = our_out[s]
        for k in ('reload_commit', 'reload_finish', 'reload_cancel'):
            r = {x for x in rset if x[1] == k}; o = {x for x in oset if x[1] == k}
            res['reload_events'][k + ':recorded'] += len(r); res['reload_events'][k + ':matched'] += len(r & o)
            res['reload_events'][k + ':ours_unmatched'] += len(o - r)
    return {k: dict(v) for k, v in res.items()}, {k: dict(v) for k, v in perw.items()}


def summarize(tot):
    lines = []
    for mode in ('step', 'run'):
        m = tot.get(mode, {})
        ks = sorted({k.rsplit(':', 1)[0] for k in m if k.endswith(':ok') or k.endswith(':bad')})
        lines.append('[%s] windows skipped (inventory change): %d  run syncs: %d' % (mode, m.get('skip_inventory', 0), tot.get('run', {}).get('sync', 0)))
        for k in ks:
            ok, bad = m.get(k + ':ok', 0), m.get(k + ':bad', 0)
            lines.append('  %-18s %8d / %8d  exact %.5f' % (k, ok, ok + bad, ok / max(1, ok + bad)))
    lines.append('[legality] ' + json.dumps(tot.get('legal', {}), sort_keys=True))
    lines.append('[reload events] ' + json.dumps(tot.get('reload_events', {}), sort_keys=True))
    lines.append('[zoom] ' + json.dumps(tot.get('zoom', {}), sort_keys=True))
    return '\n'.join(lines)


def main(argv):
    procs = 8; out = None; recs = []
    it = iter(argv)
    for a in it:
        if a == '--procs': procs = int(next(it))
        elif a == '--json': out = next(it)
        else: recs.append(a)
    from multiprocessing import Pool
    with Pool(min(procs, len(recs))) as pool:
        parts = pool.map(run_rec, recs)
    tot = collections.defaultdict(collections.Counter); perw = collections.defaultdict(collections.Counter)
    for r, pw in parts:
        for k, v in r.items(): tot[k].update(v)
        for k, v in pw.items(): perw[k].update(v)
    tot = {k: dict(v) for k, v in tot.items()}
    print(summarize(tot))
    print('[worst per weapon:field step]', collections.Counter(perw.get('step', {})).most_common(12))
    print('[worst per weapon:field run]', collections.Counter(perw.get('run', {})).most_common(12))
    if out: json.dump(dict(total=tot, per_weapon={k: dict(v) for k, v in perw.items()}, recs=[os.path.basename(r.rstrip('/')) for r in recs]), open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
