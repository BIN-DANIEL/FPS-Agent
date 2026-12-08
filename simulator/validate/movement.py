"""Movement alignment report.  usage: python -m validate.movement <rec_dir|probe_dir> [--blocks N] [--out json]
rec_dir has static.json + frames.npz.  Method (teacher forcing):
  * 20 Hz decision blocks: frame pairs (f,f+1) with tick%3==0 and +3 ticks (one held action).
  * held inputs are NOT recorded; they are inferred per block by search (free-motion closed form candidate +
    coarse grid + local refinement) minimising |v_end - v_model| + 8*|pos_end - pos_model|; walk/crouch/jump/yaw rate from state.
  * report: 1-block (3 tick) position/velocity error, and chained 20-block (1 s) rollouts with those inferred inputs
    (no state resync), split by map and mode.
"""
import sys, os, json, math, argparse, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim.common import WEAPONS
from fpssim.collision import BoxWorld, make_world
from fpssim.movement import Mover, PlayerState, MoveParams, max_speed, wrap


def load(rec):
    z = np.load(os.path.join(rec, 'frames.npz'))
    P = z['P']; cols = [str(x) for x in z['cols']]; G = z['G']
    c = {}
    for i, k in enumerate(cols): c.setdefault(k, i)
    voc = json.loads(str(z['vocab']))
    m = json.loads(open(os.path.join(rec, 'static.json')).readline())['map']
    return P, G, c, voc, m


def make_state(row, c, voc):
    s = PlayerState(x=float(row[c['x']]), y=float(row[c['y']]), z=float(row[c['z']]), vx=float(row[c['vx']]), vy=float(row[c['vy']]),
                    vz=float(row[c['vz']]), yaw=float(row[c['yaw']]), pitch=float(row[c['pitch']]), crouch=bool(row[c['crouch']]),
                    grounded=bool(row[c['grounded']]), last_jump=bool(row[c['last_jump']]), alive=bool(row[c['alive']]))
    mm = {v: k for k, v in voc['movement_mode'].items()}[int(row[c['movement_mode']])]
    s.movement_mode = mm
    return s


def run_block(mv, s0, act, M, world, others, tick0, n=3):
    s = PlayerState(**{k: getattr(s0, k) for k in ('x','y','z','vx','vy','vz','yaw','pitch','crouch','grounded','last_jump','movement_mode','ladder_id','reattach_until','alive','pinned')})
    for k in range(n):
        mv.step(s, act, M, world, others, tick0 + k)
    return s


CAND_DIRS = np.linspace(-math.pi, math.pi, 24, endpoint=False)
CAND_MAGS = (1.0, 0.85, 0.75, 0.5)


def infer_action(mv, s0, snext, base, M, world, others, tick0, n=3):
    """pick (fwd,right) minimising error; base holds walk/crouch/jump/yaw_rate/pitch_rate."""
    best = (1e9, 0.0, 0.0)
    def ev(f, r):
        a = dict(base, move_forward=f, move_right=r)
        s = run_block(mv, s0, a, M, world, others, tick0, n)
        e = math.hypot(s.vx - snext[0], s.vy - snext[1]) + 8 * math.hypot(s.x - snext[3], s.y - snext[4]) + 2 * abs(s.z - snext[5])
        return e
    cands = [(0.0, 0.0)] + [(m * math.cos(d), m * math.sin(d)) for d in CAND_DIRS for m in CAND_MAGS]
    scored = sorted((ev(f, r), f, r) for f, r in cands)[:3]
    best = scored[0]
    step = 0.1
    for it in range(14):
        improved = False
        for e0, f0, r0 in list(scored[:1]):
            for df, dr in ((step,0),(-step,0),(0,step),(0,-step),(step,step),(-step,-step),(step,-step),(-step,step)):
                f2 = max(-1, min(1, f0 + df)); r2 = max(-1, min(1, r0 + dr))
                e = ev(f2, r2)
                if e < best[0] - 1e-12: best = (e, f2, r2); improved = True
        scored = [best]
        if not improved: step *= 0.5
        if step < 1e-3: break
    return best


KIT = os.environ.get('FPS_KIT', './fps_data/fps_platform/kit/data')


def floor_traces(recs, maxn=400000):
    pts = []
    for r in recs:
        P, G, c, voc, m = load(r)
        sel = (P[:, :, c['alive']] > 0) & (P[:, :, c['grounded']] > 0) & (P[:, :, c['movement_mode']] == 0)
        pts.append(np.stack([P[:, :, c['x']][sel], P[:, :, c['y']][sel], P[:, :, c['z']][sel]], 1)[::3])
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    return pts[:maxn]


def main(rec, nblocks=3000, seed=0, rollouts=300, trace_recs=(), force_grid=False):
    P, G, c, voc, m = load(rec)
    inv_w = {v: k for k, v in voc['weapon_id'].items()}
    if force_grid:        # test the approximate GridWorld on a whitebox map (kit mapdata + floor traces), truth known
        from fpssim.collision import GridWorld
        short = m['id'].split('-')[0]
        md = json.load(open(os.path.join(KIT, f'fps-{short}.mapdata.json')))
        traces = floor_traces(list(trace_recs)) if trace_recs else None
        m2 = dict(m); m2['boxes'] = []
        world = GridWorld(m2, md, traces)
        world.B = None
        del world.B
    else:
        traces = floor_traces(list(trace_recs) if trace_recs else ([] if m.get('boxes') else [rec]))
        world = make_world(m, KIT, traces)
    mv = Mover()
    T = G[:, 0].astype(int)
    F = len(P)
    rng = np.random.default_rng(seed)
    cand = []
    for f in range(F - 1):
        if T[f] % 3 or T[f + 1] - T[f] != 3: continue
        for i in range(10):
            a, b = P[f, i], P[f + 1, i]
            if a[c['alive']] > 0 and b[c['alive']] > 0 and a[c['objective_locked']] == 0 and b[c['objective_locked']] == 0 \
               and a[c['movement_mode']] != 2 and b[c['movement_mode']] != 2:
                cand.append((f, i))
    sel = list(rng.choice(len(cand), min(nblocks, len(cand)), replace=False))
    if hasattr(world, 'B'):     # oversample wall-adjacent moving blocks so wall behaviour is actually exercised
        B = world.B; extra = []
        for k, (f, i) in enumerate(cand):
            a = P[f, i]
            if np.hypot(a[c['vx']], a[c['vy']]) < 0.3: continue
            zz = float(a[c['z']])
            gx = np.maximum(B[:, 0] - a[c['x']], a[c['x']] - B[:, 1]); gy = np.maximum(B[:, 2] - a[c['y']], a[c['y']] - B[:, 3])
            if (((np.maximum(gx, gy) - 0.3) < 0.1) & (B[:, 4] < zz + 1.7) & (B[:, 5] > zz + 0.45)).any(): extra.append(k)
        rng.shuffle(extra); sel = list(dict.fromkeys(sel + extra[:max(300, nblocks // 4)]))
    recs = []
    def blockinfo(f, i):
        a, b = P[f, i], P[f + 1, i]
        w = inv_w[int(a[c['weapon_id']])]
        M = max_speed(w, int(a[c['zoom_level']]), mv.p)
        base = dict(walk=bool(a[c['walk']]), crouch=bool(b[c['crouch']]), jump=False,
                    yaw_rate=max(-1, min(1, wrap(b[c['yaw']] - a[c['yaw']]) / (3 * mv.p.yaw_rate * mv.p.dt))),
                    pitch_rate=max(-1, min(1, (b[c['pitch']] - a[c['pitch']]) / (3 * mv.p.pitch_rate * mv.p.dt))))
        if a[c['grounded']] > 0 and b[c['grounded']] == 0 and b[c['vz']] > 3.5: base['jump'] = True
        return a, b, M, base
    for k in sel:
        f, i = cand[k]
        a, b, M, base = blockinfo(f, i)
        s0 = make_state(a, c, voc)
        others = [(P[f, j, c['x']], P[f, j, c['y']], P[f, j, c['z']]) for j in range(10) if j != i and P[f, j, c['alive']] > 0]
        snext = (b[c['vx']], b[c['vy']], b[c['vz']], b[c['x']], b[c['y']], b[c['z']])
        e, fi, ri = infer_action(mv, s0, snext, base, M, world, others, int(T[f]))
        act = dict(base, move_forward=fi, move_right=ri)
        s = run_block(mv, s0, act, M, world, others, int(T[f]))
        mode = 'air' if (a[c['grounded']] == 0 or b[c['grounded']] == 0) else ('crouch' if a[c['crouch']] else ('walk' if a[c['walk']] else 'run'))
        moving = math.hypot(a[c['vx']], a[c['vy']]) > 0.1 or math.hypot(b[c['vx']], b[c['vy']]) > 0.1
        nearwall = False
        if hasattr(world, 'B'):
            B = world.B; zz = float(a[c['z']])
            gx = np.maximum(B[:, 0] - a[c['x']], a[c['x']] - B[:, 1]); gy = np.maximum(B[:, 2] - a[c['y']], a[c['y']] - B[:, 3])
            gap = np.maximum(gx, gy) - 0.3
            nearwall = bool(((gap < 0.4) & (B[:, 4] < zz + 1.7) & (B[:, 5] > zz + 0.45)).any())
        others_close = any(math.hypot(o[0] - a[c['x']], o[1] - a[c['y']]) < 0.8 and abs(o[2] - a[c['z']]) < 1.8 for o in others)
        recs.append(dict(f=int(f), i=int(i), mode=mode, moving=bool(moving), nearwall=nearwall, pcontact=others_close,
                         pos_err=math.hypot(s.x - b[c['x']], s.y - b[c['y']]), z_err=abs(s.z - b[c['z']]),
                         vel_err=math.hypot(s.vx - b[c['vx']], s.vy - b[c['vy']]), inp=(fi, ri)))
    def stats(rs, key):
        v = np.array([r[key] for r in rs])
        if not len(v): return None
        return dict(n=len(v), med=float(np.median(v)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)), max=float(v.max()),
                    frac_lt_1mm=float((v < 1e-3).mean()), frac_lt_1cm=float((v < 1e-2).mean()))
    out = dict(map=m['id'], rec=rec, block3=dict(), rollout_1s=dict())
    groups = {'all': recs}
    for md in ('run', 'walk', 'crouch', 'air'):
        groups[md] = [r for r in recs if r['mode'] == md and r['moving']]
    groups['moving_all'] = [r for r in recs if r['moving']]
    groups['near_wall'] = [r for r in recs if r['moving'] and r['nearwall'] and not r['pcontact']]
    groups['player_contact'] = [r for r in recs if r['moving'] and r['pcontact']]
    groups['free_moving'] = [r for r in recs if r['moving'] and not r['pcontact']]
    for g, rs in groups.items():
        out['block3'][g] = dict(pos=stats(rs, 'pos_err'), z=stats(rs, 'z_err'), vel=stats(rs, 'vel_err'))
    # 1 s rollouts: 24 consecutive recorded frames (~60 ticks); inputs inferred per recorded interval (2 or 3 ticks) from the
    # teacher state at its start, then the model state is chained WITHOUT resync -> measures integration drift only.
    ro = []
    starts = [r for r in recs if r['moving']]
    rng.shuffle(starts)
    def interval_info(fa, i):
        a, b = P[fa, i], P[fa + 1, i]
        n = int(T[fa + 1] - T[fa])
        w = inv_w[int(a[c['weapon_id']])]
        M = max_speed(w, int(a[c['zoom_level']]), mv.p)
        base = dict(walk=bool(a[c['walk']]), crouch=bool(b[c['crouch']]), jump=False,
                    yaw_rate=max(-1, min(1, wrap(b[c['yaw']] - a[c['yaw']]) / (n * mv.p.yaw_rate * mv.p.dt))),
                    pitch_rate=max(-1, min(1, (b[c['pitch']] - a[c['pitch']]) / (n * mv.p.pitch_rate * mv.p.dt))))
        if a[c['grounded']] > 0 and b[c['grounded']] == 0 and b[c['vz']] > 3.5: base['jump'] = True
        return a, b, n, M, base
    for r in starts[:rollouts]:
        f, i = r['f'], r['i']
        if f + 25 >= F: continue
        ok = all(P[g, i, c['alive']] > 0 and P[g, i, c['objective_locked']] == 0 and P[g, i, c['movement_mode']] != 2 for g in range(f, f + 25))
        if not ok: continue
        # skip global stalls (all moving players frozen)
        a0 = P[f, i]; s = make_state(a0, c, voc)
        for fa in range(f, f + 24):
            a, b, n, M, base = interval_info(fa, i)
            sa = make_state(a, c, voc)
            others = [(P[fa, j, c['x']], P[fa, j, c['y']], P[fa, j, c['z']]) for j in range(10) if j != i and P[fa, j, c['alive']] > 0]
            snext = (b[c['vx']], b[c['vy']], b[c['vz']], b[c['x']], b[c['y']], b[c['z']])
            # inference uses an n-tick block from the teacher state
            best = infer_action(mv, sa, snext, base, M, world, others, int(T[fa]), n)
            s = run_block(mv, s, dict(base, move_forward=best[1], move_right=best[2]), M, world, others, int(T[fa]), n)
        bl = P[f + 24, i]
        contact = any(P[g, j, c['alive']] > 0 and abs(P[g, j, c['z']] - P[g, i, c['z']]) < 1.8 and
                      math.hypot(P[g, j, c['x']] - P[g, i, c['x']], P[g, j, c['y']] - P[g, i, c['y']]) < 1.0
                      for g in range(f, f + 25, 4) for j in range(10) if j != i)
        ro.append(dict(contact=bool(contact), pos_err=math.hypot(s.x - bl[c['x']], s.y - bl[c['y']]), z_err=abs(s.z - bl[c['z']]),
                       path=float(math.hypot(bl[c['x']] - a0[c['x']], bl[c['y']] - a0[c['y']]))))
    ro_free = [r for r in ro if not r['contact']]
    out['rollout_1s_no_contact'] = dict(n=len(ro_free), pos=stats(ro_free, 'pos_err'), z=stats(ro_free, 'z_err'))
    out['rollout_1s'] = dict(n=len(ro), pos=stats(ro, 'pos_err'), z=stats(ro, 'z_err'),
                             mean_path_len=float(np.mean([r['path'] for r in ro])) if ro else None)
    return out


def collision_check(rec, maxframes=20000):
    """Does the recorded data ever have a player hull overlapping a blocking box (top > feet+0.45, bottom < head)?
    Whitebox: validates hull half-width 0.3 and the step rule.  Dust2/Mirage: measures how much the 1 m wall voxels
    over-cover (every violation = a recorded player standing inside our walls)."""
    P, G, c, voc, m = load(rec)
    world = make_world(m, KIT, floor_traces([rec]) if not m.get('boxes') else None)
    n = 0; viol = 0; ex = []
    F = min(len(P), maxframes)
    for f in range(0, F, 2):
        for i in range(10):
            a = P[f, i]
            if a[c['alive']] <= 0 or a[c['movement_mode']] == 2: continue
            x, y, z = float(a[c['x']]), float(a[c['y']]), float(a[c['z']])
            h = 1.1 if a[c['crouch']] else 1.8
            bl = world.blockers(x - 0.3 + 1e-3, x + 0.3 - 1e-3, y - 0.3 + 1e-3, y + 0.3 - 1e-3, z, z + h - 1e-3)
            n += 1
            if len(bl) and (bl[:, 5] > z + 0.45 + 1e-3).any():
                viol += 1
                if len(ex) < 3: ex.append((f, i, x, y, z))
    return dict(samples=n, hull_box_violations=viol, rate=viol / max(n, 1), examples=ex)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('rec'); ap.add_argument('--blocks', type=int, default=3000)
    ap.add_argument('--rollouts', type=int, default=200); ap.add_argument('--out'); ap.add_argument('--traces', nargs='*', default=[]); ap.add_argument('--grid', action='store_true', help='use GridWorld even on a whitebox map')
    a = ap.parse_args()
    o = main(a.rec, a.blocks, rollouts=a.rollouts, trace_recs=a.traces, force_grid=a.grid)
    o['floor_traces_from'] = a.traces or 'self'
    o['collision_check'] = collision_check(a.rec)
    print(json.dumps(o, indent=1))
    if a.out: json.dump(o, open(a.out, 'w'), indent=1)
