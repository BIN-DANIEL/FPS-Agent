"""Teacher-forced alignment of fpssim.meshmove (triangle-mesh movement) on Dust2/Mirage recordings.

usage: python -m validate.movement_mesh <rec_dir> [--blocks N] [--procs P] [--out x.json] [--assets DIR] [--variant k=v ...]
needs <rec_dir>/move64.meshmove.npz (tools/meshmove_extract.py: float64 state from frames.jsonl.gz) + static.json.

Method: aligned 3-tick blocks (frame pair with tick t%3==0 and t+3 = exactly one held 20 Hz action), live phase only.
Start from the recorded state at t; walk / crouch / jump / yaw_rate / pitch_rate are read from the recording
(walk at t, crouch at t+3, jump = last_jump at t+3, rates = angle change / 3 ticks); (move_forward, move_right) is
inferred: (1) closed-form free-motion velocity model on a 72x20 polar grid -> best candidates, (2) Gauss-Newton on the
full mesh simulation minimising |dv| + 8|dpos_xy| + 2|dz|.  Reported: 3-tick position / velocity error of the best input.
Scenarios (exclusive, first match): frozen (state identical with v != 0, or during a stall where >= 3 players are identical: not stepped), contact (another player within 0.9 m), static (speed < 0.1 at both ends),
jump (takeoff in block), land (air -> ground), air (airborne throughout), crouch, slope (grounded, |dz| > 1 mm),
wall (hull within 5 cm of a non-walkable triangle above step height), flat.
"""
import argparse, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim.movement import PlayerState, max_speed, wrap
from fpssim import meshmove as MM

ASSETS = os.environ.get('FPS_MESH_ASSETS', './fps_data/ref/assets')
CACHE = os.environ.get('FPS_MESH_CACHE', './fps_data/tmp/meshcache')
DT = 1 / 60

G = {}      # globals for forked workers


def load(rec):
    z = np.load(os.path.join(rec, 'move64.meshmove.npz'))
    cols = json.loads(str(z['cols'])); voc = json.loads(str(z['vocab']))
    nc = {k: i for i, k in enumerate(cols['num'])}; bc = {k: i for i, k in enumerate(cols['bool'])}
    m = json.loads(open(os.path.join(rec, 'static.json')).readline())['map']
    return dict(X=z['X'], B=z['B'], W=z['W'], Z=z['Z'], MMd=z['MM'], T=z['T'], PH=z['PH'], nc=nc, bc=bc, voc=voc, map=m)


def make_state(d, f, i):
    X, B, nc, bc = d['X'], d['B'], d['nc'], d['bc']
    r = X[f, i]; b = B[f, i]
    s = PlayerState(x=r[nc['x']], y=r[nc['y']], z=r[nc['z']], vx=r[nc['vx']], vy=r[nc['vy']], vz=r[nc['vz']],
                    yaw=r[nc['yaw']], pitch=r[nc['pitch']], crouch=bool(b[bc['crouch']]), grounded=bool(b[bc['grounded']]),
                    last_jump=bool(b[bc['last_jump']]), alive=True)
    s.jump_buffer = float(r[nc['jump_buffer_remaining']])
    s.movement_mode = 'ground' if s.grounded else 'air'
    return s


def copy_state(s):
    t = PlayerState(**{k: getattr(s, k) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz', 'yaw', 'pitch', 'crouch', 'grounded',
                                                  'last_jump', 'movement_mode', 'alive', 'pinned', 'step_distance')})
    t.jump_buffer = getattr(s, 'jump_buffer', 0.0)
    return t


def run_block(mv, world, s0, act, M, others, n=3, tick0=0):
    s = copy_state(s0)
    for k in range(n):
        mv.step(s, act, M, world, others, tick0 + k)
    return s


def residual(s, tgt):
    return np.array([s.vx - tgt[3], s.vy - tgt[4], 8 * (s.x - tgt[0]), 8 * (s.y - tgt[1]), 2 * (s.z - tgt[2])])


# ---- stage 1: free-motion velocity model (no collision), vectorised over many inputs
def free_model(s0, base, M, mv, grounded_seq, GF, GR):
    vx = np.full(len(GF), s0.vx); vy = np.full(len(GF), s0.vy)
    yaw = s0.yaw
    fac = 1.0
    if base['crouch'] and base['walk'] and mv.crouch_walk_factor is not None: fac = mv.crouch_walk_factor
    elif base['crouch']: fac = mv.crouch_factor
    elif base['walk']: fac = mv.walk_factor
    mag = np.hypot(GF, GR)
    safe = np.where(mag > 0, mag, 1)
    for k in range(3):
        yaw = wrap(yaw + base['yaw_rate'] * 3.0 * DT)
        cy, sy = math.cos(yaw), math.sin(yaw)
        dx = (GF * cy + GR * sy) / safe; dy = (-GF * sy + GR * cy) / safe
        wish = fac * M * np.minimum(1, mag)
        if grounded_seq[k]:
            sp = np.hypot(vx, vy)
            ctl = np.maximum(sp, MM.SV_STOPSPEED)
            ns = np.maximum(0, sp - ctl * MM.SV_FRICTION * DT)
            f = np.where(sp >= .00254, ns / np.where(sp > 0, sp, 1), 0)
            vx = vx * f; vy = vy * f
            add = wish - (vx * dx + vy * dy)
            acc = np.where((add > 0) & (mag > 0), np.minimum(add, MM.SV_ACCELERATE * M * DT), 0)
        else:
            add = np.minimum(wish, MM.SV_AIR_WISHSPEED_CAP) - (vx * dx + vy * dy)
            ab = M if mv.air_accel_base == 'M' else wish
            acc = np.where((add > 0) & (mag > 0), np.minimum(add, MM.SV_AIRACCELERATE * ab * DT), 0)
        vx = vx + acc * dx; vy = vy + acc * dy
    return vx, vy


_g = np.linspace(-1, 1, 161)
GF0, GR0 = [q.ravel() for q in np.meshgrid(_g, _g, indexing='ij')]
_l = np.linspace(-1, 1, 21)
LF, LR = [q.ravel() for q in np.meshgrid(_l, _l, indexing='ij')]


def free_best(s0, tgt, base, M, mv, gseq):
    vx, vy = free_model(s0, base, M, mv, gseq, GF0, GR0)
    e = np.hypot(vx - tgt[3], vy - tgt[4])
    order = np.argsort(e)
    out = []
    for k0 in order[:40]:
        f0, r0 = GF0[k0], GR0[k0]
        if any(abs(f0 - q[1]) < 0.05 and abs(r0 - q[2]) < 0.05 for q in out): continue
        sp = 0.0125
        for _ in range(4):
            F = np.clip(f0 + LF * sp, -1, 1); R = np.clip(r0 + LR * sp, -1, 1)
            vx, vy = free_model(s0, base, M, mv, gseq, F, R)
            ee = np.hypot(vx - tgt[3], vy - tgt[4]); j = int(np.argmin(ee))
            f0, r0 = float(F[j]), float(R[j]); sp *= 0.12
        out.append((float(ee[j]), f0, r0))
        if len(out) >= 3: break
    return sorted(out)


def infer(mv, world, s0, tgt, base, M, others, grounded_seq):
    evals = 0

    def ev(f, r):
        nonlocal evals
        evals += 1
        s = run_block(mv, world, s0, dict(base, move_forward=f, move_right=r), M, others)
        res = residual(s, tgt)
        return float(np.hypot(res[0], res[1]) + np.hypot(res[2], res[3]) + abs(res[4])), s
    cands = [(f, r) for _, f, r in free_best(s0, tgt, base, M, mv, grounded_seq)] + [(0.0, 0.0)]
    best = None
    for f, r in cands:
        sc, s = ev(f, r)
        if best is None or sc < best[0]: best = (sc, f, r, s)
        if sc < 2e-4: return best, evals
    # compass search on the full simulation from the best candidate
    sc, f, r, s = best
    step = 0.05
    while step > 2e-5 and evals < 80:
        improved = False
        for df, dr in ((step, 0), (-step, 0), (0, step), (0, -step), (step, step), (-step, -step), (step, -step), (-step, step)):
            f2 = min(1.0, max(-1.0, f + df)); r2 = min(1.0, max(-1.0, r + dr))
            sc2, s2 = ev(f2, r2)
            if sc2 < sc - 1e-12:
                sc, f, r, s = sc2, f2, r2, s2; improved = True; break
        if not improved: step *= 0.4
    return (sc, f, r, s), evals


def classify(d, f, i, world, mv):
    X, B, nc, bc = d['X'], d['B'], d['nc'], d['bc']
    a, b = X[f, i], X[f + 1, i]; ba, bb = B[f, i], B[f + 1, i]
    nfz = sum(1 for j in range(10) if B[f, j, bc['alive']] and (X[f, j, :6] == X[f + 1, j, :6]).all())
    if (a[:6] == b[:6]).all() and (math.hypot(a[nc['vx']], a[nc['vy']]) > 0 or nfz >= 3):
        return 'frozen'          # state not advanced at all (velocity kept, no friction): player not stepped by the platform
    for g in (f, f + 1):
        for j in range(10):
            if j != i and B[g, j, bc['alive']] and math.hypot(X[g, j, 0] - X[g, i, 0], X[g, j, 1] - X[g, i, 1]) < 0.9 \
                    and abs(X[g, j, 2] - X[g, i, 2]) < 1.8:
                return 'contact'
    ga, gb = ba[bc['grounded']], bb[bc['grounded']]
    if math.hypot(a[nc['vx']], a[nc['vy']]) < 0.1 and math.hypot(b[nc['vx']], b[nc['vy']]) < 0.1 and ga and gb \
            and abs(b[nc['z']] - a[nc['z']]) < 1e-3:
        return 'static'
    if ga and not gb: return 'jump'
    if not ga and gb: return 'land'
    if not ga and not gb: return 'air'
    if ba[bc['crouch']] or bb[bc['crouch']]: return 'crouch'
    if abs(b[nc['z']] - a[nc['z']]) > 1e-3: return 'slope'
    # wall: expanded hull (5 cm) above step height overlaps a non-walkable triangle
    r = world.to_raw(a[:3])
    L = world.gather(r - 1.5, r + 2.5)
    if L.n:
        box = ([r[0] - .35, r[1] + MM.STEP_HEIGHT + .01, r[2] - .35], [r[0] + .35, r[1] + 1.8, r[2] + .35])
        m = L.overlap_mask(box) & (np.abs(L.surface[:, 1]) < .7)
        if m.any(): return 'wall'
    return 'flat'


def block_job(k):
    d = G['d']; world = G['world']; mv = G['mv']; f, i = G['cand'][k]
    X, B, nc, bc = d['X'], d['B'], d['nc'], d['bc']
    a, b = X[f, i], X[f + 1, i]
    wname = G['inv_w'][int(d['W'][f, i])]
    M = max_speed(wname, int(d['Z'][f, i]), mv.p)
    base = dict(walk=bool(B[f, i, bc['walk']]), crouch=bool(B[f + 1, i, bc['crouch']]), jump=bool(B[f + 1, i, bc['last_jump']]),
                yaw_rate=max(-1, min(1, wrap(b[nc['yaw']] - a[nc['yaw']]) / (3 * 3.0 * DT))),
                pitch_rate=max(-1, min(1, (b[nc['pitch']] - a[nc['pitch']]) / (3 * 2.0 * DT))))
    s0 = make_state(d, f, i)
    others = [(X[f, j, 0], X[f, j, 1], X[f, j, 2]) for j in range(10) if j != i and B[f, j, bc['alive']]]
    tgt = (b[nc['x']], b[nc['y']], b[nc['z']], b[nc['vx']], b[nc['vy']], b[nc['vz']])
    gseq = [bool(B[f, i, bc['grounded']]) and not base['jump']] * 3
    mv.fixed_local = mv.local_for_block(world, s0)
    t0 = time.time()
    (sc, fi, ri, s), ne = infer(mv, world, s0, tgt, base, M, others, gseq)
    dt_ = time.time() - t0
    mv.fixed_local = None
    sc_ = classify(d, f, i, world, mv)
    return dict(f=int(f), i=int(i), scen=sc_, fwd=fi, right=ri, evals=ne, sec=dt_,
                pos=math.sqrt((s.x - tgt[0]) ** 2 + (s.y - tgt[1]) ** 2 + (s.z - tgt[2]) ** 2),
                pos_xy=math.hypot(s.x - tgt[0], s.y - tgt[1]), z=abs(s.z - tgt[2]),
                vel=math.sqrt((s.vx - tgt[3]) ** 2 + (s.vy - tgt[4]) ** 2 + (s.vz - tgt[5]) ** 2),
                g_ok=bool(s.grounded == bool(B[f + 1, i, bc['grounded']])),
                crouch_ok=bool(s.crouch == bool(B[f + 1, i, bc['crouch']])))


def candidates(d):
    X, B, T, PH, bc = d['X'], d['B'], d['T'], d['PH'], d['bc']
    out = []
    for f in range(len(T) - 1):
        if T[f] % 3 or T[f + 1] - T[f] != 3 or PH[f] != 1 or PH[f + 1] != 1: continue
        for i in range(10):
            if B[f, i, bc['alive']] and B[f + 1, i, bc['alive']] and not B[f, i, bc['objective_locked']] \
                    and not B[f + 1, i, bc['objective_locked']]:
                out.append((f, i))
    return out


def stats(v):
    v = np.asarray(v)
    if not len(v): return None
    return dict(n=int(len(v)), med=float(np.median(v)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)),
                max=float(v.max()), lt_01mm=float((v < 1e-4).mean()), lt_1mm=float((v < 1e-3).mean()), lt_1cm=float((v < 1e-2).mean()))


def summarize(recs):
    out = {}
    scen = sorted(set(r['scen'] for r in recs))
    for g in ['all', 'moving'] + scen:
        rs = recs if g == 'all' else [r for r in recs if (r['scen'] not in ('static', 'frozen', 'contact') if g == 'moving' else r['scen'] == g)]
        if not rs: continue
        exact = [r['pos'] < 1e-4 and r['vel'] < 1e-3 for r in rs]
        out[g] = dict(n=len(rs), pos=stats([r['pos'] for r in rs]), vel=stats([r['vel'] for r in rs]),
                      exact=float(np.mean(exact)), grounded_ok=float(np.mean([r['g_ok'] for r in rs])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recs', nargs='+'); ap.add_argument('--blocks', type=int, default=3000)
    ap.add_argument('--procs', type=int, default=8); ap.add_argument('--out'); ap.add_argument('--assets', default=ASSETS)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--oversample', type=int, default=1,
                    help='keep all blocks but draw non-flat scenarios with this many times the weight (by z-change/air)')
    ap.add_argument('--variant', nargs='*', default=[], help='MeshMover kwargs, e.g. air_accel_base=wish')
    ap.add_argument('--leaf', type=int, default=16); ap.add_argument('--order', default='bvh')
    a = ap.parse_args()
    kw = {}
    for kv in a.variant:
        k, v = kv.split('=')
        try: v = float(v)
        except ValueError: v = {'True': True, 'False': False, 'None': None}.get(v, v)
        kw[k] = v
    allrecs = []; per = {}
    world = None
    for rec in a.recs:
        d = load(rec)
        if world is None:
            world = MM.make_mesh_world(d['map'], a.assets, cache_dir=CACHE, leaf_size=a.leaf, order_mode=a.order)
        cand = candidates(d)
        rng = np.random.default_rng(a.seed)
        X, B, nc, bc = d['X'], d['B'], d['nc'], d['bc']
        w = np.ones(len(cand))
        if a.oversample > 1:
            for k, (f, i) in enumerate(cand):
                if not (B[f, i, bc['grounded']] and B[f + 1, i, bc['grounded']]) or B[f + 1, i, bc['crouch']] \
                        or abs(X[f + 1, i, 2] - X[f, i, 2]) > 1e-3:
                    w[k] = a.oversample
        sel = rng.choice(len(cand), min(a.blocks, len(cand)), replace=False, p=w / w.sum())
        G.update(d=d, world=world, mv=MM.MeshMover(**kw), cand=cand, inv_w={v: k for k, v in d['voc']['weapon'].items()})
        t0 = time.time()
        if a.procs > 1:
            import multiprocessing as mp
            with mp.get_context('fork').Pool(a.procs) as pool:
                recs = pool.map(block_job, list(sel), chunksize=8)
        else:
            recs = [block_job(k) for k in sel]
        for r in recs: r['rec'] = os.path.basename(rec.rstrip('/'))
        print(f'{rec}: {len(recs)} blocks in {time.time() - t0:.0f}s', file=sys.stderr, flush=True)
        per[os.path.basename(rec.rstrip('/'))] = summarize(recs)
        allrecs += recs
    out = dict(map=world and d['map']['id'], variant=kw, blocks=summarize(allrecs), per_game=per)
    txt = render(out['blocks'])
    print(txt)
    if a.out:
        json.dump(dict(out, raw=allrecs), open(a.out, 'w'))
    return out


def render(bl):
    lines = ['| scenario | n | exact | pos med | pos p90 | pos p99 | <0.1mm | <1mm | <1cm | vel med (mm/s) | vel p99 | grounded ok |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for g, s in bl.items():
        p, v = s['pos'], s['vel']
        lines.append(f"| {g} | {s['n']} | {s['exact']*100:.1f}% | {p['med']*1e3:.3f} mm | {p['p90']*1e3:.2f} mm | {p['p99']*1e3:.1f} mm | "
                     f"{p['lt_01mm']*100:.1f}% | {p['lt_1mm']*100:.1f}% | {p['lt_1cm']*100:.1f}% | {v['med']*1e3:.3f} | {v['p99']*1e3:.0f} | "
                     f"{s['grounded_ok']*100:.1f}% |")
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
