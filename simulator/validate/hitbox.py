"""cs2-web hit volumes (fpssim.combat.ray_hit_player) vs recorded bullet hits at ticks that have a frame.

usage: python3 validate/hitbox.py [--json out.json] <rec_dir> [<rec_dir> ...]

For every 'hit' (kind bullet) whose shooter fired exactly one bullet at that tick and whose tick has a frame:
ray = fire 'from' along from->to; target pose = the frame at the hit tick (post-tick state; the target pose at the
shot is the frame pose, previous-tick extrapolation is worse).  Checks:
  * miss: our ray misses the target's volumes entirely
  * part: our first-hit part == recorded part
  * distance: implied distance from the exact damage formula (amount -> distance) vs our ray distance.  Residuals that
    are exactly a 0.55^k damage scale (bullet passed through k other players first, cs2-web bullet-penetration.js) are
    counted separately.  Hits whose fire event lists wall materials (wallbangs) are checked for miss/part only.
Also reports the previous orientation (platform forward as box depth axis) for comparison.
"""
import sys, os, json, math, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim import combat as C
from fpssim.common import WEAPONS

LN055 = math.log(0.55)


def implied_dist(wid, part, amount):
    w = WEAPONS[wid]; mult = w['headMultiplier'] if part == 'head' else C.PART_MULT[part]
    if w['rangeModifier'] >= 0.9999: return None
    return math.log(amount / (w['damage'] * mult)) / math.log(w['rangeModifier']) * C.RANGE_UNIT


def old_orientation(o, d, pos, yaw, crouch):
    return C.ray_hit_player(o, d, pos, -yaw, crouch)       # == the previous implementation (platform forward axis)


def collect(rec):
    dz = np.load(os.path.join(rec, 'frames.npz'))
    cols = list(dz['cols']); c = {k: i for i, k in enumerate(cols)}
    P = dz['P']; T = dz['G'][:, 1].astype(int)
    fidx = {}
    for f, t in enumerate(T): fidx.setdefault(int(t), f)
    evs = [json.loads(l) for l in open(os.path.join(rec, 'events.jsonl'))]
    fires = collections.defaultdict(list)
    for e in evs:
        if e['type'] == 'fire': fires[(e['match_tick'], e['player'])].append(e)
    rows = []
    for e in evs:
        if e['type'] != 'hit' or e.get('kind') != 'bullet' or e['match_tick'] not in fidx: continue
        fl = fires.get((e['match_tick'], e['player']))
        if not fl or len(fl) != 1: continue
        fe = fl[0]; b = P[fidx[e['match_tick']], e['target']]
        o = np.array(fe['from']); d = np.array(fe['to']) - o; d /= np.linalg.norm(d)
        rows.append(dict(o=o.tolist(), d=d.tolist(), pos=(float(b[c['x']]), float(b[c['y']]), float(b[c['z']])),
                         yaw=float(b[c['yaw']]), crouch=bool(b[c['crouch']] > .5), part=e['part'], wid=fe['weapon'],
                         amount=e['amount'], wall=bool(fe.get('materials'))))
    return rows


def evaluate(rows, fn):
    st = collections.Counter(); conf = collections.Counter(); derr = []
    for r in rows:
        h = fn(r['o'], r['d'], r['pos'], r['yaw'], r['crouch'])
        st['n'] += 1; st['n_wall'] += r['wall']
        if h is None: st['miss'] += 1; continue
        conf['%s>%s' % (r['part'], h[1])] += 1
        st['part_ok'] += h[1] == r['part']
        if r['wall']: continue
        di = implied_dist(r['wid'], r['part'], r['amount'])
        if di is None: continue
        e = di - h[0]; st['dist_n'] += 1
        if abs(e) < 1e-4: st['dist_exact'] += 1; derr.append(0.0); continue
        k = e * math.log(WEAPONS[r['wid']]['rangeModifier']) / C.RANGE_UNIT / LN055      # amount scaled by 0.55^k
        if round(k) >= 1 and abs(k - round(k)) < 1e-3: st['dist_exact_after_0.55^k'] += 1; continue
        derr.append(abs(e))
    d = np.array(derr) if derr else np.zeros(1)
    return dict(counts=dict(st), part_confusion=dict(conf), miss_rate=st['miss'] / max(1, st['n']),
                part_agree=st['part_ok'] / max(1, st['n'] - st['miss']),
                dist_exact_frac=(st['dist_exact'] + st['dist_exact_after_0.55^k']) / max(1, st['dist_n']),
                dist_abs_err_m=dict(p50=float(np.median(d)), p90=float(np.percentile(d, 90)), max=float(d.max())))


def main(argv):
    out = None; recs = []
    it = iter(argv)
    for a in it:
        if a == '--json': out = next(it)
        else: recs.append(a)
    rows = []
    for r in recs: rows += collect(r)
    res = dict(new=evaluate(rows, C.ray_hit_player), old_orientation=evaluate(rows, old_orientation), recs=len(recs))
    for k in ('new', 'old_orientation'):
        v = res[k]; cn = v['counts']
        print('%-16s hits %d (wallbang %d)  miss %d (%.4f)  part agree %.4f  distance exact %d+%d/%d (%.4f)  |err| p50 %.4f p90 %.4f m' % (
            k, cn['n'], cn.get('n_wall', 0), cn.get('miss', 0), v['miss_rate'], v['part_agree'], cn.get('dist_exact', 0),
            cn.get('dist_exact_after_0.55^k', 0), cn.get('dist_n', 0), v['dist_exact_frac'], v['dist_abs_err_m']['p50'], v['dist_abs_err_m']['p90']))
    print('part confusion (recorded>ours, new):', res['new']['part_confusion'])
    if out: json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
