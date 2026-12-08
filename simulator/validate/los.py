"""Validate static raycast against public fire events ('from' -> 'to' is the bullet's first world hit or player hit).
usage: los.py <rec_dir_or_probe> ... [--json out]"""
import sys, os, json, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fpssim.geometry import MapGeom


def load(rec):
    st = json.loads(open(os.path.join(rec, 'static.json')).readline())['map']
    ev = [json.loads(l) for l in open(os.path.join(rec, 'events.jsonl'))]
    return st, ev


def run(rec, verbose=True):
    st, ev = load(rec)
    g = MapGeom.from_static(st)
    hits = collections.defaultdict(list)
    for e in ev:
        if e['type'] == 'hit': hits[(e['match_tick'], e['player'])].append(e)
    res = collections.defaultdict(list)
    for e in ev:
        if e['type'] != 'fire': continue
        p0 = np.array(e['from']); p1 = np.array(e['to'])
        L = np.linalg.norm(p1 - p0)
        if L < 1e-6: continue
        h = hits.get((e['match_tick'], e['player']))
        d = (p1 - p0) / L
        # (a) segment from->to: obstructed before the endpoint?
        ok, t, pt, mat = g.raycast(p0, p0 + d * max(L - 0.05, 0))
        res['seg_blocked_hit' if h else 'seg_blocked_nohit'].append(float(ok))
        # (b) first hit along the full ray (extended) vs 'to' when no player was hit
        if not h:
            ok2, t2, pt2, m2 = g.raycast(p0, p0 + d * (L + 3.0))
            err = np.linalg.norm(np.array(pt2) - p1) if ok2 else np.inf
            res['endpoint_err_nohit'].append(float(err))
            res['pen'].append((bool(e.get('materials')), float(err)))
    out = {}
    for k in ('seg_blocked_hit', 'seg_blocked_nohit'):
        v = res[k]; out[k] = {'n': len(v), 'blocked_frac': float(np.mean(v)) if v else None}
    v = np.array(res['endpoint_err_nohit']) if res['endpoint_err_nohit'] else np.zeros(0)
    if len(v):
        out['endpoint_err_nohit'] = {'n': len(v), 'frac<0.05': float((v < 0.05).mean()), 'frac<0.25': float((v < 0.25).mean()),
                                     'frac<1': float((v < 1).mean()), 'median': float(np.median(v)), 'p90': float(np.percentile(v, 90))}
    out['fires_with_materials'] = int(sum(1 for e in ev if e['type'] == 'fire' and e.get('materials')))
    out['fires'] = int(sum(1 for e in ev if e['type'] == 'fire'))
    out['map'] = st['id']
    if verbose: print(json.dumps(out, indent=1))
    return out


if __name__ == '__main__':
    for r in sys.argv[1:]:
        run(r)
