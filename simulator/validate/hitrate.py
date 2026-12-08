"""Hit-rate calibration: for every recorded shot with >=1 enemy visible to the shooter (authoritative vis bitmask),
predicted P(hit) from our bullet model (view + 2*aim punch + gaussian spread, hit-volume trace) vs observed hit frequency,
by distance, shooter motion state and burst index.   usage: hitrate.py shotset.pkl [out.json]
(Predicted < observed is expected: the shot set is conditioned on the shooter aiming at a visible enemy, and the view angle
at the fire tick is only known to ~1 tick of rotation.)"""
import pickle, sys, os, math, json, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import spread_fit as SF
from fpssim import combat as C
S = pickle.load(open(sys.argv[1], 'rb'))
SF.S = S
def pred(ev):
    sig = C._spread_radius(ev['w'], ev['inacc'], ev['crouch'], ev['speed'], ev['grounded'], ev['zoom'] > 0)
    return SF.hit_any(ev, SF.dirs(ev, sig, 'gauss')).mean()
bins = {'dist': collections.defaultdict(lambda: [0, 0., 0]), 'state': collections.defaultdict(lambda: [0, 0., 0]), 'burst': collections.defaultdict(lambda: [0, 0., 0])}
for ev in S:
    p = pred(ev)
    keys = {'dist': min(int(SF.dist_of(ev) // 10) * 10, 80), 'state': SF.state(ev), 'burst': min(ev['idx'] , 12)}
    for k, v in keys.items():
        b = bins[k][v]; b[0] += 1; b[1] += p; b[2] += ev['hit']
out = {k: {str(v): dict(n=b[0], pred=round(b[1] / b[0], 3), obs=round(b[2] / b[0], 3)) for v, b in sorted(d.items(), key=lambda x: str(x[0]))} for k, d in bins.items()}
tot = [sum(b[0] for b in bins['dist'].values()), sum(b[1] for b in bins['dist'].values()), sum(b[2] for b in bins['dist'].values())]
out['overall'] = dict(n=tot[0], pred=round(tot[1] / tot[0], 3), obs=round(tot[2] / tot[0], 3))
print(json.dumps(out, indent=1))
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], 'w'), indent=1)
