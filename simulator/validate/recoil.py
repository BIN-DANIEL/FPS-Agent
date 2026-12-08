"""Replay aim punch / recoil index / inaccuracy penalty tick by tick between consecutive 24 Hz frames.

usage: python3 validate/recoil.py <rec_dir> [<rec_dir> ...] [--variant NAME]
For each alive player whose active weapon is unchanged between frames f and f+1, start from the recorded state at f,
step every 60 Hz tick (decay, then the kick of a fire event at that tick, in the order given by the variant), and
compare with the recorded state at f+1.
"""
import sys, os, json, math, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim import recoil as R

FIELDS = ['ap_pitch', 'ap_yaw', 'ap_velPitch', 'ap_velYaw', 'ap_viewPitch', 'ap_viewYaw', 'ap_index', 'inaccuracy']


def load(rec):
    d = np.load(os.path.join(rec, 'frames.npz'))
    cols = list(d['cols'])
    voc = json.loads(str(d['vocab']))
    inv = {k: {v: kk for kk, v in m.items()} for k, m in voc.items()}
    fires = collections.defaultdict(list)
    for line in open(os.path.join(rec, 'events.jsonl')):
        e = json.loads(line)
        if e['type'] == 'fire' and e.get('pellet', 0) == 0:
            fires[(e['player'], e['match_tick'])].append(e['weapon'])
    return d['P'], d['G'], cols, inv, fires


def step_tick(s, pen, wid, t, fired, last_shot, crouch, air, variant):
    dt = 1 / 60
    def decay():
        nonlocal pen
        if 'sub64' in variant:
            R.decay_step(s, 1 / 64); R.decay_step(s, dt - 1 / 64)
        else:
            R.decay_step(s, dt)
        if 'nosnap' not in variant:
            R.snap_small(s)
        # recoil index decays once a little more than one fire interval passed since the last shot
        from fpssim.common import WEAPONS
        fi = WEAPONS[wid]['fireInterval'] if wid in WEAPONS else 0.1
        if last_shot is not None and 'idxdecay' in variant:
            idle = (t - last_shot) / 60 - fi * R.RECOIL_DECAY_THRESHOLD
            if idle > 0:
                prev = (t - 1 - last_shot) / 60 - fi * R.RECOIL_DECAY_THRESHOLD
                R.decay_index(s, idle - max(prev, 0.0))
        rt = R.recovery_time(wid, crouch=crouch, in_air=air, recoil_index=s['index'])
        pen = R.decay_penalty(pen, dt, rt)
    def kick():
        nonlocal pen
        R.kick(s, wid)
        pen = (pen or 0.0) + R.inaccuracy_fire(wid)
    if fired:
        if 'kick_then_decay' in variant:
            kick(); decay()
        else:
            decay(); kick()
    else:
        decay()
    return pen


def run(recs, variant):
    err = {k: [] for k in FIELDS}
    by_w = collections.defaultdict(lambda: collections.defaultdict(list))
    nwin = 0
    for rec in recs:
        P, G, cols, inv, fires = load(rec)
        c = {k: cols.index(k) for k in cols}
        wid_of = inv['weapon_id']
        T = G[:, 0].astype(int)
        for i in range(10):
            last_shot = None
            for f in range(len(T) - 1):
                a, b = P[f, i], P[f + 1, i]
                ls = a[c['last_shot']]
                last_shot = None if ls < 0 else int(ls)
                if a[c['alive']] < .5 or b[c['alive']] < .5 or a[c['active_slot']] != b[c['active_slot']]:
                    continue
                if a[c['weapon_id']] != b[c['weapon_id']] or G[f, 3] != G[f + 1, 3]:
                    continue
                wid = wid_of[int(a[c['weapon_id']])]
                if wid in ('knife', 'None', 'c4', 'hegrenade', 'flashbang', 'smokegrenade', 'molotov', 'incgrenade', 'decoy'):
                    continue
                s = dict(index=float(a[c['ap_index']]), pitch=float(a[c['ap_pitch']]), yaw=float(a[c['ap_yaw']]),
                         velPitch=float(a[c['ap_velPitch']]), velYaw=float(a[c['ap_velYaw']]),
                         viewPitch=float(a[c['ap_viewPitch']]), viewYaw=float(a[c['ap_viewYaw']]))
                pen = float(a[c['inaccuracy']])
                crouch = a[c['crouch']] > .5
                air = a[c['grounded']] < .5
                anyfire = False
                for t in range(T[f] + 1, T[f + 1] + 1):
                    fired = (i, t) in fires
                    anyfire |= fired
                    pen = step_tick(s, pen, wid, t, fired, last_shot, crouch, air, variant)
                    if fired:
                        last_shot = t
                pred = dict(ap_pitch=s['pitch'], ap_yaw=s['yaw'], ap_velPitch=s['velPitch'], ap_velYaw=s['velYaw'],
                            ap_viewPitch=s['viewPitch'], ap_viewYaw=s['viewYaw'], ap_index=s['index'], inaccuracy=pen)
                nwin += 1
                for k in FIELDS:
                    e = abs(pred[k] - float(b[c[k]]))
                    err[k].append(e)
                    if anyfire:
                        by_w[wid][k].append(e)
    out = dict(variant=variant, windows=nwin)
    for k, v in err.items():
        v = np.array(v)
        out[k] = dict(p50=float(np.median(v)), p99=float(np.percentile(v, 99)), max=float(v.max()),
                      exact=float((v < 1e-5).mean()))
    out['fire_windows'] = {w: {k: dict(n=len(v), exact=round(float((np.array(v) < 1e-5).mean()), 4),
                                       p99=float(np.percentile(v, 99))) for k, v in d.items()} for w, d in by_w.items()}
    return out


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    variant = 'decay_then_kick'
    for a in sys.argv[1:]:
        if a.startswith('--variant='):
            variant = a.split('=', 1)[1]
    print(json.dumps(run(args, variant), indent=1))
