"""Bullet direction vs cs2-web accuracy model, using public fire events (from/to) at ticks that have a frame.

usage: python3 validate/spread.py <rec_dir>...
For each pellet-0 bullet fired at a tick with a recorded frame: centre = view (yaw, pitch) + s*2*aim_punch (pre-kick
punch, replayed from the previous frame), offset = actual direction projected on the camera right/up plane.
Reports offset / (inaccuracy + spread) (must be <= 1 if the model and bound are right) for both punch-yaw signs.
"""
import sys, os, json, math, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim import recoil as R, accuracy as A
from fpssim.common import WEAPONS
from validate.recoil import load


def main(recs):
    res = collections.defaultdict(list)
    rows = []
    for rec in recs:
        P, G, cols, inv, _ = load(rec)
        c = {k: cols.index(k) for k in cols}
        T = G[:, 0].astype(int)
        fidx = {t: f for f, t in enumerate(T)}
        fires = collections.defaultdict(list)
        for line in open(os.path.join(rec, 'events.jsonl')):
            e = json.loads(line)
            if e['type'] == 'fire':
                fires[e['player']].append(e)
        for i, evs in fires.items():
            ticks = sorted({e['match_tick'] for e in evs})
            for e in evs:
                t = e['match_tick']
                if e.get('pellet', 0) != 0 or e['weapon'] in ('knife',) or t not in fidx:
                    continue
                f = fidx[t]
                # previous frame strictly before t
                fp = f - 1
                if fp < 0:
                    continue
                a, b = P[fp, i], P[f, i]
                wid = e['weapon']
                if inv['weapon_id'][int(a[c['weapon_id']])] != wid:
                    continue
                s = dict(index=float(a[c['ap_index']]), pitch=float(a[c['ap_pitch']]), yaw=float(a[c['ap_yaw']]),
                         velPitch=float(a[c['ap_velPitch']]), velYaw=float(a[c['ap_velYaw']]),
                         viewPitch=float(a[c['ap_viewPitch']]), viewYaw=float(a[c['ap_viewYaw']]))
                pen = float(a[c['inaccuracy']])
                for tt in range(T[fp] + 1, t + 1):
                    R.tick(s)
                    rt = R.recovery_time(wid, crouch=b[c['crouch']] > .5, in_air=b[c['grounded']] < .5, recoil_index=s['index'])
                    pen = R.decay_penalty(pen, 1 / 60, rt)
                    if tt < t and any(x['match_tick'] == tt for x in evs):
                        R.kick(s, wid); pen += R.inaccuracy_fire(wid)
                fr, to = np.array(e['from']), np.array(e['to'])
                d = to - fr; d /= np.linalg.norm(d)
                yaw, pitch = float(b[c['yaw']]), float(b[c['pitch']])
                w = WEAPONS[wid]
                speed = math.hypot(float(b[c['vx']]), float(b[c['vy']]))
                acc = A.accuracy(w, speed, b[c['crouch']] > .5, b[c['grounded']] > .5, float(b[c['vz']]),
                                 int(b[c['zoom_level']]), pen)
                for sg in (1, -1):
                    fy = yaw + sg * 2 * s['yaw']; fpch = max(-1.48, min(1.48, pitch + 2 * s['pitch']))
                    fw, rt_, up = A.basis(fy, fpch)
                    x = float(np.dot(d, rt_)); y = float(np.dot(d, up)); z = float(np.dot(d, fw))
                    off = math.hypot(x, y) / max(z, 1e-9)
                    res[sg].append(off / max(acc['total'], 1e-9))
                rows.append(dict(w=wid, speed=speed, air=bool(b[c['grounded']] < .5), crouch=bool(b[c['crouch']] > .5), ina=acc['inaccuracy'], spr=acc['spread'],
                                 total=acc['total'], pen=pen, off_pos=res[1][-1] * acc['total'], off_neg=res[-1][-1] * acc['total']))
    for sg, v in res.items():
        v = np.array(v)
        print('punch-yaw sign', sg, 'n', len(v), 'ratio p50 %.3f p90 %.3f p99 %.3f max %.3f  frac<=1.001: %.4f' % (
            np.median(v), np.percentile(v, 90), np.percentile(v, 99), v.max(), (v <= 1.001).mean()))
    # PIT: P(model offset <= observed) per shot, Monte Carlo of the two-disc sampler; uniform if the model is right
    rng = np.random.default_rng(0)
    M = 4000
    u1, u2, u3, u4 = (rng.random(M) for _ in range(4))
    pit = []
    for r in rows:
        x = np.cos(u2 * 2 * np.pi) * u1 * r['ina'] + np.cos(u4 * 2 * np.pi) * u3 * r['spr']
        y = np.sin(u2 * 2 * np.pi) * u1 * r['ina'] + np.sin(u4 * 2 * np.pi) * u3 * r['spr']
        pit.append(float((np.hypot(x, y) <= r['off_pos']).mean()))
        r['pit'] = pit[-1]
    pit = np.array(pit)
    h = np.histogram(pit, bins=10, range=(0, 1))[0]
    from math import sqrt
    print('PIT deciles (uniform => each ~%.0f):' % (len(pit) / 10), h.tolist(), 'KS D = %.4f (5%% crit %.4f)' % (
        np.abs(np.sort(pit) - (np.arange(len(pit)) + .5) / len(pit)).max(), 1.36 / sqrt(len(pit))))
    for k in ('moving', 'air', 'crouch', 'still'):
        sel = [r['pit'] for r in rows if (k == 'air' and r['air']) or (k == 'crouch' and r['crouch'] and not r['air'])
               or (k == 'moving' and r['speed'] > 1 and not r['air']) or (k == 'still' and r['speed'] <= 1 and not r['air'] and not r['crouch'])]
        if sel:
            print('  %-7s n %5d PIT mean %.3f (0.5 ideal) deciles %s' % (k, len(sel), np.mean(sel), np.histogram(sel, bins=5, range=(0, 1))[0].tolist()))
    json.dump(rows, open('./fps_data/tmp/spread_rows.json', 'w'))


if __name__ == '__main__':
    main(sys.argv[1:])
