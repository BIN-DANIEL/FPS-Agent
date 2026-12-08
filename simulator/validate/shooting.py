"""Shooting alignment report.  usage: shooting.py [--json out.json] game_dir ...
Parts: (1) weapon state replay (ammo/shot_ready/inaccuracy/aim punch vs frames), (2) damage exactness,
(3) hit-rate statistics.  Each game_dir has events.jsonl + frames.npz."""
import json, sys, os, math, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim.common import WEAPONS
from fpssim import weapons as W
from fpssim import combat as C

def load(d):
    z = np.load(os.path.join(d, 'frames.npz')); cols = [str(c) for c in z['cols']]
    ci = {}
    for i, c in enumerate(cols): ci[c] = i
    vocab = json.loads(str(z['vocab'])); inv = {k: {v: kk for kk, v in dd.items()} for k, dd in vocab.items()}
    ev = [json.loads(l) for l in open(os.path.join(d, 'events.jsonl'))]
    return z['P'], z['G'][:, 0].astype(int), ci, inv, ev

def seed_weapon(row, ci, wid):
    w = W.Weapon(wid)
    w.ammo = int(row[ci['ammo']]); w.reserve = int(row[ci['reserve']])
    w.shot_ready = int(row[ci['shot_ready']]); w.shots = int(max(row[ci['shots']], 0))
    w.last_shot = None if row[ci['last_shot']] < 0 else int(row[ci['last_shot']])
    w.inaccuracy = float(row[ci['inaccuracy']])
    w.ap_pitch = float(row[ci['ap_pitch']]); w.ap_yaw = float(row[ci['ap_yaw']])
    w.vel_pitch = float(row[ci['ap_velPitch']]); w.vel_yaw = float(row[ci['ap_velYaw']])
    w.pressed = False
    return w

def weapon_replay(dirs, stride=1):
    err = collections.defaultdict(list); nwin = 0; seen = 0
    for d in dirs:
        P, T, ci, inv, ev = load(d)
        fires = collections.defaultdict(list)
        for e in ev:
            if e['type'] == 'fire' and e['pellet'] == 0 and e['weapon'] != 'knife': fires[e['player']].append((e['match_tick'], e['weapon']))
        for s, l in fires.items():
            i = 0
            while i < len(l):
                j = i
                while j + 1 < len(l) and l[j + 1][0] - l[j][0] < 40 and l[j + 1][1] == l[i][1]: j += 1
                wid = l[i][1]; t0 = l[i][0]; t1 = l[j][0] + 60
                f0 = int(np.searchsorted(T, t0 - 12)) - 0
                if f0 < 1 or int(np.searchsorted(T, t1)) >= len(T): i = j + 1; continue
                if T[f0] > t0 - 2: f0 -= 1
                row = P[f0, s]
                # require same weapon active & no reload / switch inside window
                fr = range(f0, int(np.searchsorted(T, t1)) + 1)
                okw = all(P[f, s, ci['active_slot']] == row[ci['active_slot']] and P[f, s, ci['alive']] > 0 and P[f, s, ci['reload']] == 0 for f in fr)
                if not okw or row[ci['ap_index']] < 0: i = j + 1; continue
                seen += 1
                if seen % stride: i = j + 1; continue
                ws = W.WeaponSystem(); w = seed_weapon(row, ci, wid); ws.slots[1] = w; ws.active = 1
                firet = {t for t, _ in l[i:j + 1]}
                crouch_flag = bool(row[ci['crouch']])
                fi = f0 + 1; nwin += 1
                for t in range(int(T[f0]) + 1, int(t1) + 1):
                    ws.tick(t, t in firet, False, None, True, crouch_flag)
                    while fi < len(T) and T[fi] == t:
                        r = P[fi, s]
                        err['inacc'].append(abs(w.inaccuracy - r[ci['inaccuracy']]))
                        err['ap_pitch'].append(abs(w.ap_pitch - r[ci['ap_pitch']])); err['ap_yaw'].append(abs(w.ap_yaw - r[ci['ap_yaw']]))
                        err['vel_pitch'].append(abs(w.vel_pitch - r[ci['ap_velPitch']]))
                        err['ammo'].append(abs(w.ammo - r[ci['ammo']])); err['shot_ready'].append(abs(w.shot_ready - r[ci['shot_ready']]))
                        err['shots'].append(abs(w.shots - r[ci['shots']]))
                        fi += 1
                    while fi < len(T) and T[fi] < t: fi += 1
                i = j + 1
    out = {'windows': nwin}
    for k, v in err.items():
        v = np.array(v); out[k] = dict(n=len(v), mean=float(v.mean()), p50=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(v.max()), exact_frac=float((v < 1e-9).mean()))
    return out

def damage_report(dirs):
    res = C.damage_validation(dirs, load)
    return res

if __name__ == '__main__':
    args = sys.argv[1:]; jout = None
    if args and args[0] == '--json': jout = args[1]; args = args[2:]
    rep = {'weapon_replay': weapon_replay(args)}
    try: rep['damage'] = damage_report(args)
    except AttributeError: pass
    print(json.dumps(rep, indent=1))
    if jout: json.dump(rep, open(jout, 'w'), indent=1)
