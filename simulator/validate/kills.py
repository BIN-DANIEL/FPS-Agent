"""Kill reward vs weapon catalogue, hp consistency of hit events vs frames."""
import json, sys, os, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim.common import WEAPONS
from shooting import load

def run(dirs):
    rew = collections.Counter(); hpc = collections.Counter(); anomalies = []; hp_err = []
    for d in dirs:
        P, T, ci, inv, ev = load(d)
        fire = {}; lasthit = {}
        for e in ev:
            if e['type'] == 'fire': fire[(e['match_tick'], e['player'])] = e['weapon']
            if e['type'] == 'hit': lasthit[(e['match_tick'], e['target'])] = e
            if e['type'] == 'kill':
                tgt = e['target']; att = e['attackers']
                h = lasthit.get((e['match_tick'], tgt))
                if h is None: rew['kill_without_same_tick_hit'] += 1; continue
                w = fire.get((e['match_tick'], h['player']))
                kr = None
                for x in ev:  # small: next events by id
                    pass
                e['_w'] = w; e['_k'] = h['player']
        # reward match: kill_reward follows kill with same tick
        kills = {(e['match_tick'], e['target']): e for e in ev if e['type'] == 'kill'}
        by_tick = collections.defaultdict(list)
        for e in ev:
            if e['type'] == 'kill_reward': by_tick[e['match_tick']].append(e)
        for (t, tgt), k in kills.items():
            w = k.get('_w')
            if w is None: continue
            rs = [r for r in by_tick.get(t, []) if r['killer'] == k['_k']]
            if not rs: rew['no_reward_event'] += 1; continue
            exp = WEAPONS[w]['killReward']
            ok = rs[0]['reward'] == exp
            rew['reward_match' if ok else 'reward_mismatch'] += 1
            if not ok: anomalies.append((os.path.basename(d.rstrip('/'))[:8], t, w, rs[0]['reward'], exp))
        # hp consistency: sum hp_damage between frames
        dmg = collections.defaultdict(float)
        for e in ev:
            if e['type'] == 'hit':
                f = int(np.searchsorted(T, e['match_tick']))
                dmg[(f, e['target'])] += e['hp_damage']
        for (f, tg), v in list(dmg.items())[:4000]:
            if f < 1 or f >= len(T): continue
            a = P[f - 1, tg, ci['hp']]; b = P[f, tg, ci['hp']]
            if P[f, tg, ci['alive']] < 1: hpc['dead_after'] += 1; continue
            err = (a - b) - v
            hp_err.append(abs(err)); hpc['checked'] += 1
    out = dict(rew); out['reward_anomalies'] = anomalies[:20]
    if hp_err:
        a = np.array(hp_err); out['hp_drop_vs_hit_events'] = dict(n=len(a), exact_frac=float((a < 1e-3).mean()), p50=float(np.median(a)), p95=float(np.percentile(a, 95)))
    out.update(hpc)
    return out

if __name__ == '__main__':
    print(json.dumps(run(sys.argv[1:]), indent=1))
