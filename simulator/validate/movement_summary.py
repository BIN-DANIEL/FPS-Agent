"""Summarise validate.movement json outputs: python -m validate.movement_summary dir"""
import sys, json, glob, os
def row(name, s):
    if not s: return f'{name:12s} -'
    return f"{name:12s} n={s['n']:5d} med={s['med']*1000:8.3f}mm p90={s['p90']*1000:8.2f}mm p99={s['p99']*1000:9.1f}mm <1cm={s['frac_lt_1cm']*100:5.1f}%"
for p in sorted(glob.glob(os.path.join(sys.argv[1], '*.json'))):
    o = json.load(open(p)); print('==', o['map'], os.path.basename(p))
    for g, v in o['block3'].items():
        print('  3tick pos', row(g, v['pos']), '| vel', row('', v['vel'])[13:60])
    r = o['rollout_1s']; print('  1s rollout n=%s' % r['n'], row('pos', r['pos']), 'mean path %.2fm' % (r['mean_path_len'] or 0))
