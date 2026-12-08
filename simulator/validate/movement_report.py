"""Aggregate validate.movement json outputs per map into markdown: python -m validate.movement_report <dir> [> table.md]"""
import sys, json, glob, os, collections
D = collections.defaultdict(list)
for p in sorted(glob.glob(os.path.join(sys.argv[1], '*.json'))):
    o = json.load(open(p)); D[o['map']].append(o)
def agg(os_, grp, key='pos'):
    rows = [o['block3'][grp][key] for o in os_ if o['block3'].get(grp) and o['block3'][grp].get(key)]
    n = sum(r['n'] for r in rows)
    if not n: return None
    w = lambda k: sum(r[k] * r['n'] for r in rows) / n
    return dict(n=n, med=w('med'), p90=w('p90'), p99=w('p99'), lt1mm=w('frac_lt_1mm'), lt1cm=w('frac_lt_1cm'), max=max(r['max'] for r in rows))
print('| map | games | group | n blocks | median pos err | p90 | p99 | <1 mm | <1 cm | vel med / p99 (mm/s) |')
print('|---|---|---|---|---|---|---|---|---|---|')
for mp, os_ in D.items():
    for g in ('free_moving', 'run', 'walk', 'crouch', 'air', 'near_wall', 'player_contact'):
        a = agg(os_, g); v = agg(os_, g, 'vel')
        if not a: continue
        print(f"| {mp} | {len(os_)} | {g} | {a['n']} | {a['med']*1000:.3f} mm | {a['p90']*1000:.2f} mm | {a['p99']*1000:.1f} mm | {a['lt1mm']*100:.1f}% | {a['lt1cm']*100:.1f}% | {v['med']*1000:.2f} / {v['p99']*1000:.0f} |")
print()
print('| map | games | 1 s rollouts (all / no player within 1 m) | median end-pos err | p90 | p99 | <1 cm | mean path |')
print('|---|---|---|---|---|---|---|---|')
for mp, os_ in D.items():
    rows = [o['rollout_1s'] for o in os_ if o['rollout_1s'].get('pos')]
    n = sum(r['n'] for r in rows)
    if not n: continue
    w = lambda k: sum(r['pos'][k] * r['n'] for r in rows) / n
    rows2 = [o['rollout_1s_no_contact'] for o in os_ if o.get('rollout_1s_no_contact', {}).get('pos')]
    if rows2:
        n2 = sum(r['n'] for r in rows2); w2 = lambda k: sum(r['pos'][k] * r['n'] for r in rows2) / n2
        print(f"| {mp} | {len(os_)} | {n2} (no contact) | {w2('med')*1000:.2f} mm | {w2('p90')*1000:.1f} mm | {w2('p99')*1000:.0f} mm | {w2('frac_lt_1cm')*100:.1f}% | - |")
    print(f"| {mp} | {len(os_)} | {n} (all) | {w('med')*1000:.2f} mm | {w('p90')*1000:.1f} mm | {w('p99')*1000:.0f} mm | {w('frac_lt_1cm')*100:.1f}% | {sum(r['mean_path_len']*r['n'] for r in rows)/n:.2f} m |")
print()
for mp, os_ in D.items():
    cc = [o.get('collision_check') for o in os_ if o.get('collision_check')]
    if cc: print(f"- {mp}: recorded hull-vs-box violations {sum(c['hull_box_violations'] for c in cc)} / {sum(c['samples'] for c in cc)} samples")
