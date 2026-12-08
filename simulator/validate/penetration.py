"""Wall penetration vs recorded Dust2 fire events (bullets that hit no player).
usage: python3 validate/penetration.py <assets_dir> <rec_dir>...
For each such bullet: trace along from->to with fpssim.penetration; compare end distance, number of penetrated
walls, entry/exit/material/thickness of every recorded segment."""
import sys, os, json, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim.trimesh import TriMesh
from fpssim import penetration as PEN
from fpssim.common import WEAPONS


def main(assets, recs, flip):
    mesh = None
    st = collections.Counter(); errs = []
    for rec in recs:
        evs = [json.loads(l) for l in open(os.path.join(rec, 'events.jsonl'))]
        if mesh is None:
            m = json.loads(open(os.path.join(rec, 'static.json')).readline())['map']; col = m['collision'][0]
            mesh = TriMesh(os.path.join(assets, 'map_positions.f32'), col['basis'], col['offset'],
                           os.path.join(assets, 'map_penetration-materials.u8'))
        hitk = {(e['match_tick'], e['player']) for e in evs if e['type'] == 'hit'}
        for e in evs:
            if e['type'] != 'fire' or e['weapon'] == 'knife' or (e['match_tick'], e['player']) in hitk:
                continue
            fr, to = np.array(e['from']), np.array(e['to'])
            L = np.linalg.norm(to - fr); d = (to - fr) / L
            w = WEAPONS[e['weapon']]
            cr = PEN.surfaces(mesh, fr, d, w.get('range') or 200, flip=flip)
            r = PEN.trace_bullet(fr, d, w, [], cr)
            rec_segs = e['materials']
            st['n'] += 1
            st['pen_%d' % min(len(rec_segs), 2)] += 1
            okend = abs(r['end_distance'] - L) < 1e-3
            okn = len(r['segments']) == len(rec_segs)
            okseg = okn and all(abs(a['entry'] - b['entry']) < 1e-3 and abs(a['exit'] - b['exit']) < 1e-3 and a['material'] == b['material']
                                for a, b in zip(r['segments'], rec_segs))
            st['end_ok'] += okend; st['nseg_ok'] += okn; st['seg_ok'] += okseg
            if rec_segs:
                st['pen_n'] += 1; st['pen_seg_ok'] += okseg; st['pen_end_ok'] += okend
            if not (okend and okseg) and len(errs) < 12:
                errs.append(dict(w=e['weapon'], L=round(L, 3), ours=round(r['end_distance'], 3), rec=rec_segs,
                                 our=[(round(s['entry'], 3), round(s['exit'], 3), s['material']) for s in r['segments']],
                                 cross=[(round(c['distance'], 3), c['material'], round(float(np.dot(c['normal'], d)), 2)) for c in cr[:4]]))
    print('flip', flip, dict(st))
    for x in errs: print('  ', x)


if __name__ == '__main__':
    a = sys.argv[1]; recs = [x for x in sys.argv[2:] if not x.startswith('--')]
    main(a, recs, flip='--noflip' not in sys.argv)
