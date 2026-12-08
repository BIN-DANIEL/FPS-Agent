"""Visibility alignment: fpssim.visibility.visible_enemies vs the recorded per-seat visibility bitmask.

usage: python3 -m validate.visibility <job> <chunk> <nchunks> <step> <out_dir>      (one task, writes a json)
       python3 -m validate.visibility --report <out_dir>                          (aggregate per map)
Players are taken from data/rec/<job>/frames.npz; smokes from tmp/gren/<job>.json (tools/grenade_extract.py)
evaluated with fpssim.grenades.segment_intersects_smoke.  Enemy pairs only (observation contract).
"""
import collections
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim import grenades as G               # noqa: E402
from fpssim import visibility as VZ            # noqa: E402
from fpssim.trimesh import TriMesh             # noqa: E402
from tools.vis_pairs import smokes_for, smoke_state, R   # noqa: E402


def task(job, ch, nch, step, out):
    st = json.loads(open(f'{R}/data/rec/{job}/static.json').readline())['map']
    if st.get('boxes'):
        geom = st
    else:
        col = st['collision'][0]
        geom = TriMesh(f'{R}/ref/assets/map_positions.f32', col['basis'], col['offset'])
    los = VZ.LOS(geom)
    z = np.load(f'{R}/data/rec/{job}/frames.npz', allow_pickle=False)
    P = z['P']; Gt = z['G'][:, 0]; V = z['vis']; cols = list(z['cols'])
    ks = ('x', 'y', 'z', 'yaw', 'pitch', 'alive', 'crouch', 'team', 'blind_until', 'blind_start')
    c = {k: cols.index(k) for k in ks}
    hists = smokes_for(job)
    gs = G.GrenadeSystem.__new__(G.GrenadeSystem)
    C = collections.Counter(); bad = []
    for f in list(range(0, len(P), step))[ch::nch]:
        t = int(Gt[f])
        gs.smokes = smoke_state(hists, t) if hists else []
        pl = [dict(seat=i, **{k: float(P[f, i, c[k]]) for k in ks}) for i in range(10)]
        for p in pl:
            p['alive'] = p['alive'] > .5; p['crouch'] = p['crouch'] > .5
        res = VZ.visible_enemies(pl, los, gs.smoke_blocks if gs.smokes else None, t)
        for i in range(10):
            if not pl[i]['alive']:
                continue
            pred = {s for s, _ in res[i]}
            for s in range(10):
                if s == i or not pl[s]['alive'] or pl[s]['team'] == pl[i]['team']:
                    continue
                rv = bool((int(V[f, i]) >> s) & 1); pv = s in pred
                C['pairs'] += 1; C['rec_vis'] += rv; C['tp'] += rv and pv
                C['fp'] += pv and not rv; C['fn'] += rv and not pv
                if gs.smokes:
                    C['pairs_smoke_active'] += 1
                if rv != pv and len(bad) < 200:
                    bad.append((f, t, i, s, int(rv)))
    json.dump(dict(job=job, map=st['id'], counts=C, mismatches=bad),
              open(os.path.join(out, f'{job[:8]}_{ch:03d}.json'), 'w'))


def report(out):
    by = collections.defaultdict(collections.Counter)
    for f in glob.glob(os.path.join(out, '*.json')):
        d = json.load(open(f)); by[d['map']].update(d['counts'])
    R_ = {}
    for m, C in sorted(by.items()):
        agree = 1 - (C['fp'] + C['fn']) / max(1, C['pairs'])
        R_[m] = dict(C, agreement=agree, precision=C['tp'] / max(1, C['tp'] + C['fp']),
                     recall=C['tp'] / max(1, C['rec_vis']))
        print('%-16s pairs %9d visible %7d  FP %5d  FN %5d  agreement %.5f  precision %.4f  recall %.4f'
              % (m, C['pairs'], C['rec_vis'], C['fp'], C['fn'], agree, R_[m]['precision'], R_[m]['recall']))
    json.dump(R_, open(os.path.join(out, 'report.json'), 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == '--report':
        report(sys.argv[2])
    else:
        os.makedirs(sys.argv[5], exist_ok=True)
        task(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
