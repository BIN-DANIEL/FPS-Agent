"""Reconstruct the platform Mirage penetration-materials file (per-triangle 0 concrete/1 wood/2 metal/3 glass) from recordings.

The platform's mirage-materials.u8 (sha 68d1dc67...) is a rebuild that is not public; cs2-web derives its own from a
Source 2 Viewer render export we do not have.  Every recorded fire event lists the walls it penetrated
(entry/exit distance + material name).  We trace the same ray on the exact mesh, find the triangles at the recorded
entry and exit distances and vote their material.  Untouched triangles get concrete (0) unless --spread, which copies a
label to edge-adjacent coplanar triangles (same wall/door panel), never across a triangle that has a 'concrete' vote or
a stop constraint the label would violate.
usage: python3 tools/mirage_materials.py POSITIONS OUT.u8 [--spread] [--islands MAXTRIS] [--holdout K] rec_dir...
  --islands N: a connected island of <= N triangles whose votes are all one non-concrete material takes that material.
  --holdout K: build from all but every K-th recording and report accuracy on the held-out ones (no file written)."""
import sys, os, json, collections, hashlib
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fpssim.trimesh import TriMesh
from fpssim import penetration as PEN
from fpssim.common import WEAPONS

NAME = {'concrete': 0, 'wood': 1, 'metal': 2, 'glass': 3}
DEPTH = {k: v[1] for k, v in PEN.SURFACE_RULES.items()}


def shots(recs):
    for rec in recs:
        evs = [json.loads(l) for l in open(os.path.join(rec, 'events.jsonl'))]
        hitk = {(e['match_tick'], e['player']) for e in evs if e['type'] == 'hit'}
        for e in evs:
            if e['type'] != 'fire' or e['weapon'] == 'knife' or (e['match_tick'], e['player']) in hitk:
                continue
            yield rec, e


def collect(mesh, recs, tol=2e-3):
    """votes[tri] = Counter(material) ; stops[tri] = list of (power, thickness, scale_before) at the stopping crossing."""
    votes = collections.defaultdict(collections.Counter); stops = collections.defaultdict(list)
    n = miss = 0
    for rec, e in shots(recs):
        fr, to = np.array(e['from']), np.array(e['to']); L = np.linalg.norm(to - fr); d = (to - fr) / L
        w = WEAPONS[e['weapon']]; R = w.get('range') or 200
        cr = PEN.surfaces(mesh, fr, d, R)
        dist = np.array([c['distance'] for c in cr])
        n += 1
        for s in e['materials']:
            m = NAME[s['material']]
            for key in ('entry', 'exit'):
                if not len(dist): miss += 1; continue
                k = int(np.argmin(np.abs(dist - s[key])))
                if abs(dist[k] - s[key]) < tol: votes[cr[k]['triangle']][m] += 1
                else: miss += 1
        if L < R - 1e-3 and len(dist):
            k = int(np.argmin(np.abs(dist - L)))
            if abs(dist[k] - L) < tol and k + 1 < len(cr):
                stops[cr[k]['triangle']].append((PEN.POWER.get(e['weapon'], 0), cr[k + 1]['distance'] - cr[k]['distance'], cr[k + 1]['triangle']))
    return votes, stops, n, miss


def adjacency(mesh):
    """edge-adjacent coplanar triangle pairs (shared edge by rounded vertex coordinates, |n1.n2| > 0.999, same plane)."""
    v = np.round(mesh.tri, 3)
    nrm = np.cross(mesh.e1, mesh.e2); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    edges = collections.defaultdict(list)
    for t in range(len(v)):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            k = tuple(sorted((tuple(v[t, a]), tuple(v[t, b]))))
            edges[k].append(t)
    adj = collections.defaultdict(set)
    for ts in edges.values():
        for i in ts:
            for j in ts:
                if i < j and abs(float(nrm[i] @ nrm[j])) > .999 and abs(float(nrm[i] @ (mesh.v0[j] - mesh.v0[i]))) < 5e-3:
                    adj[i].add(j); adj[j].add(i)
    return adj


def islands(mesh):
    """connected components over shared (exact) vertices"""
    _, vid = np.unique(mesh.tri.reshape(-1, 3), axis=0, return_inverse=True); vid = vid.reshape(-1, 3)
    par = np.arange(vid.max() + 1)
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for a, b, c in vid.tolist():
        for p, q in ((a, b), (b, c)):
            rp, rq = f(p), f(q)
            if rp != rq: par[max(rp, rq)] = min(rp, rq)
    return np.array([f(a) for a in vid[:, 0].tolist()])


def build(mesh, votes, stops, spread, island_max=0):
    mat = np.zeros(len(mesh.tri), np.uint8)
    fixed = set()
    for t, c in votes.items():
        mat[t] = c.most_common(1)[0][0]; fixed.add(t)
    def ok(t, m):          # a stop at t would have penetrated if t had material m (thickness within max depth)
        return all(not (p and th <= DEPTH[m] * p) for p, th, _ in stops.get(t, ()))
    if island_max:
        isl = islands(mesh)
        lab = collections.defaultdict(set)
        for t in fixed: lab[isl[t]].add(int(mat[t]))
        size = collections.Counter(isl.tolist())
        for i, ms in lab.items():
            if len(ms) != 1 or 0 in ms or size[i] > island_max: continue
            m = next(iter(ms))
            for t in np.nonzero(isl == i)[0]:
                if t not in fixed and ok(t, m): mat[t] = m; fixed.add(int(t))
    if spread:
        adj = adjacency(mesh)
        front = [t for t in fixed if mat[t]]
        while front:
            nxt = []
            for t in front:
                for u in adj.get(t, ()):
                    if u in fixed or not ok(u, mat[t]): continue
                    mat[u] = mat[t]; fixed.add(u); nxt.append(u)
            front = nxt
    return mat


def evaluate(mesh, recs):
    st = collections.Counter()
    for rec, e in shots(recs):
        fr, to = np.array(e['from']), np.array(e['to']); L = np.linalg.norm(to - fr); d = (to - fr) / L
        w = WEAPONS[e['weapon']]
        r = PEN.trace_bullet(fr, d, w, [], PEN.surfaces(mesh, fr, d, w.get('range') or 200))
        segs = e['materials']
        okend = abs(r['end_distance'] - L) < 1e-3
        okseg = len(r['segments']) == len(segs) and all(abs(a['entry'] - b['entry']) < 1e-3 and a['material'] == b['material']
                                                       for a, b in zip(r['segments'], segs))
        st['n'] += 1; st['ok'] += okend and okseg
        if segs: st['pen_n'] += 1; st['pen_ok'] += okend and okseg
        else: st['nopen_n'] += 1; st['nopen_ok'] += okend and okseg
    return st


def main():
    a = sys.argv[1:]
    spread = '--spread' in a; a = [x for x in a if x != '--spread']
    hold = 0; imax = 0
    if '--islands' in a:
        i = a.index('--islands'); imax = int(a[i + 1]); del a[i:i + 2]
    if '--holdout' in a:
        i = a.index('--holdout'); hold = int(a[i + 1]); del a[i:i + 2]
    pos, out, recs = a[0], a[1], a[2:]
    col = json.loads(open(os.path.join(recs[0], 'static.json')).readline())['map']['collision'][0]
    mesh = TriMesh(pos, col['basis'], col['offset'])
    if hold:
        test = recs[::hold]; train = [r for r in recs if r not in test]
    else:
        train, test = recs, []
    votes, stops, n, miss = collect(mesh, train)
    conflict = sum(1 for c in votes.values() if len(c) > 1)
    mat = build(mesh, votes, stops, spread, imax)
    print(json.dumps(dict(train=len(train), shots=n, seg_end_unmatched=miss, voted_tris=len(votes), conflicting=conflict,
                          counts={int(k): int(v) for k, v in zip(*np.unique(mat, return_counts=True))})), flush=True)
    mesh.mat = mat
    if test:
        print('holdout', dict(evaluate(mesh, test)))
    else:
        print('train', dict(evaluate(mesh, train)))
        open(out, 'wb').write(mat.tobytes())
        print('wrote', out, hashlib.sha256(mat.tobytes()).hexdigest())


if __name__ == '__main__':
    main()
