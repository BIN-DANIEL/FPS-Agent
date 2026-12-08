"""Build cs2-web positions.f32 (+ cs2-web heuristic materials.u8) from an Awpy <map>.mesh.
Exact port of cs2-web scripts/map-build.py (commit e0e7e858) collision section:
AWMH v1 -> verts[:, [0,2,1]] * 0.0254, z negated, drop triangles with |cross| <= 1e-5, round to 4 dp, float32 LE.
usage: python3 tools/mirage_build_mesh.py <map>.mesh OUT_DIR"""
import sys, struct, pathlib, hashlib, json
import numpy as np

SCALE = 0.0254


def components(n, a, b):
    """connected components (same labelling semantics as scipy csgraph: labels by first-seen order)"""
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    except ImportError:
        par = np.arange(n)
        def find(x):
            r = x
            while par[r] != r: r = par[r]
            while par[x] != r: par[x], x = r, par[x]
            return r
        for x, y in zip(a.tolist(), b.tolist()):
            rx, ry = find(x), find(y)
            if rx != ry: par[max(rx, ry)] = min(rx, ry)
        roots = np.array([find(i) for i in range(n)])
        _, labels = np.unique(roots, return_inverse=True)
        return int(labels.max()) + 1, labels


def build(path):
    data = pathlib.Path(path).read_bytes()
    magic, version, nv, nt = struct.unpack_from('<4sIII', data)
    assert magic == b'AWMH' and version == 1
    vertices = np.frombuffer(data, dtype='<f4', offset=16, count=nv * 3).reshape(-1, 3)
    indices = np.frombuffer(data, dtype='<u4', offset=16 + nv * 12, count=nt * 3).reshape(-1, 3)
    world = vertices[:, [0, 2, 1]].astype(np.float64) * SCALE
    world[:, 2] *= -1
    tri = world[indices]
    norm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    valid = np.linalg.norm(norm, axis=1) > .00001
    tri = tri[valid]
    positions = np.array(np.round(tri, 4).reshape(-1).tolist(), dtype='<f4')
    # cs2-web materials.u8 heuristic (normals + connected islands)
    norm = norm[valid]
    normals = norm / np.linalg.norm(norm, axis=1)[:, None]
    mat = np.ones(len(tri), dtype=np.uint8)
    mat[normals[:, 1] > .68] = 0
    mat[normals[:, 1] < -.65] = 5
    ea = np.concatenate([indices[:, 0], indices[:, 1], indices[:, 2]])
    eb = np.concatenate([indices[:, 1], indices[:, 2], indices[:, 0]])
    count, labels = components(nv, ea, eb)
    isl = labels[indices[:, 0]][valid]
    for c in range(count):
        v = world[labels == c]
        ext = np.ptp(v, axis=0)
        if len(v) > 8 and .55 < ext[1] < 3.9 and max(ext[0], ext[2]) < 6 and min(ext[0], ext[2]) > .15:
            mat[isl == c] = 3
            if len(v) > 85 and 1 < ext[1] < 2 and min(ext[0], ext[2]) > 2.2 and max(ext[0], ext[2]) > 4:
                mat[isl == c] = 4
    return positions, mat, dict(nv=nv, nt=nt, kept=int(valid.sum()))


if __name__ == '__main__':
    pos, mat, info = build(sys.argv[1])
    out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    stem = pathlib.Path(sys.argv[1]).stem
    (out / f'{stem}_positions.f32').write_bytes(pos.tobytes())
    (out / f'{stem}_materials_cs2web.u8').write_bytes(mat.tobytes())
    info.update(positions_sha256=hashlib.sha256(pos.tobytes()).hexdigest(),
                materials_sha256=hashlib.sha256(mat.tobytes()).hexdigest(), triangles=len(mat))
    print(json.dumps(info))
