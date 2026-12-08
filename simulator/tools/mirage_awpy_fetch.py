"""Fetch <map>.mesh (Awpy collision/visibility triangles) from the awpy-data GitHub release, by ZIP byte ranges.
Same source and release as cs2-web scripts/map-fetch.py (awpy-data 2000905); URL scheme from awpy 3.3.0 awpy/data.py.
The download is data only (nothing is executed).
usage: python3 tools/mirage_awpy_fetch.py OUT_DIR de_mirage de_dust2 [--release 2000905]"""
import io, sys, json, pathlib, zipfile, urllib.request, hashlib

URL = 'https://github.com/pnxenopoulos/awpy-data/releases/download/{rel}/{name}'


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'awpy'}), timeout=30) as r:
            self.url, self.length = r.url, int(r.headers['Content-Length'])
        self.pos = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, n, whence=0):
        self.pos = n if whence == 0 else self.pos + n if whence == 1 else self.length + n
        return self.pos
    def read(self, n=-1):
        if n < 0: n = self.length - self.pos
        n = min(n, self.length - self.pos)
        if n <= 0: return b''
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{self.pos + n - 1}', 'User-Agent': 'awpy'})
        with urllib.request.urlopen(req, timeout=120) as r:
            assert r.status == 206, r.status
            data = r.read()
        assert len(data) == n
        self.pos += n
        return data


def main():
    args = [a for a in sys.argv[1:]]
    rel = '2000905'
    if '--release' in args:
        i = args.index('--release'); rel = args[i + 1]; del args[i:i + 2]
    out = pathlib.Path(args[0]); out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(RemoteZip(URL.format(rel=rel, name='geometry.zip')))
    for m in args[1:]:
        member = next(n for n in z.namelist() if pathlib.PurePosixPath(n).name == m + '.mesh')
        data = z.read(member)
        (out / (m + '.mesh')).write_bytes(data)
        print(json.dumps({'member': member, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}), flush=True)
    with urllib.request.urlopen(urllib.request.Request(URL.format(rel=rel, name='manifest.json'), headers={'User-Agent': 'awpy'}), timeout=30) as r:
        (out / 'manifest.json').write_bytes(r.read())


if __name__ == '__main__':
    main()
