"""PatchStore: what the scan knows about each surface patch, kept incrementally.

A patch is one cell of a fixed lattice (default 0.20 m) that has received points.
Per patch the store keeps only quantities that can be updated one sweep at a time
and combined across sessions without the points:

    n, sum x, sum x x^T      -> centroid, plane normal, thickness      (added)
    sum of view directions   -> which side the surface was seen from   (added)
    three bit masks, nb x nb -> which sub-cells of the patch, projected along each
                                world axis, have received a point      (OR-ed)
    min range per direction  -> the closest view from each of ND
                                directions on the sphere               (min-ed)

Add, OR and min are associative and commutative, so two stores built from
different sweeps (another session, another robot, a deleted part of the walk)
merge exactly: merge(A, B) == store built from A's and B's sweeps together.
"""
import numpy as np

ND = 64


def _fib_sphere(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    ph = i * np.pi * (3 - 5 ** 0.5)
    s = np.sqrt(1 - z * z)
    return np.stack([s * np.cos(ph), s * np.sin(ph), z], 1)


DIRS = _fib_sphere(ND)          # unit vectors, direction sensor -> point


def _key(ijk):
    """One integer per lattice cell."""
    q = ijk + (1 << 19)
    return (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]


class Lookup:
    """Find patches by lattice cell: Lookup(cells)(others) is the row in `cells` of each of
    `others`, -1 where it is not there. Works across scans on the same lattice."""
    def __init__(self, ijk):
        k = _key(ijk)
        self.order = np.argsort(k)
        self.keys = k[self.order]

    def __call__(self, ijk):
        if not len(self.keys):
            return np.full(len(ijk), -1)
        k = _key(ijk)
        pos = np.clip(np.searchsorted(self.keys, k), 0, len(self.keys) - 1)
        return np.where(self.keys[pos] == k, self.order[pos], -1)


class PatchStore:
    def __init__(self, lo, hi, g=0.20, nb=8):
        gl = np.floor(np.asarray(lo, float) / g).astype(np.int64)
        gh = np.ceil(np.asarray(hi, float) / g).astype(np.int64)
        self._start(float(g), int(nb), gl, tuple((gh - gl).tolist()))

    @classmethod
    def like(cls, other):
        """An empty store on the lattice of another one, so that the two can be merged."""
        s = cls.__new__(cls)
        s._start(other.g, other.nb, other.gl.copy(), other.shape)
        return s

    # ---------------------------------------------------------------- storage
    def _start(self, g, nb, gl, shape, cap=1 << 16):
        self.g, self.nb, self.gl, self.shape = g, nb, gl, shape
        self.lut = np.full(shape, -1, np.int32)          # lattice cell -> row
        self.n_rows = self.cap = 0
        self._alloc(cap)

    def _alloc(self, cap):
        n = self.n_rows

        def grow(name, shape, dtype, fill):
            a = np.full((cap,) + shape, fill, dtype)
            if n:
                a[:n] = getattr(self, name)[:n]
            setattr(self, name, a)
        grow("ijk", (3,), np.int32, 0)
        grow("M", (13,), np.float64, 0.0)        # n | x y z | xx xy xz yy yz zz | dx dy dz
        grow("mask", (3, self.nb * self.nb), bool, False)
        grow("vr", (ND,), np.float32, np.inf)
        grow("dirty", (), bool, False)           # touched since last looked at: for local replanning (P2)
        self.cap = cap

    def _add_rows(self, cells):
        """The next free rows for lattice cells (flat index) that have none yet."""
        n = self.n_rows + len(cells)
        if n > self.cap:
            self._alloc(max(self.cap * 2, n))
        rows = np.arange(self.n_rows, n, dtype=np.int32)
        self.lut.reshape(-1)[cells] = rows
        self.ijk[rows] = np.stack(np.unravel_index(cells, self.shape), 1)
        self.n_rows = n

    def _rows(self, world):
        """Row of each point (cells seen for the first time get one), and which points lie on the lattice."""
        ijk = np.floor(world / self.g).astype(np.int64) - self.gl
        ok = ((ijk >= 0) & (ijk < np.array(self.shape))).all(1)
        cells = np.ravel_multi_index(ijk[ok].T, self.shape)
        lut = self.lut.reshape(-1)
        self._add_rows(np.unique(cells[lut[cells] < 0]))
        return lut[cells], ok

    # ---------------------------------------------------------------- update
    def add(self, world, origin, rng):
        """Add one or more sweeps: points, the sensor position of each, its range."""
        rows, ok = self._rows(world)
        if not ok.all():
            world, origin, rng = world[ok], origin[ok], rng[ok]
        d = world - origin
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        x, y, z = world.T
        cols = (None, x, y, z, x*x, x*y, x*z, y*y, y*z, z*z, d[:, 0], d[:, 1], d[:, 2])
        ur, inv = np.unique(rows, return_inverse=True)
        for c, w in enumerate(cols):
            self.M[ur, c] += np.bincount(inv, weights=w, minlength=len(ur))
        f = world / self.g
        b = np.minimum((self.nb * (f - np.floor(f))).astype(np.int64), self.nb - 1)
        self.mask[rows, 0, b[:, 1] * self.nb + b[:, 2]] = True      # seen along x: (y, z)
        self.mask[rows, 1, b[:, 0] * self.nb + b[:, 2]] = True      # seen along y: (x, z)
        self.mask[rows, 2, b[:, 0] * self.nb + b[:, 1]] = True      # seen along z: (x, y)
        k = np.argmax(d @ DIRS.T, axis=1)
        np.minimum.at(self.vr.reshape(-1), rows.astype(np.int64) * ND + k, rng.astype(np.float32))
        self.dirty[ur] = True

    def merge(self, other):
        """Fold another store on the same lattice into this one."""
        assert other.g == self.g and other.nb == self.nb and other.shape == self.shape \
            and (other.gl == self.gl).all(), "stores must share the lattice"
        m = other.n_rows
        cells = np.ravel_multi_index(other.ijk[:m].T.astype(np.int64), self.shape)
        lut = self.lut.reshape(-1)
        self._add_rows(cells[lut[cells] < 0])
        r = lut[cells]
        self.M[r] += other.M[:m]
        self.mask[r] |= other.mask[:m]
        self.vr[r] = np.minimum(self.vr[r], other.vr[:m])
        self.dirty[r] = True
        return self

    # ---------------------------------------------------------------- access
    def view(self):
        n = self.n_rows
        return dict(ijk=self.ijk[:n].astype(np.int64) + self.gl, M=self.M[:n],
                    mask=self.mask[:n], vr=self.vr[:n])

    def neighbours(self, offsets):
        """Row index of each patch's neighbour at the given lattice offsets (-1 if none)."""
        n = self.n_rows
        ijk = self.ijk[:n].astype(np.int64)
        out = np.full((n, len(offsets)), -1, np.int32)
        sh = np.array(self.shape)
        for c, off in enumerate(offsets):
            q = ijk + np.asarray(off)
            ok = ((q >= 0) & (q < sh)).all(1)
            out[ok, c] = self.lut[q[ok, 0], q[ok, 1], q[ok, 2]]
        return out

    def save(self, path):
        n = self.n_rows
        np.savez_compressed(path, g=self.g, nb=self.nb, gl=self.gl, shape=np.array(self.shape),
                            ijk=self.ijk[:n], M=self.M[:n],
                            mask=np.packbits(self.mask[:n], axis=-1), vr=self.vr[:n])

    @classmethod
    def load(cls, path):
        z = np.load(path)
        n = len(z["ijk"])
        s = cls.__new__(cls)
        s._start(float(z["g"]), int(z["nb"]), z["gl"], tuple(z["shape"].tolist()), cap=max(n, 1))
        s.n_rows = n
        s.ijk[:n] = z["ijk"]; s.M[:n] = z["M"]; s.vr[:n] = z["vr"]
        s.mask[:n] = np.unpackbits(z["mask"], axis=-1)[..., :s.nb * s.nb].astype(bool)
        s.lut[tuple(s.ijk[:n].T)] = np.arange(n, dtype=np.int32)
        return s
