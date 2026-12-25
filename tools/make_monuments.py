#!/usr/bin/env python3
"""Turns the monument and crate models (big .glb files) into the small .mon files the game loads.

    python3 tools/make_monuments.py          (needs numpy, Pillow and g++; run it again after a model changes)

For each monument: the crates and recyclers that are part of the model are removed, and only their places are kept
(the game puts the models from models/Boxes there, as separate objects, so that they can be opened later). The meshes
are simplified for the iPad (tools/simplify.cpp), tiny details are dropped, the pictures are made smaller and the
collision boxes, ladders and doors are prepared for the game.

A .mon file: b'MON1', u32 length of the JSON, the JSON (padded to 4 bytes), the binary data.
JSON: {tex: [[off, len]], mats: [{t, cut, inn, v: [off, count], i: [off, count]}], sh: [{v, i, b: bounds}],
       box: [x, y, z, hx, hy, hz, yaw ...], cyl: [x, z, r, y0, y1 ...], bb: [...], loot: [[type, x, y, z, yaw]],
       lad: [[x0, y0, z0, x1, y1, z1, exit x, exit y, exit z]], floor: [x0, z0, nx, nz, 0/1 per 1 m cell ...],
       ug: [] or [opening x0, x1, z0, z1, tunnel area x0, x1, z0, z1, floor y, ceiling y]};
a vertex is 6 floats x y z u v code.
"""
import ctypes, io, json, math, os, re, struct, subprocess, tempfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOOT_TYPES = ['common', 'military', 'weapon', 'elite', 'recycler']
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}

_tmp = tempfile.mkdtemp()
_so = os.path.join(_tmp, 'simplify.so')
subprocess.check_call(['g++', '-O2', '-std=c++17', '-shared', '-fPIC', os.path.join(ROOT, 'tools', 'simplify.cpp'), '-o', _so])
_lib = ctypes.CDLL(_so)
_lib.simplify.restype = ctypes.c_int


def simplify(V, T, target, err):
    """V: (nv, 5) x y z u v; T: (nt, 3). Returns a new (n, 3) array of indices into V."""
    if len(T) == 0:
        return T
    V = np.ascontiguousarray(V, np.float32)
    T = np.ascontiguousarray(T, np.int32)
    out = np.empty((len(T), 3), np.int32)
    n = _lib.simplify(V.ctypes.data_as(ctypes.c_void_p), len(V), T.ctypes.data_as(ctypes.c_void_p), len(T),
                      int(target), ctypes.c_float(err), out.ctypes.data_as(ctypes.c_void_p))
    return out[:n]


# ---- reading a .glb ----------------------------------------------------------------------------------------------------
def load_glb(path):
    d = open(path, 'rb').read()
    if d[:4] != b'glTF':
        raise SystemExit('%s is not a model file (it has %d bytes: was it damaged by a rename on the web page?)' % (path, len(d)))
    off, js, blob = 12, None, None
    while off < len(d):
        cl, ct = struct.unpack_from('<II', d, off)
        if ct == 0x4E4F534A:
            js = json.loads(d[off + 8:off + 8 + cl])
        elif ct == 0x004E4942:
            blob = d[off + 8:off + 8 + cl]
        off += 8 + cl
    return js, blob


def accessor(js, blob, i):
    a = js['accessors'][i]
    bv = js['bufferViews'][a['bufferView']]
    n = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
    dt = CT[a['componentType']]
    sz = np.dtype(dt).itemsize
    stride = bv.get('byteStride') or sz * n
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    cnt = a['count']
    if stride == sz * n:
        out = np.frombuffer(blob, dt, count=cnt * n, offset=off).reshape(cnt, n)
    else:
        raw = np.frombuffer(blob, np.uint8, count=(cnt - 1) * stride + sz * n, offset=off)
        out = raw[np.arange(cnt)[:, None] * stride + np.arange(sz * n)[None, :]].view(dt).reshape(cnt, n)
    if a.get('normalized'):
        out = np.maximum(out.astype(np.float64) / {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}[a['componentType']], -1)
    return out


def node_matrix(n):
    if 'matrix' in n:
        return np.array(n['matrix'], float).reshape(4, 4).T
    x, y, z, w = n.get('rotation', [0, 0, 0, 1])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * np.array(n.get('scale', [1, 1, 1]), float)[None, :]
    M[:3, 3] = n.get('translation', [0, 0, 0])
    return M


def mesh_nodes(js):
    out = []

    def walk(i, M):
        nd = js['nodes'][i]
        W = M @ node_matrix(nd)
        if 'mesh' in nd:
            out.append((nd.get('name', ''), nd['mesh'], W))
        for c in nd.get('children', []):
            walk(c, W)

    for i in js['scenes'][js.get('scene', 0)]['nodes']:
        walk(i, np.eye(4))
    return out


# ---- pictures --------------------------------------------------------------------------------------------------------
def srgb(c):
    return tuple(int(round(255 * max(0.0, min(1.0, x)) ** (1 / 2.2))) for x in c[:3])


def pot(x, top):
    return max(4, min(top, 1 << int(round(math.log2(max(1.0, x))))))


class Textures:
    """The pictures of one .mon file. All plain colours share one palette picture."""

    def __init__(self, max_tex):
        self.max_tex = max_tex
        self.data = []
        self.keys = {}
        self.colors = []
        self.pal = None

    def color(self, rgb):
        if self.pal is None:
            self.pal = len(self.data)
            self.data.append(None)
        if rgb not in self.colors:
            self.colors.append(rgb)
        k = self.colors.index(rgb)
        assert k < 64
        return self.pal, ((k % 8) * 16 + 8) / 128.0, ((k // 8) * 16 + 8) / 128.0

    def material(self, js, blob, ma):
        """-> (texture index, None) for a picture, (palette index, (u, v)) for a plain colour."""
        pbr = ma.get('pbrMetallicRoughness', {})
        bt = pbr.get('baseColorTexture')
        fac = pbr.get('baseColorFactor', [1, 1, 1, 1])
        cut = ma.get('alphaMode') == 'MASK'
        if bt is None:
            em = ma.get('emissiveFactor')
            c = em if em and max(em) > .05 else pbr.get('baseColorFactor', [.8, .8, .8])
            t, u, v = self.color(srgb(c))
            return t, (u, v)
        tx = js['textures'][bt['index']]
        src = tx.get('extensions', {}).get('EXT_texture_webp', {}).get('source', tx.get('source'))
        key = (src, tuple(round(f, 3) for f in fac), cut)
        if key not in self.keys:
            im = js['images'][src]
            bv = js['bufferViews'][im['bufferView']]
            o = bv.get('byteOffset', 0)
            pic = Image.open(io.BytesIO(blob[o:o + bv['byteLength']])).convert('RGBA')
            a = np.asarray(pic, np.float64)
            if any(abs(f - 1) > .01 for f in fac[:3]):
                a = a.copy()
                a[..., :3] *= np.array([f ** (1 / 2.2) for f in fac[:3]])
                pic = Image.fromarray(np.clip(a + .5, 0, 255).astype(np.uint8), 'RGBA')
            if not cut and a[..., :3].reshape(-1, 3).std(axis=0).max() < 4:
                self.keys[key] = ('c', tuple(int(x) for x in a[..., :3].reshape(-1, 3).mean(axis=0).round()))
            else:
                w, h = pic.size
                s = min(1.0, self.max_tex / max(w, h))
                size = (pot(w * s, self.max_tex), pot(h * s, self.max_tex))
                if size != pic.size:
                    pic = pic.resize(size, Image.LANCZOS)
                out = io.BytesIO()
                if cut:
                    pic.save(out, 'WEBP', quality=86, method=6)
                else:
                    pic.convert('RGB').save(out, 'WEBP', quality=80, method=6)
                self.keys[key] = ('t', len(self.data))
                self.data.append(out.getvalue())
        kind, val = self.keys[key]
        if kind == 'c':
            t, u, v = self.color(val)
            return t, (u, v)
        return val, None

    def finish(self):
        if self.pal is not None:
            pic = Image.new('RGB', (128, 128), (128, 128, 128))
            for k, c in enumerate(self.colors):
                pic.paste(c, ((k % 8) * 16, (k // 8) * 16, (k % 8) * 16 + 16, (k // 8) * 16 + 16))
            out = io.BytesIO()
            pic.save(out, 'PNG', optimize=True)
            self.data[self.pal] = out.getvalue()
        return self.data


# ---- geometry --------------------------------------------------------------------------------------------------------
def clip_box(V, T, keep):
    """Cuts the triangles at the sides of the box (x0, x1, z0, z1); V is (n, 5). Returns new (V, T)."""
    x0, x1, z0, z1 = keep
    P = V[:, [0, 2]][T]
    inside = ((P[..., 0] >= x0) & (P[..., 0] <= x1) & (P[..., 1] >= z0) & (P[..., 1] <= z1)).all(axis=1)
    outside = ((P[..., 0] < x0).all(axis=1) | (P[..., 0] > x1).all(axis=1) | (P[..., 1] < z0).all(axis=1) | (P[..., 1] > z1).all(axis=1))
    newV, newT = [], []
    base = len(V)
    for t in T[~inside & ~outside]:
        poly = [V[i] for i in t]
        for axis, lim, sign in ((0, x0, 1), (0, x1, -1), (2, z0, 1), (2, z1, -1)):
            res = []
            for k in range(len(poly)):
                a, b = poly[k], poly[(k + 1) % len(poly)]
                da, db = sign * (a[axis] - lim), sign * (b[axis] - lim)
                if da >= 0:
                    res.append(a)
                if (da >= 0) != (db >= 0):
                    res.append(a + (b - a) * (da / (da - db)))
            poly = res
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        s = base + len(newV)
        newV.extend(poly)
        newT.extend((s, s + k, s + k + 1) for k in range(1, len(poly) - 1))
    Vout = np.vstack([V, np.array(newV)]) if newV else V
    Tout = np.vstack([T[inside], np.array(newT, np.int64)]) if newT else T[inside]
    return Vout, Tout


def components(V, T):
    """Component number of every triangle (triangles that share a position belong together) and the size of each component."""
    _, pid = np.unique(np.round(V[:, :3] * 2000).astype(np.int64), axis=0, return_inverse=True)
    pid = pid.reshape(-1)
    parent = np.arange(pid.max() + 1)

    def find(a):
        r = a
        while parent[r] != r:
            r = parent[r]
        while parent[a] != r:
            parent[a], a = r, parent[a]
        return r

    PT = pid[T]
    for a, b, c in PT:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    root = np.array([find(a) for a in PT[:, 0]])
    ids, comp = np.unique(root, return_inverse=True)
    lo = np.full((len(ids), 3), 1e18)
    hi = -lo
    for k in range(3):
        np.minimum.at(lo, comp, V[T[:, k], :3])
        np.maximum.at(hi, comp, V[T[:, k], :3])
    return comp, hi - lo


def drop_tiny(V, T, tiny):
    if len(T) == 0:
        return T
    comp, ext = components(V, T)
    return T[np.linalg.norm(ext, axis=1)[comp] >= tiny]


def floor_mask(tris, cell=1.0):
    """tris: (n, 3, 3) corners of the flat pieces at ground level -> [x0, z0, nx, nz, 0/1 per cell]: where the model has its own floor
    (the game grows no grass there)."""
    if not len(tris):
        return []
    P = tris[..., [0, 2]]
    x0, z0 = np.floor(P.reshape(-1, 2).min(axis=0))
    x1, z1 = np.ceil(P.reshape(-1, 2).max(axis=0))
    nx, nz = int((x1 - x0) / cell), int((z1 - z0) / cell)
    mask = np.zeros((nz, nx), bool)
    for a, b, c in P:
        lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
        i0, i1 = max(0, int((lo[0] - x0) / cell)), min(nx - 1, int((hi[0] - x0) / cell))
        j0, j1 = max(0, int((lo[1] - z0) / cell)), min(nz - 1, int((hi[1] - z0) / cell))
        if i1 < i0 or j1 < j0:
            continue
        gx, gz = np.meshgrid(x0 + (np.arange(i0, i1 + 1) + .5) * cell, z0 + (np.arange(j0, j1 + 1) + .5) * cell)
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-9:
            continue
        u = ((gx - a[0]) * (c[1] - a[1]) - (gz - a[1]) * (c[0] - a[0])) / d
        v = ((b[0] - a[0]) * (gz - a[1]) - (b[1] - a[1]) * (gx - a[0])) / d
        mask[j0:j1 + 1, i0:i1 + 1] |= (u >= -.02) & (v >= -.02) & (u + v <= 1.02)
    return [float(x0), float(z0), nx, nz] + [int(m) for m in mask.reshape(-1)]


def chunks(V, T, limit=60000):
    """Splits an indexed mesh so that every piece has at most `limit` vertices (16-bit indices)."""
    out = []
    start = 0
    while start < len(T):
        end = min(len(T), start + limit // 3)
        while end < len(T) and len(np.unique(T[start:min(len(T), end + 1000)])) <= limit:
            end = min(len(T), end + 1000)
        used, inv = np.unique(T[start:end], return_inverse=True)
        out.append((V[used], inv.reshape(-1, 3)))
        start = end
    return out


# ---- one model -------------------------------------------------------------------------------------------------------
def build(src, cfg, prop=False):
    js, blob = load_glb(os.path.join(ROOT, src))
    extras = js['scenes'][js.get('scene', 0)].get('extras', {})
    get = lambda k: (json.loads(extras[k]) if isinstance(extras.get(k), str) else extras.get(k))
    meta = get('meta') or {}
    collision = get('collision') or {}
    doors = get('doors') or []
    scale = cfg.get('scale', 1.0)
    under = cfg.get('under')   # the model has a part under the ground (a pit, a shaft, a tunnel): kept, and lit by its own lamps
    sx, sz = cfg.get('shift', (0.0, 0.0))
    lift = cfg.get('lift', 0.0)
    keep = cfg.get('keep')
    move = np.array([sx, -lift, sz])
    tex = Textures(cfg['max_tex'])
    groups = {}      # (texture, cut, inside) -> [list of V, list of T, vertex count]
    shadow = [[], [], 0]
    flat = []
    lamps = []
    open_doors = {d['node']: d['swing'] for d in doors if not d.get('locked') and d.get('node')}
    skip = re.compile(cfg['skip']) if cfg.get('skip') else None
    total = 0

    for name, mesh, W in mesh_nodes(js):
        if (skip and skip.search(name)) or (not prop and re.match(r'(crate|recycler)_', name)):
            continue
        if name in open_doors:
            a = math.radians(open_doors[name])
            R = np.eye(4)
            R[0, 0] = R[2, 2] = math.cos(a)
            R[0, 2] = math.sin(a)
            R[2, 0] = -math.sin(a)
            W = W @ R
        inn = bool(cfg.get('inn') and re.search(cfg['inn'], name))
        for p in js['meshes'][mesh]['primitives']:
            if p.get('mode', 4) != 4:
                continue
            ma = js['materials'][p.get('material', 0)]
            if ma.get('alphaMode') == 'BLEND':
                continue
            if cfg.get('drop_mats') and re.search(cfg['drop_mats'], ma.get('name', '')):
                continue
            pos = accessor(js, blob, p['attributes']['POSITION']).astype(np.float64)
            pos = (pos @ W[:3, :3].T + W[:3, 3]) * scale
            T = accessor(js, blob, p['indices']).reshape(-1, 3).astype(np.int64) if 'indices' in p else np.arange(len(pos)).reshape(-1, 3)
            total += len(T)
            cut = ma.get('alphaMode') == 'MASK'
            ti, swatch = tex.material(js, blob, ma)
            if swatch is None and 'TEXCOORD_0' in p['attributes']:
                uv = accessor(js, blob, p['attributes']['TEXCOORD_0']).astype(np.float64)
                tr = ma['pbrMetallicRoughness']['baseColorTexture'].get('extensions', {}).get('KHR_texture_transform', {})
                s = np.array(tr.get('scale', [1, 1]))
                rot = tr.get('rotation', 0)
                uv = uv * s
                if rot:
                    c, sn = math.cos(rot), math.sin(rot)
                    uv = np.stack([uv[:, 0] * c + uv[:, 1] * sn, -uv[:, 0] * sn + uv[:, 1] * c], axis=1)
                uv = uv + np.array(tr.get('offset', [0, 0]))
            else:
                uv = np.tile(np.array(swatch if swatch else (0.0, 0.0)), (len(pos), 1))
            V = np.hstack([pos, uv])
            Tpit = Tdeep = T[:0]
            if under:   # what lies under the ground inside the tunnel area stays: the pit (in daylight) and the tunnel below it
                C = V[:, :3][T]
                top, mid = C[..., 1].max(axis=1), C.mean(axis=1)
                below = (top <= -.06) & (mid[:, 0] > under['x'][0]) & (mid[:, 0] < under['x'][1]) & (mid[:, 2] > under['z'][0]) & (mid[:, 2] < under['z'][1])
                deep = below & ((top < under['lit_y']) | (mid[:, 2] < under['lit_z']))
                Tpit, Tdeep, T = T[below & ~deep], T[deep], T[~below]
            if keep:
                V, T = clip_box(V, T, keep)
            if len(T):
                T = T[V[:, 1][T].max(axis=1) > -.06]   # what is under the ground cannot be seen
            V = V.copy()
            V[:, :3] -= move
            if not prop and len(T):
                C = V[:, :3][T]
                n = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0])
                low = (C[..., 1].max(axis=1) < .45) & (np.abs(n[:, 1]) > .8 * np.linalg.norm(n, axis=1))
                flat.append(C[low])
            if len(Tdeep) and ma.get('name') == under.get('lamp'):
                lamps.extend(V[:, :3][Tdeep].mean(axis=1))
            for part, level in ((np.vstack([T, Tpit]), int(inn)), (Tdeep, 2)):
                if not len(part):
                    continue
                used, inv = np.unique(part, return_inverse=True)
                Vp, Tp = V[used], inv.reshape(-1, 3)
                g = groups.setdefault((ti, cut, level, int(level == 2 and ma.get('name') == under.get('lamp'))), [[], [], 0])
                g[0].append(Vp)
                g[1].append(Tp + g[2])
                g[2] += len(Vp)
            if not prop and not inn and not cut and len(T):
                used, inv = np.unique(T, return_inverse=True)
                V, T = V[used], inv.reshape(-1, 3)
                sel = T if cfg.get('shd') and re.search(cfg['shd'], name) else None
                if not cfg.get('shd'):
                    comp, ext = components(V, T)
                    sel = T[np.linalg.norm(ext, axis=1)[comp] > cfg.get('shd_size', 2.5)]
                if sel is not None and len(sel):
                    shadow[0].append(V)
                    shadow[1].append(sel + shadow[2])
                    shadow[2] += len(V)

    mats = []
    tris = 0
    bb_lo, bb_hi = np.full(3, 1e9), np.full(3, -1e9)
    spots3 = []   # the lamps of the tunnel, one point per lamp
    for c in lamps:
        if all(np.linalg.norm(c - o) > 1.0 for o in spots3):
            spots3.append(c)
    for (ti, cut, inn, lamp), (vs, ts, _) in sorted(groups.items()):
        V, T = np.vstack(vs), np.vstack(ts)
        T = drop_tiny(V, T, cfg['tiny'])
        if not len(T):
            continue
        T = simplify(V, T, max(len(T) * cfg['ratio'], min(len(T), 24)), cfg['err'])
        for cv, ct in chunks(V, T):
            if not inn:
                bb_lo, bb_hi = np.minimum(bb_lo, cv[:, :3].min(axis=0)), np.maximum(bb_hi, cv[:, :3].max(axis=0))
            out = np.zeros((len(cv), 6), np.float32)
            out[:, :5] = cv
            out[:, 5] = 30 if cut else 20
            if inn == 2 and not cut:   # the tunnel: the fraction of the code says how much lamp light reaches the point (20.1 dark .. 20.45 the lamp itself)
                lit = np.zeros(len(cv))
                for c in spots3:
                    lit = np.maximum(lit, 1.0 / (1.0 + (np.linalg.norm(cv[:, :3] - c, axis=1) / 2.2) ** 2))
                out[:, 5] = 20.45 if lamp else 20.1 + .32 * lit
            mats.append({'t': ti, 'cut': int(cut), 'inn': int(inn), 'v': out, 'i': ct.astype(np.uint16).reshape(-1)})
            tris += len(ct)

    sh = []
    shtris = 0
    if shadow[2]:
        V, T = np.vstack(shadow[0]), np.vstack(shadow[1])
        V = V.copy()
        V[:, 3:] = 0
        comp, ext = components(V, T)   # thin bars and small bits cast shadows that are not seen: only what has some width, or is very long
        T = T[((np.sort(ext, axis=1)[:, 1] > .25) | (np.linalg.norm(ext, axis=1) > 6))[comp]]
        T = simplify(V, T, len(T) * cfg.get('shd_ratio', .15), cfg['err'] * 7)
        xz = V[T][:, :, [0, 2]]   # split into squares on the ground: a shadow tile then draws only the pieces that reach it
        mid = xz.mean(axis=1)
        big = (np.ptp(xz, axis=1).max(axis=1) > SH_CELL * .5)   # long triangles go together, so they do not stretch the squares
        cell = np.floor(mid / SH_CELL).astype(int)
        groups_sh = [np.flatnonzero((cell == key).all(axis=1) & ~big) for key in np.unique(cell, axis=0)]
        groups_sh = [g for g in groups_sh if len(g)]
        while len(groups_sh) > 1:   # a square with only a few triangles joins its nearest neighbour: fewer draw calls
            k = min(range(len(groups_sh)), key=lambda i: len(groups_sh[i]))
            if len(groups_sh[k]) >= 200:
                break
            small = groups_sh.pop(k)
            centre = mid[small].mean(axis=0)
            near = min(range(len(groups_sh)), key=lambda i: np.linalg.norm(mid[groups_sh[i]].mean(axis=0) - centre))
            groups_sh[near] = np.concatenate([groups_sh[near], small])
        if big.any():
            groups_sh.append(np.flatnonzero(big))
        for ids in groups_sh:
            for cv, ct in chunks(V, T[ids]):
                out = np.zeros((len(cv), 6), np.float32)
                out[:, :3] = cv[:, :3]
                out[:, 5] = 20
                bb = [round(float(x), 2) for x in list(cv[:, :3].min(axis=0)) + list(cv[:, :3].max(axis=0))]
                sh.append({'v': out, 'i': ct.astype(np.uint16).reshape(-1), 'b': bb})
                shtris += len(ct)

    box, cyl, loot, lad = [], [], [], []
    floor = [] if prop or not flat else floor_mask(np.vstack(flat))
    if not prop:
        spots = meta.get('loot', [])
        for s_ in spots:
            if s_['pos'][1] < -.5 and not under:
                continue
            p = np.array(s_['pos'], float) - move
            loot.append([LOOT_TYPES.index(s_['type']), round(p[0], 3), round(p[1], 3), round(p[2], 3), s_.get('yaw', 0)])

        def inkeep(x, z):
            return not keep or (keep[0] - .3 <= x <= keep[1] + .3 and keep[2] - .3 <= z <= keep[3] + .3)

        def is_loot_box(b):   # the box that stands exactly on a crate place (its own box; a pallet under it stays)
            return any(abs(b[0] - s['pos'][0]) < .1 and abs(b[2] - s['pos'][2]) < .1 and abs(b[1] - b[4] - s['pos'][1]) < .08 and max(b[3], b[5]) < 1.2 for s in spots)

        allb = [list(b[:7]) + [0] * (7 - len(b[:7])) for b in collision.get('boxes', [])]
        removed = 0
        for b in allb:
            if b[3] >= 40 or b[5] >= 40:   # the model's own ground slab and its boundary walls
                continue
            if is_loot_box(b):
                removed += 1
                continue
            tunnel = under and b[1] + b[4] < .02 and under['x'][0] < b[0] < under['x'][1] and under['z'][0] < b[2] < under['z'][1]
            if not tunnel and (b[1] + b[4] < .02 or not inkeep(b[0], b[2])):
                continue
            if any(d['node'] in open_doors and abs(b[0] - d['box'][0]) < .2 and abs(b[2] - d['box'][2]) < .2 and abs(b[1] - d['box'][1]) < .2 for d in doors if d.get('node')):
                continue
            box.append(b)
        assert removed >= len(spots), ('collision boxes of the crates', removed, len(spots))
        for d in doors:
            if d.get('locked'):
                box.append(list(d['box'][:7]))
        for c in collision.get('cyls', []):
            if c[2] < 40 and inkeep(c[0], c[1]) and c[4] > .02:
                cyl.append(list(c[:5]))
        for b in box:
            b[0], b[1], b[2] = b[0] - sx, b[1] + lift, b[2] - sz
        for c in cyl:
            c[0], c[1], c[3], c[4] = c[0] - sx, c[1] - sz, c[3] + lift, c[4] + lift
        lad = ladders(get('ladders') or [], box, move, lift, bool(under))

    ug = []
    if under and not prop:
        h = get('holes')[0]   # the opening in the ground: x0, x1, z0, z1
        hole = [h[0] - sx, h[1] - sx, h[2] - sz, h[3] - sz]
        region = [under['x'][0] - sx, under['x'][1] - sx, under['z'][0] - sz, under['z'][1] - sz]
        ug = [round(float(v), 3) for v in hole + region + [get('under')['floor'] + lift, under['ceil'] + lift]]
        q = np.array([[hole[0], 0, hole[2]], [hole[1], 0, hole[2]], [hole[1], 0, hole[3]], [hole[0], 0, hole[3]]])
        flat.append(q[np.array([[0, 1, 2], [0, 2, 3]])])   # no grass over the opening
        floor = floor_mask(np.vstack(flat))

    textures = tex.finish()
    if not (bb_lo < bb_hi).all():
        bb_lo, bb_hi = np.zeros(3), np.ones(3)
    return {'tex': textures, 'mats': mats, 'sh': sh,
            'box': [round(float(x), 3) for b in box for x in b], 'cyl': [round(float(x), 3) for c in cyl for x in c],
            'bb': [round(float(x), 2) for x in list(bb_lo) + list(bb_hi)], 'loot': loot, 'lad': lad, 'floor': floor, 'ug': ug,
            'info': (total, tris, len(mats), shtris, len(box), len(cyl), [LOOT_TYPES[l[0]] for l in loot], len(lad))}


def ladders(raw, box, move, lift, under=False):
    """Every ladder as a climb line (bottom, top) and the place where the player steps off at the top."""
    B = np.array(box, float) if box else np.zeros((0, 7))

    def step_off(top, toward):
        best = None
        for r in (.7, 1.0, 1.4, 1.9):
            for k in range(24):
                a = k * math.pi / 12
                x, z = top[0] + r * math.cos(a), top[2] + r * math.sin(a)
                ex, ez = x - B[:, 0], z - B[:, 2]
                ca, sa = np.cos(np.radians(B[:, 6])), np.sin(np.radians(B[:, 6]))
                bx, bz = ex * ca - ez * sa, ex * sa + ez * ca
                t = B[:, 1] + B[:, 4]
                on = (np.abs(bx) < B[:, 3]) & (np.abs(bz) < B[:, 5]) & (t > top[1] - .5) & (t < top[1] + .9)
                if not on.any():
                    continue
                y = t[on].max()
                # nothing solid where the body will be
                if ((np.abs(bx) < B[:, 3] + .2) & (np.abs(bz) < B[:, 5] + .2) & (t > y + .45) & (B[:, 1] - B[:, 4] < y + 1.6)).any():
                    continue
                d = (math.cos(a) * toward[0] + math.sin(a) * toward[1])
                score = r + (0 if d > .3 else .6) + abs(y - top[1]) * .3 - d * .1
                if best is None or score < best[0]:
                    best = (score, x, y + .02, z)
        if best:
            return list(best[1:])
        return [top[0] + toward[0] * .9, top[1] + .1, top[2] + toward[1] * .9]

    def toward_centre(p):
        v = np.array([-move[0] - p[0], -move[2] - p[2]])
        n = np.linalg.norm(v)
        return v / n if n > 1e-6 else np.array([1.0, 0.0])

    out = []
    segs = []
    for l in raw:
        if 'from' in l:
            a, b = np.array(l['from'], float) - move, np.array(l['to'], float) - move
        elif 'pos' in l:
            a = np.array(l['pos'], float) - move
            b = a + [0, l['height'], 0]
        else:
            if l['y0'] < -.5 and not under:
                continue
            x = (l['x0'] + l['x1']) / 2
            a = np.array([x, l['y0'], l['zLine']], float) - move
            b = np.array([x, l['y1'], l['zLine']], float) - move
            e = np.array([l['exit'][0], l['y1'], l['exit'][1]], float) - move
            out.append([round(float(v), 3) for v in list(a) + list(b) + list(e)])
            continue
        segs.append((a, b))
    for a, b in segs:
        cont = any(np.linalg.norm(b - a2) < .3 for a2, _ in segs)   # another piece goes on from this top
        e = list(b) if cont else step_off(b, toward_centre(b))
        out.append([round(float(v), 3) for v in list(a) + list(b) + list(e)])
    return out


def write(path, m):
    blob = bytearray()

    def put(data):
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        blob.extend(data)
        return off

    js = {'tex': [[put(t), len(t)] for t in m['tex']], 'mats': [], 'sh': [],
          'box': m['box'], 'cyl': m['cyl'], 'bb': m['bb'], 'loot': m['loot'], 'lad': m['lad'], 'floor': m['floor'], 'ug': m['ug']}
    for q in m['mats']:
        js['mats'].append({'t': q['t'], 'cut': q['cut'], 'inn': q['inn'],
                           'v': [put(q['v'].astype('<f4').tobytes()), len(q['v'])], 'i': [put(q['i'].astype('<u2').tobytes()), len(q['i'])]})
    for q in m['sh']:
        js['sh'].append({'b': q['b'], 'v': [put(q['v'].astype('<f4').tobytes()), len(q['v'])], 'i': [put(q['i'].astype('<u2').tobytes()), len(q['i'])]})
    j = json.dumps(js, separators=(',', ':')).encode()
    while len(j) % 4:
        j += b' '
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(b'MON1' + struct.pack('<I', len(j)) + j + blob)


SH_CELL = 22.0   # metres: the shadow mesh of a monument is cut into squares of this size

MONUMENTS = {
    'warehouse': ('models/Monuments/Basic/Warehouse.glb', dict(
        skip=r'^Ground$', inn=r'Machines|Office|Props|Racks', shd=r'Floor|Roof|Shell', tiny=.07, ratio=.35, err=.03, max_tex=512)),
    'station': ('models/Monuments/Basic/Refuelling.glb', dict(
        keep=(-30.5, 28.5, -20.0, 28.6), shift=(-1.0, 4.3), lift=.05, drop_mats=r'^(grass_dry|asphalt_road|soil|grass_tuft|bark|leaf_tree)$',
        tiny=.09, ratio=.3, err=.035, max_tex=256, shd_size=2.5,
        under=dict(x=(7.5, 28.0), z=(-38.0, -5.9), lit_y=-1.7, lit_z=-13.05, ceil=-1.42, lamp='lamp_lit'))),
    'sphere': ('models/Monuments/Basic/Sphere.glb', dict(
        shift=(-12.4, -1.4), lift=.03, inn=r'Interior', shd=r'Sphere|Silos|Sheds|Supports|Walkways|Foundation', tiny=.1, ratio=.3, err=.045, max_tex=256)),
}
CRATE = dict(tiny=.03, ratio=.22, err=.012, max_tex=512)
PROPS = {
    # scale: the size the crates have inside the monuments (the common one reaches the waist, the military one is 1.3 m long)
    'common': ('models/Boxes/04_common_crate.glb', dict(CRATE, scale=1.45)),
    'military': ('models/Boxes/03_military_crate.glb', dict(CRATE, scale=1.35)),
    'weapon': ('models/Boxes/01_weapon_crate.glb', dict(CRATE, scale=1.4)),
    'elite': ('models/Boxes/02_elite_crate.glb', dict(CRATE, scale=1.4)),
    'recycler': ('models/Boxes/Processor/Recycler.glb', dict(tiny=.06, ratio=.12, err=.02, max_tex=256)),
}

if __name__ == '__main__':
    for group, outdir, prop in ((MONUMENTS, 'models/Monuments/game', False), (PROPS, 'models/Boxes/game', True)):
        for name, (src, cfg) in group.items():
            m = build(src, cfg, prop)
            out = os.path.join(ROOT, outdir, name + '.mon')
            write(out, m)
            total, tris, draws, shtris, nb, nc, loot, nl = m['info']
            counts = {k: loot.count(k) for k in LOOT_TYPES if k in loot}
            print('%-10s %6d -> %5d triangles, %2d draws, %4d KB, shadow %5d, %4d boxes, %3d cylinders, ladders %d, loot %s'
                  % (name, total, tris, draws, os.path.getsize(out) // 1024, shtris, nb, nc, nl, counts or '-'))
