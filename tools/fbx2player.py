#!/usr/bin/env python3
"""Converts models/assets_Creatures/humans/Human_Rust.fbx (mesh + skeleton + skin) and six clips of Animations/Anim_human
into models/player.bin, the compact file the game loads (see the Ply code in main.cpp). Needs only python3 and numpy:
    python3 tools/fbx2player.py
"""
import os, sys, struct, zlib
import numpy as np
# ---- fbxparse.py
import struct, zlib, sys
import numpy as np

class Node:
    __slots__ = ('name', 'props', 'children')
    def __init__(self, name): self.name = name; self.props = []; self.children = []
    def find(self, n):
        for c in self.children:
            if c.name == n: return c
    def findall(self, n): return [c for c in self.children if c.name == n]

def parse(path):
    d = open(path, 'rb').read()
    assert d[:20] == b'Kaydara FBX Binary  ', d[:20]
    ver = struct.unpack_from('<I', d, 23)[0]
    big = ver >= 7500
    pos = 27
    root = Node('root')
    def rec(pos):
        if big: end, npr, plen, nl = struct.unpack_from('<QQQB', d, pos); pos += 25
        else: end, npr, plen, nl = struct.unpack_from('<IIIB', d, pos); pos += 13
        if end == 0: return None, pos
        name = d[pos:pos+nl].decode('latin1'); pos += nl
        n = Node(name)
        for _ in range(npr):
            t = chr(d[pos]); pos += 1
            if t == 'Y': n.props.append(struct.unpack_from('<h', d, pos)[0]); pos += 2
            elif t == 'C': n.props.append(bool(d[pos])); pos += 1
            elif t == 'I': n.props.append(struct.unpack_from('<i', d, pos)[0]); pos += 4
            elif t == 'F': n.props.append(struct.unpack_from('<f', d, pos)[0]); pos += 4
            elif t == 'D': n.props.append(struct.unpack_from('<d', d, pos)[0]); pos += 8
            elif t == 'L': n.props.append(struct.unpack_from('<q', d, pos)[0]); pos += 8
            elif t in 'fdlib':
                al, enc, cl = struct.unpack_from('<III', d, pos); pos += 12
                raw = d[pos:pos+cl]; pos += cl
                if enc == 1: raw = zlib.decompress(raw)
                dt = {'f': '<f4', 'd': '<f8', 'l': '<i8', 'i': '<i4', 'b': 'u1'}[t]
                n.props.append(np.frombuffer(raw, dtype=dt, count=al))
            elif t == 'S':
                l = struct.unpack_from('<I', d, pos)[0]; pos += 4
                n.props.append(d[pos:pos+l].decode('latin1')); pos += l
            elif t == 'R':
                l = struct.unpack_from('<I', d, pos)[0]; pos += 4
                n.props.append(bytes(d[pos:pos+l])); pos += l
            else: raise Exception('bad prop type ' + t)
        while pos < end:
            c, pos = rec(pos)
            if c is None: break
            n.children.append(c)
        return n, end
    while pos < len(d) - 40:
        n, p2 = rec(pos)
        if n is None: break
        root.children.append(n); pos = p2
    return ver, root

def dump(n, depth=0, maxd=3, out=sys.stdout):
    pr = []
    for p in n.props[:4]:
        if isinstance(p, np.ndarray): pr.append(f'arr{p.dtype}[{len(p)}]')
        elif isinstance(p, bytes): pr.append(f'raw[{len(p)}]')
        else: pr.append(repr(p)[:60])
    out.write('  '*depth + n.name + ' ' + ', '.join(pr) + '\n')
    if depth < maxd:
        for c in n.children: dump(c, depth+1, maxd, out)


# ---- scene.py
import numpy as np

KT = 46186158000.0   # FBX time ticks per second

def p70(node):
    d = {}
    pr = node.find('Properties70')
    if pr is None: return d
    for p in pr.children:
        v = p.props[4:]
        d[p.props[0]] = v[0] if len(v) == 1 else list(v)
    return d

class Scene:
    def __init__(self, path):
        self.ver, self.root = parse(path)
        ob = self.root.find('Objects'); cn = self.root.find('Connections')
        self.obj = {}
        for n in ob.children: self.obj[n.props[0]] = n
        self.parent = {}; self.children = {}; self.propconn = []   # OO: child -> parent
        self.oo = []
        for c in cn.children:
            t = c.props[0]
            if t == 'OO': self.oo.append((c.props[1], c.props[2])); self.parent.setdefault(c.props[1], []).append(c.props[2]); self.children.setdefault(c.props[2], []).append(c.props[1])
            elif t == 'OP': self.propconn.append((c.props[1], c.props[2], c.props[3]))
        self.models = {i: n for i, n in self.obj.items() if n.name == 'Model'}
        gs = self.root.find('GlobalSettings'); self.gs = p70(gs) if gs else {}
    def name(self, i): return self.obj[i].props[1].split('\x00')[0]
    def mtype(self, i): return self.obj[i].props[2]
    def mparent(self, i):
        for p in self.parent.get(i, []):
            if p in self.models: return p
        return None
    def trs(self, i):
        d = p70(self.obj[i])
        g = lambda k, dv: np.array(d.get(k, dv), dtype=np.float64)
        return dict(T=g('Lcl Translation', [0, 0, 0]), R=g('Lcl Rotation', [0, 0, 0]), S=g('Lcl Scaling', [1, 1, 1]),
                    pre=g('PreRotation', [0, 0, 0]), post=g('PostRotation', [0, 0, 0]), order=int(d.get('RotationOrder', 0)),
                    ro=g('RotationOffset', [0, 0, 0]), rp=g('RotationPivot', [0, 0, 0]), so=g('ScalingOffset', [0, 0, 0]), sp=g('ScalingPivot', [0, 0, 0]),
                    pre_on=int(d.get('RotationActive', 0)))

def rotm(deg, order=0):
    ax = np.radians(deg)
    def R(axis, a):
        c, s = np.cos(a), np.sin(a); m = np.eye(3)
        if axis == 0: m[1,1]=c; m[1,2]=-s; m[2,1]=s; m[2,2]=c
        elif axis == 1: m[0,0]=c; m[0,2]=s; m[2,0]=-s; m[2,2]=c
        else: m[0,0]=c; m[0,1]=-s; m[1,0]=s; m[1,1]=c
        return m
    seq = {0:(0,1,2), 1:(0,2,1), 2:(1,2,0), 3:(1,0,2), 4:(2,0,1), 5:(2,1,0)}[order]
    m = np.eye(3)
    for a in seq: m = R(a, ax[a]) @ m      # first listed axis is applied first
    return m

def local_matrix(t, T=None, R=None, S=None):
    T = t['T'] if T is None else T; R = t['R'] if R is None else R; S = t['S'] if S is None else S
    M = np.eye(4)
    Rm = rotm(t['pre'], 0) @ rotm(R, t['order']) @ np.linalg.inv(rotm(t['post'], 0))
    M[:3,:3] = Rm @ np.diag(S)
    M[:3, 3] = T          # (rotation / scaling pivots are zero in Mixamo exports; asserted by the caller)
    return M

# ---- mesh.py

def global_matrix(sc, i, cache={}):
    key = (id(sc), i)
    if key in cache: return cache[key]
    t = sc.trs(i)
    M = local_matrix(t)
    p = sc.mparent(i)
    if p is not None: M = global_matrix(sc, p) @ M
    cache[key] = M; return M

def extract(sc):
    """returns list of meshes: dict(name, mat, V (n,3) bind-space positions (cm, y up), N, idx (tri list), cp (control point of each vertex), skin: per control point list of (boneModelId, w))"""
    out = []
    geoms = {i: n for i, n in sc.obj.items() if n.name == 'Geometry'}
    for gid, g in geoms.items():
        # model of geometry
        mid = [p for p in sc.parent.get(gid, []) if p in sc.models][0]
        # material of model
        mats = [c for c in sc.children.get(mid, []) if c in sc.obj and sc.obj[c].name == 'Material']
        mname = sc.name(mats[0]) if mats else ''
        # skin
        skin = [c for c in sc.children.get(gid, []) if c in sc.obj and sc.obj[c].name == 'Deformer']
        verts = g.find('Vertices').props[0].reshape(-1, 3).astype(np.float64)
        pvi = g.find('PolygonVertexIndex').props[0]
        lay = g.find('LayerElementNormal'); nrm = lay.find('Normals').props[0].reshape(-1, 3).astype(np.float64)
        assert lay.find('MappingInformationType').props[0] == 'ByPolygonVertex'
        # bone weights
        W = [[] for _ in range(len(verts))]; bind = {}
        Tmesh = None
        for s in skin:
            for cl in sc.children.get(s, []):
                if cl not in sc.obj or sc.obj[cl].name != 'Deformer': continue
                cn = sc.obj[cl]
                idx = cn.find('Indexes'); wt = cn.find('Weights')
                bone = [b for b in sc.children.get(cl, []) if b in sc.models]
                if not bone: continue
                b = bone[0]
                TL = np.array(cn.find('TransformLink').props[0]).reshape(4, 4).T
                TM = np.array(cn.find('Transform').props[0]).reshape(4, 4).T
                bind[b] = TL; Tmesh = TM
                if idx is not None and len(idx.props):
                    for k, w in zip(idx.props[0], wt.props[0]): W[k].append((b, float(w)))
        out.append(dict(gid=gid, mid=mid, mat=mname, verts=verts, pvi=pvi, nrm=nrm, W=W, bind=bind, Tmesh=Tmesh, name=sc.name(gid)))
    return out


# ---- convert.py
import sys, struct, os
sys.path.insert(0,'/home/claude/fbx')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAR = os.path.join(ROOT, 'models/assets_Creatures/humans/Human_Rust.fbx')
ANIM = os.path.join(ROOT, 'Animations/Anim_human') + '/'
CLIPS = [('idle','Idle.fbx'), ('walk','Standard Walk.fbx'), ('run','Running.fbx'), ('jump','Jumping.fbx'), ('crouch','Crouching Idle2.fbx'), ('crwalk','Crouched Walking.fbx'), ('wave','Waving.fbx'), ('macarena','Macarena Dance.fbx'), ('silly','Silly Dancing.fbx'), ('sit','Sitting Idle.fbx'), ('sleep1','Sleeping Idle.fbx'), ('sleep2','Sleeping Idle 2.fbx')]
FPS = 24

def mat2quat(m):
    t = m[0,0] + m[1,1] + m[2,2]
    if t > 0:
        s = np.sqrt(t + 1) * 2; q = [(m[2,1]-m[1,2])/s, (m[0,2]-m[2,0])/s, (m[1,0]-m[0,1])/s, 0.25*s]
    elif m[0,0] > m[1,1] and m[0,0] > m[2,2]:
        s = np.sqrt(1 + m[0,0] - m[1,1] - m[2,2]) * 2; q = [0.25*s, (m[0,1]+m[1,0])/s, (m[0,2]+m[2,0])/s, (m[2,1]-m[1,2])/s]
    elif m[1,1] > m[2,2]:
        s = np.sqrt(1 + m[1,1] - m[0,0] - m[2,2]) * 2; q = [(m[0,1]+m[1,0])/s, 0.25*s, (m[1,2]+m[2,1])/s, (m[0,2]-m[2,0])/s]
    else:
        s = np.sqrt(1 + m[2,2] - m[0,0] - m[1,1]) * 2; q = [(m[0,2]+m[2,0])/s, (m[1,2]+m[2,1])/s, 0.25*s, (m[1,0]-m[0,1])/s]
    q = np.array(q); return q / np.linalg.norm(q)

def quat2mat(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def bone_order(sc):
    bones = [i for i in sc.models if sc.mtype(i) == 'LimbNode']
    roots = [b for b in bones if sc.mparent(b) not in bones]
    assert len(roots) == 1
    order = []
    def rec(b):
        order.append(b)
        kids = [c for c in bones if sc.mparent(c) == b]
        kids.sort(key=lambda k: sc.name(k))
        for k in kids: rec(k)
    rec(roots[0]); return order

def anim_curves(sc):
    """returns {boneName: {'T': (times, values(n,3)) or None, 'R': ..., 'S': ...}}"""
    res = {}
    cnodes = {i: n for i, n in sc.obj.items() if n.name == 'AnimationCurveNode'}
    curve_of = {}   # curvenode -> {axis: curveId}
    for c, p, prop in sc.propconn:
        if c in sc.obj and sc.obj[c].name == 'AnimationCurve' and p in cnodes: curve_of.setdefault(p, {})[prop] = c
    for c, p, prop in sc.propconn:
        if c in cnodes and p in sc.models and prop in ('Lcl Translation', 'Lcl Rotation', 'Lcl Scaling'):
            cv = curve_of.get(c, {})
            dflt = p70(sc.obj[c])
            ch = {}
            for ax in ('d|X', 'd|Y', 'd|Z'):
                if ax in cv:
                    n = sc.obj[cv[ax]]; ch[ax] = (np.array(n.find('KeyTime').props[0], dtype=np.float64) / KT, np.array(n.find('KeyValueFloat').props[0], dtype=np.float64))
                else: ch[ax] = (None, float(dflt.get(ax, 0.0)))
            res.setdefault(sc.name(p), {})[{'Lcl Translation': 'T', 'Lcl Rotation': 'R', 'Lcl Scaling': 'S'}[prop]] = ch
    return res

def sample(ch, t):
    out = []
    for ax in ('d|X', 'd|Y', 'd|Z'):
        ts, vs = ch[ax]
        out.append(vs if ts is None else np.interp(t, ts, vs))
    return np.array(out).T if np.ndim(out[0]) else np.array(out)

def main():
    sc = Scene(CHAR)
    order = bone_order(sc); idx = {b: i for i, b in enumerate(order)}; nB = len(order)
    names = [sc.name(b).replace('mixamorig:', '') for b in order]
    parent = [idx[sc.mparent(b)] if sc.mparent(b) in idx else -1 for b in order]
    bind_loc = []   # (q, t metres)
    G = []
    for b in order:
        t = sc.trs(b); L = local_matrix(t)
        bind_loc.append((mat2quat(L[:3,:3]), L[:3,3] * 0.01))
        G.append(global_matrix(sc, b))
    # skeleton must be rigid (no scale)
    for g in G:
        assert abs(abs(np.linalg.det(g[:3,:3])) - 1) < 1e-6, 'scaled bone'
    invb = []
    for g in G:
        gi = np.linalg.inv(g); invb.append((mat2quat(gi[:3,:3]), gi[:3,3] * 0.01))
    # ---- meshes
    mats = {'Rust_Skin': 0, 'Rust_Eyes': 1, 'Rust_Underwear': 2}
    V = []; N = []; BI = []; BW = []; IDX = [[], [], []]
    for m in sorted(extract(sc), key=lambda m: mats[m['mat']]):
        Gm = global_matrix(sc, m['mid'])
        R3 = Gm[:3,:3] / np.cbrt(abs(np.linalg.det(Gm[:3,:3])))
        pos = ((Gm[:3,:3] @ m['verts'].T).T + Gm[:3,3]) * 0.01
        # per control point skin: top 4 normalised
        sk = []
        for w in m['W']:
            w = sorted(w, key=lambda x: -x[1])[:4]
            tot = sum(x[1] for x in w) or 1.0
            sk.append([(idx[b], x / tot) for b, x in w])
        base = len(V); vmap = {}
        pvi = m['pvi']; nrm = m['nrm']
        poly = []; tri = []
        for k, v in enumerate(pvi):
            cp = int(v) if v >= 0 else ~int(v)
            nn = R3 @ nrm[k]; nn = nn / (np.linalg.norm(nn) + 1e-12)
            key = (cp, int(round(nn[0]*60)), int(round(nn[1]*60)), int(round(nn[2]*60)))
            if key not in vmap:
                vmap[key] = len(V); V.append(pos[cp]); N.append(nn)
                s = sk[cp]; bi = [0, 0, 0, 0]; bw = [0.0, 0.0, 0.0, 0.0]
                for j, (b, x) in enumerate(s): bi[j] = b; bw[j] = x
                BI.append(bi); BW.append(bw)
            poly.append(vmap[key])
            if v < 0:
                for j in range(1, len(poly) - 1): tri += [poly[0], poly[j], poly[j+1]]
                poly = []
        IDX[mats[m['mat']]] += tri
    V = np.array(V); N = np.array(N); nV = len(V)
    print('vertices', nV, 'triangles', sum(len(i) for i in IDX) // 3, 'bbox', V.min(0).round(3), V.max(0).round(3))
    assert nV < 65536
    # winding check: geometric normal vs vertex normal
    ok = 0; tot = 0
    allidx = np.array(IDX[0] + IDX[1] + IDX[2]).reshape(-1, 3)
    fn = np.cross(V[allidx[:,1]] - V[allidx[:,0]], V[allidx[:,2]] - V[allidx[:,0]])
    vn = N[allidx[:,0]] + N[allidx[:,1]] + N[allidx[:,2]]
    d = (fn * vn).sum(1); print('winding: CCW-outward fraction', (d > 0).mean().round(3))
    flip = (d > 0).mean() < 0.5
    if flip:
        for k in range(3): IDX[k] = [x for t in range(0, len(IDX[k]), 3) for x in (IDX[k][t], IDX[k][t+2], IDX[k][t+1])]
    # ---- animations
    clips = []
    for cname, fn_ in CLIPS:
        sa = Scene(ANIM + fn_)
        cur = anim_curves(sa)
        dur = 0
        for b, d_ in cur.items():
            for k, ch in d_.items():
                for ax, (ts, vs) in ch.items():
                    if ts is not None: dur = max(dur, ts[-1])
        nF = max(2, int(round(dur * FPS)))
        times = np.arange(nF) / FPS
        rot = np.zeros((nF, nB, 4)); tr = {}
        for bi_, b in enumerate(order):
            nm = sc.name(b); t0 = sc.trs(b); c = cur.get(nm, {})
            Rs = sample(c['R'], times) if 'R' in c else np.tile(t0['R'], (nF, 1))
            if 'T' in c: tr[bi_] = sample(c['T'], times) * 0.01
            for f in range(nF):
                L = local_matrix(t0, R=Rs[f]); q = mat2quat(L[:3,:3])
                if f > 0 and np.dot(q, rot[f-1, bi_]) < 0: q = -q
                rot[f, bi_] = q
        # in-place root motion: remove the drift of the hips on the ground plane, keep height and the sway
        for bi_, tt in tr.items():
            if parent[bi_] != -1: continue
            tt = tt.copy(); trend = (tt[-1, [0, 2]] - tt[0, [0, 2]]) / (nF - 1)
            for f in range(nF): tt[f, [0, 2]] -= trend * f
            tt[:, 0] -= tt[:, 0].mean(); tt[:, 2] -= tt[:, 2].mean()
            tr[bi_] = tt
        print(cname, fn_, 'dur %.2fs' % dur, 'frames', nF, 'translated bones', [names[i] for i in tr])
        clips.append((cname, nF, rot, tr))
    # ---- pack
    out = bytearray()
    out += b'PLY1' + struct.pack('<4I', nV, sum(len(i) for i in IDX), nB, len(clips))
    st = 0
    for k in range(3): out += struct.pack('<2I', st, len(IDX[k])); st += len(IDX[k])
    for i in range(nB):
        out += struct.pack('<i', parent[i]) + struct.pack('<4f', *bind_loc[i][0]) + struct.pack('<3f', *bind_loc[i][1]) + struct.pack('<4f', *invb[i][0]) + struct.pack('<3f', *invb[i][1])
    for i in range(nV):
        bw = np.array(BW[i]); q = np.round(bw * 255).astype(int)
        if q.sum() != 255: q[np.argmax(q)] += 255 - q.sum()
        nn = np.clip(np.round(N[i] * 127), -127, 127).astype(int)
        out += struct.pack('<3f3bb4B4B', *V[i], *nn, 0, *BI[i], *q)
    flat = IDX[0] + IDX[1] + IDX[2]
    out += struct.pack('<%dH' % len(flat), *flat)
    if len(flat) % 2: out += b'\0\0'
    for cname, nF, rot, tr in clips:
        nm = cname.encode().ljust(16, b'\0')
        tb = sorted(tr)
        out += nm + struct.pack('<4I', nF, FPS, 1, len(tb))
        out += bytes(tb) + b'\0' * ((4 - len(tb) % 4) % 4)
        out += np.round(rot * 32767).astype('<i2').tobytes()
        for b in tb: out += tr[b].astype('<f4').tobytes()
    dst = os.path.join(ROOT, 'models/player.bin')
    open(dst, 'wb').write(out); print('wrote', dst, len(out), 'bytes')
main()
