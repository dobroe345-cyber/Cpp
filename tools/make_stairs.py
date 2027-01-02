#!/usr/bin/env python3
"""Makes the two stairs of every building tier (own geometry, the textures of the tier): <tier>_stairs_u.glb (forward and back) and <tier>_stairs_l.glb (forward and to the right).
Each stands on exactly one square foundation (3 x 3 m): a flight up, a landing at half the height of a storey, a second flight to the top of the ceiling beside it.
   python3 tools/make_stairs.py [repo dir]
Two nodes: «Stair» and «Legs» (what holds it up from the floor: posts, the masonry under the stone ones). Stairs that stand on top of other stairs are drawn without the legs.
Metres here, the files are in model units (2 per metre) like the other pieces. x right, y up, he comes in at z = +1.5 and goes to -z. The same numbers are in main.cpp (STH, SRU, SRL: height, length of a flight)."""
import json, math, os, random, struct, sys

H = 3.325                      # from the floor to the top of the ceiling over it
N = 8                          # risers of one flight (the last one leads onto the landing / the upper floor)
R = H/2/N
E = 1.485                      # how far the stairs reach to the sides (walls stand at 1.5)
RUN = {'u': 2.1, 'l': 1.5}     # the length of a flight
W = {'u': 1.5, 'l': 1.5}       # its width: half a foundation, so that he gets through the doorway in the wall at either end


def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def mul(a, k): return (a[0]*k, a[1]*k, a[2]*k)
def dot(a, b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def nrm(a):
    l = math.sqrt(dot(a, a)) or 1.
    return mul(a, 1/l)


# texture: (grain runs along u?, repeats per metre along the grain, across it)
TEX = {'planks_top': (True, 1.0, 1.0), 'wood_beam': (False, 1.5, 3.0), 'trim': (False, 1.5, 3.0), 'planks': (True, 1.3, 1.3), 'bamboo': (False, 1.3, 2.6), 'straw': (True, 1.34, 1.34), 'twigs': (False, .65, .65),
       'stone_mortar': (True, 1.1, 1.1), 'stone_cut': (True, 1.2, 1.2), 'stone_dark': (True, 1.2, 1.2), 'stone_found': (True, .47, .47), 'stone_paving': (True, .31, .31),
       'metal_rim': (True, 1.6, 1.6), 'metal_sheet': (False, .5, .5), 'metal_grate': (True, .53, .53), 'hqm_rust': (True, 1.4, 1.4), 'hqm_mesh': (True, .53, .53)}


class Mesh:
    def __init__(s, legs=True): s.m = {}; s.rng = random.Random(7); s.legs = Mesh(False) if legs else None
    def tri(s, mat, P, UV):
        V, I = s.m.setdefault(mat, ([], []))
        b = len(V); V.extend(zip(P, UV)); I.extend((b, b+1, b+2))
    def poly(s, mat, P, grain, off, k=1.):
        """a flat convex face, corners counter-clockwise seen from outside; the grain of the texture along `grain`"""
        n = nrm(cross(sub(P[1], P[0]), sub(P[2], P[0]))); g = sub(grain, mul(n, dot(grain, n)))
        if dot(g, g) < 1e-6: g = cross(n, (0, 1, 0)) if abs(n[1]) < .9 else (1, 0, 0)
        g = nrm(g); c = cross(n, g); along, al, ac = TEX[mat]; UV = []
        for p in P:
            a, b = dot(p, g)*al*k+off[0], dot(p, c)*ac*k+off[1]; UV.append((a, b) if along else (b, a))
        V, I = s.m.setdefault(mat, ([], [])); b = len(V); V.extend(zip(P, UV))
        for i in range(1, len(P)-1): I.extend((b, b+i, b+i+1))
    def hull(s, faces, mid, grain, mats, k=1.):
        """faces: lists of corners in any order of turning; they are turned to look away from mid. mats: one material or one per face (None: left out)"""
        off = (s.rng.random(), s.rng.random())
        for i, F in enumerate(faces):
            m = mats[i] if isinstance(mats, (list, tuple)) else mats
            if not m: continue
            n = cross(sub(F[1], F[0]), sub(F[2], F[0]))
            if dot(n, sub(F[0], mid)) < 0: F = F[::-1]
            s.poly(m, F, grain, off, k)
    def prism(s, prof, f, a, b, grain, mats, k=1.):
        """a profile [(s, y)..] swept across from a to b in the frame f(s, w, y). mats: [one per side.., face a, face b]"""
        A = [f(p[0], a, p[1]) for p in prof]; B = [f(p[0], b, p[1]) for p in prof]; n = len(prof); mid = mul(add_all(A+B), 1/(2*n))
        F = [[A[i], A[(i+1) % n], B[(i+1) % n], B[i]] for i in range(n)]+[A, B]
        if isinstance(mats, str): mats = [mats]*(n+2)
        s.hull(F, mid, grain, mats, k)
    def box(s, a, b, mats, grain=(1, 0, 0), k=1.):
        """faces: -x +x -y +y -z +z"""
        x0, y0, z0 = a; x1, y1, z1 = b; c = lambda i, j, k: ((x0, x1)[i], (y0, y1)[j], (z0, z1)[k])
        F = [[c(0, 0, 0), c(0, 0, 1), c(0, 1, 1), c(0, 1, 0)], [c(1, 0, 0), c(1, 1, 0), c(1, 1, 1), c(1, 0, 1)], [c(0, 0, 0), c(1, 0, 0), c(1, 0, 1), c(0, 0, 1)], [c(0, 1, 0), c(0, 1, 1), c(1, 1, 1), c(1, 1, 0)], [c(0, 0, 0), c(0, 1, 0), c(1, 1, 0), c(1, 0, 0)], [c(0, 0, 1), c(1, 0, 1), c(1, 1, 1), c(0, 1, 1)]]
        s.hull(F, ((x0+x1)/2, (y0+y1)/2, (z0+z1)/2), grain, mats, k)
    def pole(s, a, b, r, n=7, mat='bamboo', r1=None, cap=True):
        d = nrm(sub(b, a)); x = nrm(cross(d, (0, 1, 0) if abs(d[1]) < .9 else (1, 0, 0))); y = cross(d, x); L = math.sqrt(dot(sub(b, a), sub(b, a))); r1 = r1 or r; o = (s.rng.random(), s.rng.random()); _, al, ac = TEX[mat]; rep = max(1, round(2*math.pi*r*ac)); tw = s.rng.random()*6.28
        V, I = s.m.setdefault(mat, ([], [])); v0 = len(V)
        for i in range(n+1):
            t = tw+i*2*math.pi/n; e = add(mul(x, math.cos(t)), mul(y, math.sin(t))); u = o[0]+rep*i/n
            V.append((add(a, mul(e, r)), (u, o[1]))); V.append((add(b, mul(e, r1)), (u, o[1]+L*al)))
        for i in range(n): p = v0+i*2; I.extend((p, p+2, p+3, p, p+3, p+1))
        if cap:
            for q, c, rr, sg in ((0, a, r, -1), (1, b, r1, 1)):
                P = [add(c, mul(add(mul(x, math.cos(tw+i*2*math.pi/n)), mul(y, math.sin(tw+i*2*math.pi/n))), rr)) for i in range(n)]
                if dot(cross(sub(P[1], P[0]), sub(P[2], P[0])), d)*sg < 0: P = P[::-1]
                s.poly(mat, P, x, o)


def add_all(l):
    o = (0, 0, 0)
    for p in l: o = add(o, p)
    return o


def frames(kind):
    """the two flights as frames (s along the flight, w across it from its inner side to its outer one, y over the foot of the flight) and the landing (x0, x1, z0, z1)"""
    run = RUN[kind]; w = W[kind]
    if kind == 'u':
        f1 = lambda s, a, y: (-a, y, 1.5-s); f2 = lambda s, a, y: (a, H/2+y, 1.5-run+s); land = (-E, E, -E, 1.5-run)
    else:
        f1 = lambda s, a, y: (-1.5+w-a, y, 1.5-s); f2 = lambda s, a, y: (1.5-run+s, H/2+y, -1.5+w-a); land = (-E, -1.5+w, -E, -1.5+w)
    return f1, f2, land, run, w-(1.5-E)


def common(M, kind, st):
    f1, f2, land, run, w = frames(kind); t = run/(N-1); sl = (N-1)*R/run
    for q, f in enumerate((f1, f2)):
        along = nrm(sub(f(1, 0, sl), f(0, 0, 0))); acr = nrm(sub(f(0, 1, 0), f(0, 0, 0)))
        st(M, f, q, run, t, sl, w, along, acr)
    return f1, f2, land, run, w


def stairs_wood(M, kind):
    def st(M, f, q, run, t, sl, w, al, ac):
        sw = .055
        for a in (.0, w-sw):   # the side boards: the steps are let into them
            if q == 0: prof = [(0, 0), (0, R+.045), (run, N*R-.001), (run, N*R-.30), (max(0, (.30-R*.8)/sl), 0)]
            else: prof = [(-.0, -.17), (0, R+.045), (run-.006, N*R-.001), (run-.006, N*R-.30)]
            M.prism(prof, f, a, a+sw, al, 'wood_beam')
        for k in range(1, N):
            s0 = (k-1)*t; M.prism([(s0-.025, k*R), (s0+t, k*R), (s0+t, k*R-.048), (s0-.025, k*R-.048)], f, sw-.004, w-sw+.004, ac, 'planks_top')
        for k in range(1, N+1):
            s0 = (k-1)*t-(.03 if q and k == N else 0); M.prism([(s0+.004, k*R-.046), (s0+.026, k*R-.046), (s0+.026, max(0, (k-1)*R-.02)), (s0+.004, max(0, (k-1)*R-.02))], f, sw-.004, w-sw+.004, ac, 'wood_beam')
    f1, f2, (x0, x1, z0, z1), run, w = common(M, kind, st); h = H/2; bw = .11
    M.box((x0, h-.05, z0), (x1, h, z1), 'planks_top', (1, 0, 0))
    for z in (z0, z1-bw): M.box((x0, h-.21, z), (x1, h-.05, z+bw), ['wood_beam', 'wood_beam', 'wood_beam', None, 'wood_beam', 'wood_beam'], (1, 0, 0))
    for x in (x0, x1-bw): M.box((x, h-.21, z0+bw), (x+bw, h-.05, z1-bw), ['wood_beam', 'wood_beam', 'wood_beam', None, None, None], (0, 0, 1))
    if kind == 'u': M.box((-bw/2, h-.21, z0+bw), (bw/2, h-.05, z1-bw), ['wood_beam', 'wood_beam', 'wood_beam', None, None, None], (0, 0, 1))
    for x in ((x0+.01, -.06, x1-bw-.01) if kind == 'u' else (x0+.01, x1-bw-.01)):
        for z in (z0+.01, z1-bw-.01): M.legs.box((x, 0, z), (x+bw, h-.21, z+bw), ['trim', 'trim', None, None, 'trim', 'trim'], (0, 1, 0))


def stairs_thatch(M, kind):
    def st(M, f, q, run, t, sl, w, al, ac):
        for a in (.10, w-.10): M.pole(f(-.02 if q == 0 else -.05, a, .03 if q == 0 else -.10), f(run-.03, a, N*R-.20), .050, 8)
        if q == 0:
            for a in (.10, w-.10): M.pole(f(run+.035, a, N*R-.24), f(run+.035, a, N*R-.06), .045, 8)   # it hangs on the edge of the landing
        r = t/8
        for k in range(1, N):
            s0 = (k-1)*t
            for j in range(4): e = M.rng.uniform(-.018, .018); M.pole(f(s0+r+j*2*r, .012+max(e, -.01), k*R-r), f(s0+r+j*2*r, w-.012+min(e, .01), k*R-r), r*1.04, 6)
            if k > 1 or q:
                for a in (.10, w-.10): M.pole(f(s0+t*.5, a, k*R-2*r+.01), f(s0+t*.5, a, (s0+t*.5)*sl*.97+(.03 if q == 0 else -.06)), .034, 5)
    f1, f2, (x0, x1, z0, z1), run, w = common(M, kind, st); h = H/2; r = .05
    M.box((x0+.05, h-.055, z0+.05), (x1-.05, h-.006, z1-.05), 'straw')
    for z in (z0+r, z1-r): M.pole((x0, h-r, z), (x1, h-r, z), r, 8)
    for x in (x0+r, x1-r) + ((0,) if kind == 'u' else ()): M.pole((x, h-r-.012, z0), (x, h-r-.012, z1), r*.98, 8)
    for i in range(1, 4): z = z0+(z1-z0)*i/4; M.pole((x0+.02, h-.085, z), (x1-.02, h-.085, z), .034, 6)
    L = ((x0+.07, 0, x1-.07) if kind == 'u' else (x0+.07, x1-.07))
    for x in L:
        for z in (z0+.07, z1-.07): M.legs.pole((x, 0, z), (x, h-.06, z), .054, 8)
        M.legs.pole((x, .18, z1-.07), (x, h-.24, z0+.07), .032, 6)
    for a, b in zip(L, L[1:]): M.legs.pole((a, .20, z0+.07), (b, h-.26, z0+.07), .032, 6)


def stairs_stone(M, kind):
    def st(M, f, q, run, t, sl, w, al, ac):
        for k in range(1, N):
            s0 = (k-1)*t; lo = lambda s: max(0. if q == 0 else -.30, s*sl-.26)
            M.prism([(s0-.028, k*R), (s0+t, k*R), (s0+t, k*R-.062), (s0-.028, k*R-.062)], f, -.004 if q else .0, w, ac, 'stone_mortar')
            M.prism([(s0, k*R-.062), (s0+t, k*R-.062), (s0+t, lo(s0+t)), (s0, lo(s0))], f, .012, w-.006, ac, [None, 'stone_cut' if q == 0 and k == N-1 else None, 'stone_cut', 'stone_dark', 'stone_found', 'stone_found'])
        M.prism([(run, N*R-.06), (run+.01, N*R-.06), (run+.01, (N-1)*R-.02), (run, (N-1)*R-.02)], f, .012, w-.006, ac, 'stone_dark') if q == 0 else None
        if q == 0:   # the wall under the flight, a little set back
            a = .26/sl; M.legs.prism([(a, 0), (run+.05, 0), (run+.05, run*sl-.25)], f, .035, w-.03, ac, [None, None, None, 'stone_found', 'stone_found'])
        if q: M.prism([(run-.02, N*R-.001), (run, N*R-.001), (run, run*sl-.26), (run-.02, run*sl-.26)], f, .012, w-.006, ac, 'stone_cut')
    f1, f2, (x0, x1, z0, z1), run, w = common(M, kind, st); h = H/2
    M.box((x0, h-.07, z0), (x1, h, z1+(.028 if kind == 'u' else 0)), 'stone_mortar')
    M.box((x0+.006, h-.27, z0+.006), (x1-.006, h-.07, z1-.001), ['stone_cut', 'stone_cut', 'stone_dark', None, 'stone_cut', 'stone_cut'])
    M.legs.box((x0+.03, 0, z0+.03), (x1-.03, h-.26, z1-.03), ['stone_found', 'stone_found', None, None, 'stone_found', 'stone_found'])


def stairs_iron(M, kind, rim, grate, riser):
    def st(M, f, q, run, t, sl, w, al, ac):
        sw = .05
        for a in (.0, w-sw):
            if q == 0: prof = [(0, 0), (0, R+.05), (run, N*R-.001), (run, N*R-.27), (max(0, (.27-R*.8)/sl), 0)]
            else: prof = [(0, -.15), (0, R+.05), (run-.006, N*R-.001), (run-.006, N*R-.27)]
            M.prism(prof, f, a, a+sw, al, rim)
            i = a+sw if a == 0 else a   # the flange of the beam, on its inner side underneath
        for k in range(1, N):
            s0 = (k-1)*t
            M.prism([(s0+.03, k*R-.004), (s0+t, k*R-.004), (s0+t, k*R-.026), (s0+.03, k*R-.026)], f, sw-.004, w-sw+.004, ac, grate)
            M.prism([(s0-.016, k*R), (s0+.034, k*R), (s0+.034, k*R-.052), (s0-.016, k*R-.052)], f, sw-.004, w-sw+.004, ac, rim)
        for k in range(1, N+1):
            s0 = (k-1)*t-(.03 if q and k == N else 0); M.prism([(s0+.010, k*R-.045), (s0+.024, k*R-.045), (s0+.024, max(0, (k-1)*R-.01)), (s0+.010, max(0, (k-1)*R-.01))], f, sw-.004, w-sw+.004, (0, 1, 0), riser)
    f1, f2, (x0, x1, z0, z1), run, w = common(M, kind, st); h = H/2; bw = .09
    M.box((x0+.05, h-.03, z0+.05), (x1-.05, h-.004, z1-.05), grate)
    for z in (z0, z1-bw): M.box((x0, h-.19, z), (x1, h, z+bw), rim)
    for x in (x0, x1-bw): M.box((x, h-.19, z0+bw), (x+bw, h, z1-bw), [rim, rim, rim, rim, None, None], (0, 0, 1))
    if kind == 'u': M.box((-bw/2, h-.19, z0+bw), (bw/2, h-.001, z1-bw), [rim, rim, rim, rim, None, None], (0, 0, 1))
    L = (x0+.005, -bw/2, x1-bw-.005) if kind == 'u' else (x0+.005, x1-bw-.005)
    for x in L:
        for z in (z0+.005, z1-bw-.005): M.legs.box((x, 0, z), (x+bw, h-.19, z+bw), [rim, rim, None, None, rim, rim], (0, 1, 0)); M.legs.box((x-.02, 0, z-.02), (x+bw+.02, .022, z+bw+.02), [rim, rim, None, rim, rim, rim])
    for a, b in zip(L, L[1:]):   # a cross of flat iron at the back
        for p, q in (((a+bw, .16), (b, h-.26)), ((a+bw, h-.26), (b, .16))):
            z = z0+.03+(.016 if p[1] < q[1] else 0); d = nrm((q[0]-p[0], q[1]-p[1], 0)); n = (-d[1]*.028, d[0]*.028, 0); P = [add((p[0], p[1], z), n), add((q[0], q[1], z), n), sub((q[0], q[1], z), n), sub((p[0], p[1], z), n)]; Q = [add(v, (0, 0, .012)) for v in P]
            M.legs.hull([P, Q]+[[P[i], P[(i+1) % 4], Q[(i+1) % 4], Q[i]] for i in range(4)], mul(add_all(P+Q), 1/8), d, rim)


TIERS = [('lv0', 'thatch', stairs_thatch), ('lv1', 'wood', stairs_wood), ('lv2', 'stone', stairs_stone),
         ('lv3', 'metal', lambda M, k: stairs_iron(M, k, 'metal_rim', 'metal_grate', 'metal_sheet')), ('lv4', 'hqm', lambda M, k: stairs_iron(M, k, 'hqm_rust', 'hqm_mesh', 'hqm_mesh'))]


def glb(parts, path):
    """parts: [(node name, mesh)..]"""
    bin_, views, accs, mats, texs, imgs, nodes, meshes, mi = bytearray(), [], [], [], [], [], [], [], {}
    def view(b, tgt):
        while len(bin_) % 4: bin_.append(0)
        views.append({'buffer': 0, 'byteOffset': len(bin_), 'byteLength': len(b), 'target': tgt}); bin_.extend(b); return len(views)-1
    tris = []
    for name, M in parts:
        prims = []; tris.append(0)
        for m, (V, I) in M.m.items():
            seen, VV, II = {}, [], []
            for i in I:   # equal corners are kept once
                p, uv = V[i]; k = tuple(round(c*2, 4) for c in p)+tuple(round(c, 4) for c in uv)
                if k not in seen: seen[k] = len(VV); VV.append(k)
                II.append(seen[k])
            P = [v[:3] for v in VV]; tris[-1] += len(II)//3; a = len(accs)
            accs.append({'bufferView': view(struct.pack('<%df' % (3*len(P)), *[c for p in P for c in p]), 34962), 'componentType': 5126, 'count': len(P), 'type': 'VEC3', 'min': [min(p[i] for p in P) for i in range(3)], 'max': [max(p[i] for p in P) for i in range(3)]})
            accs.append({'bufferView': view(struct.pack('<%df' % (2*len(P)), *[c for v in VV for c in v[3:]]), 34962), 'componentType': 5126, 'count': len(P), 'type': 'VEC2', 'min': [min(v[3+i] for v in VV) for i in range(2)], 'max': [max(v[3+i] for v in VV) for i in range(2)]})
            accs.append({'bufferView': view(struct.pack('<%dH' % len(II), *II), 34963), 'componentType': 5123, 'count': len(II), 'type': 'SCALAR'})
            if m not in mi:
                mi[m] = len(mats); mats.append({'name': m, 'pbrMetallicRoughness': {'baseColorTexture': {'index': len(texs)}, 'metallicFactor': 0, 'roughnessFactor': .9}}); texs.append({'source': len(imgs), 'sampler': 0}); imgs.append({'uri': '../textures/%s_c.jpg' % m, 'name': m+'_c'})
            prims.append({'attributes': {'POSITION': a, 'TEXCOORD_0': a+1}, 'indices': a+2, 'material': mi[m]})
        nodes.append({'name': name, 'mesh': len(meshes)}); meshes.append({'name': name, 'primitives': prims})
    while len(bin_) % 4: bin_.append(0)
    j = {'asset': {'version': '2.0', 'generator': 'tools/make_stairs.py'}, 'scene': 0, 'scenes': [{'nodes': list(range(len(nodes)))}], 'nodes': nodes, 'meshes': meshes, 'materials': mats, 'textures': texs,
         'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}], 'images': imgs, 'accessors': accs, 'bufferViews': views, 'buffers': [{'byteLength': len(bin_)}]}
    s = json.dumps(j, separators=(',', ':')).encode(); s += b' '*(-len(s) % 4)
    with open(path, 'wb') as f: f.write(struct.pack('<3I', 0x46546C67, 2, 28+len(s)+len(bin_))+struct.pack('<2I', len(s), 0x4E4F534A)+s+struct.pack('<2I', len(bin_), 0x004E4942)+bytes(bin_))
    print('%-22s %s triangles %6d bytes' % (os.path.basename(path), '%5d + %4d' % tuple(tris), os.path.getsize(path)))


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    for lv, n, fn in TIERS:
        for k in 'ul':
            M = Mesh(); fn(M, k); glb([('Stair', M), ('Legs', M.legs)], os.path.join(root, 'models', 'Building', lv, '%s_stairs_%s.glb' % (n, k)))
