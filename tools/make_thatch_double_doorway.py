#!/usr/bin/env python3
"""Makes models/Building/lv0/thatch_double_doorway.glb out of thatch_doorway.glb: the opening gets the same size as in the other tiers
(half width 2.22, height 4.72 in model units), so one double door fits all of them.   python3 tools/make_thatch_double_doorway.py

The posts of the opening move outwards by D, the poles of the side panels and the panels themselves get shorter, the pole over the opening and
the panel over it get longer. The texture follows the new lengths, so nothing is stretched."""
import json, os, struct
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'Building', 'lv0')
D = 1.11
data = open(os.path.join(ROOT, 'thatch_doorway.glb'), 'rb').read()
n = struct.unpack('<I', data[12:16])[0]
js = json.loads(data[20:20 + n]); body = bytearray(data[28 + n:])


def view(i):
    a = js['accessors'][i]; v = js['bufferViews'][a['bufferView']]; k = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
    f, s = {5126: ('f', 4), 5123: ('H', 2), 5125: ('I', 4)}[a['componentType']]
    return a, v.get('byteOffset', 0) + a.get('byteOffset', 0), v.get('byteStride', k*s), '<%d%s' % (k, f)


def read(i):
    a, o, st, f = view(i); return [list(struct.unpack_from(f, body, o + k*st)) for k in range(a['count'])]


def write(i, r):
    a, o, st, f = view(i)
    for k, q in enumerate(r): struct.pack_into(f, body, o + k*st, *q)
    if 'min' in a: a['min'] = [min(q[c] for q in r) for c in range(len(r[0]))]; a['max'] = [max(q[c] for q in r) for c in range(len(r[0]))]


for pr in js['meshes'][0]['primitives']:
    P, T, I = read(pr['attributes']['POSITION']), read(pr['attributes']['TEXCOORD_0']), [q[0] for q in read(pr['indices'])]
    root = list(range(len(P))); seen = {}

    def find(a):
        while root[a] != a: root[a] = root[root[a]]; a = root[a]
        return a
    for i, q in enumerate(P):
        k = tuple(round(c, 3) for c in q); j = seen.setdefault(k, i); root[find(i)] = find(j)
    for t in range(0, len(I), 3): root[find(I[t])] = find(I[t + 1]); root[find(I[t + 1])] = find(I[t + 2])
    parts = {}
    for i in range(len(P)): parts.setdefault(find(i), []).append(i)
    for v in parts.values():
        x0, x1 = min(P[i][0] for i in v), max(P[i][0] for i in v)
        if x1 - x0 > 6 or max(abs(x0), abs(x1)) > 3.2: continue      # the beams above and below, the corner posts
        s = -1 if x0 + x1 < -.1 else 1 if x0 + x1 > .1 else 0
        if s and x1 - x0 < .5:                                        # a post of the opening
            for i in v: P[i][0] += s*D
            continue
        if s: a, b = (x0, x1 - D) if s < 0 else (x0 + D, x1)          # a pole / a panel at the side
        else: a, b = x0 - D, x1 + D                                   # over the opening
        k = (b - a)/(x1 - x0); c = 1 if len(v) > 100 else 0           # poles: the texture runs along v, panels: along u
        u0 = min(T[i][c] for i in v); mid = None if c or s else (min(T[i][0] for i in v) + max(T[i][0] for i in v))/2
        for i in v:
            P[i][0] = a + (P[i][0] - x0)*k
            T[i][c] = u0 + (T[i][c] - u0)*k if mid is None else mid + (T[i][c] - mid)*k
    write(pr['attributes']['POSITION'], P); write(pr['attributes']['TEXCOORD_0'], T)
js['meshes'][0]['name'] = js['nodes'][0]['name'] = 'double_doorway'
if 'extras' in js['scenes'][0]: js['scenes'][0].pop('extras')
t = json.dumps(js, separators=(',', ':')).encode(); t += b' '*(-len(t) % 4)
out = os.path.join(ROOT, 'thatch_double_doorway.glb')
open(out, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(t) + len(body)) + struct.pack('<I4s', len(t), b'JSON') + t + struct.pack('<I4s', len(body), b'BIN\0') + body)
print(out, 28 + len(t) + len(body), 'bytes')
