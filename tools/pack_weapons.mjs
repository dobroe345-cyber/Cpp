// Packs the weapons for the game: models/Weapons (light models) + Animations/Weapons (first person clips) -> models/Weapons/game/<item>.bin and arms.bin.
//   npm i meshoptimizer  (only for the lighter arms)   node tools/pack_weapons.mjs     then: python3 tools/pack_weapons_tex.py (the textures)
// The reader is in main.cpp (wpParse, wpArms). All numbers little-endian.
import fs from 'fs'; import path from 'path'; import { createRequire } from 'module';
const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..'), out = root + '/models/Weapons/game'; fs.mkdirSync(out, { recursive: true });
const { MeshoptSimplifier: MS, MeshoptEncoder: ME } = await import(process.env.MESHOPT || 'meshoptimizer'); await MS.ready; await ME.ready;
const CLIPS = ['Idle', 'Run', 'Draw', 'Fire', 'Fire2', 'AimIdle', 'AimFire', 'AimFire2', 'Reload', 'Hit1', 'Hit2', 'Miss1', 'Miss2', 'Aim', 'Throw', 'Plant', 'Low', 'RunE', 'Empty', 'IdleL', 'RunL', 'HitL', 'MissL', 'Light', 'Ext', 'Build'];
const EVS = ['shot', 'next', 'ready', 'grab', 'magout', 'magin', 'bolt', 'bolt2', 'open', 'eject', 'shell', 'shut', 'loaded', 'drop', 'swing', 'hit', 'release', 'slide', 'down', 'strike', 'lit', 'flick', 'pull', 'b1', 'b2', 'b3', 'slam', 'plant', 'scratch', 'whoosh', 'pat', 'out', 'smoke', 'snap', 'build', 'toss', 'swing2', 'catch'];
class W { constructor() { this.b = []; this.n = 0; } raw(x) { x = Buffer.from(x.buffer ? new Uint8Array(x.buffer, x.byteOffset, x.byteLength) : x); this.b.push(x); this.n += x.length; }
  u8(...a) { this.raw(Uint8Array.from(a)); } u16(...a) { this.raw(Uint16Array.from(a)); } u32(...a) { this.raw(Uint32Array.from(a)); } f32(...a) { this.raw(Float32Array.from(a)); } pad() { while (this.n & 3) this.u8(0); } get() { return Buffer.concat(this.b); } }
const qmul = (a, b) => [a[3]*b[0] + a[0]*b[3] + a[1]*b[2] - a[2]*b[1], a[3]*b[1] - a[0]*b[2] + a[1]*b[3] + a[2]*b[0], a[3]*b[2] + a[0]*b[1] - a[1]*b[0] + a[2]*b[3], a[3]*b[3] - a[0]*b[0] - a[1]*b[1] - a[2]*b[2]];
const qrot = (q, v) => { const [x, y, z, w] = q, c = (a, b) => [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]], u = [x, y, z], t = c(u, v).map((k, i) => k + w*v[i]), r = c(u, t); return v.map((k, i) => k + 2*r[i]); };
function m2q(m) { // rows of a 3x3 rotation
  const [a, b, c, d, e, f, g, h, i] = m, t = a + e + i; let s, q;
  if (t > 0) { s = Math.sqrt(t + 1)*2; q = [(h - f)/s, (c - g)/s, (d - b)/s, s/4]; } else if (a > e && a > i) { s = Math.sqrt(1 + a - e - i)*2; q = [s/4, (b + d)/s, (c + g)/s, (h - f)/s]; }
  else if (e > i) { s = Math.sqrt(1 + e - a - i)*2; q = [(b + d)/s, s/4, (f + h)/s, (c - g)/s]; } else { s = Math.sqrt(1 + i - a - e)*2; q = [(c + g)/s, (f + h)/s, s/4, (d - b)/s]; }
  const l = Math.hypot(...q); return q.map(x => x/l); }
function glb(file) { const b = fs.readFileSync(file), n = b.readUInt32LE(12), j = JSON.parse(b.subarray(20, 20 + n)), bin = b.subarray(28 + n);
  const acc = i => { const a = j.accessors[i], v = j.bufferViews[a.bufferView], nc = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[a.type], sz = { 5121: 1, 5123: 2, 5125: 4, 5126: 4 }[a.componentType], st = v.byteStride || nc*sz, o0 = (v.byteOffset || 0) + (a.byteOffset || 0), r = [];
    for (let k = 0; k < a.count; k++) for (let c = 0; c < nc; c++) { const o = o0 + k*st + c*sz; r.push(a.componentType === 5126 ? bin.readFloatLE(o) : a.componentType === 5125 ? bin.readUInt32LE(o) : a.componentType === 5123 ? bin.readUInt16LE(o)/(a.normalized ? 65535 : 1) : bin.readUInt8(o)); } return r; };
  return { j, acc }; }
// ---- the arms: one skin for guns and for tools, every list of triangles full and light
{ const A = root + '/Animations/Weapons/player/', s = JSON.parse(fs.readFileSync(A + 'skin.json')), b = fs.readFileSync(A + 'skin.bin'), fb = JSON.parse(fs.readFileSync(root + '/Animations/Weapons/Guns/kalash.json')).fp_bones, lists = [];
  const pos = i => [0, 2, 4].map(k => b.readInt16LE(i*20 + k)/10000), nor = i => [0, 1, 2].map(k => b.readInt8(i*20 + 8 + k)/127), used = new Map();
  for (const k of ['arms_guns', 'arms_melee']) { const [o, l] = s[k], I = []; for (let i = 0; i < l/2; i++) I.push(b.readUInt16LE(o + i*2)); lists.push(I); }
  const all = [], P = []; for (const I of lists) for (const i of I) if (!used.has(i)) { used.set(i, all.length); all.push(i); }
  const PF = Float32Array.from(all.flatMap(pos)), NF = Float32Array.from(all.flatMap(nor)); let L = lists.map(I => Uint32Array.from(I.map(i => used.get(i))));
  const lt = L.map(I => { const [r, e] = MS.simplifyWithAttributes(I, PF, 3, NF, 3, [.25, .25, .25], null, 4800*3, .05, ['LockBorder']); console.log('arms', I.length/3, '->', r.length/3, 'error', e.toFixed(4)); return r; });
  L = [L[0], lt[0], L[1], lt[1]].map(I => { ME.reorderMesh(Uint32Array.from(I), true, true); return I; });
  // the skin ends at the shoulders: from that open edge a sleeve goes on, its far end hangs on a bone of its own (fb.length: his left, + 1: his right) that the game keeps behind the eye, so the end of an arm is never seen
  const raw = all.map(i => { const v = Buffer.from(b.subarray(i*20, i*20 + 20)); for (let k = 0; k < 4; k++) { let q = fb.indexOf(v[12 + k]); if (q < 0) { if (v[16 + k] && v[12 + k] !== 12) throw 'bone ' + v[12 + k]; q = 0; } v[12 + k] = q; } return v; });
  const at = new Map(), rep = all.map((_, i) => { const k = PF.subarray(i*3, i*3 + 3).join(); if (!at.has(k)) at.set(k, i); return at.get(k); }), far = new Map(), end = i => { if (!far.has(i)) { const v = Buffer.from(raw[i]); v.fill(0, 12); v[12] = fb.length + (PF[i*3] > 0 ? 0 : 1); v[16] = 255; far.set(i, raw.length); raw.push(v); } return far.get(i); };
  L = L.map(I => { const E = new Map(), add = []; for (let t = 0; t < I.length; t += 3) for (let k = 0; k < 3; k++) { const x = I[t + k], y = I[t + (k + 1)%3], a = rep[x], c = rep[y], id = Math.min(a, c) + ':' + Math.max(a, c); if (a !== c) E.set(id, E.has(id) ? 0 : [x, y]); }
    for (const e of E.values()) if (e) { const [x, y] = e, fx = end(rep[x]), fy = end(rep[y]); add.push(y, x, fx, y, fx, fy); } console.log('sleeve', add.length/3); return Uint32Array.from([...I, ...add]); });
  const w = new W(); w.raw(Buffer.from('ARM1')); w.u16(raw.length, fb.length); w.u32(...L.map(I => I.length));
  const o = s.inverse_bind[0]; for (const k of fb) { const m = []; for (let i = 0; i < 12; i++) m.push(b.readFloatLE(o + k*48 + i*4)); w.f32(...m2q([m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]]), m[3], m[7], m[11]); }
  for (const v of raw) w.raw(v);
  for (const I of L) w.raw(Uint16Array.from(I)); w.pad(); fs.writeFileSync(out + '/arms.bin', w.get()); console.log('arms.bin', w.n); }
// ---- the items
for (const d of ['Guns', 'Tools', 'Spears', 'Other']) for (const f of fs.readdirSync(root + '/Animations/Weapons/' + d).filter(x => x.endsWith('.json'))) {
  const j = JSON.parse(fs.readFileSync(`${root}/Animations/Weapons/${d}/${f}`)), an = fs.readFileSync(`${root}/Animations/Weapons/${d}/${j.data}`), { j: g, acc } = glb(root + '/' + j.model_low);
  const parts = [], V = [], I = []; const walk = (i, q, t, rootNode) => { const n = g.nodes[i], lq = n.rotation || [0, 0, 0, 1], lt = n.translation || [0, 0, 0], Q = qmul(q, lq), T = qrot(q, lt).map((x, k) => x + t[k]);
    if (n.mesh !== undefined) { const p = parts.length; parts.push({ name: n.name, q: Q, t: T }); for (const pr of g.meshes[n.mesh].primitives) { const P = acc(pr.attributes.POSITION), N = acc(pr.attributes.NORMAL), U = acc(pr.attributes.TEXCOORD_0), b0 = V.length; for (let k = 0; k < P.length/3; k++) V.push([P[k*3], P[k*3 + 1], P[k*3 + 2], N[k*3], N[k*3 + 1], N[k*3 + 2], U[k*2], U[k*2 + 1], p]); for (const x of acc(pr.indices)) I.push(b0 + x); } }
    for (const c of n.children || []) walk(c, Q, T); };
  const top = g.nodes[g.scenes[0].nodes[0]].name; for (const r of g.scenes[0].nodes) walk(r, [0, 0, 0, 1], [0, 0, 0]);
  if (parts.length > 8) {   // nothing in it moves by itself (the building plan): one part, with every strip in its place
    if (Object.values(j.clips).some(c => (c.parts || []).length || c.hidden)) throw f + ': too many parts'; const R = (q, t, v) => qrot(q, v).map((x, k) => x + t[k]);
    for (const v of V) { const p = parts[v[8]], a = R(p.q, p.t, v.slice(0, 3)), n = qrot(p.q, v.slice(3, 6)); v.splice(0, 6, ...a, ...n); v[8] = 0; } parts.splice(0, parts.length, { name: top, q: [0, 0, 0, 1], t: [0, 0, 0] }); }
  const w = new W(); w.raw(Buffer.from('WPN1')); w.u16(V.length, I.length, parts.length, Object.keys(j.clips).length); w.f32(...(j.fp_shift || [0, 0, 0]), ...(j.tip || [0, 0, 0])); const mz = j.muzzle || []; w.u32(mz.length); for (let k = 0; k < 2; k++) w.f32(...(mz[k] || mz[0] || [0, 0, 0]));
  for (const p of parts) w.f32(...p.q, ...p.t);
  const s16 = x => Math.max(-32767, Math.min(32767, Math.round(x))); let um = 0;
  for (const v of V) { w.raw(Int16Array.from([v[0], v[1], v[2]].map(x => s16(x*30000)))); w.u8(v[8], 0); w.raw(Int8Array.from([v[3]*127, v[4]*127, v[5]*127, 0].map(Math.round))); um = Math.max(um, v[6], v[7], 1 - v[6], 1 - v[7]); w.raw(Uint16Array.from([v[6], v[7]].map(x => Math.max(0, Math.min(65535, Math.round(x*65535)))))); }
  w.raw(Uint16Array.from(I)); w.pad(); const geo = w.n;
  for (const [nm, c] of Object.entries(j.clips)) { const id = CLIPS.indexOf(nm); if (id < 0) throw nm; const ap = (c.parts || []).map(x => parts.findIndex(p => p.name === x)); if (ap.includes(-1)) throw f + nm + c.parts;
    const ev = Object.entries(c.events).map(([e, t]) => { const i = EVS.indexOf(e); if (i < 0) throw e; return [t, i]; }).sort((a, b) => a[0] - b[0]), hid = [];
    for (const [p, l] of Object.entries(c.hidden || {})) for (const [a, b] of l) if (p !== top) { const k = parts.findIndex(x => x.name === p); if (k < 0) throw p; hid.push([k, a, b]); }
    const nb = j.fp_bones.length, c0 = nb*7 + 7 + 6, c1 = ap.length*7, nc = c0 + c1, nf = c.frames; w.u8(id, c.loop ? 1 : 0, ap.length, ev.length); w.u16(nf, hid.length); w.f32(c.dur); if (ap.length) { w.u8(...ap); w.pad(); }
    for (const [t, i] of ev) { w.f32(t); w.u32(i); } for (const [k, a, b] of hid) { w.u32(k); w.f32(a, b); }
    const lo = Buffer.alloc(nc*nf), hi = Buffer.alloc(nc*nf); let o = 0;   // every channel by itself, differences between the frames, low and high bytes apart: packs well
    for (let q = 0; q < nc; q++) { let p = 0; for (let k = 0; k < nf; k++) { const v = q < c0 ? an.readInt16LE(c.fp + (k*c0 + q)*2) : an.readInt16LE(c.fp_parts + (k*c1 + q - c0)*2), e = (v - p) & 65535; p = v; lo[o] = e & 255; hi[o++] = e >> 8; } }
    w.raw(lo); w.raw(hi); w.pad(); }
  fs.writeFileSync(`${out}/${j.item}.bin`, w.get()); console.log(j.item, 'v', V.length, 't', I.length/3, 'parts', parts.map(p => p.name).join(','), 'geo', geo, 'all', w.n, 'uv max', um.toFixed(3)); }
