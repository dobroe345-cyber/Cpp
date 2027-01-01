// node tools/make_light.js   (needs playwright with Chromium)
// Makes the light files the game really loads out of the big originals. Run it again after a change in models/tree_assets or models/Building/textures.
//   models/trees.bin                    <- models/tree_assets/*.glb : three detail levels of every plant, packed, every texture once in the size the game uses
//   models/Building/tex512/<name>.webp  <- models/Building/textures/<name>_c.jpg : 512 x 512, the size the game draws them at
// trees.bin: 'TRB1', length of the JSON, the JSON, the data. A mesh = 3 x positions, 2 x texture coordinates (16 bit inside their own range), 1 byte code, 16 bit indices. 16-bit numbers are stored
// as differences to the one before, first all low bytes, then all high bytes (that is what gzip packs best).
const {chromium} = require('playwright'), http = require('http'), fs = require('fs'), path = require('path'), R = path.join(__dirname, '..');
const NAMES = ['oak_01','oak_02','oak_03','birch_short_01','birch_tall_01','birch_tall_02','spruce_small_01','spruce_mid_01','spruce_tall_01','bush_tall_01','bush_wide_01','bush_hedge_01','bush_dry_01','cactus_saguaro_01','cactus_saguaro_02','cactus_barrel_01','cactus_pear_01'];
(async () => {
  const srv = http.createServer((q, r) => { const u = decodeURIComponent(q.url.split('?')[0]); if (u === '/') { r.writeHead(200, {'Content-Type': 'text/html'}); r.end('<script src="tools/tree_parse.js"></script>'); return; } fs.readFile(path.join(R, u), (e, b) => { r.writeHead(e ? 404 : 200, {'Content-Type': u.endsWith('.js') ? 'text/javascript' : 'application/octet-stream'}); r.end(e ? '' : b); }); });
  await new Promise(k => srv.listen(0, k)); const br = await chromium.launch({args: ['--no-sandbox']}), pg = await br.newPage(); pg.on('pageerror', e => { console.log('ERROR', String(e)); process.exit(1); }); await pg.goto(`http://127.0.0.1:${srv.address().port}/`);
  const b64 = await pg.evaluate(async NAMES => {
    for (const n of NAMES) { const r = await fetch('models/tree_assets/' + n + '.glb'); if (!r.ok) throw new Error(n); treeParse(await r.arrayBuffer(), n); }
    const png = {}; treeTT.jobs.forEach(j => { png[j.gi] = !!j.png; }); await new Promise(k => treeJobs(k));
    const out = [], head = {n: [], t: []}; let len = 0; const put = u => { const o = len; out.push(u); len += u.length; return o; };
    const d16 = a => { const n = a.length, u = new Uint8Array(n*2); let p = 0; for (let i = 0; i < n; i++) { const d = (a[i] - p) & 65535; p = a[i]; u[i] = d & 255; u[n + i] = d >> 8; } return u; };
    const mesh = m => { const n = m.v.length/6, rg = [], o = len; if (!n) return [0, 0, 0, []]; for (let c = 0; c < 5; c++) { let a = 1e9, b = -1e9; for (let i = 0; i < n; i++) { const x = m.v[i*6 + c]; a = Math.min(a, x); b = Math.max(b, x); } const q = new Uint16Array(n), k = b > a ? 65535/(b - a) : 0; for (let i = 0; i < n; i++) q[i] = Math.round((m.v[i*6 + c] - a)*k); rg.push(a, b - a); put(d16(q)); }
      const cd = new Uint8Array(n); for (let i = 0; i < n; i++) cd[i] = m.v[i*6 + 5]; put(cd); put(d16(m.i)); return [o, n, m.i.length, rg]; };
    for (const n of NAMES) { const t = TR[n]; head.n.push({n, bb: t.bb, trunk: t.trunk, slots: t.slots, lod: t.lod.map(l => [mesh(l.op), mesh(l.cut)])}); }
    for (let g = 0; g < TRT.length; g++) { const t = TRT[g]; if (t.w === 2) { head.t.push({w: 2, c: [t.d[0], t.d[1], t.d[2]]}); continue; }
      const c = document.createElement('canvas'); c.width = t.w; c.height = t.h; c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(t.d), t.w, t.h), 0, 0); const b = new Uint8Array(await (await new Promise(k => c.toBlob(k, 'image/webp', png[g] ? .93 : .9))).arrayBuffer()); head.t.push({w: t.w, a: png[g] ? 1 : 0, o: put(b), l: b.length}); }
    const js = new TextEncoder().encode(JSON.stringify(head)), all = new Uint8Array(8 + js.length + len); all.set([84, 82, 66, 49]); new DataView(all.buffer).setUint32(4, js.length, true); all.set(js, 8); let o = 8 + js.length; for (const u of out) { all.set(u, o); o += u.length; }
    let s = ''; for (let i = 0; i < all.length; i += 32768) s += String.fromCharCode.apply(null, all.subarray(i, i + 32768)); return btoa(s); }, NAMES);
  fs.writeFileSync(path.join(R, 'models/trees.bin'), Buffer.from(b64, 'base64')); const gz = b => require('zlib').gzipSync(b).length; console.log('trees.bin', Buffer.from(b64, 'base64').length, 'gzip', gz(Buffer.from(b64, 'base64')));
  const src = path.join(R, 'models/Building/textures'), dst = path.join(R, 'models/Building/tex512'); fs.mkdirSync(dst, {recursive: true}); let sum = 0;
  for (const f of fs.readdirSync(src).filter(f => /_c\.jpg$/.test(f))) { const b = await pg.evaluate(async u => { const bm = await createImageBitmap(await (await fetch(u)).blob()), c = document.createElement('canvas'); c.width = c.height = 512; const g = c.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(bm, 0, 0, 512, 512); return c.toDataURL('image/webp', .84).split(',')[1]; }, 'models/Building/textures/' + f); const d = Buffer.from(b, 'base64'); sum += d.length; fs.writeFileSync(path.join(dst, f.replace('.jpg', '.webp')), d); }
  console.log('tex512', fs.readdirSync(dst).length, 'files', sum); await br.close(); srv.close(); })().catch(e => { console.log('FAILED', String(e).slice(0, 500)); process.exit(1); });
