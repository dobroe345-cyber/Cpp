// Fust: survival sandbox. C++ -> WebAssembly (Emscripten), touch controls for iPhone.
// =====================================================================================================
//  PERFORMANCE NOTES (what the engine does so that a big map stays fast)
//   * terrain:   5-unit lattice cache (heights / normals / biome, 80x80 unit blocks) -> static indexed meshes, frustum culled
//   * nodes:     plants (GLB models: trees / bushes / cacti, 3 detail levels, instanced) and rocks live in 64x64 chunks (hash grid, SoA); rocks and pebbles are baked into 32x32 static batches
//                baked once, rebuilt only when a node is harvested / respawns or the detail level changes; horizon occlusion culling
//   * grass:     16x16 static batches, the wind runs in the vertex shader
//   * shadows:   one cached shadow map, redrawn only when the sun moves, the player leaves the middle or a caster changes
//   * pieces:    spatial hash grid (collision, aiming, snapping), cached matrices, sleeping doors, instanced drawing
//   * streaming: everything near the player is generated / baked with a small per-frame time budget, far chunks are released
//   * adaptation lattice and keep-clear map are sparse (memory grows with road length, not with the map area)
//   * draw order: opaque -> terrain -> grass -> alpha-tested -> clouds (only on visible sky) -> water (early z, no overdraw of the heavy terrain shader)
//   * shader variants: the one big shader is compiled once per material (tx is a constant there), and only the leaf / cloud variants
//                contain `discard` -> tile GPUs (iPad / iPhone) keep hidden surface removal for everything opaque; uniforms are mirrored lazily
//   * the shadow map is redrawn BEFORE the frame starts on the screen (no mid-frame render target switch, tile GPUs store / reload the screen otherwise)
//   * instance matrices: one buffer upload per pass and kind (plants / pieces) instead of one per species and detail level
//  Profiling: build with -DPROF, open the browser console: one "PROF {...}" line every 15 frames (CPU ms, draw calls, MB uploaded).
//  Recommended build: see build.sh  (-O3 -flto -sGL_TRACK_ERRORS=0 -sMALLOC=emmalloc -sALLOW_MEMORY_GROWTH=1 ...)
// =====================================================================================================
#include <emscripten.h>
#include <emscripten/html5.h>
#define GL_GLEXT_PROTOTYPES 1
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <queue>
#include <functional>
#include <cstring>
#include <cstdlib>
#include <unordered_map>
#include <string>
using namespace std;


static long pC[8];   // always on (one addition per call): draw calls, bytes uploaded, vertices drawn, hidden cells; read by the performance report of the settings menu
#define glDrawArrays(a, b, c) (pC[0]++, pC[2] += (c), glDrawArrays(a, b, c))
#define glDrawElements(a, b, c, d) (pC[0]++, pC[2] += (b), glDrawElements(a, b, c, d))
#define glDrawElementsInstancedANGLE(a, b, c, d, e) (pC[0]++, pC[2] += (long)(b)*(e), glDrawElementsInstancedANGLE(a, b, c, d, e))
#define glBufferData(a, b, c, d) (pC[1] += (b), glBufferData(a, b, c, d))
static int profNodes(); static int profChunks();
#ifdef PROF   // build with -DPROF to get a per-frame CPU / draw call report in the browser console (zero cost otherwise)
static double pT[32], pM[32]; static int pFr = 0;
struct PS { int i; double t0; PS(int i_) : i(i_), t0(emscripten_get_now()) {} ~PS() { double d = emscripten_get_now() - t0; pT[i] += d; if (d > pM[i]) pM[i] = d; } };
#define SLOW_BEGIN double _sb = emscripten_get_now();
#define SLOW_BEGIN2 double _sb2 = emscripten_get_now();
#define SLOW_END2(name) { double _d = emscripten_get_now() - _sb2; if (_d > 2.0) { char _b[96]; snprintf(_b, sizeof _b, "SLOW %s %.1f ms", name, _d); EM_ASM({ console.log(UTF8ToString($0)); }, _b); } }
#define SLOW_END(name) { double _d = emscripten_get_now() - _sb; if (_d > 2.0) { char _b[96]; snprintf(_b, sizeof _b, "SLOW %s %.1f ms", name, _d); EM_ASM({ console.log(UTF8ToString($0)); }, _b); } }
#define PS_CAT2(a, b) a##b
#define PS_CAT(a, b) PS_CAT2(a, b)
#define PROF_SCOPE(i) PS PS_CAT(_ps, __LINE__)(i)
static void profFrame() {
  if (++pFr % 15) return;
  char b[900]; snprintf(b, sizeof b, "PROF {\"mx\":[%.1f,%.1f,%.1f,%.1f,%.1f],\"x\":[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f],\"frames\":15,\"upd\":%.2f,\"stream\":%.2f,\"shadow\":%.2f,\"world\":%.2f,\"frame\":%.2f,\"draws\":%ld,\"uploadKB\":%ld,\"verts\":%ld,\"occ\":%ld,\"nodes\":%d,\"chunks\":%d}",
    pM[1], pM[12], pM[3], pM[15], pM[20],
    pT[20]/15, pT[21]/15, pT[22]/15, pT[23]/15, pT[24]/15, pT[25]/15, pT[26]/15, pT[1]/15, pT[12]/15, pT[3]/15, pT[15]/15, pT[0]/15, pC[0]/15, pC[1]/15/1024, pC[2]/15, pC[3]/15, profNodes(), profChunks());
  EM_ASM({ console.log(UTF8ToString($0)); }, b);
  memset(pT, 0, sizeof pT); memset(pC, 0, sizeof pC); memset(pM, 0, sizeof pM);
}
#else
#define PROF_SCOPE(i)
#define SLOW_BEGIN
#define SLOW_BEGIN2
#define SLOW_END(name)
#define SLOW_END2(name)
#endif
struct V { float x, y, z, r, g, b; };
struct Blk { float x, z, w, d; bool wall; float y; };       // building piece
struct Fin { int id; float x, y, bx, by; };        // finger

static vector<V> vb; static vector<Blk> blks;
static GLuint shFbo, shTex, shFboD, shTexB; static bool shOk = false; static vector<V> sv; static float txOn = 1; static int W = 0, H = 0; static float K = 1;
// Graphics quality, chosen in the game's settings (⚙️ button, page: window.GQ / window.GQV). The page sends
//   [render pixel ratio cap, lighter shadows 0/1, lighter clouds 0/1, automatic sharpness 0/1]; "Максимальное" = [1.5, 0, 0, 0] = the picture as it always was.
EM_JS(int, gqVer, (), { return window.GQV | 0; });
static int gqSh = 0, gqLo = 0;   // gqSh: simpler shadows; gqLo: the light drawing of the ground, the rocks and the sea for weak graphics chips
static int gqNS = 0, gqNC = 0, gqGr = 2, gqFar = 3, gqGl = 2, gqWa = 1;   // no shadows | no clouds | grass 0 none, 1 little, 2 all | how far one can see 0..3 | sun glare 0 none, 1 on the water and round the sun, 2 with shafts of light | 1: the full sea with a mirror
static float farR = 900.f;   // the land is drawn up to here (less on the shorter distances: the haze gets thicker and hides the edge)
EM_JS(float, gqGet, (int i), { var q = window.GQ, d = [1.5, 2, 2, 0, 0, 3, 2, 2, 1]; return q && q.length > i ? +q[i] : d[i]; });   // [sharpness, shadows 0..2, clouds 0..2, automatic sharpness, light drawing, distance 0..3, grass 0..2, glare 0..2, water 0..1]
EM_JS(int, meterOn, (), { if (window.PMET) return 1; if (window.PMT === undefined) window.PMT = /[?&]fps=1/.test(location.search) ? 1 : 0; return window.PMT; });
EM_JS(void, perfCtl, (float* o), { o >>= 2; HEAPF32[o] = window.PFIX ? 1 : 0; HEAPF32[o + 1] = window.RSC > 0 ? +window.RSC : 1; HEAPF32[o + 2] = window.PSYNC ? 1 : 0; });   // performance report (the page): PFIX = no automatic sharpness during a test, RSC = render scale of the test, PSYNC = wait for the graphics card after each frame (measures it)
EM_JS(void, perfOut, (double* a), { a >>= 3; var q = window.PQ; if (!q) q = window.PQ = new Float64Array(8); for (var i = 0; i < 8; i++) q[i] += HEAPF64[a + i]; var s = window.PST; if (!s) s = window.PST = new Float64Array(16); for (var i = 0; i < 16; i++) s[i] = HEAPF64[a + 8 + i]; });   // sums of the frame counters (count, update ms, render ms, wait ms, draws, KB uploaded, vertices, hidden cells) and the latest state of the world
EM_JS(void, cpuOut, (double ms), { var w = window; w.CPUA = (w.CPUA || 0) + ms; w.CPUN = (w.CPUN || 0) + 1; });

static float px = 0, py = 0, pz = 0, vy = 0, yaw = 0, pitch = 0, hp = 100, food = 100;
static float crK = 0.f;   // 0..1: crouched (the page's «Присесть» button): the eye is lower, the walk slower
static bool runOn = false;   // running: only with the «Бег» button held on (the stick alone just walks)
// The jump (heights in units = metres): a rise of 1.3 with a quicker fall, speed kept in the air, a short grace after an edge and before landing, and a camera that
// eases over steps and gives a little when he lands. Ledges up to STEP above the feet are climbed onto from the top of the jump.
static const float JUMPH = 1.3f, GUP = 18.f, GDN = 21.f, JUMPV = 6.84f, AIRACC = 12.f;   // JUMPV = sqrt(2*GUP*JUMPH)
static bool airS = false; static float airT = 0.f, jbufT = 0.f, coyT = 0.f, landT = 9.f, hvx = 0.f, hvz = 0.f;   // airS: off the ground | jbufT: jump pressed a moment ago | coyT: just left an edge | landT: since the last landing
// Jump after jump the legs get tired: the first one is full, the second one reaches 60 % of the height, the third one hardly leaves the ground, and a tired player is slower. Five seconds on the ground give everything back.
static float jFat = 0.f, jV0 = JUMPV; static const float JREST = 5.f;   // jFat: 0 rested .. 1 tired out | jV0: the speed of the last take-off
EM_JS(void, jmpInfo, (float k), { if (window.jumpRest) window.jumpRest(k); });   // the ring round the jump button
static float eyeS = 0.f, dipY = 0.f, dipV = 0.f;   // eyeS: the eye catching up after a step | dipY / dipV: the spring of the landing
static float sldX = 0.f, sldZ = 0.f; static bool sldOn = false, natOn = false;   // sliding down a slope that is too steep to stand on | he stands on the land or on a rock, not on a floor
static void moveReset() { vy = jFat = sldX = sldZ = 0.f; sldOn = natOn = false; airS = false; airT = jbufT = coyT = hvx = hvz = eyeS = dipY = dipV = 0.f; landT = 9.f; }   // teleport, respawn, a new world
static float camF = .55f;   // half of the angle of view, up and down (smaller when he aims)
static inline float eyeH() { return 1.7f - .45f*crK + eyeS + dipY; }   // height of the eye over the feet
static float snowI = 0.f;   // snowfall / winter weather 0..1 (fog, grey sky, thick clouds, snowflakes)
static int invOpen = 0;   // inventory screen is open (set by the page: window.G[13])
static float tod = .1f, cd = 0, hudT = 0; static int wood = 1000, stone = 1000, metal = 1000, sulfur = 1000, hqm = 1000, mode = 0; static float thirst = 100;   // for building: 1000 of every (smelted) resource to start with
static int mOre = 0, sOre = 0, hOre = 0;   // raw ores: what the deposits give; they still have to be smelted (furnace menu, later) into metal / sulfur / hqm
static bool inBush = false; static Fin st = {-1}, lk = {-1};
static double last = 0; static unsigned rs = 12345;

EM_JS(int, gk, (int i), { var v = window.G[i] | 0; if (i == 1 || i == 12 || i == 14 || i == 15 || i == 16 || i == 19 || i == 22 || i == 23) window.G[i] = 0; return v; });
EM_JS(int, gpk, (int i), { return window.G[i] ? 1 : 0; });   // look at a slot without clearing it
EM_JS(float, gf, (int i), { var v = window.G[i] || 0; if (i > 4) window.G[i] = 0; return v; });
// the things and the doors <-> the page (menus, windows, the contents of a wardrobe / a furnace)
EM_JS(void, useBusy, (int b), { window.DBSY = b; var o = document.getElementById('opn'); if (o) o.classList.toggle('bsy', !!b); });   // the door he looks at is still moving: its button is pale
EM_JS(void, useInfo, (int id, int type, int st, int lk, int pk), { window.UT = id ? [id, type, st, lk, pk] : null; if (window.useTarget) window.useTarget(); });   // what the crosshair is on: number, piece type, 1 = open / burning, the lock of a door (0 none, 1 unlocked, 2 locked, + 4: somebody else's); pk: may he take it along: 0 by hand, 1 only with the mallet, 2 somebody else's and no wardrobe of his own here, 3 somebody else's, with the mallet
EM_JS(int, useCmd, (int* o), { var q = window.UC; if (!q || !q.length) return 0; var r = q.shift(); HEAP32[o >> 2] = r[0] | 0; HEAP32[(o >> 2) + 1] = r[1] | 0; return 1; });   // [number, action] from the page
EM_JS(void, dbgDoor, (int id, float o), { (window.DOOR = window.DOOR || {})[id] = o; });   // for tests: how far a door is open
EM_JS(float, itemUsed, (int type), { return window.thingUsed ? +window.thingUsed(type) || 1.0 : 1.0; });   // a door / a thing was placed: it leaves the hotbar; how much of its strength is left (0 .. 1)
EM_JS(void, pkInfo, (float k, int type), { if (window.pickBar) window.pickBar(k, type); });   // taking a thing off with the mallet: how far he is (0 .. 1), -1: no longer
EM_JS(void, pkAsk, (int id, int type), { if (window.THG) window.THG.pickup(id, type); });   // the page looks whether there is room for it, then the command 4 comes
EM_JS(void, wpWorn, (int it, float k), { if (window.wpWear) window.wpWear(it, k); });   // the tool in the hands has worn by this much (1 = all of it)
EM_JS(void, pcPlaced, (int id, int type, float x, float z), { if (window.thingPlaced) window.thingPlaced(id, type, x, z); });
EM_JS(void, pcGoneJ, (int id, int type, float k), { if (window.thingGone) window.thingGone(id, type, k); });
static inline void pcGone(int id, int type, float k = 1.f) { pcGoneJ(id, type, k); }   // a door / a thing was taken away: it and what was in it go back to the player; id 0: a new world, everything is gone
EM_JS(int, bagPick, (), { var v = window.BAGSEL | 0; window.BAGSEL = 0; return v; });   // the death screen: the sleeping bag to wake up in (0 = a random place)
EM_JS(void, sfx, (int id), { if (window.audioEvent) window.audioEvent(id); });
EM_JS(void, fireSnd, (float v), { if (window.audioFire) window.audioFire(v); });   // how loud the nearest burning furnace is
EM_JS(void, sparkDbg, (float* a, int n), { window.SPD = Array.from(HEAPF32.subarray(a >> 2, (a >> 2) + n)); });   // test hook: how the mark of a cactus was built
EM_JS(void, sparkInfo, (float x, float y, float z, float r, int on, int ty), { window.SPK = on ? [x, y, z, r, ty] : null; });   // test hook: where the weak spot of the node in front of the player is
EM_JS(int, glbN, (const char* nm, int k), { var m = window.GL3 && window.GL3[UTF8ToString(nm)]; if (!m) return 0; return k == 0 ? m.v.length/6 : m.i.length; });
EM_JS(void, glbV, (const char* nm, float* dst), { HEAPF32.set(window.GL3[UTF8ToString(nm)].v, dst >> 2); });
EM_JS(void, glbI, (const char* nm, unsigned short* dst), { HEAPU16.set(window.GL3[UTF8ToString(nm)].i, dst >> 1); });
// slot 5 of a tier = atlas (1024x1024): the single-use textures + the colour palette; slots 0..4 = repeating textures
EM_JS(int, texUp, (int id, int k), { var im = window.TSLOT && window.TSLOT[k]; if (!im) return 0; var g = GLctx; g.activeTexture(g.TEXTURE0); g.bindTexture(g.TEXTURE_2D, GL.textures[id]); g.pixelStorei(g.UNPACK_FLIP_Y_WEBGL, false); g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, im); if (k % 6 == 5) { g.generateMipmap(g.TEXTURE_2D); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR_MIPMAP_LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE); } else { g.generateMipmap(g.TEXTURE_2D); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR_MIPMAP_LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.REPEAT); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.REPEAT); } return 1; });
EM_JS(float, glbB, (const char* nm, int k), { var m = window.GL3 && window.GL3[UTF8ToString(nm)]; if (!m) return 0; return k < 6 ? m.bb[k] : k == 6 ? m.topw : k == 7 ? m.topd : m.piv[0]; });
// ---- plant models: parsed / simplified by the loader in index.html (window.TR / TRT / TRNAMES / TRDY), uploaded and drawn further down ----
EM_JS(int, trReady, (), { return window.TRDY ? 1 : 0; });
EM_JS(int, fsxGet, (int i, int w, char* dst, int cap), { var r = window.FSR; if (!r || i >= r.length) return -1; var e = new TextEncoder().encode(r[i][w]); if (e.length + 1 > cap) return -2; HEAPU8.set(e, dst); HEAPU8[dst + e.length] = 0; return e.length; });   // test hook: window.FSR = [[from, to], ...] edits the screen shader text before it is compiled (quick A/B of shader changes)
EM_JS(int, immOn, (), { return window.IMM ? 1 : 0; });   // the performance test (menu "Запустить" / settings): the player is immortal, health / hunger / thirst stay full
EM_JS(int, uiCover, (), { var g = window.GMEL || (window.GMEL = document.getElementById('gm')); return g && g.classList.contains('on') ? 1 : 0; });   // the settings screen covers the whole window: the world behind it is not drawn (it only stole the graphics card from the menu)
EM_JS(int, trNTex, (), { return window.TRT ? window.TRT.length : 0; });
EM_JS(int, trN, (int s, int lod, int part, int k), { var m = window.TR && window.TR[window.TRNAMES[s]]; if (!m) return 0; var q = m.lod[lod][part ? 'cut' : 'op']; return k == 0 ? q.v.length/6 : q.i.length; });
EM_JS(void, trV, (int s, int lod, int part, float* dst), { HEAPF32.set(window.TR[window.TRNAMES[s]].lod[lod][part ? 'cut' : 'op'].v, dst >> 2); });
EM_JS(void, trI, (int s, int lod, int part, unsigned short* dst), { HEAPU16.set(window.TR[window.TRNAMES[s]].lod[lod][part ? 'cut' : 'op'].i, dst >> 1); });
EM_JS(float, trB, (int s, int k), { var m = window.TR && window.TR[window.TRNAMES[s]]; return m ? m.bb[k] : 0; });
EM_JS(int, trSlot, (int s, int k), { var m = window.TR && window.TR[window.TRNAMES[s]]; return m && k < m.slots.length ? m.slots[k] : -1; });
EM_JS(int, trTexUp, (int id, int gi), { var t = window.TRT && window.TRT[gi]; if (!t || !t.d) return 0; var g = GLctx; g.activeTexture(g.TEXTURE0); g.bindTexture(g.TEXTURE_2D, GL.textures[id]); g.pixelStorei(g.UNPACK_FLIP_Y_WEBGL, false); g.pixelStorei(g.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, t.w, t.h, 0, g.RGBA, g.UNSIGNED_BYTE, t.d); g.generateMipmap(g.TEXTURE_2D); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR_MIPMAP_LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.REPEAT); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.REPEAT); return 1; });
// monuments, crates, recycler (index.html reads the .mon files into window.MONM[k]; here the buffers, textures, collision lists, loot places and ladders are taken over)
EM_JS(int, monRdy, (int k), { return window.MONM && window.MONM[k] ? 1 : 0; });
EM_JS(int, monCnt, (int k, int w), { var m = window.MONM[k]; return (w == 0 ? m.mats : w == 1 ? m.sh : w == 2 ? m.tex : w == 3 ? m.box : w == 4 ? m.cyl : w == 5 ? m.loot : w == 6 ? m.lad : w == 7 ? m.floor : m.ug || []).length; });
EM_JS(int, monN, (int k, int i, int sh, int w), { var m = window.MONM[k], q = sh ? m.sh[i] : m.mats[i]; return w == 0 ? q.v.length/6 : q.i.length; });
EM_JS(void, monV, (int k, int i, int sh, float* dst), { var m = window.MONM[k], q = sh ? m.sh[i] : m.mats[i]; HEAPF32.set(q.v, dst >> 2); });
EM_JS(void, monI, (int k, int i, int sh, unsigned short* dst), { var m = window.MONM[k], q = sh ? m.sh[i] : m.mats[i]; HEAPU16.set(q.i, dst >> 1); });
EM_JS(int, monMat, (int k, int i, int w), { var q = window.MONM[k].mats[i]; return w == 0 ? q.tex : (q.cut ? 1 : 0) | (q.inn == 2 ? 4 : q.inn ? 2 : 0); });
EM_JS(void, monArr, (int k, int w, float* dst), { var m = window.MONM[k]; HEAPF32.set(w == 3 ? m.box : w == 4 ? m.cyl : w == 5 ? m.loot : w == 6 ? m.lad : w == 7 ? m.floor : m.ug, dst >> 2); });
EM_JS(float, monBB, (int k, int i), { return window.MONM[k].bb[i]; });
EM_JS(float, monShB, (int k, int i, int w), { return window.MONM[k].sh[i].b[w]; });
EM_JS(int, monTexUp, (int id, int k, int ti), { var im = window.MONM[k].tex[ti]; if (!im) return 0; var g = GLctx; g.activeTexture(g.TEXTURE0); g.bindTexture(g.TEXTURE_2D, GL.textures[id]); g.pixelStorei(g.UNPACK_FLIP_Y_WEBGL, false); g.pixelStorei(g.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, im);
  var w = im.width, h = im.height, pot = (w & (w - 1)) == 0 && (h & (h - 1)) == 0, md = g.TEXTURE_MAG_FILTER;
  if (pot) { g.generateMipmap(g.TEXTURE_2D); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR_MIPMAP_LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.REPEAT); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.REPEAT); }
  else { g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE); }
  g.texParameteri(g.TEXTURE_2D, md, g.LINEAR); return 1; });
EM_JS(void, monFree, (int k), { var m = window.MONM[k]; m.mats = []; m.sh = []; m.tex = []; });   // everything is on the GPU now
EM_JS(void, monClear, (), { window.MON = []; window.PLH = []; });
EM_JS(void, monPush, (float x, float z, float yaw, int k, float h), { window.MON.push([x, z, yaw, k]); window.PLH.push(h); });   // the full-screen map draws a badge and a name for each
EM_JS(int, rsGet, (int* o), { var t = window.RS; if (!t) return 0; window.RS = null; for (var i = 0; i < 8; i++) HEAP32[(o >> 2) + i] = t[i] | 0; return 1; });   // test hook: window.RS = [wood, stone, metal, sulfur, hqm, metal ore, sulfur ore, hqm ore] sets the amounts
EM_JS(void, pcInfo, (int n), { window.PCN = n; });
EM_JS(void, dustInfo, (int n), { window.DN = n; });   // test hook: how many dust sprites are alive
EM_JS(int, pcDbg, (), { return window.PCD ? 1 : 0; });   // test hook: window.PCD = 1 makes the game list every piece in window.PCS = [[type, x, y, z, yaw, tier], ...]
EM_JS(void, pcDump, (int k, int ty, float x, float y, float z, float yaw, int tier, float op, float hp), { if (k == 0) window.PCS = []; window.PCS.push([ty, x, y, z, yaw, tier, op, hp]); });   // test hook: how many building pieces stand in the world
EM_JS(int, tpGet, (float* o), { var t = window.TP; if (!t) return 0; window.TP = null; for (var i = 0; i < 8; i++) HEAPF32[(o >> 2) + i] = +t[i] || 0; return 1; });   // test hook: window.TP = [x, z, yaw, pitch] teleports the player
EM_JS(float, fbkHook, (float d), { return window.FBK !== undefined ? +window.FBK : d; });   // test hook: window.FBK = how far behind the camera the neck of the first person body is
EM_JS(void, tpHist, (int* a, int n), { window.TPH = Array.from(HEAP32.subarray(a >> 2, (a >> 2) + n)); });
EM_JS(void, trStat, (int tris, int inst), { window.TRS = [tris, inst]; });
EM_JS(void, tpInfo, (float x, float z, float h, float b), { window.TPI = [x, z, h, b]; });
EM_JS(void, hlInfo, (float a, float b, float c, float d, float e), { window.HL = [a, b, c, d, e]; });   // test hook (only while window.PCD is set): the mallet glow [live, strength, r, g, b]
EM_JS(void, pyInfo, (float y, float vy, float eye, int cr, float x, float z), { window.PY = [y, vy, eye, cr, x, z]; if (window.PYL) window.PYL.push([x, y, z, vy, cr, window.G[1], window.G[17]]); });   // test hook (only while window.PCD is set): the feet, the speed, crouched; window.PYL = [] records every frame
EM_JS(int, paGet, (float* o), { var t = window.PCA; if (!t) return 0; if (!t.length) { window.PCA = null; return 0; } var r = t.shift(); for (var i = 0; i < 9; i++) HEAPF32[(o >> 2) + i] = +r[i] || 0; return 1; });   // test hook: window.PCA = [[type, x, y, z, yaw, tier], ...] builds these pieces (type -1: removes everything first; tier + 10: a door with its hinges on the other side; then the hit points and, for a door, the state of somebody else's lock, then 1: somebody else placed it)
EM_JS(void, pmInfo, (float a, float b, float c, float d, float e), { window.PM = [a, b, c, d, e]; });   // test hook: the measured sizes: wall, half wall, low wall, foundation, ceiling
EM_JS(int, rdGet, (int* o), { var t = window.RD; if (!t) return 0; window.RD = null; for (var i = 0; i < 8; i++) HEAP32[(o >> 2) + i] = t[i] | 0; return 1; });   // the page spends resources (crafting): window.RD = [wood, stone, metal, sulfur, hqm, metal ore, sulfur ore, hqm ore] is ADDED once (negative = spent)
EM_JS(void, flInfo, (float* f, int n, float* t, int m), { window.FL = Array.from(HEAPF32.subarray(f >> 2, (f >> 2) + n)); window.TN = Array.from(HEAPF32.subarray(t >> 2, (t >> 2) + m)); });   // test hook (only while window.PCD is set): window.FL = felled trees [state, foot x y z, tilt, middle x z, speed across, speed along, pitch, kg, weight] x n, window.TN = trees around [x y z type scale dist] x n   // test hook (only while window.PCD is set): the player's feet height and vertical speed
EM_JS(void, aud, (int sf, int sp, int bu, float td, int jm), { if (window.audioState) window.audioState(sf, sp, bu, td, jm); });
EM_JS(void, note, (int kind, int id, int n), { if (window.gameNote) window.gameNote(kind, id, n); });   // the notices at the top left: kind 1 gathered (id: the place of the resource in window.RES, n: how much), 2 the same with a hit on the mark, 3 water
EM_JS(void, hpInfo, (int type, int tier, int hp, int mx), { if (window.hpShow) window.hpShow(type, tier, hp, mx); });   // a piece of a building was struck
EM_JS(void, brkSet, (int id), { window.BRK = id; });   // this door / thing was broken with the axe: it does not go back to the inventory, only what was in it
EM_JS(void, hintTo, (const char* s), { if (window.toast) window.toast(UTF8ToString(s)); });   // why something cannot be done: a short line under the crosshair
EM_JS(void, bldNote, (int st, int secs, int cup), { if (window.bldState) window.bldState(st, secs, cup); });   // where he stands: 0 nowhere, 1 a building that is kept (cup: its wardrobe), 2 a building that rots (secs: until its first piece falls), 3 somebody else's ground
EM_JS(void, upkInfo, (const char* s), { if (window.upkSet) window.upkSet(UTF8ToString(s)); });   // the buildings with a wardrobe: «wardrobe,wardrobe;pieces;wood;stone;metal;high-quality metal|...», what they eat in 24 hours
EM_JS(int, upkOk, (int id), { return window.UPKOK && window.UPKOK[id] ? 1 : 0; });   // the page: does this wardrobe still have what the building eats
EM_JS(float, upkX, (), { return window.UPX === undefined ? 1.0 : +window.UPX; });   // test hook: how many times faster buildings rot
EM_JS(void, hud, (const char* s), { if (window.hudUpdate) window.hudUpdate(UTF8ToString(s)); });
EM_JS(void, cmpNote, (float x, float z, float y), { var a = window.CMV || (window.CMV = new Float32Array(3)); a[0] = x; a[1] = z; a[2] = y; });   // every frame: player position and look direction for the compass at the top of the screen
EM_JS(double, wcf, (int i, double d), { return window.WC && window.WC.length > i ? +window.WC[i] : d; });   // world settings from the menu
EM_JS(void, wready, (double seed, int np, double rk, double tk), { if (window.worldReady) window.worldReady(seed, np, rk, tk); });
EM_JS(void, mapStrip, (const unsigned char* p, int m, float e, int y0, int n), { if (y0 === 0) { window.mapTmp = document.createElement('canvas'); window.mapTmp.width = window.mapTmp.height = m; } var c = window.mapTmp, g = c.getContext('2d'), d = g.createImageData(m, n); d.data.set(HEAPU8.subarray(p + y0*m*4, p + (y0 + n)*m*4)); g.putImageData(d, 0, y0); if (y0 + n >= m) { window.mapCanvas = c; window.MAPE = e; window.MAPM = m; window.mapTmp = null; } });   // the 2048 x 2048 picture goes to the page in strips of 128 rows, one per frame (one big putImageData froze the game for a moment)

static const char* VS = "attribute vec3 p;attribute vec3 c;attribute vec4 i0;attribute vec4 i1;attribute vec4 i2;attribute vec4 i3;uniform mat4 m;uniform mat4 lm;uniform mat4 mm;uniform float tx;uniform float tm;uniform float inst;uniform vec4 gp[16];uniform vec3 ey;uniform vec3 nrc;varying vec3 vc;varying float d;varying vec3 wp;varying vec4 ls;varying float wo;varying float vsn;"
  "void main(){vec3 q=p,cc=c;float o=0.;if(tx>1.5&&tx<2.5){float D=c.g,Dm=max(D,2.5),fr=1.-smoothstep(30.,46.,distance(p.xz,ey.xz));cc.b=.62*Dm+2.2*sqrt(Dm+.6)+tm*1.35+1.3*sin(dot(p.xz,vec2(.047,.061)))+.8*sin(dot(p.xz,vec2(-.11,.083)));"
  "float s1=sin(cc.b),k=.5+.5*sin(cc.b+.5*s1);o=(1.-smoothstep(9.,20.,D))*(.2+.07*sin(dot(p.xz,vec2(.035,-.052))+tm*.31))*(mix(.85*k,k*(.35+.65*k*k),smoothstep(2.,7.,D))-.3);"   // the surf: crests that roll in along the distance from the shore (c.g), steep in front, closer together where it gets shallow; from 2.5 units before the water line on (Dm) the water rises and falls as one, so no puddle is left on the sand: the same wave runs up the sand and back
  "q.y+=fr*(o+smoothstep(3.,14.,D)*(.095*sin(dot(p.xz,vec2(.58,.4))-tm*2.2+1.5*sin(dot(p.xz,vec2(.053,-.089))))+.06*sin(dot(p.xz,vec2(-.31,.96))-tm*2.6+1.5*sin(dot(p.xz,vec2(.097,.041))))));}"
  "else if(tx>7.5&&c.r>1.5){float k=floor(c.r*.5);cc.r-=2.*k;float g=sin(tm*1.9+p.x*.55+p.z*.4)*.7+sin(tm*3.3+p.x*1.7-p.z*.9)*.3,w=g*(k>1.5?.07:.02);q.x+=w;q.z+=w*.55;q.y-=abs(w)*(k>1.5?.35:0.);vec2 d0=q.xz-gp[0].xz;if(dot(d0,d0)<30.){vec2 pv=vec2(0.);float ws=0.,hs=0.;for(int j=0;j<8;j++){vec2 dj=q.xz-gp[j].xz;float R=(j<1||j>6)?2.2:1.3,r=length(dj),u=1.-smoothstep(.2,R,r),f=gp[j].w*u*(.4+.6*u);ws+=f;hs+=f*max(q.y-gp[j].y,0.);pv+=dj/max(r,.08)*f;}if(ws>.001){float hr=hs/ws;q.xz+=pv/max(ws,1.)*hr*.95;q.y-=min(ws,1.)*hr*.8;}}}"   // blades sway in the vertex shader: red channel +2 = middle, +4 = tip
  "mat4 M=inst>.5?mat4(i0,i1,i2,i3):mm;vsn=M[0][3];if(tx>8.5&&tx<9.5){vec3 s2=vec3(dot(M[0].xyz,M[0].xyz),dot(M[1].xyz,M[1].xyz),dot(M[2].xyz,M[2].xyz));cc=normalize(M[0].xyz*(c.x/s2.x)+M[1].xyz*(c.y/s2.y)+M[2].xyz*(c.z/s2.z))*length(c);}if(tx>10.5){vec2 e=normalize(ey.xz-i0.xz+.001);q=vec3(i0.x+e.y*p.x*i1.x,i0.y+i1.y+(i1.z-i1.y)*p.y,i0.z-e.x*p.x*i1.x);M=mat4(1.);cc=vec3((i1.w-6.*floor(i1.w/6.+.01)+.5+p.x*.47)/6.,(floor(i1.w/6.+.01)+.03+.94*p.y)/6.,p.x);vsn=i0.w;}else if(tx>9.5){vsn=i0.x;o=i0.y;if(max(abs(p.x-nrc.x),abs(p.z-nrc.y))<nrc.z-.5)q.y=-400.;}vec4 w4=M*vec4(q,1.);w4.w=1.;gl_Position=m*w4;vc=cc;d=gl_Position.w;wp=w4.xyz;ls=lm*w4;wo=o;}";
// value noise n(): the lattice values come from the hash h() (ALU: 4 hashes + 3 mixes, ~45 operations per call, and the ground shader calls it 15+ times per pixel).
// Where the GPU has a 9th texture unit the lattice values live in a 512x512 texture instead (NTEX) and the hardware blends the two neighbours (the quintic fade is applied to the fraction first): one fetch per call.
#define NALU "float ns(vec2 p){vec2 i=floor(p),f=fract(p);f=mix(f,f*f*(3.-2.*f),.5);return mix(mix(h(i),h(i+vec2(1.,0.)),f.x),mix(h(i+vec2(0.,1.)),h(i+vec2(1.,1.)),f.x),f.y);}float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*f*(f*(f*6.-15.)+10.);return mix(mix(h(i),h(i+vec2(1.,0.)),f.x),mix(h(i+vec2(0.,1.)),h(i+vec2(1.,1.)),f.x),f.y);}"
#define NTEX "uniform sampler2D nz;float ns(vec2 p){vec2 i=floor(p),f=p-i;f=mix(f,f*f*(3.-2.*f),.5);return texture2D(nz,(i+f+.5)*.001953125).r;}float n(vec2 p){vec2 i=floor(p),f=p-i;f=f*f*f*(f*(f*6.-15.)+10.);return texture2D(nz,(i+f+.5)*.001953125).r;}"
// the surf in the fragment shaders (vc: depth, distance from the shore, phase). SURFN: its slope; SURFF: its foam - white water on the breaking crests, a lace left behind them, a soft line at the edge of the water
#define SURFN "float D=vc.g,sf=1.-smoothstep(9.,20.,D),s1=sin(vc.b),si1=vc.b+.5*s1,sq=.5+.5*sin(si1);vec2 dir=normalize(aa);{float q2=sq*sq;gd-=dir*(1.15*(1.-smoothstep(32.,85.,d))*smoothstep(1.,3.5,D)*sf*.2*(.35+1.95*q2)*.5*cos(si1)*(1.+.5*cos(vc.b))*(.62+1.1/sqrt(max(D,0.)+.6)));}"
#define SURFF "{float e=dp+(fo-.5)*.07,ed=smoothstep(.0,.02,e)*(1.-smoothstep(.02,.09,e)),wk=.5+.5*sin(vc.b-1.25),lc=fo*.55+bub*.45,la=smoothstep(.66,.8,lc+.24*wk)*(1.-smoothstep(1.5,7.5,D)),br=smoothstep(.8,1.02,sq+(lc-.5)*.7)*(1.-smoothstep(3.,8.,D))*smoothstep(.02,.2,dp)*smoothstep(-2.,3.,D);foam=max(max(ed*(.45+.55*smoothstep(.35,.6,lc)),la*.75),br*.92);}"
static const char* FS = "#extension GL_OES_standard_derivatives : enable\n"
  "precision highp float;varying vec3 vc;varying float d;varying vec3 wp;varying vec4 ls;varying float wo;varying float vsn;uniform vec3 mkp;uniform vec3 fog;uniform vec3 sd;uniform vec3 ey;uniform float lit;uniform float tw;uniform float tl;uniform vec4 pj[16];uniform vec3 lse;uniform float tx;uniform float tm;uniform sampler2D sm;uniform float ss;uniform sampler2D t0;uniform sampler2D t1;uniform sampler2D t2;uniform sampler2D t3;uniform sampler2D t4;uniform sampler2D t5;uniform float gt;uniform vec3 hcl;uniform sampler2D rm;uniform vec3 rmo;uniform float wsn;@DMU@"
  "float h(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}"
  NALU
  "@OCN@"
  "vec3 wk(vec2 p){vec2 ip=floor(p),fp=p-ip;float f1=9.,f2=9.,id=0.;for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){vec2 g=vec2(float(i),float(j)),c=ip+g,o=vec2(h(c),h(c+vec2(17.3,5.1)));vec2 r=g+.12+.76*o-fp;float dd=dot(r,r);if(dd<f1){f2=f1;f1=dd;id=h(c+vec2(3.7,9.1));}else if(dd<f2)f2=dd;}return vec3(sqrt(f1),sqrt(f2)-sqrt(f1),id);}"   // Worley cells: x = distance to the nearest point, y = F2-F1 (0 on the borders between cells), z = random id of the cell
  "float ck(vec2 p){p+=vec2(n(p*5.3+vec2(3.,8.)),n(p*4.7+vec2(9.,2.)))*.2-.1;float e1=wk(p*.55).y/.55,e2=wk(p*.15+vec2(7.,3.)).y/.15,m1=smoothstep(.3,.52,n(p*.17+vec2(2.,9.))),m2=smoothstep(.22,.45,n(p*.09+vec2(31.,4.))),w1=.014+.03*n(p*3.1+vec2(5.,1.)),w2=.02+.035*n(p*1.7+vec2(2.,6.));return max((1.-smoothstep(0.,w1*2.,e1))*m1,(1.-smoothstep(0.,w2*2.,e2))*m2);}"   // asphalt cracks: a net of small plates in some patches + long cracks around big slabs
  "float sv(float y){return smoothstep(-.02,.3,y);}vec3 sc3(float y){return mix(vec3(1.,.52,.26),vec3(1.,.87,.63),smoothstep(.04,.4,y));}"
  "vec3 fgc(){vec3 f=fog*(1.-.2*wsn);if(tw>.001){vec3 r=normalize(wp-ey);float q=max(dot(r,normalize(sd)),0.);q*=q;q*=q;f=mix(f,vec3(1.,.5,.22),clamp(q*tw*.85*exp(-abs(r.y)*2.2),0.,.9));}return f;}"   // the sky colour at the horizon in this direction (the sky shader uses the same function, so far ground melts into it): towards the sun it glows at sunrise / sunset
  "float hf(vec3 w){return n(w.xz*1.1+w.y*.7)*.65+n(w.xz*2.9-w.y*1.7)*.35;}"
  "float rcr,rfn,rbb;vec3 rkn(vec3 w,float pw,float q){vec2 uv=w.xz+vec2(.63,1.1)*w.y;float a=afb(uv*.82),b=afb(uv*7.);vec2 r=vec2(w.x+w.z*.73,w.y*1.8+w.z*.15-w.x*.21)+a*.29;float cr=afb(r*2.2),fn=afb(r*15.),big=afb(vec2(r.x*.1,r.y*.13)+vec2(a*2.,b));vec3 k=mix(vec3(.205,.2,.195),vec3(.71,.67,.59),smoothstep(.22,.79,cr*.56+b*.28+a*.3));k*=.64+.73*fn-.29*(1.-smoothstep(0.,.052,abs(cr-.385)));k*=mix(vec3(.94,.9,.85),vec3(1.16,1.08,.96),smoothstep(.3,.7,big));rcr=cr;rfn=fn;rbb=b;return k;}"   // rock relief field: its gradient tilts the normal, so the faces are chipped and pitted, not smooth planes
  "@RKT@"   // the baked rock texture (unit 14): RG slope, B cavity, A tone
  "vec3 rkA(vec3 w,vec3 N,float bio,out vec3 NN,out float ao){vec3 a=max(abs(N)-.2,0.);a*=a;a/=a.x+a.y+a.z;a=max(a-.04,0.);a/=a.x+a.y+a.z;bvec3 on=greaterThan(a,vec3(0.));vec2 qx=w.zy*.115,qy=w.xz*.115+.37,qz=w.xy*.115+.71;vec4 X=vec4(.5),Y=X,Z=X;if(on.x)X=rkx(qx);if(on.y)Y=rkx(qy);if(on.z)Z=rkx(qz);vec4 t=X*a.x+Y*a.y+Z*a.z;"
  "vec3 g=vec3(0.,X.y-.5,X.x-.5)*a.x+vec3(Y.x-.5,0.,Y.y-.5)*a.y+vec3(Z.x-.5,Z.y-.5,0.)*a.z;float tn=t.a,cv=t.b;"
  "if(d<60.){float k=1.-smoothstep(25.,60.,d);if(on.x)X=rkx(w.yz*.47+.2);if(on.y)Y=rkx(w.zx*.47);if(on.z)Z=rkx(w.yx*.47+.6);vec4 u=X*a.x+Y*a.y+Z*a.z;g+=(vec3(0.,X.x-.5,X.y-.5)*a.x+vec3(Y.y-.5,0.,Y.x-.5)*a.y+vec3(Z.y-.5,Z.x-.5,0.)*a.z)*.6*k;tn+=(u.a-.5)*.55*k;cv*=mix(1.,.55+.9*u.b,k);if(d<18.){k=1.-smoothstep(7.,18.,d);if(on.x)X=rkx(w.zy*1.83+.3);if(on.y)Y=rkx(w.xz*1.83+.1);if(on.z)Z=rkx(w.xy*1.83+.8);u=X*a.x+Y*a.y+Z*a.z;g+=(vec3(0.,u.g-.5,u.r-.5)*a.x+vec3(u.r-.5,0.,u.g-.5)*a.y+vec3(u.r-.5,u.g-.5,0.)*a.z)*.45*k;tn+=(u.a-.5)*.4*k;cv*=mix(1.,.65+.7*u.b,k);}}"
  "NN=normalize(N-g*2.1);ao=clamp(.3+1.4*cv,0.,1.1);float sd1=1.-smoothstep(.45,.8,N.y),m=afb(vec2(w.x+w.z*.7,w.y*.8+w.x*.3)*.11),b=afb(vec2((w.x-w.z)*.05,w.y*.55)),v=afb(vec2((w.x-w.z)*.8,w.y*.07));"
  "vec3 c=mix(vec3(.225,.215,.2),vec3(.52,.495,.45),clamp(tn*1.1-.05,0.,1.));c*=mix(vec3(.84,.9,.97),vec3(1.16,1.05,.9),smoothstep(.3,.7,m))*mix(1.,.78+.44*b,sd1)*(1.-.34*smoothstep(.52,.74,v)*sd1);"   // warm and cool parts, faint strata, dark stains running down the walls
  "c=mix(c,vec3(.44,.43,.36),smoothstep(.66,.8,afb(w.xz*.9+w.y*vec2(.7,.5)))*.28);"   // pale lichen
  "float ds=smoothstep(.2,.8,bio),sn=smoothstep(1.,1.7,-bio);c=mix(c,c*vec3(1.4,1.1,.82)+vec3(.04,.02,.005),ds);"   // the desert has orange rock
  "float up=N.y+(tn-.5)*.35+(m-.5)*.3;c=mix(c,mix(vec3(.13,.17,.05),vec3(.24,.27,.1),tn),smoothstep(.55,.8,up)*(1.-ds)*(1.-sn)*.8*(1.-smoothstep(50.,75.,w.y)));"   // moss and grass on what faces up
  "float al=smoothstep(54.,72.,w.y+(m-.5)*26.)*(1.-ds);c=mix(c,vec3(.58,.615,.67),max(sn,al)*smoothstep(.42,.66,up));return c;}"   // snow on the ledges of the high peaks and in the winter
  "vec3 lgt(vec3 N,float ao,float sh){vec3 L=normalize(sd);float nt=1.-clamp(L.y*4.+.6,0.,1.),dl=dot(N,L),hm=.5+.5*N.y;return (.35+.4*hm)*ao*mix(mix(vec3(.86,.96,1.17),vec3(1.02,.98,1.),tw),vec3(.5,.64,1.05),nt)*mix(lit,.62,nt)*(1.+.65*tw*(1.-nt))+sv(L.y)*(max(dl,0.)*sh*(.8+.2*ao)*sc3(L.y)*.98+vec3(.17,.14,.1)*(1.-hm)*ao)+vec3(.4,.5,.8)*.34*max(-dl,0.)*nt;}"   // sky light from above, the sun, a little light thrown back by the ground, the moon
  "float fgf(){float q=d/mix(360.,85.,wsn);return max((1.-exp(-pow(q,1.3)))*(1.-.22*smoothstep(15.,90.,wp.y)*(1.-wsn)),smoothstep(720.,900.,d));}"   // haze: thin near by, the mountains stay visible for hundreds of metres; the peaks stand clear of it
  "vec3 grd(vec3 c){c=max(c,0.);vec3 e=max(c-.72,0.);c=min(c,.72)+.28*(1.-exp(-e*2.6));c=mix(c,c*c*(3.-2.*c),.22);return mix(vec3(dot(c,vec3(.3,.59,.11))),c,.97);}"   // soft highlights, a little contrast
  "float hlf(vec2 p,float r){float a=n(p*.23+vec2(41.,7.))*.55+n(p*.71+vec2(3.,19.))*.3+n(p*2.3+vec2(8.,2.))*.15+(n(p*5.7+vec2(13.,3.))-.5)*.1;return a-(.64-.1*(1.-smoothstep(.5,.93,r)));}"   // > 0 where the asphalt is broken away (more towards the road edge)
  "float fb(vec2 p){float a=.5,s=0.;for(int i=0;i<5;i++){s+=a*n(p);p=mat2(.8,.6,-.6,.8)*p*2.03+vec2(17.1,9.2);a*=.5;}return s;}"
  "float wv(vec2 p){p=mat2(.8,.6,-.6,.8)*p;float a=n(p*.35+vec2(tm*.25,tm*.15))*.6;p=mat2(.8,.6,-.6,.8)*p*2.1;return a+n(p-vec2(tm*.45,tm*.3))*.28+n(p*2.3+tm*.6)*.12;}"
  "float up(vec4 c){return dot(c,vec4(1.,1./255.,1./65025.,1./16581375.));}"
  "float shw1(float bs){vec3 q=ls.xyz/ls.w*.5+.5;if(q.x<0.||q.x>1.||q.y<0.||q.y>1.||q.z>1.)return 1.;return (q.z-bs>up(texture2D(sm,q.xy)))?0.:1.;}"   // one tap: for the grass blades (thin, many layers on top of each other when looking down)
  "float sc1(vec2 u,float z){return z>up(texture2D(sm,u))?0.:1.;}"
  "float shb(vec2 q,float z){vec2 t=q*@SN@.-.5,f=fract(t),b=(floor(t)+.5)/@SN@.;const float o=1./@SN@.;float a=sc1(b,z),c=sc1(b+vec2(o,0.),z),d=sc1(b+vec2(0.,o),z),e=sc1(b+vec2(o),z);return mix(mix(a,c,f.x),mix(d,e,f.x),f.y);}"   // the 4 texels around the point are compared and blended by the position inside the texel: no stair steps at the texel size
  "float shw(float bs){vec3 q=ls.xyz/ls.w*.5+.5;if(q.x<0.||q.x>1.||q.y<0.||q.y>1.||q.z>1.)return 1.;float z=q.z-bs,r=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))*6.2832;vec2 o1=vec2(cos(r),sin(r))*.0011,o2=vec2(-o1.y,o1.x);float c0=shb(q.xy,z),s;"
  "if(d>70.||((c0<.001||c0>.999)&&sc1(q.xy+o1,z)==c0&&sc1(q.xy-o1,z)==c0))s=c0;else s=(c0*2.+sc1(q.xy+o1,z)+sc1(q.xy-o1,z)+sc1(q.xy+o2,z)+sc1(q.xy-o2,z))/6.;"   // inside a lit / shadowed area 6 fetches, on an edge the 4 more (turned at random per pixel: the edge is soft and grainy instead of square)
  "float e=max(abs(q.x-.5),abs(q.y-.5))*2.;return mix(1.,s,1.-smoothstep(.8,1.,e));}"
  "float vray(){vec3 L=normalize(sd),r=wp-ey;float dist=length(r);r/=max(dist,.01);float c=dot(r,L),g=.72,ph=(1.-g*g)/pow(1.+g*g-2.*g*c,1.5)/18.;if(ss<.5||ph<.03||dist<1.5)return 0.;"
  "float te=min(1.,38./dist),jt=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));vec3 d=(ls.xyz/ls.w-lse)*te;float s=0.;"
  "for(int i=0;i<8;i++){vec3 q=(lse+d*((float(i)+jt)*.125))*.5+.5;float ins=1.-smoothstep(.78,.95,max(abs(q.x-.5),abs(q.y-.5))*2.);s+=mix(1.,(q.z-.004>up(texture2D(sm,q.xy)))?0.:1.,ins);}"
  "float hd=exp(-max(.5*(ey.y+wp.y)-ey.y+1.7,0.)*.16);s*=.125;float v=ph*s*s*1.4*(1.-exp(-dist*te*@D@))*hd;"
  "if(dist>38.){vec3 ax=abs(L.y)<.9?vec3(0.,1.,0.):vec3(1.,0.,0.),u=normalize(cross(L,ax));vec2 q=vec2(dot(r,u),dot(r,cross(L,u)));q/=max(length(q),1e-4);float st=n(q*4.+vec2(3.,9.))*.55+n(q*9.+vec2(1.,4.))*.45;v+=ph*1.4*exp(-max(wp.y-ey.y,0.)*.03)*(1.-exp(-(dist-38.)*.07))*smoothstep(.3,.7,st)*2.2;}return v;}"   // sun shafts: the share of the air along the view ray (first 38 m) that the sun reaches, looked up in the shadow map in 8 jittered steps; scattered mostly forwards, so they show when looking towards the sun. Beyond the shadow box (the far forest seen from outside) there is no shadow data: there the shafts are radial streaks around the sun axis (a ring of noise over the angle round the sun)
  "float cap(vec3 A,vec3 B,float r,vec3 L){vec3 u=B-A,w=wp-A;float a=dot(u,u),b=dot(u,L),dd=dot(u,w),e=dot(L,w),s=clamp((dd-b*e)/max(a-b*b,1e-4),0.,1.),t=max(b*s-e,0.);return smoothstep(r*.6,r+.03+.035*t,length(w+L*t-u*s));}"   // the ray from the point to the sun against a capsule (a bone of the player): 0 inside, 1 outside, a soft edge that widens with the distance
  "float psh(){if(ss<.5||pj[0].w<.5)return 1.;vec3 q=wp-pj[0].xyz;if(dot(q.xz,q.xz)>900.)return 1.;vec3 L=normalize(sd);if(cap((pj[6].xyz+pj[9].xyz)*.5,pj[3].xyz,.9,L)>.999)return 1.;"
  "return cap(pj[0].xyz,pj[1].xyz,.17,L)*cap(pj[2].xyz,pj[3].xyz,.1,L)*cap(pj[4].xyz,pj[5].xyz,.1,L)*cap(pj[5].xyz,pj[6].xyz,.065,L)*cap(pj[7].xyz,pj[8].xyz,.1,L)*cap(pj[8].xyz,pj[9].xyz,.065,L)"
  "*cap(pj[10].xyz,pj[11].xyz,.055,L)*cap(pj[11].xyz,pj[12].xyz,.045,L)*cap(pj[13].xyz,pj[14].xyz,.055,L)*cap(pj[14].xyz,pj[15].xyz,.045,L)*cap(pj[10].xyz,pj[13].xyz,.07,L);}"   // the whole body: torso, shoulders, head, two bones of each leg and arm
  "void main(){vec3 c=vc;float a=1.;"
  "if(tx<.5){vec3 al=vc;vec3 N=normalize(cross(dFdx(wp),dFdy(wp)));if(dot(N,ey-wp)<0.)N=-N;bool pc=vc.b>19.5,lfx=vc.b>29.5,rk=vc.r>5.&&!pc;"
  "if(rk){float m10=floor(vc.r/10.),mt=m10-1.,sn=0.;if(mt>7.5){mt-=8.;sn=1.;}vec3 bs=mt<.5?vec3(.62,.62,.64):(mt<1.5?vec3(.3,.2,.16):(mt<2.5?vec3(.2,.22,.17):(mt<3.5?vec3(.42,.4,.38):(mt<4.5?vec3(.2,.42,.16):(mt<5.5?vec3(.05,.15,.05):(mt<6.5?vec3(.08,.18,.07):vec3(.3,.26,.12)))))));"
  "float st=n(vec2(wp.y*5.+n(wp.xz*1.1)*3.,(wp.x+wp.z)*.35)),gr=n(wp.xz*16.+wp.y*13.),vz=abs(n(wp.xz*2.4+wp.y*2.1)-.5),vein=1.-smoothstep(0.,.05,vz);al=bs*(.7+.45*st)*(.82+.3*gr);"
  "if(mt<2.5){if(d<45.){vec3 t1=normalize(cross(N,abs(N.y)<.9?vec3(0.,1.,0.):vec3(1.,0.,0.))),t2=cross(N,t1);float h0=hf(wp);N=normalize(N-((hf(wp+t1*.3)-h0)*t1+(hf(wp+t2*.3)-h0)*t2)*.7*(1.-smoothstep(18.,45.,d)));}"
  "vec2 mp=wp.xz*.8+wp.y*vec2(.9,.4);float pw2=max(length(dFdx(wp)),length(dFdy(wp)));al=rkn(wp,pw2,1.-smoothstep(30.,70.,d))*1.15*(.9+.2*st)*(.92+.16*gr);if(d<45.)N=normalize(N+vec3(rcr-.5,rfn-.5,rbb-.5)*.35*(1.-smoothstep(15.,45.,d)));"
  "float bo=smoothstep(.35,.7,n(mp*.9+5.)),sp=n(wp.xz*16.+wp.y*vec2(11.,-8.))*.6+n(wp.xz*33.+wp.y*vec2(-14.,21.))*.4,sp2=n(wp.xz*26.+wp.y*vec2(9.,15.));"
  "float gv=step(1.5,vc.g)*(1.-step(2.5,vc.g)),br=step(2.5,vc.g),nu=step(.5,vc.b),gd=clamp(vc.b*2.5,0.,1.)*(1.-nu),ew=clamp(-vc.b*2.5,0.,1.)*(.5+.6*sp2),gk=dot(al,vec3(.3,.6,.1)),tw=nu>.5?smoothstep(.7,.85,n(wp.xz*31.+wp.y*23.+normalize(ey-wp).xz*6.))*(1.-smoothstep(14.,40.,d)):0.;"   // gd: down in a crack, ew: a worn edge, tw: lumps of ore twinkle when he walks past
  "if(mt<.5){al=vec3(gk)*vec3(.84,.87,.92)+.015;al=mix(al,vec3(.24,.29,.13),smoothstep(.7,.95,N.y)*smoothstep(.6,.78,n(wp.xz*5.))*.35*(1.-sn)*(1.-br));al=mix(al,vec3(.6,.63,.68)*(.6+.55*sp2),nu);}"
  "else if(mt<1.5){al=mix(vec3(gk),al,.25)*vec3(.66,.62,.62);float ru=max(smoothstep(.56,.84,sp*.7+bo*.42)*.45,vein*smoothstep(.45,.8,bo)*.6);ru=max(ru,br*smoothstep(.55,.66,sp*.85+bo*.1)*.85);al=mix(al,mix(vec3(.5,.24,.1),vec3(.8,.42,.16),br*sp)*(.7+.6*sp2),ru*(1.-nu));al=mix(al,mix(vec3(.44,.17,.06),vec3(.98,.56,.22),smoothstep(.3,.75,sp*.6+sp2*.4))*(.85+.3*gr),nu);}"
  "else{al=vec3(gk)*vec3(.8,.78,.68);float ye=max(smoothstep(.56,.8,sp*.7+bo*.42)*.5,vein*smoothstep(.45,.8,bo)*.6);ye=max(ye,br*smoothstep(.55,.66,sp*.85+bo*.1)*.85);al=mix(al,mix(vec3(.72,.64,.14),vec3(.92,.84,.16),br*sp)*(.7+.5*sp2),ye*(1.-nu));al=mix(al,mix(vec3(.62,.52,.05),vec3(1.,.93,.2),smoothstep(.25,.68,sp*.6+sp2*.4))*(.85+.3*gr),nu);}"
  "al*=(1.+.22*br)*(1.+.3*ew)*(1.-.35*gv*(1.-gd))*(1.-.86*gd);al+=tw*(mt<.5?vec3(.25):mt<1.5?vec3(.7,.5,.3):vec3(.6,.55,.2));"
  "}else if(mt>3.5&&mt<4.5){al*=.78+.3*abs(sin(vc.g*50.27))+.15*h(floor(wp.xz*11.+wp.y*7.));}"
  "if(mt>2.5&&mt<3.5&&vc.g>.5){vec3 nn;float oc;float ds=step(1.5,vc.b);al=rkA(wp,N,sn>.5?-2.:ds,nn,oc)*(.82+.4*(vc.b-2.*ds))*(.55+.45*oc);N=nn;sn=0.;}if(mt>5.5&&mt<6.5)sn=1.;if(sn>.5)al=mix(al,vec3(.93,.96,1.),smoothstep(.3,.7,N.y)*(mt<2.5&&vc.b>.5?.3:.92));}"
  "if(pc){float id=floor(vc.b-19.5);bool lq=id>9.5;if(lq)id-=10.;vec2 tc=vc.rg;vec4 tq;if(id<.5)tq=texture2D(t0,tc);else if(id<1.5)tq=texture2D(t1,tc);else if(id<2.5)tq=texture2D(t2,tc);else if(id<3.5)tq=texture2D(t3,tc);else if(id<4.5)tq=texture2D(t4,tc);else tq=texture2D(t5,tc);if(lq){vec3 ma=wp-ey,mb=mkp-ey;float mt=dot(ma,mb)/dot(mb,mb),mr=length(ma-mb*mt),ig=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));if(tq.a<.5||(d<1.2&&ig>d*.83)||(mt<1.04&&mr<(.1+.3*mt)*(.75+.5*ig)))discard;}al=tq.rgb;if(vsn>.01)al=mix(al,vec3(.66,.7,.77),smoothstep(.1,.6,N.y)*vsn*(lq?.9:.5));}"
  "vec3 L=normalize(sd);float dl=dot(N,L),dif=lfx?(max(dl,0.)+.25*max(-dl,0.)):max(dl,0.),hm=.5+.5*N.y,si=sv(L.y),nt=1.-clamp(L.y*4.+.6,0.,1.);"
  "float g=0.;if(lfx||!(rk||pc)){g=n(wp.xz*5.+wp.y*3.)*.55+.225;if(d<(pc?9.:28.))g+=n(wp.xz*19.+wp.y*11.)*.45-.225;}c=al*(lfx?.84+.28*g:((rk||pc)?1.:.72+.56*g));float sh=1.;if(ss>.5){if(pc){sh=shw1(.0012+.004*(1.-dif));if(d<4.)sh*=psh();}else sh=shw(.0012+.004*(1.-dif))*psh();}c*=(rk?.38+.17*hm:pc?.3+.34*hm:.22+.3*hm)*(1.+.45*tw*(1.-nt))*mix(vec3(.9,.95,1.1),vec3(.5,.65,1.25),nt)*mix(lit,.62,nt)+si*dif*sh*sc3(L.y)+vec3(.45,.55,.95)*.5*max(-dl,0.)*nt;if(vc.b>20.05&&vc.b<20.49){float bk=clamp((vc.b-20.1)*3.125,0.,1.);c=vc.b>20.44?al*1.25:al*(vec3(.19,.2,.23)*(.6+.4*hm)+vec3(1.05,.82,.52)*bk*(.75+.25*max(N.y,0.)));}if(gt>2.5){float hk=clamp(gt-3.,0.,1.),hp=.5+.5*sin(tm*3.2),hw=.5+.5*sin(tm*2.1-(wp.x*.8+wp.z*1.1+wp.y*1.6)*2.6);hw*=hw;c=hcl*(.62+.5*dif+.2*hm)+vec3(.2)*hw;a=hk*(.2+.14*hp+.24*hw);}else if(gt>.5){vec3 gc=gt<1.5?vec3(.22,.6,1.):vec3(1.,.25,.2);c=gc*(.5+.6*dif+.3*hm);a=.6;}}"
  "else if(tx<1.5){if(wp.y>-2.7){vec2 p=wp.xz;float hh=wp.y;vec3 Nv=vec3(vc.r,0.,vc.g);Nv.y=sqrt(max(.01,1.-dot(Nv.xz,Nv.xz)));Nv=normalize(Nv);vec3 Nl=Nv;float sl=1.-Nv.y,bio=vc.b,ao=1.,big=ns(p*.07),mid=ns(p*.6);vec2 pq=mat2(.8,.6,-.6,.8)*p,dpx=dFdx(p),dpy=dFdy(p);float pw=sqrt(max(dot(dpx,dpx),dot(dpy,dpy)));float f13=.5,f5=.5,f3=.5;if(pw<.0667)f13=mix(.5,ns(pq*9.+vec2(5.,2.)),1.-smoothstep(.2,.6,pw*9.));if(pw<.1463)f5=mix(.5,ns(pq*4.1+vec2(8.,3.)),1.-smoothstep(.2,.6,pw*4.1));if(pw<.2609)f3=mix(.5,ns(p*2.3),1.-smoothstep(.2,.6,pw*2.3));float fine=f3*.45+f5*.3+f13*.25;"
  "float rkm=max(smoothstep(.13,.25,sl+(fine-.5)*.09+(mid-.5)*.06),smoothstep(42.,66.,hh+(big-.5)*24.)*smoothstep(.04,.11,sl+(mid-.5)*.05));vec3 sa=mix(vec3(.6,.53,.38),vec3(.68,.61,.45),fine),sw=mix(vec3(.53,.57,.635),vec3(.6,.635,.69),smoothstep(.3,.7,mid*.5+big*.5))*(.97+.06*fine);"
  "float sf=0.;if(rkm<.985&&hh<3.4){sf=1.-smoothstep(.8,2.3,hh+(n(p*.35)-.5)*1.6+(fine-.5)*.6);if(sf>.003){vec2 uw=p+vec2(.63,1.1)*hh;float sA=afb(uw*.82),sB=afb(uw*7.);sa=mix(vec3(.47,.385,.285),vec3(.78,.69,.54),clamp(sA*.65+sB*.45,0.,1.));sa*=mix(.66,1.,smoothstep(.09,.56,hh+.2+.08*sB));sa+=.1*(sB-.5);if(pw<.06){sa+=.18*(1.-smoothstep(.015,.06,pw))*(n(uw*21.)-.5);if(pw<.02)sa+=.1*(1.-smoothstep(.005,.02,pw))*(n(uw*73.)-.5);}}}float dz=smoothstep(.2,.8,bio),sz=smoothstep(1.2,1.8,-bio);"   // above 3.4 m the sand is gone for sure: no noise fetch
  "vec3 gr=mix(vec3(.135,.2,.055),vec3(.235,.29,.09),clamp(mid*.65+fine*.5-.08,0.,1.));if(rkm<.985&&sf<.997&&dz<.998){{float gA=afb(p*2.1+3.),gB=afb(p*vec2(8.3,9.1));gr*=.5+.62*gA+.38*gB;gr+=vec3(.05,.045,.012)*(smoothstep(.5,.75,gB)-.3);}gr=mix(gr,vec3(.08,.145,.04),smoothstep(.5,.8,n(p*.05+vec2(21.,5.)))*.7);gr=mix(gr,gr*vec3(1.35,1.1,.7),smoothstep(.45,.8,big)*.7);gr=mix(gr,vec3(.4,.34,.17),smoothstep(.58,.82,n(p*.035+vec2(4.,17.)))*.6);float so=smoothstep(.52,.7,n(p*.1+vec2(9.,2.))+(fine-.5)*.3+sl*1.2);if(so>.01){float q9=.5;if(pw<.0667)q9=n(p*9.);float eA=afb(p*.82),eB=afb(p*7.);vec3 sc=mix(vec3(.23,.165,.1),vec3(.5,.39,.255),clamp(eA*.65+eB*.45,0.,1.))+.1*(eB-.5)+.08*(q9-.5);sc=mix(sc,vec3(.16,.105,.065),smoothstep(.55,.75,n(p*.45+7.))*.6);sc=mix(sc,vec3(.66,.5,.32),smoothstep(.6,.8,n(p*1.3+3.))*.3);if(pw<.05)sc*=1.+(.32*n(p*27.)-.16)*(1.-smoothstep(.015,.05,pw));gr=mix(gr,sc,so*.95);}}"
  "vec3 al=mix(gr,sa,sf);if(rkm<.985&&dz>.002){vec2 uw=p+vec2(.63,1.1)*hh;float sA=afb(uw*.82),sB=afb(uw*7.);vec3 dd=mix(vec3(.47,.355,.23),vec3(.76,.62,.42),clamp(sA*.65+sB*.45,0.,1.))*(.92+.16*sin(p.x*.5+p.y*.3+sA*6.))+.1*(sB-.5);if(pw<.06)dd+=.16*(1.-smoothstep(.015,.06,pw))*(n(uw*21.)-.5);if(pw<.02)dd+=.09*(1.-smoothstep(.005,.02,pw))*(n(uw*73.)-.5);dd*=mix(.66,1.,smoothstep(.09,.56,hh+.2+.08*sB));al=mix(al,dd,dz);}if(sz>.002)al=mix(al,sw,sz*(1.-.5*sf));al*=mix(.62+.38*max(sf,dz),1.,smoothstep(-.3,.5,hh));vec3 Nf=normalize(cross(dFdx(wp),dFdy(wp)));if(Nf.y<0.)Nf=-Nf;if(rkm>.004){float eb=smoothstep(.004,.2,rkm)*(1.-smoothstep(.3,.75,rkm))*(1.-sf)*(1.-dz)*(1.-sz);if(eb>.003)al=mix(al,mix(vec3(.17,.125,.08),vec3(.38,.3,.2),clamp(afb(p*.82)*.65+afb(p*7.)*.45,0.,1.)),eb*.85);}"   // bare earth and grit at the foot of the rock
  "if(rkm>.01){vec3 nr;float oc;vec3 rb=rkA(wp,Nv,bio,nr,oc);al=mix(al,rb,rkm);Nl=normalize(mix(Nv,nr,rkm));ao=mix(1.,oc,rkm);}"
  "{float as=smoothstep(54.,72.,hh+(big-.5)*22.+(mid-.5)*9.)*smoothstep(.72,.86,Nl.y)*(1.-dz);al=mix(al,sw,as);}"   // the peaks carry snow
  "float rdm=0.;vec4 rv=vec4(0.);if(rmo.z>0.)rv=texture2D(rm,(wp.xz-rmo.xy)/rmo.z);if(rv.r+rv.g+rv.b>.01){float g2=n(p*22.)*.5+n(p*7.)*.5,ra=smoothstep(.44,.56,rv.r+(fine-.5)*.26+(mid-.5)*.18+(n(p*2.2+5.)-.5)*.3),rg=smoothstep(.03,.3,rv.r+(fine-.5)*.2),tq=smoothstep(.3,.62,rv.g+(fine-.5)*.3),pa=smoothstep(.46,.54,rv.b),mq=smoothstep(.46,.54,rv.a);vec3 tc=mix(mix(vec3(.4,.3,.19),vec3(.5,.39,.25),g2),mix(vec3(.66,.5,.3),vec3(.72,.57,.35),g2),dz);if(sz>.002){vec3 wt=mix(vec3(.3,.22,.15),vec3(.45,.35,.24),g2);wt=mix(wt,vec3(.66,.68,.73),smoothstep(.56,.76,n(p*1.7+3.)+(g2-.5)*.35)*.85);tc=mix(tc,wt,sz);}float cr=ck(p)*(1.-smoothstep(26.,70.,d)),ha=hlf(p,rv.r),hole=smoothstep(0.,.04,ha);vec3 ac=vec3(.33,.33,.34)*(.8+.5*g2)*(.8+.4*mix(.5,n(p*64.),1.-smoothstep(8.,30.,d)))*(.9+.2*n(p*26.))*(.9+.2*n(p*1.5))*(.86+.26*n(p*.35+5.));ac=mix(ac,vec3(.46,.45,.43),smoothstep(.6,.8,n(p*.9+3.))*.45);ac=mix(ac,vec3(.17,.17,.18),smoothstep(.62,.8,n(p*.5+19.))*.35);ac=mix(ac,vec3(.44,.43,.4),smoothstep(-.05,0.,ha)*(1.-hole)*.55);ac=mix(ac,vec3(.04,.04,.045),cr*.95*(1.-hole));float scv=sz*smoothstep(.32,.66,ns(p*.42+vec2(2.,8.)));vec3 snd=mix(vec3(.72,.62,.42),vec3(.84,.74,.52),g2),snv=mix(vec3(.82,.86,.93),vec3(.96,.98,1.),g2),grn=mix(mix(vec3(.16,.29,.075),vec3(.5,.46,.27),dz),vec3(.9,.94,1.),sz);ac=mix(ac,snv,scv*.95);ac=mix(ac,snd,dz*smoothstep(.4,.7,ns(p*.5+vec2(13.,3.)))*.65*(1.-hole)*(1.-cr*.7));vec3 dt=mix(vec3(.27,.19,.12),vec3(.4,.3,.19),g2)*(.85+.3*ns(p*9.));dt=mix(dt,snd*(.92+.12*ns(p*5.)),dz);dt=mix(dt,snv,sz);dt=mix(dt,grn,smoothstep(.4,.62,ns(p*2.6+9.))*.85*(1.-dz*.6)*(1.-sz*.5));dt=mix(dt,mix(vec3(.09,.07,.05),vec3(.5,.58,.72),sz),(1.-smoothstep(.02,.1,ha))*.55);ac=mix(ac,dt,hole);vec3 gv=mix(vec3(.33,.26,.18),vec3(.45,.37,.26),g2);gv=mix(gv,snd,dz);gv=mix(gv,snv,sz);gv=mix(gv,grn,smoothstep(.45,.7,ns(p*5.+2.))*.6*(1.-ra)*(1.-dz*.7)*(1.-sz*.7));vec3 rc=mix(gv,ac,ra);rdm=max(max(pa,rg*ra*(1.-scv)),tq*sz*.85);vec3 cc=mix(vec3(.5),vec3(.62,.62,.6),g2)*(.88+.2*n(p*.8));al=mix(al,tc,tq*.92);al=mix(al,rc,rg);al=mix(al,cc,pa);al=mix(al,rv.b>.5?vec3(.92,.74,.1):vec3(.9,.82,.5),mq*(.45+.55*smoothstep(.25,.6,n(p*2.7+7.)))*(1.-cr)*(1.-hole)*max(ra,pa));}"
  "float snc=sz*(1.-rdm),imk=smoothstep(.62,.92,sz*(1.-.5*sf)*(1.-rkm))*(1.-rdm);vec3 snb=vec3(1.);if(snc>.01&&d<130.){float aaK=1.-smoothstep(.15,.5,pw*2.3);float hs=ns(p*.31+vec2(3.,7.))*.6+ns(pq*.9+vec2(1.,5.))*.34+mix(.5,ns(p*2.3+vec2(6.,1.)),aaK)*.06;float Hh=(hs-.5)*.2,dep=0.;vec2 gd=vec2(0.);@DMF@dep*=imk;gd*=imk;vec3 sX=dFdx(wp),sY=dFdy(wp),R1=cross(sY,Nf),R2=cross(Nf,sX);float dtm=dot(sX,R1);vec3 Ns=normalize(abs(dtm)*Nf-sign(dtm)*(dFdx(Hh)*R1+dFdy(Hh)*R2));Ns=normalize(Ns+vec3(.1*gd.x,0.,.1*gd.y));vec3 Lb=normalize(vec3(sd.x,abs(sd.y)*.75+.28,sd.z));float rel=(max(dot(Ns,Lb),0.)+.5)/(max(dot(Nf,Lb),0.)+.5),bm=snc*(1.-smoothstep(60.,130.,d)),hol=1.-smoothstep(.3,.6,hs),dd=smoothstep(0.,1.,dep);snb=vec3(mix(1.,rel,bm*.5))*(1.-bm*(.15*dd+.04*hol))*mix(vec3(1.),vec3(.88,.93,1.04),bm*(dd*.5+.1*hol))*(1.+.06*bm);}"
  "float nt=1.-clamp(normalize(sd).y*4.+.6,0.,1.),shg=1.;if(ss>.5)shg=1.-(1.-shw(.004)*psh())*smoothstep(-.9,-.15,hh);c=al*(.84+.32*(mid*.4+fine*.6))*snb*lgt(Nl,ao,shg);if(hh<-.2){float yd=hh+.2,ca=abs(swn(p*.37+tm*.021)-swn(p*.35-tm*.017));c+=vec3(.22,.322,.24)*exp(-ca*34.)*mix(lit,.62,nt)*smoothstep(.02,.3,-yd);c=mix(c*mix(vec3(1.),vec3(.74,1.05,1.14),smoothstep(0.,.2,-yd)),vec3(.015,.42,.445)*(.6+.4*sv(sd.y))*mix(lit,.62,nt)*mix(vec3(1.),vec3(.55,.7,1.25),nt),1.-exp(yd*1.34));}}"
  "else{float nt=1.-clamp(normalize(sd).y*4.+.6,0.,1.);vec3 k=mix(lit,.62,nt)*mix(vec3(1.),vec3(.55,.7,1.25),nt);c=mix(vec3(.5,.4,.28)*k,vec3(.015,.42,.445)*(.6+.4*sv(sd.y))*k,1.-exp((wp.y+.2)*1.34));}}"   // deeper than 2.5 m: no sand, grass or rock to work out
  "else if(tx<2.5){vec2 aa=wp.xz;float dp=vc.r+wo;vec3 r3=rpw(aa)*(1.-smoothstep(8.5,11.,d)),s3=swellg(aa);float wv0=r3.x,sw0=s3.x;"   // the ocean of the "Дикий берег" project: normals from the swell texture and the wave grid, planar mirror, depth colour, foam
  "vec2 gd=-.04*s3.yz-.5*r3.yz;gd*=1.-.55*smoothstep(25.,120.,d);"
  "float am=smoothstep(3.,14.,vc.g),wfd=1.-smoothstep(32.,85.,d),ph1=dot(aa,vec2(.58,.4))-tm*2.2+1.5*sin(dot(aa,vec2(.053,-.089)));{float c2=cos(dot(aa,vec2(-.31,.96))-tm*2.6+1.5*sin(dot(aa,vec2(.097,.041)))),c3=cos(dot(aa,vec2(1.45,-.62))-tm*3.4);gd-=am*wfd*1.15*(.095*cos(ph1)*vec2(.58,.4)+.06*c2*vec2(-.31,.96)+.028*(1.-smoothstep(18.,55.,d))*c3*vec2(1.45,-.62));}" SURFN   // the swell: the same two waves that move the surface, plus a shorter one; then the surf
  "vec3 N=normalize(vec3(gd.x,.53,gd.y)),V=normalize(ey-wp),L=normalize(sd);float nt=1.-clamp(L.y*4.+.6,0.,1.),si=sv(L.y),fres=pow(1.-max(0.,dot(V,N)),3.),sh=1.;"
  "vec3 dl=mix(lit,.62,nt)*mix(vec3(1.),vec3(.55,.7,1.25),nt);"
  "vec3 R=reflect(-V,N),zen=fog*mix(vec3(.14,.2,.35),vec3(.3,.52,.89),1.-nt),skr=mix(fog*1.04,zen,smoothstep(0.,.6,abs(R.y)));{float m2=max(dot(R,normalize(sd)),0.),q2=m2*m2;q2*=q2;skr=mix(skr,vec3(1.,.5,.22),clamp(q2*tw*.85*exp(-abs(R.y)*2.2),0.,.9));skr=mix(skr,mix(vec3(1.,.42,.14),vec3(1.,.78,.42),pow(m2,12.)),clamp(tw*pow(m2,2.5)*exp(-max(R.y,0.)*1.5)*.8,0.,.85));}"   // the sky where the mirror picture has no ground (the sky is not drawn into it)
  "vec4 q4=mvp*vec4(wp,1.),mu=vec4(q4.xy/q4.w*.5+.5+N.xz*vec2(.022,.048),0.,0.),m1=mir(clamp(mu.xy,.002,.998)),m2=mir(clamp(mu.xy+vec2(.002,.007),.002,.998));float ma=m1.a+m2.a,ed=smoothstep(-.03,.02,min(min(mu.x,1.-mu.x),min(mu.y,1.-mu.y)));vec3 refl=mix(skr,(m1.rgb*m1.a+m2.rgb*m2.a)/max(ma,.001),.5*ma*ed);"
  "float deep=smoothstep(.03,2.9,dp);vec3 base=mix(vec3(.12,.79,.69),vec3(.012,.322,.37),deep)*(.54+.46*sh)*dl;base+=(vec3(.012,.065,.055)*am*wfd*max(0.,sin(ph1))+vec3(.03,.13,.11)*sq*sq*sf*smoothstep(.1,.6,dp))*dl;"
  "c=mix(base,refl,.15+.8*fres);"
  "vec3 Ls=L.y>0.?L:-L;float spc=max(dot(R,Ls),0.),slv=L.y>0.?si:.3*clamp(-L.y*3.,0.,1.);vec3 sgc=L.y>0.?mix(sc3(L.y),vec3(1.,.955,.8),smoothstep(.12,.55,L.y)):vec3(.7,.8,1.1);c+=sh*sgc*slv*(pow(spc,130.)*2.+pow(spc,13.)*.165);"
  "float wsl=length(r3.yz)*.25,wf=clamp(wsl*14.+abs(wv0)*.3,0.,1.),foam=0.;"
  "if(wf>.02||D<9.){vec2 fu=aa+dir*.35*sq;vec2 fv2=mat2(.8,.6,-.6,.8)*fu;float fo=swn(fu*.137+tm*.006)*.6+swn(fv2*.331-tm*.009)*.4,bub=swn(fv2.yx*.823+tm*.02)*.6+swn(fu*1.91-tm*.03)*.4;" SURFF "foam=max(foam,smoothstep(.59,.765,fo*.62+bub*.38+wf*.45)*wf);}"
  "float alp=clamp(.135+.72*deep+fres*.75,.16,.986);c=mix(c,vec3(.66,.91,.89)*dl,.3*(1.-smoothstep(0.,.5,dp)));c=mix(c,vec3(.957,1.,1.)*(.62+.38*sh)*dl,foam);a=mix(alp,1.,foam)*smoothstep(0.,.045,dp);}"
"else if(tx>10.5){vec4 q=texture2D(t0,vc.xy);if(q.a<.45)discard;vec3 L=normalize(sd);float nt=1.-clamp(L.y*4.+.6,0.,1.);c=q.rgb/max(q.a,.45);c=mix(c,vec3(.8,.84,.9),smoothstep(.25,.6,c.g*1.5+.25*ns(vc.xy*160.))*vsn*.75);c*=.46*mix(lit,.62,nt)*mix(vec3(1.),vec3(.55,.7,1.25),nt)*mix(1.,.7,nt)+.6*sv(L.y)*sc3(L.y)*vec3(1.,1.12,1.45);}"   // a distant tree: a picture of its model turned to the camera
"else if(tx>9.5){vec2 p=wp.xz;vec3 Nv=vec3(vc.r,0.,vc.g);Nv.y=sqrt(max(.01,1.-dot(Nv.xz,Nv.xz)));Nv=normalize(Nv);float bio=vc.b,sl=1.-Nv.y,big=ns(p*.07),mid=ns(p*.021);"   // the land beyond the near blocks: the same colours without the small detail
  "if(wp.y<-.12){vec3 V=normalize(ey-wp);float fr=pow(1.-max(V.y,0.),3.),nt=1.-clamp(normalize(sd).y*4.+.6,0.,1.);vec3 zen=fog*mix(vec3(.14,.2,.35),vec3(.3,.52,.89),1.-nt),skr=mix(fog*1.04,zen,smoothstep(0.,.6,V.y+.06));c=mix(vec3(.012,.31,.36)*mix(lit,.62,nt)*mix(vec3(1.),vec3(.55,.7,1.25),nt),skr,.15+.62*fr);}"
  "else{float dz=smoothstep(.2,.8,bio),sz=smoothstep(1.2,1.8,-bio),rkm=max(smoothstep(.12,.23,sl+(big-.5)*.07),smoothstep(42.,66.,wp.y+(big-.5)*24.)*smoothstep(.04,.11,sl)),sf=1.-smoothstep(.8,2.3,wp.y);"
  "vec3 al=mix(vec3(.17,.235,.068),vec3(.25,.27,.1),big*.7);al=mix(al,vec3(.08,.145,.04),smoothstep(.5,.8,n(p*.05+vec2(21.,5.)))*.7);al=mix(al,vec3(.4,.34,.17),smoothstep(.58,.82,n(p*.035+vec2(4.,17.)))*.6);al=mix(al,vec3(.33,.24,.15),smoothstep(.52,.7,n(p*.1+vec2(9.,2.))+sl)*.8);"
  "al=mix(al,vec3(.045,.085,.03)*(.7+.9*ns(p*.23)),vsn*(.55+.45*smoothstep(.3,.6,ns(p*.16+5.)))*(1.-sz*.55));al=mix(al,vec3(.64,.55,.41),sf);al=mix(al,vec3(.62,.49,.32),dz);al=mix(al,vec3(.57,.605,.665),sz*(1.-.55*vsn));al=mix(al,vec3(.3,.28,.25),clamp(wo,0.,1.)*.75);vec3 Nl=Nv;float ao=1.;"
  "if(rkm>.01){vec3 nr;float oc;vec3 rb=rkA(wp*vec3(.45),Nv,bio,nr,oc);al=mix(al,rb,rkm);Nl=normalize(mix(Nv,nr,rkm*.8));ao=mix(1.,oc,rkm);}float as=smoothstep(54.,72.,wp.y+(big-.5)*22.)*smoothstep(.6,.8,Nl.y)*(1.-dz);al=mix(al,vec3(.57,.61,.67),as);c=al*lgt(Nl,ao,1.);}}"
  "else if(tx>8.5){float ao=clamp(length(vc),0.,1.);vec3 N=normalize(vc),nr;float oc;vec3 al=rkA(wp,N,vsn,nr,oc);float dl=max(dot(N,normalize(sd)),0.),sh=1.;if(ss>.5)sh=shw(.0015+.004*(1.-dl))*psh();c=al*lgt(nr,(.25+.75*ao)*oc,sh*smoothstep(0.,.16,dot(N,normalize(sd))));}"   // the big rocks
  "else if(tx>7.5){c=vc*(.8+.4*n(wp.xz*4.));float nt=1.-clamp(normalize(sd).y*4.+.6,0.,1.);c*=mix(lit,.62,nt)*mix(vec3(1.),vec3(.55,.7,1.25),nt);if(ss>.5)c*=1.-(1.-shw1(.004))*.45*sv(sd.y);}"
  "else if(tx>5.5){c=vc;}"
  "else if(tx>3.5){vec2 q=(vc.xy-.5)*2.;float r=length(q);bool sn=vc.z<.5;float sw=max(-vc.z,0.);if(sn){float core=exp(-r*r*1500.),hz=clamp(exp(-r*6.)*.46+exp(-r*2.4)*.15,0.,1.),gl=exp(-r*22.)*.55+core*1.5;vec3 hc=mix(vec3(1.,.9,.7),vec3(1.,.6,.26),sw),gc=mix(vec3(1.,.97,.9),vec3(1.,.88,.55),sw);c=hc*hz+gc*gl;a=hz;}else{float dsk=1.-smoothstep(.04,.07,r),gw=clamp(exp(-r*7.)*.5+exp(-r*20.)*.5,0.,1.);c=mix(vec3(.72,.82,1.)*gw,vec3(.93,.95,1.),dsk)*.6;a=gw+dsk*(1.-gw);}}"
  "if(tx<1.5)c+=sc3(normalize(sd).y)*sv(normalize(sd).y)*vray()*@G@;"
  "if(tx<1.5||tx>7.5)c*=mix(vec3(1.),vec3(1.,.78,.58),tw*.8);"
  "if(tl>.001&&d<24.&&(tx<3.5||tx>7.5)){float q=length(wp-ey),l=dot(c,vec3(.25,.45,.3)),k=mix(1.-smoothstep(.2,.6,l),1.,1.-clamp(normalize(sd).y*4.+.6,0.,1.));vec3 g=(mix(c,vec3(l),.75)*vec3(7.,4.5,2.2)+vec3(.02,.01,.003));g/=1.+.95*g.r;c=mix(c,max(c*vec3(1.,.86,.3),g),min(1.,k*tl*(1.-smoothstep(6.,23.,q))*1.5/(1.+q*q*.05)));}if(tx<3.5||(tx>7.5&&tx<10.5))c=grd(c);float ff=(tx>3.5&&tx<7.5)?0.:fgf();gl_FragColor=vec4(mix(c,fgc(),ff),a);}";

EM_JS(void, shfail, (const char* s), { alert('Shader error:\n' + UTF8ToString(s)); });
static GLuint sh(GLenum t, const char* s) {
  GLuint o = glCreateShader(t); glShaderSource(o, 1, &s, 0); glCompileShader(o);
  GLint ok = 0; glGetShaderiv(o, GL_COMPILE_STATUS, &ok);
  if (!ok) { char log[600]; glGetShaderInfoLog(o, 600, 0, log); shfail(log); }
  return o;
}
// ---- shader variants: the same source with tx turned into a constant (one program per material), `discard` only where a material needs it ----
// Uniform values live here; a program gets a value when it is bound (only the ones that changed since it was bound last), so every
// variant always sees exactly the state the single program used to see.
enum { U_M, U_FOG, U_LIT, U_SD, U_EY, U_TM, U_LM, U_SM, U_SS, U_MM, U_GT, U_RM, U_RMO, U_INST, U_TW, U_PJ, U_GP, U_LSE, U_SN, U_HC, U_MK, U_MV, U_NR, U_LA, U_LS, U_LB, U_LN, U_TL, U_SLM, U_SMM, U_SINST, U_N };   // (the shadow program's own uniforms come last: ids >= U_SLM exist only there)
static const char* const UNAME[U_N] = {"m", "fog", "lit", "sd", "ey", "tm", "lm", "sm", "ss", "mm", "gt", "rm", "rmo", "inst", "tw", "pj[0]", "gp[0]", "lse", "wsn", "hcl", "mkp", "mvp", "nrc", "lam", "lsu", "lmo", "sdn", "tl", "lm", "mm", "inst"};
static const unsigned char UKIND[U_N] = {16, 3, 1, 3, 3, 1, 16, 0, 1, 16, 1, 0, 3, 1, 1, 4, 4, 3, 1, 3, 3, 16, 3, 3, 3, 3, 3, 1, 16, 16, 1};   // 16 mat4 | 4 array of 16 vec4 | 3 vec3 | 1 float | 0 int (sampler)
enum { V_T0, V_T1, V_T2, V_T3, V_T4, V_T6, V_T7, V_T8, V_T9, V_T10, V_T11, V_LEAF, V_SH, V_SHLEAF, V_N };   // V_T<n> = tx n | V_LEAF = tx 0 with the alpha test (leaf cards) | shadow casters without / with the alpha test
struct Prog { GLuint p; GLint loc[U_N]; unsigned dirty; };
static_assert(U_N <= 32, "dirty mask is 32 bits"); static const unsigned U_ALL = (1u << U_N) - 1;   // dirty bits only for the U_N real uniforms
static Prog PV[V_N]; static int curV = -1; static float uVal[U_N][64]; static float txU = 1;   // txU: the tx of the last flush / setU (the program the world was drawn with)
static void uPut(const Prog& P, int id) { GLint l = P.loc[id]; if (l < 0) return; const float* v = uVal[id];
  switch (UKIND[id]) { case 16: glUniformMatrix4fv(l, 1, 0, v); break; case 4: glUniform4fv(l, 16, v); break; case 3: glUniform3fv(l, 1, v); break; case 1: glUniform1f(l, v[0]); break; default: glUniform1i(l, (int)v[0]); } }
static void uSet(int id, const float* v, int n) {
  if (!memcmp(uVal[id], v, n*4)) return;   // same value: every program already has it or will get it when bound
  memcpy(uVal[id], v, n*4); for (int k = 0; k < V_N; k++) PV[k].dirty |= 1u << id;
  if (curV >= 0) { uPut(PV[curV], id); PV[curV].dirty &= ~(1u << id); }
}
static void uMat(int id, const float* m) { uSet(id, m, 16); }
static void uV3(int id, const float* v) { uSet(id, v, 3); }
static void uV3(int id, float a, float b, float c) { float v[3] = {a, b, c}; uSet(id, v, 3); }
static void uF(int id, float a) { uSet(id, &a, 1); }
static void useV(int k) { if (k == curV) return; Prog& P = PV[k]; glUseProgram(P.p); curV = k; unsigned d = P.dirty; P.dirty = 0; for (int id = 0; d && id < U_N; id++, d >>= 1) if (d & 1) uPut(P, id); }
static int txV(float t) { int i = (int)(t + .5f); return i <= 0 ? V_T0 : i == 1 ? V_T1 : i == 2 ? V_T2 : i == 3 ? V_T3 : i <= 5 ? V_T4 : i == 6 ? V_T6 : i == 7 ? V_T7 : i == 8 ? V_T8 : i == 9 ? V_T9 : i == 10 ? V_T10 : V_T11; }
static void liteLight(float lit) {   // the light quality levels: what depends only on the sun, the sky and the night is worked out here once instead of in every pixel (same formulas as lgt() of the shader)
  const float* S = uVal[U_SD]; float l = sqrtf(S[0]*S[0] + S[1]*S[1] + S[2]*S[2]) + 1e-6f, y = S[1]/l, tw = uVal[U_TW][0]; auto ss_ = [](float a, float b, float x) { float t = fminf(fmaxf((x - a)/(b - a), 0.f), 1.f); return t*t*(3.f - 2.f*t); };
  float nt = 1.f - fminf(fmaxf(y*4.f + .6f, 0.f), 1.f), sv = ss_(-.02f, .3f, y), w = ss_(.04f, .4f, y), k = (lit + (.62f - lit)*nt)*(1.f + .65f*tw*(1.f - nt)); static const float D[3] = {.86f, .96f, 1.17f}, T[3] = {1.02f, .98f, 1.f}, N[3] = {.5f, .64f, 1.05f}, A[3] = {1.f, .52f, .26f}, B[3] = {1.f, .87f, .63f};
  float a[3], b[3]; for (int i = 0; i < 3; i++) { float q = D[i] + (T[i] - D[i])*tw; a[i] = (q + (N[i] - q)*nt)*k; b[i] = sv*(A[i] + (B[i] - A[i])*w); }
  uV3(U_LA, a); uV3(U_LS, b); uV3(U_LB, nt, sv, (.6f + .4f*sv)*(lit + (.62f - lit)*nt)); uV3(U_LN, S[0]/l, y, S[2]/l);
}
static void useTx() { useV(txV(txU)); }   // back to the world program after another program (shadow, player model) was used
static string strRep(string s, const string& a, const string& b) { size_t i = s.find(a); if (i != string::npos) s.replace(i, a.size(), b); return s; }
static bool nzOn = false, dmOn = false, rpOn = false, rkOn = false; static GLuint rkTex = 0; static GLuint nzTex = 0, rpTex = 0;   // texture-based value noise (see NTEX)
// A program is made in two steps: mkProg only hands it to the graphics driver, mkDone waits for it and asks for its uniforms. In between the driver compiles on its own: at the start the world is worked out meanwhile.
static struct { bool on, shadow; GLuint v, f; } mkP[V_N];
static void mkProg(int k, const string& vs, const string& fs, bool shadow) {
  auto one = [](GLenum t, const char* s) { GLuint o = glCreateShader(t); glShaderSource(o, 1, &s, 0); glCompileShader(o); return o; };
  GLuint p = glCreateProgram(); mkP[k] = {true, shadow, one(GL_VERTEX_SHADER, vs.c_str()), one(GL_FRAGMENT_SHADER, fs.c_str())}; glAttachShader(p, mkP[k].v); glAttachShader(p, mkP[k].f);
  const char* an[6] = {"p", "c", "i0", "i1", "i2", "i3"}; for (int a = 0; a < 6; a++) glBindAttribLocation(p, a, an[a]); glLinkProgram(p); PV[k].p = p;
}
static void mkDone(int k) {
  if (!mkP[k].on) return; mkP[k].on = false; const bool shadow = mkP[k].shadow;
  Prog& P = PV[k]; const GLuint p = P.p; P.dirty = U_ALL; GLint ok = 0; glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) { char log[600] = "link"; for (GLuint o : {mkP[k].v, mkP[k].f}) { glGetShaderiv(o, GL_COMPILE_STATUS, &ok); if (!ok) { glGetShaderInfoLog(o, 600, 0, log); break; } } shfail(log); }
  for (int id = 0; id < U_N; id++) P.loc[id] = (shadow == (id >= U_SLM)) ? glGetUniformLocation(p, UNAME[id]) : -1;
  glUseProgram(p); curV = k; const char* tn[6] = {"t0", "t1", "t2", "t3", "t4", "t5"}; for (int t = 0; t < (shadow ? 4 : 6); t++) glUniform1i(glGetUniformLocation(p, tn[t]), 2 + t);
  if (!shadow && nzOn) glUniform1i(glGetUniformLocation(p, "nz"), 8);   // the noise texture lives on unit 8 for good
  if (!shadow && dmOn) glUniform1i(glGetUniformLocation(p, "dm"), 9);   // the snow imprints live on unit 9 for good
  if (!shadow && rpOn) { glUniform1i(glGetUniformLocation(p, "rp"), 10); glUniform1i(glGetUniformLocation(p, "mr"), 11); glUniform1i(glGetUniformLocation(p, "sw"), 12); }
  if (!shadow && rkOn) glUniform1i(glGetUniformLocation(p, "rkt"), 14);   // the wave grid (10), the mirror picture of the sea (11) and the swell texture (12) live on their units for good
  curV = -1;   // bound, but its uniforms are not uploaded yet: the next useV() binds it properly
}
static void tv(float x, float y, float z, float r, float g, float b) { vb.push_back({x, y, z, r, g, b}); }
// @@WORLD_BEGIN  (pure CPU code, no GL: seed, terrain, platforms, roads, trails, road mask, minimap)
static unsigned SD = 0;   // world seed, mixed into every vn() so that every seed gives a different island
static float vn(int x, int z) { unsigned h = x*374761393u + z*668265263u + SD; h = (h ^ (h >> 13))*1274126177u; return ((h ^ (h >> 16)) & 0xffff)/65535.f; }
static float pn(float x, float z) {
  int ix = (int)floorf(x), iz = (int)floorf(z); float fx = x-ix, fz = z-iz; fx = fx*fx*(3-2*fx); fz = fz*fz*(3-2*fz);
  return (vn(ix,iz)*(1-fx) + vn(ix+1,iz)*fx)*(1-fz) + (vn(ix,iz+1)*(1-fx) + vn(ix+1,iz+1)*fx)*fz;
}
static float MS = 1.4f, bioRot = 0.f, WE = 616.f;   // map scale (1 = the original island), biome rotation, half-size of the world
// The training ground (the server «Полигон» of the menu): a small flat island with a paved yard. Weapons, tools and animations are tried out here on the figures that stand and walk on it.
static bool POLY = false; static const float PLH = 5.f, PLCZ = 6.f, PLHX = 18.f, PLHZ = 32.f, PLZ0 = 30.f;   // its height, the middle and the half sizes of the yard, the firing line (the distances are counted from it, towards -z)
static float polR(float cu, float su) { return 80.f + 14.f*(pn(cu*2.1f + 5, su*2.1f + 5) - .5f) + 4.f*(pn(cu*7.f, su*7.f) - .5f); }   // the coast
static float polSst(float a, float b, float x) { float t = fminf(1.f, fmaxf(0.f, (x - a)/(b - a))); return t*t*(3.f - 2.f*t); }
static float polH(float x, float z) {
  float r = hypotf(x, z), dc = polR(r > .01f ? x/r : 1.f, r > .01f ? z/r : 0.f) - r, h = -1.f + (PLH + 1.f)*polSst(-2.f, 27.f, dc) + (pn(x*.06f + 3, z*.06f) - .5f)*.7f*polSst(16.f, 30.f, dc) + fminf(fmaxf(dc, -60.f), 0.f)*.06f;
  return h < -.2f ? -.2f + (h + .2f)*3.f : h;
}
// Biome weights: d = desert (0..1), w = winter (0..1). The two biomes have different shapes on purpose:
//  - the desert is a wide wedge with straight rays that opens outwards from an apex lying 85 units * map scale from the centre,
//  - the winter is a rounded, lobed patch (a snow cap) with a wobbly outline that sits near the coast on the opposite side of the island.
// They lie on opposite sides, so they can never touch and the middle of the island stays temperate.
// The wobble of the wedge's edges depends on the distance from its apex only (plus a slow sine of the angle, slope < 1): the angle coordinate always
// grows with the real angle, so every edge is one curve running outwards and the desert can never get islands of another biome inside it.
static float bnAt(float x, float z) {
  float th = atan2f(z, x)/6.2832f + .5f;
  float bn = th + bioRot + (pn(hypotf(x, z)*.0065f + 3.f, 7.7f) - .5f)*.16f + .03f*sinf(12.566f*th + 1.3f);
  return bn - floorf(bn);
}
static void bioParts(float x, float z, float& d, float& w) {
  if (POLY) { d = w = 0.f; return; }
  auto sm = [](float a, float b, float x) { float t=fminf(1.f,fmaxf(0.f,(x-a)/(b-a))); return t*t*(3.f-2.f*t); };
  float R0 = 85.f*MS, ad = (.23f - bioRot - .5f)*6.2832f, as = (.73f - bioRot - .5f)*6.2832f;
  float bd = bnAt(x - cosf(ad)*R0, z - sinf(ad)*R0);
  float dd = sm(.04f, .13f, bd) * (1.f - sm(.33f, .42f, bd));
  // winter patch: centre, size and number of lobes come from the seed; the outline is warped by low-frequency noise (curly, not straight)
  float k = bioRot*7.31f; k -= floorf(k);
  float RR = 300.f*MS, cd = RR*(.58f + .1f*k), cx = cosf(as)*cd, cz = sinf(as)*cd, Rb = RR*(.42f + .08f*(1.f - k));
  float qx = x + (pn(x*.0042f + 5.f, z*.0042f - 2.f) - .5f)*150.f, qz = z + (pn(x*.0042f - 8.f, z*.0042f + 4.f) - .5f)*150.f;
  float ex = qx - cx, ez = qz - cz, an = atan2f(ez, ex), lobe = 1.f + .2f*sinf(3.f*an + 6.2832f*k) + .1f*sinf(7.f*an + 11.f*k) + .06f*(pn(x*.012f + 1.f, z*.012f) - .5f)*2.f;
  float sn = 1.f - sm(.8f, 1.f, hypotf(ex, ez)/(Rb*lobe));
  float land = .72f + .28f*pn(x*.0028f + 17.f, z*.0028f - 9.f);
  w = sn;
  d = dd*land*(1.f - fminf(1.f, w*8.f));
}
// gameplay class (plants, rocks, audio): 0 temperate, 0..1 desert amount, 1.4 = ramp to the snow (ground half snow), 2 = snow
static float biomeAt(float x, float z) { float d, w; bioParts(x, z, d, w); return w > .9f ? 2.f : w > .6f ? 1.4f : d; }
static float bioW(float x, float z) { float d, w; bioParts(x, z, d, w); return w; }
static float biomeV(float x, float z) { float d, w; bioParts(x, z, d, w); return d - 2.f*w; }   // terrain vertex channel: > 0 desert, < 0 winter (never mixed)
static inline float sst(float a, float b, float x) { float t = fminf(1.f, fmaxf(0.f, (x - a)/(b - a))); return t*t*(3.f - 2.f*t); }
static inline float rdg(float v) { v = 1.f - fabsf(2.f*v - 1.f); return v*v; }   // ridged noise: sharp crest where the value noise crosses .5
// natural terrain, island radius ~330*MS. Pure function of (x,z) and the seed, so every chunk / lattice node agrees (no seams).
// Layers: irregular coast -> plains / hill regions -> carved lowland valleys -> separate mountain massifs (ridged, domain warped,
// varying height) cut by passes and gorges -> broken rock ledges and cliffs -> sea cliffs -> fine surface roughness.
static float cliffAt(float x, float z) { if (POLY) return 0.f; float ang = atan2f(z, x); return fminf(1.f, fmaxf(0.f, (pn(cosf(ang)*2.3f + 11, sinf(ang)*2.3f + 11) - .48f)*7.f)); }   // 0..1: how much of a sea cliff the coast has at this bearing (same field as hgtB)
// The cliffs and mountains of the island project (terrain.cpp): they are "mesas" - flat-topped blocks with steep walls and squarish, sheared footprints whose edge is wobbled by noise - laid
// over smooth relief noise (.44 m + .15 k + .7 n). Where they stand is unchanged: our massif masks say where the mountains are and how high, our rocky patches and sea cliffs where the outcrops are.
// The old ridge detail, stepped ledges, crag lumps, buttresses and the random shove per vertex are gone.
static inline float mesaH(float x, float z, float w, float d, float hh, float rough) {   // the project's mesa()
  x = fabsf(x/w); z = fabsf(z/d); float r = fmaxf(x, z) + .23f*(x + z - fmaxf(x, z)); return hh*sst(0.f, 1.f, (1.f - r + rough*.085f)*3.8f);
}
static float mesaField(float wx, float wz, float CS, float rough, float empty) {   // the highest of the blocks around (a jittered lattice of cells CS): 0 (between them) .. 1 (the tallest top)
  int ci = (int)floorf(wx/CS), cj = (int)floorf(wz/CS); float t = 0.f;
  for (int dj = -1; dj <= 1; dj++) for (int di = -1; di <= 1; di++) {
    int a = ci + di, b = cj + dj; if (vn(a*19 + 3, b*23 + 7) < empty) continue;
    float X = (a + .12f + .76f*vn(a*7 + 1, b*13 + 5))*CS, Z = (b + .12f + .76f*vn(a*11 + 5, b*3 + 9))*CS, W = (.35f + .4f*vn(a*5 + 2, b*17 + 1))*CS, D = (.35f + .4f*vn(a*13 + 6, b*7 + 2))*CS;
    float hh = .45f + .55f*vn(a*3 + 8, b*29 + 4), skew = (vn(a*31 + 2, b*5 + 6) - .5f)*.9f;
    if (hh > t) t = fmaxf(t, mesaH(wx - X + (wz - Z)*skew, wz - Z, W, D, hh, rough));
  }
  return t;
}
// The mountains, as in Rust: bent ridges with spurs and gullies (a ridged multifractal), broken by bands of cliffs with gentle grassy ledges between them. The big rocks of
// cliffCell() stand on the steep bands, so the faces are real rock and the ground between them can be walked.
static float massifH(float x, float z, float wx, float wz, float mt, float pass) {
  float amp = 48.f + 58.f*pn(x*.0042f + 70, z*.0042f), qx = wx + (pn(wx*.021f + 5, wz*.021f) - .5f)*34.f, qz = wz + (pn(wx*.021f, wz*.021f + 7) - .5f)*34.f;
  float s = 0.f, w = 1.f, f = .0085f, a = .5f, sp = 0.f;
  for (int o = 0; o < 5; o++) { float v = pn(qx*f + o*17.f, qz*f - o*9.f), r = 1.f - fabsf(2.f*v - 1.f); r *= r; if (o == 1 || o == 2) sp += r*(o == 1 ? .6f : .4f); r *= w; s += r*a; w = fminf(1.f, r*1.8f + .15f); f *= 2.13f; a *= .5f; }   // spurs grow on the ridges: the gullies stay smooth
  float m = mt*pass; m = fmaxf(0.f, m - 1.75f*(1.f - sp)*m*(1.f - m))*sst(.02f, .3f, m);   // the flanks are cut by gullies between the spurs, no even wall round the massif
  float e = amp*m*(.3f + .98f*s);
  float B = 13.f + 10.f*pn(x*.006f, z*.006f + 40), n1 = pn(x*.024f + 2, z*.024f - 8), n2 = pn(x*.085f, z*.085f + 3) - .5f, n3 = pn(x*.19f + 6, z*.19f) - .5f, no = n1*1.1f + n2*.36f + n3*.16f;   // the bands of cliffs run up and down, their edge has buttresses and notches
  float q = e/B + no, fq = floorf(q), t = q - fq, st = (fq + .34f*t + .66f*sst(.38f, .7f, t) - no)*B;
  e += (st - e)*sst(5.f, 16.f, e)*(.25f + .75f*sst(.3f, .6f, pn(x*.013f - 20, z*.013f + 6)));
  return e + sst(3.f, 12.f, e)*(n2*3.2f + n3*1.8f);
}
static float mtAt(float x, float z) {   // how much of a mountain massif this place is: 0 plain .. 1 mountain (the "mt" of hgtB)
  if (POLY) return 0.f;
  float ang = atan2f(z, x), cu = cosf(ang), su = sinf(ang), r = hypotf(x, z), dc = 330.f*MS*(.72f + .45f*pn(cu*1.7f + 5, su*1.7f + 5) + .1f*(pn(cu*7.f, su*7.f) - .5f)) - r, ux = .8f*x - .6f*z, uz = .6f*x + .8f*z;
  float wx = ux + (pn(x*.006f + 3, z*.006f) - .5f)*120.f + (pn(uz*.017f, ux*.017f + 3) - .5f)*30.f, wz = uz + (pn(x*.006f, z*.006f + 8) - .5f)*120.f + (pn(ux*.017f + 9, uz*.017f) - .5f)*30.f;
  return sst(.54f, .72f, pn(wx*.0022f + 17, wz*.0022f - 5)*.55f + pn(wz*.0031f - 3, wx*.0031f + 29)*.3f + pn(wx*.013f, wz*.013f + 21)*.15f)*sst(25.f, 110.f, dc)*sst(20.f, 80.f, r);
}
static float hgtB(float x, float z) {
  if (POLY) return polH(x, z);
  float ang = atan2f(z, x), cu = cosf(ang), su = sinf(ang), r = hypotf(x, z), cl = fminf(1.f, fmaxf(0.f, (pn(cu*2.3f + 11, su*2.3f + 11) - .48f)*7.f));   // cl: sea cliffs
 
  float rr = 330.f*MS*(.72f + .45f*pn(cu*1.7f + 5, su*1.7f + 5) + .1f*(pn(cu*7.f, su*7.f) - .5f)), dc = rr - r;
  if (dc <= 0.f) {   // the sea floor: more than half of the map, and nothing of what follows reaches it (the same numbers as the long way)
    float h = fmaxf(dc, -60.f)*.06f - 1.f; if (h < -1.f) h = -1.f - .3f*(1.f - expf(-(-1.f - h)/.3f)); return h < -.2f ? -.2f + (h + .2f)*3.f : h;
  }
  float coast = fminf(fmaxf(dc/33.f, 0.f), 1.f), inland = sst(25.f, 110.f, dc), centre = sst(20.f, 80.f, r);
  float ux = .8f*x - .6f*z, uz = .6f*x + .8f*z;   // rotated frame: the layers' value-noise lattices do not line up (no boxy shapes)
  float wx = ux + (pn(x*.006f + 3, z*.006f) - .5f)*120.f + (pn(uz*.017f, ux*.017f + 3) - .5f)*30.f, wz = uz + (pn(x*.006f, z*.006f + 8) - .5f)*120.f + (pn(ux*.017f + 9, uz*.017f) - .5f)*30.f;   // domain warp: bent ridges, no grid look
  float reg = pn(wx*.0022f + 17, wz*.0022f - 5)*.55f + pn(wz*.0031f - 3, wx*.0031f + 29)*.3f + pn(wx*.013f, wz*.013f + 21)*.15f;   // where the massifs are: a few big ranges (low frequency), not a mountain every 300 units
  float mt = sst(.54f, .72f, reg)*inland*centre;   // mountain massifs: a few separate ranges with wide plains between them (about a tenth of the land)
  {   // steep rock is shoved sideways, a different amount at every mesh vertex (the noise is finer than the 5 unit mesh): on a steep face that makes ribs, grooves and ledges 5..10 units tall, not one smooth plane
    float J = 0.f, Jc = 3.2f*cl*sst(4.f, 14.f, dc);
    if (J > .02f) { float jx = (pn(x*.23f + 2, z*.19f - 7) - .5f)*2.f*J, jz = (pn(x*.21f - 6, z*.27f + 3) - .5f)*2.f*J; x += jx; z += jz; wx += jx; wz += jz; }
    if (Jc > .02f) dc += (pn(x*.25f + 4, z*.23f) - .5f)*2.f*Jc;
  }
  float hil = sst(.3f, .72f, pn(x*.0045f - 9, z*.0045f + 13));                              // plains vs hill country
  float e = pn(x*.012f, z*.012f)*.55f + pn(x*.03f + 9, z*.03f)*.3f + pn(x*.07f, z*.07f + 4)*.15f;
  float h = (e - .32f)*(8.f + 20.f*hil)*coast + fminf(fmaxf(dc, -60.f), 120.f)*.06f - 1.f;
  // lowlands: long winding valleys pulled down towards a flat floor above the beach
  float vr = fabsf(pn(wx*.0065f + 31, wz*.0065f - 7) - .5f)*2.f, val = (1.f - sst(.03f, .22f, vr))*inland*(1.f - mt);
  float fl = 3.6f + 1.2f*pn(x*.02f, z*.02f + 30);
  if (h > fl) h += (fl - h)*val*.85f;
  float pv = fabsf(pn(wx*.0047f - 40, wz*.0047f + 40) - .5f)*2.f, pv2 = fabsf(pn(x*.0061f + 13, z*.0061f - 27) - .5f)*2.f;
  float pass = .02f + .98f*sst(.1f, .52f, pv)*sst(.08f, .42f, pv2);   // two crossing networks of passes / gorges
  // mountains: ridged multifractal, each massif with its own height; passes and gorges cut through them
  float nn = pn(x*.013f, z*.013f) - .5f, nm = pn(x*.053f + 4, z*.053f) - .5f, nk = pn(x*.17f, z*.17f + 6) - .5f, rough = nn*.6f + nm + .44f*nk;   // the project's three noises
  if (mt > 0.f) h += massifH(x, z, wx, wz, mt, pass);
  // the outcrops of the rocky hill patches and along the sea cliffs: the project's small cliffs (flat tops, steep walls)
  float rk = pass*(1.f - val)*fminf(1.f, sst(.6f, .76f, pn(x*.017f + 3, z*.017f))*(.3f + .7f*hil));
  float ow = fminf(1.f, rk + cl*sst(8.f, 20.f, dc)*(1.f - sst(45.f, 90.f, dc)));
  if (h > 3.5f && ow > 0.f) {
    float t = mesaField(ux + nm*6.f, uz + nk*4.f, 27.f, rough, .22f);
    h += ((t*7.f - 2.f) + (nm*.44f + nk*.15f + nn*.7f)*2.2f)*ow*sst(3.5f, 8.f, h);
  }
  if (cl > 0.f) {   // the wall: ragged edge, one lower ledge, then a steep face up to the plateau (6 units wide instead of the old 18 unit ramp)
    float top = 9.f + 12.f*pn(x*.012f, z*.012f + 7) + (pn(x*.035f + 4, z*.035f) - .5f)*8.f + (pn(x*.09f, z*.09f + 2) - .5f)*3.5f;
    float d2 = dc + (pn(x*.07f + 5, z*.07f) - .5f)*9.f + (pn(x*.17f, z*.17f + 3) - .5f)*3.f, wall = fmaxf(sst(6.f, 9.5f, d2)*.34f, sst(11.f, 17.f, d2));
    h = fmaxf(h, h + (top - h)*cl*wall*(1.f - sst(45.f, 90.f, dc)));
    h += (rdg(pn(x*.15f + 9, z*.15f - 4))*.6f + rdg(pn(x*.31f - 5, z*.31f + 8))*.4f - .35f)*4.f*cl*sst(5.f, 11.f, d2)*(1.f - sst(16.f, 24.f, d2));   // broken, knobbly face: the wall is not one planar sheet
  }
  h += ((pn(x*.075f + 1, z*.075f) - .5f)*1.1f + (pn(x*.095f, z*.095f + 5) - .5f)*(.45f + 1.2f*rk))*sst(2.5f, 6.f, h);   // surface roughness
  {   // no ponds: away from the shore the ground never dips down to the water, so the only water is the sea. The floor rises from the sea bed over the beach to dry land
    float fl = -1.f + 1.15f*sst(4.f, 12.f, dc) + 1.85f*sst(12.f, 50.f, dc);
    if (h < fl) h = fl - .3f*(1.f - expf(-(fl - h)/.3f));
  }
  if (h < -.2f) h = -.2f + (h + .2f)*3.f;
  return h;
}
static const float AC = 2.5f; static int AN = 0; static float AO = 0.f;   // terrain adaptation lattice (roads / platforms level the ground), stored sparsely in 16x16 node blocks
struct ABlock { float w[256], wh[256]; unsigned short gen[256]; };   // weight, weight*height, id of the polyline that wrote the node
static vector<ABlock*> aTab; static int ABN = 0; static unsigned short aGen = 0;
static void adjInit(int an) { for (size_t i = 0; i < aTab.size(); i++) delete aTab[i]; AN = an; ABN = (an >> 4) + 1; aTab.assign((size_t)ABN*ABN, (ABlock*)0); }
static inline ABlock* adjBlk(int i, int j, bool make) {
  ABlock*& b = aTab[(size_t)(j >> 4)*ABN + (i >> 4)];
  if (!b && make) { b = new ABlock(); memset(b->w, 0, sizeof b->w); memset(b->wh, 0, sizeof b->wh); memset(b->gen, 0, sizeof b->gen); }
  return b;
}
static void adjAt(float x, float z, float& w, float& wh) {
  w = wh = 0.f; if (!AN) return;
  float fx = (x - AO)/AC, fz = (z - AO)/AC; int ix = (int)floorf(fx), iz = (int)floorf(fz);
  if (ix < 0 || iz < 0 || ix >= AN - 1 || iz >= AN - 1) return;
  float u = fx - ix, v = fz - iz, a[4] = {0, 0, 0, 0}, b[4] = {0, 0, 0, 0}; bool any = false;
  for (int k = 0; k < 4; k++) { int i = ix + (k & 1), j = iz + (k >> 1); const ABlock* B = aTab[(size_t)(j >> 4)*ABN + (i >> 4)]; if (B) { int q = (j & 15)*16 + (i & 15); a[k] = B->w[q]; b[k] = B->wh[q]; any = true; } }
  if (!any) return;
  w = (a[0]*(1 - u) + a[1]*u)*(1 - v) + (a[2]*(1 - u) + a[3]*u)*v;
  wh = (b[0]*(1 - u) + b[1]*u)*(1 - v) + (b[2]*(1 - u) + b[3]*u)*v;
}
static inline float hgtAdj(float h, float x, float z) { float w, wh; adjAt(x, z, w, wh); if (w > 1e-4f) h += (wh/w - h)*fminf(w, 1.f); return h; }
static float hgt(float x, float z) { return hgtAdj(hgtB(x, z), x, z); }   // terrain height = natural terrain, levelled under roads, trails and platforms
// The ridged noise of the mountains sometimes puts up a wall one or two mesh cells thick and 10..30 units tall (a "sheet of paper" on a summit). hgtRow() works out the heights of a square of
// lattice points without them: whatever a disc of 10 units across does not fit under (a grey-scale opening) may stand out by 3 units at most. Cliffs, plateaus and broad ridges keep their shape.
static const int TRB = 4;   // border that the opening needs
static void hgtTrim(const float* A, int n, float* out, int m) {   // A: n x n natural heights, out: the m x m ones in the middle (n = m + 2*TRB)
  static vector<float> E; E.assign((size_t)n*n, 0.f); static const int OF[21][2] = {{0,0},{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1},{2,0},{-2,0},{0,2},{0,-2},{2,1},{2,-1},{-2,1},{-2,-1},{1,2},{-1,2},{1,-2},{-1,-2}};
  for (int j = 2; j < n - 2; j++) for (int i = 2; i < n - 2; i++) { const float* a = A + j*n + i; float v = a[0]; for (int k = 1; k < 21; k++) v = fminf(v, a[OF[k][1]*n + OF[k][0]]); E[j*n + i] = v; }
  for (int j = 0; j < m; j++) for (int i = 0; i < m; i++) { int c = (j + TRB)*n + i + TRB; const float* e = E.data() + c; float v = e[0], h = A[c]; for (int k = 1; k < 21; k++) v = fmaxf(v, e[OF[k][1]*n + OF[k][0]]);
    float d = h - v; if (d > 1.5f) { float k = v + 1.5f + 1.5f*(1.f - expf(-(d - 1.5f)*.5f)); h += (k - h)*sst(7.f, 12.f, h); } out[j*m + i] = h; }
}
static bool finAt(float x, float z, float h) {   // is this point on such a thin wall? (it is lower on both sides)
  for (int k = 0; k < 4; k++) { float a = k*.7854f, dx = cosf(a)*6.f, dz = sinf(a)*6.f; if (h > fmaxf(hgtB(x + dx, z + dz), hgtB(x - dx, z - dz)) + 3.5f) return true; } return false;
}
// ---- terrain cache: heights, normals, biome and water quads of every 80x80 unit block are computed once and shared by the mesh, physics, nodes and grass ----
static const int TCN = 32, TCV = TCN + 1, TCB = 5, TCM = TCN - 1; static const float TCS = 2.5f;   // 32x32 cells of 2.5 units per block (TCB / TCM: shift and mask cell -> block)
struct TChunk { int cx, cz; unsigned vbo, wvbo, nvbo; bool up, wup, nup; int wn, nn; float y0, y1; float h[TCV*TCV]; V v[TCV*TCV]; vector<V> wv, nv; unsigned hvbo; int hn; };   // hvbo / hn: the block with the opening cut out (-1: not built)
static unordered_map<long long, TChunk*> tcm; static vector<TChunk*> tcPool; static TChunk* tcLast = 0;
static inline long long ckey(int a, int b) { return ((long long)a << 32) ^ (long long)(unsigned)b; }
// How far out at sea a point is: the distance from the water line of its bearing (worked out once for every 4 units of the coast). The surf rolls along it: smooth, whatever the sea bed looks like.
static vector<float> rwT; static float coastR(float cu, float su) { if (POLY) return polR(cu, su); return 330.f*MS*(.72f + .45f*pn(cu*1.7f + 5, su*1.7f + 5) + .1f*(pn(cu*7.f, su*7.f) - .5f)); }   // the radius of the island, as in hgtB
static float rwBin(int i) { float& w = rwT[i]; if (w > 0.f) return w; float a = i*6.2831853f/rwT.size(), cu = cosf(a), su = sinf(a), R = coastR(cu, su), dc = 13.f, h0 = 1e9f; while (dc > -8.f) { float h = hgtB(cu*(R - dc), su*(R - dc)); if (h < -.2f) { dc += 1.5f*(h0 > 99.f ? 0.f : (-.2f - h)/(h0 - h)); break; } h0 = h; dc -= 1.5f; } return w = R - dc; }
static float seaD(float x, float z) { if (rwT.empty()) rwT.assign((int)(330.f*MS*6.2831853f/4.f) + 1, 0.f); int n = (int)rwT.size(); float f = atan2f(z, x)/6.2831853f*n; f -= floorf(f/n)*n; int i = (int)f; f -= i; i %= n; f = f*f*(3.f - 2.f*f); float a = rwBin(i), b = rwBin((i + 1) % n); return fminf(fmaxf(hypotf(x, z) - a - (b - a)*f, -8.f), 60.f); }
static void tcFine(vector<V>& out, int cx, int cz, int i, int j, float a, float b, float d, float e) {   // one sea cell as 2x2 sub-quads; depth = water level minus the height of the rendered terrain triangle (same split as meshH), so the water meets the sand exactly
  static const int Q[6][2] = {{0,0},{1,0},{1,1},{0,0},{1,1},{0,1}};
  float sh[3][3], sd[3][3]; for (int sj = 0; sj < 3; sj++) for (int si = 0; si < 3; si++) { float u = si*.5f, v = sj*.5f;
    sh[sj][si] = -.2f - (u >= v ? a + (b - a)*u + (e - b)*v : a + (e - d)*u + (d - a)*v); sd[sj][si] = seaD((cx*TCN + i + u)*TCS, (cz*TCN + j + v)*TCS); }
  for (int sj = 0; sj < 2; sj++) for (int si = 0; si < 2; si++) for (int k = 0; k < 6; k++) { int ii = si + Q[k][0], jj = sj + Q[k][1];
    V t = {(cx*TCN + i)*TCS + ii*TCS*.5f, -.2f, (cz*TCN + j)*TCS + jj*TCS*.5f, sh[jj][ii], sd[jj][ii], 0}; out.push_back(t); }
}
static const int TGW = TCV + 2, TBW = TGW + 2*TRB;
struct TcJob { int cx, cz, st; bool on; float hi, N[TBW*TBW]; }; static TcJob tcj = {0, 0, 0, false, 0.f, {0}};   // the block the streaming is working on: a row of heights per call
static bool tcRow(TcJob& J) {   // one more row; true when all heights are there. First the block itself, then (only where the ground is high enough for thin walls) the border around it
  if (J.st == TGW && J.hi <= 7.f) return true; if (J.st >= TGW + TBW) return true;
  bool in = J.st < TGW; int j = in ? J.st + TRB : J.st - TGW; J.st++;
  for (int i = in ? TRB : 0; i < (in ? TBW - TRB : TBW); i++) { if (!in && j >= TRB && j < TBW - TRB && i >= TRB && i < TBW - TRB) continue; float h = hgtB((J.cx*TCN + i - 1 - TRB)*TCS, (J.cz*TCN + j - 1 - TRB)*TCS); J.N[j*TBW + i] = h; if (in) J.hi = fmaxf(J.hi, h); }
  return false;
}
static TChunk* tcMake(int cx, int cz) {
  static TcJob own; TcJob& J = tcj.on && tcj.cx == cx && tcj.cz == cz ? tcj : own; if (&J == &own) { J.cx = cx; J.cz = cz; J.st = 0; J.hi = -1e9f; } else tcj.on = false; while (!tcRow(J)) {}
  TChunk* c; if (!tcPool.empty()) { c = tcPool.back(); tcPool.pop_back(); } else { c = new TChunk(); c->vbo = c->wvbo = c->nvbo = 0; }
  c->cx = cx; c->cz = cz; c->hn = -1; c->up = c->wup = c->nup = false; c->wv.clear(); c->nv.clear(); c->nn = 0; float y0 = 1e9f, y1 = -1e9f;
  static float G[TGW*TGW]; const int GW = TGW;   // the heights with a border of one cell: the normals come from the neighbours (one height per vertex instead of five)
  if (J.hi > 7.f) hgtTrim(J.N, TBW, G, GW); else for (int j = 0; j < GW; j++) for (int i = 0; i < GW; i++) G[j*GW + i] = J.N[(j + TRB)*TBW + i + TRB];
  for (int j = 0; j < GW; j++) for (int i = 0; i < GW; i++) G[j*GW + i] = hgtAdj(G[j*GW + i], (cx*TCN + i - 1)*TCS, (cz*TCN + j - 1)*TCS);
  for (int j = 0; j < TCV; j++) for (int i = 0; i < TCV; i++) {
    float x = (cx*TCN + i)*TCS, z = (cz*TCN + j)*TCS; const float* g = G + (j + 1)*GW + i + 1; float h = g[0];
    float dx = g[-1] - g[1], dz = g[-GW] - g[GW], l = sqrtf(dx*dx + 4.f*TCS*TCS + dz*dz);
    c->h[j*TCV + i] = h; V t = {x, h, z, dx/l, dz/l, biomeV(x, z)}; c->v[j*TCV + i] = t;   // red, green: x and z of the normal (y is what is left of 1)
    y0 = fminf(y0, h); y1 = fmaxf(y1, h);
  }
  for (int j = 0; j < TCN; j += 2) for (int i = 0; i < TCN; i += 2) {   // the sea: 5 unit squares far from the shore, 1.25 unit ones along it
    float lo = 1e9f, hi = -1e9f; for (int b = 0; b < 3; b++) for (int a = 0; a < 3; a++) { float h = c->h[(j + b)*TCV + i + a]; lo = fminf(lo, h); hi = fmaxf(hi, h); }
    if (lo > .5f) continue;
    static const int Q[6][2] = {{0,0},{1,0},{1,1},{0,0},{1,1},{0,1}};
    if (hi < -1.2f) { for (int k = 0; k < 6; k++) { int ii = i + Q[k][0]*2, jj = j + Q[k][1]*2; V t = {(cx*TCN + ii)*TCS, -.2f, (cz*TCN + jj)*TCS, -.2f - c->h[jj*TCV + ii], seaD((cx*TCN + ii)*TCS, (cz*TCN + jj)*TCS), 0}; c->wv.push_back(t); } continue; }
    for (int q = 0; q < 4; q++) { int ii = i + (q & 1), jj = j + (q >> 1); const float* H = c->h + jj*TCV + ii; float a = H[0], b = H[1], d = H[TCV], e = H[TCV + 1];
      if (fminf(fminf(a, b), fminf(d, e)) <= .5f) tcFine(c->wv, cx, cz, ii, jj, a, b, d, e); }   // shore cells
  }
  c->wn = (int)c->wv.size(); if (c->wn) y0 = fminf(y0, -.2f);
  c->y0 = y0; c->y1 = y1; return c;
}
static TChunk* tcGet(int cx, int cz) {   // find or build (the last hit is remembered: physics and node placement ask for the same block again and again)
  if (tcLast && tcLast->cx == cx && tcLast->cz == cz) return tcLast;
  long long k = ckey(cx, cz); auto it = tcm.find(k); if (it != tcm.end()) return tcLast = it->second;
  TChunk* c = tcMake(cx, cz); tcm[k] = c; return tcLast = c;
}
static float meshH(float x, float z, float* slope = 0) {   // height of the rendered terrain triangle at (x,z), read from the cache
  float fx = x/TCS, fz = z/TCS; int gx = (int)floorf(fx), gz = (int)floorf(fz); float u = fx - gx, v = fz - gz;
  const float* H = tcGet(gx >> TCB, gz >> TCB)->h + (gz & TCM)*TCV + (gx & TCM);
  float h00 = H[0], h10 = H[1], h01 = H[TCV], h11 = H[TCV + 1], h, sx, sz;
  if (u >= v) { h = h00 + (h10 - h00)*u + (h11 - h10)*v; sx = (h10 - h00)/TCS; sz = (h11 - h10)/TCS; }
  else { h = h00 + (h11 - h01)*u + (h01 - h00)*v; sx = (h11 - h01)/TCS; sz = (h01 - h00)/TCS; }
  if (slope) *slope = sqrtf(sx*sx + sz*sz);
  return h;
}

// ===================== procedural world: platforms, roads, trails (pure CPU, no GL) =====================
struct Poly { int type; vector<float> x, z, h, s; };   // type 0 = road, 1 = trail; points every ~2 units
// Platform = placeholder for a future monument (RT): centre x,z, rotation yaw, half sizes hx,hz, ground height h. Roads lead to its centre, trees keep off it.
// Later a real RT can simply be placed on every entry of plats[] (platProps() draws the placeholder pole / flag / bollards).
struct Plat { float x, z, yaw, hx, hz, h; int mon; };   // mon: 0 = placeholder pole, k = monument model k (MONL[k - 1] in index.html)
struct Cfg { double seed; float size; int plat, loops, trails; bool poly = false; };
static vector<Poly> polys; static vector<Plat> plats;
// ---- tunables (the seed, map size and the number of platforms / roads / trails come from the menu in index.html) ----
// RHW/RSH: half width of the asphalt / of the gravel shoulder.  THW/TSH: the same for a trail.  PHX/PHZ: half size of a platform (24 x 18 units).
static const float RHW = 3.8f, RSH = 2.f, THW = .8f, TSH = .8f, PHX = 12.f, PHZ = 9.f;
static const float RMINH = 3.4f, TMINH = 3.f;          // roads / trails never go lower than this (the beach sand ends here)
static float spX = 0, spZ = 0, spYaw = 0;              // spawn point (next to a road)
static struct { int nPlat, nRoad, nTrail, unlinked; float roadLen, trailLen; } WS;
// Monument models: kind m (1-based in Plat::mon) sits on a platform instead of the placeholder pole; the platform gets the half size of the model's yard.
static const int NMON = 3;   // warehouse, gas station, sphere (the order of MONL in index.html)
static const float MON_HX[NMON] = {17.f, 29.f, 74.f}, MON_HZ[NMON] = {14.f, 25.f, 34.f};
// Where a way ends, in the model's own axes: the warehouse's gates are in its two end walls (x = +-14: the edge of the concrete apron in front of them),
// the sphere's entrance is at the southern edge of its foundation; the gas station is not the end of a trail at all: a road runs along its forecourt.
static const float WH_GATE = 14.f, SPH_GX = 12.4f, SPH_GZ = 34.f;
static const float ST_RZ = 27.3f, ST_RX = 46.f;   // the road past the station: its centre line in the model's axes (the pavement meets the two drive-ins), and how far the straight stretch reaches to each side
static const int MON_ORDER[4] = {2, 1, 0, 0};   // which platforms get what: the big ones first (they need a flat site of their own), then two warehouses
static unsigned gsd = 1;
static float grnd() { gsd ^= gsd << 13; gsd ^= gsd >> 17; gsd ^= gsd << 5; return (gsd & 0xffffff)/16777216.f; }
static float sstep(float a, float b, float x) { float t = fminf(fmaxf((x - a)/(b - a), 0.f), 1.f); return t*t*(3.f - 2.f*t); }
static float segD(float x, float z, float x0, float z0, float x1, float z1, float* tt = 0) {   // distance point -> segment
  float dx = x1 - x0, dz = z1 - z0, l2 = dx*dx + dz*dz, t = l2 > 1e-8f ? ((x - x0)*dx + (z - z0)*dz)/l2 : 0.f; t = fminf(fmaxf(t, 0.f), 1.f);
  if (tt) *tt = t; return hypotf(x - (x0 + dx*t), z - (z0 + dz*t));
}
static float rectSdf(const Plat& p, float x, float z) {   // signed distance to the platform rectangle (negative inside)
  float c = cosf(p.yaw), s = sinf(p.yaw), dx = x - p.x, dz = z - p.z, lx = dx*c - dz*s, lz = dx*s + dz*c, qx = fabsf(lx) - p.hx, qz = fabsf(lz) - p.hz;
  return hypotf(fmaxf(qx, 0.f), fmaxf(qz, 0.f)) + fminf(fmaxf(qx, qz), 0.f);
}
// ---- terrain adaptation: flatten the ground under roads and platforms ----
static void adjPut(int i, int j, float w, float ht) {
  ABlock* B = adjBlk(i, j, true); int q = (j & 15)*16 + (i & 15);
  float wo = B->w[q], ho = wo > 1e-5f ? B->wh[q]/wo : ht, a = wo*wo, b = w*w, hn = a + b > 1e-9f ? (a*ho + b*ht)/(a + b) : ht, wn = fmaxf(wo, w);
  B->w[q] = wn; B->wh[q] = wn*hn; B->gen[q] = aGen;
}
static void stampSeg(float x0, float z0, float h0, float x1, float z1, float h1, float core, float blend, float wmax, bool lockOld) {   // lockOld: nodes that an older polyline / platform already levelled completely are left alone
  float R = core + blend;
  int i0 = max(0, (int)floorf((fminf(x0, x1) - R - AO)/AC)), i1 = min(AN - 1, (int)ceilf((fmaxf(x0, x1) + R - AO)/AC));
  int j0 = max(0, (int)floorf((fminf(z0, z1) - R - AO)/AC)), j1 = min(AN - 1, (int)ceilf((fmaxf(z0, z1) + R - AO)/AC));
  for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) {
    if (lockOld) { const ABlock* B = adjBlk(i, j, false); if (B) { int q = (j & 15)*16 + (i & 15); if (B->w[q] >= .999f && B->gen[q] != aGen) continue; } }
    float t, d = segD(AO + i*AC, AO + j*AC, x0, z0, x1, z1, &t); if (d >= R) continue;
    adjPut(i, j, wmax*(1.f - sstep(core, R, d)), h0 + (h1 - h0)*t);
  }
}
static void stampPlat(const Plat& p, float core, float blend) {
  float R = hypotf(p.hx, p.hz) + core + blend;
  int i0 = max(0, (int)floorf((p.x - R - AO)/AC)), i1 = min(AN - 1, (int)ceilf((p.x + R - AO)/AC)), j0 = max(0, (int)floorf((p.z - R - AO)/AC)), j1 = min(AN - 1, (int)ceilf((p.z + R - AO)/AC));
  for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) {
    float d = rectSdf(p, AO + i*AC, AO + j*AC) - core; adjPut(i, j, 1.f - sstep(0.f, blend, fmaxf(d, 0.f)), p.h);
  }
}
// ---- keep-clear map (trees / rocks stay off roads and platforms), sparse 32x32 cell blocks ----
static const float CC = 2.f; static int CN = 0, CBN = 0; static vector<unsigned char*> cTab;
static void clrInit(int cn) { for (size_t i = 0; i < cTab.size(); i++) delete[] cTab[i]; CN = cn; CBN = (cn >> 5) + 1; cTab.assign((size_t)CBN*CBN, (unsigned char*)0); }
static inline void clrSet(int i, int j) { unsigned char*& b = cTab[(size_t)(j >> 5)*CBN + (i >> 5)]; if (!b) { b = new unsigned char[1024]; memset(b, 0, 1024); } b[(j & 31)*32 + (i & 31)] = 1; }
static void clrSeg(float x0, float z0, float x1, float z1, float r) {
  int i0 = max(0, (int)floorf((fminf(x0, x1) - r + WE)/CC)), i1 = min(CN - 1, (int)floorf((fmaxf(x0, x1) + r + WE)/CC));
  int j0 = max(0, (int)floorf((fminf(z0, z1) - r + WE)/CC)), j1 = min(CN - 1, (int)floorf((fmaxf(z0, z1) + r + WE)/CC));
  for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) if (segD(-WE + (i + .5f)*CC, -WE + (j + .5f)*CC, x0, z0, x1, z1) <= r) clrSet(i, j);
}
static void clrPlat(const Plat& p, float m) {
  float R = hypotf(p.hx, p.hz) + m + 2.f;
  int i0 = max(0, (int)floorf((p.x - R + WE)/CC)), i1 = min(CN - 1, (int)floorf((p.x + R + WE)/CC)), j0 = max(0, (int)floorf((p.z - R + WE)/CC)), j1 = min(CN - 1, (int)floorf((p.z + R + WE)/CC));
  for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) if (rectSdf(p, -WE + (i + .5f)*CC, -WE + (j + .5f)*CC) <= m) clrSet(i, j);
}
static bool blockedAt(float x, float z) {
  if (!CN) return false; int i = (int)floorf((x + WE)/CC), j = (int)floorf((z + WE)/CC);
  if (i < 0 || j < 0 || i >= CN || j >= CN) return false;
  const unsigned char* b = cTab[(size_t)(j >> 5)*CBN + (i >> 5)]; return b && b[(j & 31)*32 + (i & 31)];
}
// ---- route-finding grid ----
static const float GC = 4.f; static int GN = 0; static float GO = 0.f;
static vector<float> gH, gS, gNz, gRd, gTd; static vector<unsigned char> gOk, gPl;   // gOk bits: 1 road, 2 trail, 4 relaxed road; gPl = platform id + 1
static int cellAt(float x, float z) { int i = (int)floorf((x - GO)/GC), j = (int)floorf((z - GO)/GC); i = min(max(i, 0), GN - 1); j = min(max(j, 0), GN - 1); return j*GN + i; }
static float sampG(const vector<float>& g, float x, float z) {   // bilinear sample of a per-cell field
  float fx = (x - GO)/GC - .5f, fz = (z - GO)/GC - .5f; int i = (int)floorf(fx), j = (int)floorf(fz); float u = fx - i, v = fz - j;
  int i1 = min(max(i + 1, 0), GN - 1), j1 = min(max(j + 1, 0), GN - 1); i = min(max(i, 0), GN - 1); j = min(max(j, 0), GN - 1);
  return (g[j*GN + i]*(1 - u) + g[j*GN + i1]*u)*(1 - v) + (g[j1*GN + i]*(1 - u) + g[j1*GN + i1]*u)*v;
}
static float mulAt(int c, int cls, int pa, int pb) {   // cost multiplier of a cell for a route class (0 road, 1 trail, 2 relaxed road); < 0 = impassable
  if (!(gOk[c] & (cls == 0 ? 1 : cls == 1 ? 2 : 4))) return -1.f;
  unsigned char pl = gPl[c]; bool foreign = pl && pl != pa + 1 && pl != pb + 1; if (foreign && (cls == 1 || plats[pl - 1].mon)) return -1.f;   // trails keep out of platforms; roads keep out of a monument (it is the end of its own trail)
  float s = gS[c], m = (1.f + 5.f*s*s)*(1.f + .5f*gNz[c])*(foreign ? .9f : 1.f), dr = gRd[c], dt = gTd[c];                 // roads simply drive through a platform that is in the way
  if (cls != 1) { if (dr < 2.8f) m *= .3f; else if (dr < 16.f) m *= 1.f + 2.4f*(1.f - (dr - 2.8f)/13.2f); }          // merge into roads, don't run beside them
  else {
    if (dr < 2.8f) m *= .5f; else if (dr < 12.f) m *= 1.f + 1.6f*(1.f - (dr - 2.8f)/9.2f);
    if (dt < 2.4f) m *= .4f; else if (dt < 8.f) m *= 1.f + 1.f*(1.f - (dt - 2.4f)/5.6f);
  }
  return m;
}
static bool astar(int s, int t, int cls, int pa, int pb, vector<int>& out) {   // 16-neighbour A* (knight moves keep the paths from looking grid-like)
  static vector<float> G; static vector<int> P; static vector<unsigned char> C;
  struct Q { float f; int c; bool operator<(const Q& o) const { return f > o.f; } };
  static const int D[16][2] = {{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1},{2,1},{2,-1},{-2,1},{-2,-1},{1,2},{-1,2},{1,-2},{-1,-2}};
  int N = GN*GN, tx = t % GN, tz = t / GN, guard = 0; G.assign(N, 1e30f); P.assign(N, -1); C.assign(N, 0);
  priority_queue<Q> pq; G[s] = 0.f; pq.push({0.f, s});
  while (!pq.empty()) {
    Q q = pq.top(); pq.pop(); int c = q.c; if (C[c]) continue; C[c] = 1; if (c == t) break; if (++guard > 3000000) break;
    int ci = c % GN, cj = c / GN; float mc = mulAt(c, cls, pa, pb); if (mc < 0.f) mc = 1.f;
    for (int k = 0; k < 16; k++) {
      int dx = D[k][0], dz = D[k][1], ni = ci + dx, nj = cj + dz; if (ni < 0 || nj < 0 || ni >= GN || nj >= GN) continue;
      int n2 = nj*GN + ni; if (C[n2]) continue;
      float mn = mulAt(n2, cls, pa, pb); if (mn < 0.f) continue;
      int ax = dx < 0 ? -dx : dx, az = dz < 0 ? -dz : dz; bool pass = true;   // no corner cutting through blocked cells
      if (ax == 1 && az == 1) pass = mulAt(cj*GN + ni, cls, pa, pb) >= 0.f && mulAt(nj*GN + ci, cls, pa, pb) >= 0.f;
      else if (ax == 2) { int sx = dx > 0 ? 1 : -1; pass = mulAt(cj*GN + ci + sx, cls, pa, pb) >= 0.f && mulAt(nj*GN + ci + sx, cls, pa, pb) >= 0.f; }
      else if (az == 2) { int sz = dz > 0 ? 1 : -1; pass = mulAt((cj + sz)*GN + ci, cls, pa, pb) >= 0.f && mulAt((cj + sz)*GN + ni, cls, pa, pb) >= 0.f; }
      if (!pass) continue;
      float len = sqrtf((float)(dx*dx + dz*dz))*GC, dh = fabsf(gH[n2] - gH[c])/len, ng = G[c] + len*.5f*(mc + mn)*(1.f + 14.f*dh*dh);
      if (ng < G[n2]) { G[n2] = ng; P[n2] = c; pq.push({ng + .55f*hypotf((float)(ni - tx), (float)(nj - tz))*GC, n2}); }
    }
  }
  if (!C[t]) return false;
  out.clear(); for (int c = t; c >= 0; c = P[c]) out.push_back(c); reverse(out.begin(), out.end()); return true;
}
static void chaikin(vector<float>& X, vector<float>& Z) {   // corner cutting, end points stay fixed
  vector<float> nx, nz; nx.push_back(X[0]); nz.push_back(Z[0]);
  for (size_t i = 0; i + 1 < X.size(); i++) {
    nx.push_back(.75f*X[i] + .25f*X[i+1]); nz.push_back(.75f*Z[i] + .25f*Z[i+1]);
    nx.push_back(.25f*X[i] + .75f*X[i+1]); nz.push_back(.25f*Z[i] + .75f*Z[i+1]);
  }
  nx.push_back(X.back()); nz.push_back(Z.back()); X.swap(nx); Z.swap(nz);
}
static void resample(vector<float>& X, vector<float>& Z, float sp) {   // uniform spacing along the polyline
  vector<float> nx, nz; nx.push_back(X[0]); nz.push_back(Z[0]); float carry = 0.f;
  for (size_t i = 0; i + 1 < X.size(); i++) {
    float ax = X[i], az = Z[i], bx = X[i+1], bz = Z[i+1], len = hypotf(bx - ax, bz - az); if (len < 1e-5f) continue;
    float d = sp - carry;
    while (d <= len) { float t = d/len; nx.push_back(ax + (bx - ax)*t); nz.push_back(az + (bz - az)*t); d += sp; }
    carry = len - (d - sp);
  }
  if (hypotf(nx.back() - X.back(), nz.back() - Z.back()) > .4f) { nx.push_back(X.back()); nz.push_back(Z.back()); } else { nx.back() = X.back(); nz.back() = Z.back(); }
  X.swap(nx); Z.swap(nz);
}
static void profile(Poly& P) {   // height of the road surface along the route: smooth, limited grade, limited cut / fill
  int n = (int)P.x.size(); bool road = P.type == 0; vector<float> hb(n), h(n); vector<char> pin(n, 0);
  for (int i = 0; i < n; i++) { float w, wh; adjAt(P.x[i], P.z[i], w, wh); hb[i] = hgt(P.x[i], P.z[i]); pin[i] = w > .65f; }   // pinned: already on a platform / another road
  h = hb; float cut = road ? 2.4f : 1.f, minH = road ? RMINH : TMINH, grade = road ? .22f : .4f;
  for (int it = 0; it < 90; it++) for (int i = 1; i + 1 < n; i++) if (!pin[i]) {
    h[i] += ((h[i-1] + h[i+1])*.5f - h[i])*.5f; h[i] = fmaxf(fminf(fmaxf(h[i], hb[i] - cut), hb[i] + cut), minH);
  }
  vector<float> lim(n, grade);   // per-segment grade limit; between two pinned points it is raised just enough to make the join feasible
  for (int a = 0, i = 1; i < n; i++) if (pin[i] || i == n - 1) {
    if (pin[a] && pin[i] && i > a + 1) { float g = 1.15f*fabsf(h[i] - h[a])/fmaxf(P.s[i] - P.s[a], 1.f); if (g > grade) for (int k = a + 1; k <= i; k++) lim[k] = g; }
    a = i;
  }
  for (int pass = 0; pass < 3; pass++) {
    for (int i = 1; i < n; i++) if (!pin[i]) { float l = lim[i]*hypotf(P.x[i] - P.x[i-1], P.z[i] - P.z[i-1]); h[i] = fminf(fmaxf(h[i], h[i-1] - l), h[i-1] + l); }
    for (int i = n - 2; i >= 0; i--) if (!pin[i]) { float l = lim[i+1]*hypotf(P.x[i+1] - P.x[i], P.z[i+1] - P.z[i]); h[i] = fminf(fmaxf(h[i], h[i+1] - l), h[i+1] + l); }
  }
  P.h = h;
}
static void finalizePoly(Poly& P) {   // arc length, height profile, flatten the terrain, keep-clear, distance fields
  int n = (int)P.x.size(); if (n < 2) return;
  P.s.assign(n, 0.f); for (int i = 1; i < n; i++) P.s[i] = P.s[i-1] + hypotf(P.x[i] - P.x[i-1], P.z[i] - P.z[i-1]);
  profile(P);
  bool road = P.type == 0; float core = road ? RHW + RSH + 2.4f : THW + 1.f, blend = road ? 9.f : 4.5f, wmax = road ? 1.f : .6f, kc = road ? RHW + RSH + 1.f : 1.8f, dr = road ? 18.f : 9.f;
  vector<float>& DF = road ? gRd : gTd; aGen = (unsigned short)(aGen + 1); if (!aGen) aGen = 1;   // every polyline gets its own id (platforms use 0)
  for (int i = 0; i + 1 < n; i++) {
    float x0 = P.x[i], z0 = P.z[i], x1 = P.x[i+1], z1 = P.z[i+1];
    stampSeg(x0, z0, P.h[i], x1, z1, P.h[i+1], core, blend, wmax, true); clrSeg(x0, z0, x1, z1, kc);
    int i0 = max(0, (int)floorf((fminf(x0, x1) - dr - GO)/GC)), i1 = min(GN - 1, (int)floorf((fmaxf(x0, x1) + dr - GO)/GC)), j0 = max(0, (int)floorf((fminf(z0, z1) - dr - GO)/GC)), j1 = min(GN - 1, (int)floorf((fmaxf(z0, z1) + dr - GO)/GC));
    for (int j = j0; j <= j1; j++) for (int ii = i0; ii <= i1; ii++) { float d = segD(GO + (ii + .5f)*GC, GO + (j + .5f)*GC, x0, z0, x1, z1); if (d < DF[j*GN + ii]) DF[j*GN + ii] = d; }
  }
  polys.push_back(P);
}
static float addSections(vector<float>& X, vector<float>& Z, int type) {   // keep only the parts that are not on an existing road / trail
  int n = (int)X.size(); vector<char> on(n); float added = 0.f;
  for (int i = 0; i < n; i++) { float dr = sampG(gRd, X[i], Z[i]); on[i] = type == 0 ? dr < 2.8f : (dr < 2.8f || sampG(gTd, X[i], Z[i]) < 2.4f); }
  int i = 0;
  while (i < n) {
    if (on[i]) { i++; continue; }
    int a = i; while (i < n && !on[i]) i++; int b = i - 1, s0 = a > 0 ? a - 1 : a, s1 = b + 1 < n ? b + 1 : b; float len = 0.f;
    for (int k = s0; k < s1; k++) len += hypotf(X[k+1] - X[k], Z[k+1] - Z[k]);
    if (len < 6.f) continue;
    Poly P; P.type = type; for (int k = s0; k <= s1; k++) { P.x.push_back(X[k]); P.z.push_back(Z[k]); }
    finalizePoly(P); added += len;
  }
  return added;
}
static float route(float x0, float z0, float x1, float z1, int cls, int pa, int pb, int type, const float* tail = 0) {   // returns new length, or -1 if there is no way; tail: one more straight piece after the end (the way into an entrance)
  int s = cellAt(x0, z0), t = cellAt(x1, z1); vector<int> path; if (!astar(s, t, cls, pa, pb, path)) return -1.f;
  vector<float> X, Z; X.push_back(x0); Z.push_back(z0);
  for (size_t k = 1; k + 1 < path.size(); k++) { X.push_back(GO + (path[k] % GN + .5f)*GC); Z.push_back(GO + (path[k]/GN + .5f)*GC); }
  X.push_back(x1); Z.push_back(z1);
  if (tail) { X.push_back(tail[0]); Z.push_back(tail[1]); }
  for (int k = 0; k < 3; k++) chaikin(X, Z);
  resample(X, Z, 2.f);
  for (int it = 0; it < 6; it++) for (size_t k = 1; k + 1 < X.size(); k++) { X[k] = (X[k-1] + 2*X[k] + X[k+1])*.25f; Z[k] = (Z[k-1] + 2*Z[k] + Z[k+1])*.25f; }
  return addSections(X, Z, type);
}
// ---- platforms ----
static bool siteOk(float x, float z, float& hm, float& rg) {
  float mn = 1e9f, mx = -1e9f, sum = 0.f;
  for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) { float h = hgtB(x + i*9.f, z + j*9.f); if (h < 4.2f) return false; mn = fminf(mn, h); mx = fmaxf(mx, h); sum += h; }
  hm = sum/25.f; rg = mx - mn; return mx <= 45.f && rg <= 6.f;
}
static bool monSite(const Plat& p, float& mean, float& range) {   // is the natural ground under this yard dry all over? -> its mean height and how uneven it is
  float c = cosf(p.yaw), s = sinf(p.yaw), mn = 1e9f, mx = -1e9f, sum = 0.f; int ni = (int)ceilf(p.hx/5.5f), nj = (int)ceilf(p.hz/5.5f), n = 0;
  for (int i = 0; i <= ni; i++) for (int j = 0; j <= nj; j++) {
    float lx = p.hx*(2.f*i/ni - 1.f), lz = p.hz*(2.f*j/nj - 1.f), x = p.x + lx*c + lz*s, z = p.z - lx*s + lz*c;
    if (fabsf(x) > WE*.96f || fabsf(z) > WE*.96f) return false;
    float h = hgtB(x, z); if (h < 3.3f) return false; mn = fminf(mn, h); mx = fmaxf(mx, h); sum += h; n++;
  }
  mean = sum/n; range = mx - mn; return true;
}
static void placePlats(int N) {   // best-candidate sampling: every new platform goes as far as possible from the others
  plats.clear(); if (N <= 0) return;
  int land = 0; for (size_t i = 0; i < gH.size(); i++) if (gH[i] >= 4.f) land++;
  float minD = N > 1 ? .6f*sqrtf((float)land*GC*GC/N) : 0.f;
  for (int k = 0; k < N; k++) for (int relax = 0; relax < 6; relax++) {
    float bs = -1e9f, bx = 0, bz = 0, bh = 0; bool found = false;
    for (int tr = 0; tr < 80; tr++) {
      float x = (grnd()*2 - 1)*WE*.9f, z = (grnd()*2 - 1)*WE*.9f, hm, rg; if (!siteOk(x, z, hm, rg)) continue;
      float dmin = 1e9f; for (size_t q = 0; q < plats.size(); q++) dmin = fminf(dmin, hypotf(plats[q].x - x, plats[q].z - z));
      if (dmin < minD*(1.f - .17f*relax)) continue;
      float sc = fminf(dmin, 900.f) - 6.f*rg; if (sc > bs) { bs = sc; bx = x; bz = z; bh = hm; found = true; }
    }
    if (found) { Plat p = {bx, bz, grnd()*6.2832f, PHX, PHZ, bh}; plats.push_back(p); break; }
  }
}
static void makeTrails(int T) {   // trails start at any point of any road, on either side, and wander off over the land
  float tot = 0.f; for (size_t k = 0; k < polys.size(); k++) if (polys[k].type == 0) tot += polys[k].s.back();
  if (tot < 20.f) return;
  for (int k = 0; k < T; k++) for (int at = 0; at < 10; at++) {
    float r = grnd()*tot, acc = 0.f; int pi = -1;
    for (size_t q = 0; q < polys.size(); q++) if (polys[q].type == 0) { acc += polys[q].s.back(); pi = (int)q; if (r <= acc) break; }
    if (pi < 0) return;
    int n = (int)polys[pi].x.size(); if (n < 8) continue;
    int i = 3 + (int)(grnd()*(n - 6)); float sx = polys[pi].x[i], sz = polys[pi].z[i], tx = 0, tz = 0; bool ok = false;
    for (int q = 0; q < 24 && !ok; q++) {
      float a = grnd()*6.2832f, d = 60.f + grnd()*190.f; tx = sx + cosf(a)*d; tz = sz + sinf(a)*d;
      if (fabsf(tx) > WE*.95f || fabsf(tz) > WE*.95f) continue;
      int c = cellAt(tx, tz); if (!(gOk[c] & 2) || gPl[c] || gRd[c] < 22.f || gTd[c] < 12.f) continue; ok = true;
    }
    if (!ok) continue;
    if (route(sx, sz, tx, tz, 1, -1, -1, 1) > 25.f) break;
  }
}
// ---- spawn: only on the beach, never in the winter biome (cold is coming later). Points are found on the finished map, so they follow every seed ----
struct SpawnPt { float x, z, yaw; };
static vector<SpawnPt> spawns; static int spLast = -1;
EM_JS(void, spClear, (), { window.SPL = []; });
EM_JS(void, spDbg, (int a, int b, int c, int d), { window.SPD = [a, b, c, d]; });
EM_JS(void, spPush, (float x, float z, float h, float w, int lakes), { window.SPL.push([x, z, h, w, lakes]); });
static int lakeCells() {   // water cells that are not connected to the sea (must stay 0)
  int N = GN*GN; vector<unsigned char> sea(N, 0); vector<int> st; static const int D[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
  for (int i = 0; i < GN; i++) for (int e = 0; e < 4; e++) { int c = e == 0 ? i : e == 1 ? (GN - 1)*GN + i : e == 2 ? i*GN : i*GN + GN - 1; if (gH[c] < -.2f && !sea[c]) { sea[c] = 1; st.push_back(c); } }
  while (!st.empty()) { int c = st.back(); st.pop_back(); int ci = c % GN, cj = c/GN; for (int k = 0; k < 4; k++) { int ni = ci + D[k][0], nj = cj + D[k][1]; if (ni < 0 || nj < 0 || ni >= GN || nj >= GN) continue; int n = nj*GN + ni; if (!sea[n] && gH[n] < -.2f) { sea[n] = 1; st.push_back(n); } } }
  int lk = 0; for (int c = 0; c < N; c++) if (gH[c] < -.2f && !sea[c]) lk++;
  return lk;
}
static bool beachOk(float x, float z, float hMin, float hMax, float gMax, const vector<unsigned char>* reach) {   // sand, gentle, no road / platform, not winter, the sea close by, open ground around, a walkable way to the roads
  float h = sampG(gH, x, z); if (h < hMin || h > hMax || sampG(gS, x, z) > gMax) return false;
  if (bioW(x, z) > .02f) return false;
  int c = cellAt(x, z); if (gOk[c] || gPl[c] || (reach && !(*reach)[c])) return false;
  for (int k = 0; k < 8; k++) for (float d = 6.f; d <= 11.f; d += 5.f) { float xx = x + cosf(k*.7854f)*d, zz = z + sinf(k*.7854f)*d; if (sampG(gH, xx, zz) > -.2f && sampG(gS, xx, zz) > .6f) return false; }   // no cliff wall right next to the spawn
  for (int k = 0; k < 8; k++) { float a = k*.7854f; for (float d = 8.f; d <= 28.f; d += 10.f) if (sampG(gH, x + cosf(a)*d, z + sinf(a)*d) < -.2f) return true; }
  return false;
}
static float openYaw(float x, float z) {   // look along the longest stretch of open ground, preferably towards the middle of the island
  float cd = atan2f(-z, -x), best = -1e9f, ba = cd;
  for (int k = 0; k < 16; k++) {
    float a = k*.3927f, L = 0.f;
    for (float d = 4.f; d <= 48.f; d += 4.f) { float xx = x + cosf(a)*d, zz = z + sinf(a)*d; if (sampG(gH, xx, zz) < -.2f || sampG(gS, xx, zz) > .5f) break; L = d; }
    float da = fabsf(remainderf(a - cd, 6.2832f)), sc = L - 14.f*da; if (sc > best) { best = sc; ba = a; }
  }
  return atan2f(-cosf(ba), -sinf(ba));
}
static void nextSpawn() {   // a random point of the set, never the same one twice in a row
  int n = (int)spawns.size(); if (!n) return;
  int k = n == 1 ? 0 : (int)((long long)emscripten_get_now() % n); if (n > 1 && k == spLast) k = (k + 1) % n;
  spLast = k; spX = spawns[k].x; spZ = spawns[k].z; spYaw = spawns[k].yaw;
}
static bool roadSpawn() {   // fallback when the island has no usable beach: next to the road that is closest to the centre, looking at it
  float bd = 1e30f; int bp = -1, bi = 0;
  for (size_t q = 0; q < polys.size(); q++) if (polys[q].type == 0) for (int i = 4; i + 4 < (int)polys[q].x.size(); i += 2) { float d = hypotf(polys[q].x[i], polys[q].z[i]); if (d < bd) { bd = d; bp = (int)q; bi = i; } }
  if (bp >= 0) {
    const Poly& P = polys[bp]; float tx = P.x[bi + 2] - P.x[bi - 2], tz = P.z[bi + 2] - P.z[bi - 2], l = hypotf(tx, tz) + 1e-6f; tx /= l; tz /= l;
    for (int sg = 1; sg >= -1; sg -= 2) {
      float sx = P.x[bi] - tz*sg*7.f, sz = P.z[bi] + tx*sg*7.f;
      if (hgt(sx, sz) >= 3.f && bioW(sx, sz) <= .02f) { spawns.push_back({sx, sz, atan2f(-(P.x[bi] - sx), -(P.z[bi] - sz))}); return true; }
    }
  }
  for (float r = 0; r < WE; r += 8.f) for (int k = 0; k < 16; k++) { float a = k*.3927f, x = cosf(a)*r, z = sinf(a)*r; if (hgt(x, z) >= 3.5f && bioW(x, z) <= .02f) { spawns.push_back({x, z, 0.f}); return true; } }
  spawns.push_back({0.f, 0.f, 0.f}); return false;
}
static void pickSpawn() {
  spawns.clear(); spLast = -1;
  if (POLY) { spawns.push_back({0.f, PLZ0 + 5.5f, 0.f}); spClear(); spPush(0.f, PLZ0 + 5.5f, PLH, 0.f, 0); nextSpawn(); return; }
  vector<SpawnPt> cand;
  vector<unsigned char> reach(GN*GN, 0); vector<int> st;   // ground that can be walked from the roads / platforms (not cut off by cliffs or the sea)
  for (int c = 0; c < GN*GN; c++) if ((gOk[c] & 3) || gPl[c]) { reach[c] = 1; st.push_back(c); }
  bool useReach = !st.empty();
  while (!st.empty()) { int c = st.back(); st.pop_back(); int ci = c % GN, cj = c/GN; static const int D[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    for (int k = 0; k < 4; k++) { int ni = ci + D[k][0], nj = cj + D[k][1]; if (ni < 0 || nj < 0 || ni >= GN || nj >= GN) continue; int n = nj*GN + ni; if (!reach[n] && gH[n] > -.2f && gS[n] < 1.f) { reach[n] = 1; st.push_back(n); } } }
  const float SEP = 55.f*MS; const size_t MAXP = 12; int nc[2] = {0, 0};   // spread around the coast, as many as the beaches allow (up to 12)
  for (int pass = 0; pass < 2 && spawns.size() < 6; pass++) {   // 1st pass: real sand (the terrain shader is sandy below ~1 m) | 2nd pass (only when that gave too few): any gentle low shore
    float hMin = pass ? .2f : .3f, hMax = pass ? 1.5f : 1.f, gMax = pass ? .45f : .28f;
    cand.clear(); for (int j = 2; j < GN - 2; j++) for (int i = 2; i < GN - 2; i++) { float x = GO + (i + .5f)*GC, z = GO + (j + .5f)*GC; if (beachOk(x, z, hMin, hMax, gMax, useReach ? &reach : 0)) cand.push_back({x, z, 0.f}); }
    nc[pass] = (int)cand.size();
    unsigned r = SD | 1u;
    for (size_t i = cand.size(); i > 1; i--) { r = r*1664525u + 1013904223u; size_t k = (r >> 8) % i; swap(cand[i - 1], cand[k]); }
    for (size_t i = 0; i < cand.size() && spawns.size() < MAXP; i++) {
      bool far = true; for (size_t k = 0; k < spawns.size(); k++) if (hypotf(cand[i].x - spawns[k].x, cand[i].z - spawns[k].z) < SEP) { far = false; break; }
      if (far) spawns.push_back({cand[i].x, cand[i].z, openYaw(cand[i].x, cand[i].z)});
    }
  }
  { int rc = 0; for (size_t c = 0; c < reach.size(); c++) rc += reach[c]; spDbg(nc[0], nc[1], rc, GN*GN); }
  if (spawns.empty()) roadSpawn();
  int lk = lakeCells(); spClear(); for (size_t i = 0; i < spawns.size(); i++) spPush(spawns[i].x, spawns[i].z, sampG(gH, spawns[i].x, spawns[i].z), bioW(spawns[i].x, spawns[i].z), lk);
  nextSpawn();
}
static void genWorld(const Cfg& c) {
  unsigned sd = (unsigned)c.seed; SD = sd*2654435761u + 0x9E3779B9u; SD ^= SD >> 15; SD *= 2246822519u; SD ^= SD >> 13;
  gsd = SD | 1u; POLY = c.poly; rwT.clear(); MS = POLY ? .36f : fminf(fmaxf(c.size, .6f), 8.f); WE = 440.f*MS; bioRot = ((SD >> 5) & 0xffff)/65536.f;
  polys.clear(); plats.clear(); WS.nPlat = WS.nRoad = WS.nTrail = WS.unlinked = 0; WS.roadLen = WS.trailLen = 0.f;
  aGen = 0; adjInit((int)ceilf(2*WE/AC) + 3); AO = -WE - AC;
  clrInit((int)ceilf(2*WE/CC) + 1);
  GN = (int)ceilf(2*WE/GC); GO = -WE; int NC = GN*GN;
  gH.assign(NC, 0.f); gS.assign(NC, 0.f); gNz.assign(NC, 0.f); gRd.assign(NC, 1e9f); gTd.assign(NC, 1e9f); gOk.assign(NC, 0); gPl.assign(NC, 0);
  for (int j = 0; j < GN; j++) for (int i = 0; i < GN; i++) { float x = GO + (i + .5f)*GC, z = GO + (j + .5f)*GC; gH[j*GN + i] = hgtB(x, z); gNz[j*GN + i] = pn(x*.02f + 7.f, z*.02f + 3.f); }
  for (int j = 0; j < GN; j++) for (int i = 0; i < GN; i++) {
    int i0 = max(i - 1, 0), i1 = min(i + 1, GN - 1), j0 = max(j - 1, 0), j1 = min(j + 1, GN - 1);
    gS[j*GN + i] = hypotf((gH[j*GN + i1] - gH[j*GN + i0])/((i1 - i0)*GC), (gH[j1*GN + i] - gH[j0*GN + i])/((j1 - j0)*GC));
  }
  {
    vector<unsigned char> rl(NC), tr(NC), r1(NC);
    for (int c2 = 0; c2 < NC; c2++) { r1[c2] = gH[c2] >= RMINH && gS[c2] <= .42f; rl[c2] = gH[c2] >= RMINH - .3f && gS[c2] <= .6f; tr[c2] = gH[c2] >= TMINH && gS[c2] <= .7f; }
    auto erode = [&](int R, int i, int j) { for (int dj = -R; dj <= R; dj++) for (int di = -R; di <= R; di++) { int ii = i + di, jj = j + dj; if (ii < 0 || jj < 0 || ii >= GN || jj >= GN || !rl[jj*GN + ii]) return false; } return true; };
    for (int j = 0; j < GN; j++) for (int i = 0; i < GN; i++) {
      int c2 = j*GN + i; unsigned char f = 0;
      if (r1[c2] && erode(2, i, j)) f |= 1;     // roads keep 8+ units away from the beach and from steep ground
      if (tr[c2]) f |= 2;
      if (rl[c2] && erode(1, i, j)) f |= 4;
      gOk[c2] = f;
    }
  }
  placePlats(POLY ? 0 : min(max(c.plat, 0), 40)); if (POLY) plats.push_back({0.f, PLCZ, 0.f, PLHX, PLHZ, PLH, 0});
  vector<float> blendK(plats.size(), 14.f);
  {   // the monuments. The warehouse keeps its platform and turns its gates (its long axis) to the nearest other one. The station and the sphere are much bigger:
      // of many places on the island they take the flattest dry one that is clear of the other platforms, their entrance turned to the nearest platform
    int n = (int)plats.size(), k = 0;
    auto nearest = [&](int skip, float x, float z, float& bx, float& bz) { float bd = 1e30f; for (int j = 0; j < n; j++) if (j != skip) { float dx = plats[j].x - x, dz = plats[j].z - z, d = dx*dx + dz*dz; if (d < bd) { bd = d; bx = dx; bz = dz; } } return bd < 1e29f ? sqrtf(bd) : -1.f; };
    for (int o = 0; o < 4 && k < n && !POLY; o++) {
      int m = MON_ORDER[o]; Plat& p = plats[k];
      if (m == 0) { p.mon = 1; p.hx = MON_HX[0]; p.hz = MON_HZ[0]; float bx = 1.f, bz = 0.f; if (nearest(k, p.x, p.z, bx, bz) >= 0.f) p.yaw = atan2f(-bz, bx); k++; continue; }
      Plat best = p; float bs = -1e30f, br = 0.f;
      vector<int> ord; for (int j = 4; j < n; j++) ord.push_back(j);   // the platforms that stay ordinary: the roads run between them
      for (int need = 1; need >= 0 && bs < -1e29f; need--)   // the station first looks for a place BETWEEN two of them, so that its road goes on to both sides
      for (int tr = 0; tr < 700; tr++) {
        Plat c = p; c.x = (grnd()*2 - 1)*WE*.82f; c.z = (grnd()*2 - 1)*WE*.82f; c.hx = MON_HX[m]; c.hz = MON_HZ[m]; c.mon = m + 1;
        float bx = 0.f, bz = 1.f, dn = nearest(k, c.x, c.z, bx, bz); c.yaw = atan2f(bx, bz); float between = 0.f;
        if (m == 1 && ord.size() > 1) {
          vector<pair<float, int> > nb; for (int j : ord) nb.push_back(make_pair(hypotf(plats[j].x - c.x, plats[j].z - c.z), j)); sort(nb.begin(), nb.end());
          float bb = -1e9f, dx = 1.f, dz = 0.f;
          for (size_t a = 0; a < nb.size() && a < 7; a++) for (size_t b = a + 1; b < nb.size() && b < 7; b++) {
            float ax = (plats[nb[a].second].x - c.x)/fmaxf(nb[a].first, 1.f), az = (plats[nb[a].second].z - c.z)/fmaxf(nb[a].first, 1.f);
            float ex = (plats[nb[b].second].x - c.x)/fmaxf(nb[b].first, 1.f), ez = (plats[nb[b].second].z - c.z)/fmaxf(nb[b].first, 1.f);
            float opp = -(ax*ex + az*ez), sc = opp - (nb[a].first + nb[b].first)/2500.f;
            if (sc > bb) { bb = sc; float l = fmaxf(hypotf(ex - ax, ez - az), 1e-3f); dx = (ex - ax)/l; dz = (ez - az)/l; between = opp; }
          }
          c.yaw = atan2f(-dz, dx); if (sinf(c.yaw)*bx + cosf(c.yaw)*bz < 0.f) c.yaw += 3.14159265f;   // the road lies along the line between them, the forecourt faces the nearer side
          if (need && between < .45f) continue;
        }
        bool free = true; for (int j = 0; j < n && free; j++) if (j != k) { const Plat& q = plats[j]; if (rectSdf(c, q.x, q.z) < hypotf(q.hx, q.hz) + 22.f || (q.mon && rectSdf(q, c.x, c.z) < hypotf(c.hx, c.hz) + 14.f)) free = false; }
        float mean, range; if (!free || !monSite(c, mean, range)) continue;
        if (m == 1) {   // the station stands on a road: the straight stretch in front of it must run over dry, fairly even ground, clear of the other platforms
          float cy = cosf(c.yaw), sy = sinf(c.yaw);
          for (float lx = -ST_RX; lx <= ST_RX + 1.f && free; lx += ST_RX/6.f) {
            float x = c.x + lx*cy + ST_RZ*sy, z = c.z - lx*sy + ST_RZ*cy, h = hgtB(x, z);
            if (fabsf(x) > WE*.94f || fabsf(z) > WE*.94f || h < RMINH + .2f || fabsf(h - mean) > 3.5f) free = false;
            for (int j = 0; j < n && free; j++) if (j != k && rectSdf(plats[j], x, z) < 14.f) free = false;
          }
          if (!free) continue;
        }
        float sc = -range*10.f + fminf(dn < 0.f ? 0.f : dn, 400.f)*.1f + between*25.f; if (sc > bs) { bs = sc; br = range; c.h = mean; best = c; }
      }
      if (bs > -1e29f) { p = best; blendK[k] = 14.f + fminf(br, 18.f); k++; }   // (no site at all: the platform stays an ordinary one)
    }
  }
  for (size_t k = 0; k < plats.size(); k++) {
    const Plat& p = plats[k]; stampPlat(p, p.mon ? 5.f : 2.f, blendK[k]); clrPlat(p, p.mon ? 4.f : 3.f);
    if (p.mon == 2) { Plat u = p; float c = cosf(p.yaw), s = sinf(p.yaw); u.x = p.x + 18.75f*c - 29.f*s; u.z = p.z - 18.75f*s - 29.f*c; u.hx = 11.f; u.hz = 14.f; stampPlat(u, 3.f, blendK[k]); clrPlat(u, 2.f); }   // the station's tunnel reaches out behind its yard
    float R = hypotf(p.hx, p.hz) + 6.f;
    for (int j = max(0, (int)floorf((p.z - R - GO)/GC)); j <= min(GN - 1, (int)floorf((p.z + R - GO)/GC)); j++) for (int i = max(0, (int)floorf((p.x - R - GO)/GC)); i <= min(GN - 1, (int)floorf((p.x + R - GO)/GC)); i++)
      if (p.mon ? rectSdf(p, GO + (i + .5f)*GC, GO + (j + .5f)*GC) <= 6.f : hypotf(GO + (i + .5f)*GC - p.x, GO + (j + .5f)*GC - p.z) <= R) { gPl[j*GN + i] = (unsigned char)(k + 1); gOk[j*GN + i] |= 7; }
  }
  int n = (int)plats.size(); WS.nPlat = n;
  vector<int> idx; for (int i = 0; i < n; i++) if (!plats[i].mon) idx.push_back(i);   // the roads join the ordinary platforms only: a monument (the warehouse) stands at the END of a trail, not on a road
  int nn = (int)idx.size();
  auto PX = [&](int i) { return plats[idx[i]].x; }; auto PZ = [&](int i) { return plats[idx[i]].z; };
  if (nn > 1) {
    vector<int> uf(nn); for (int i = 0; i < nn; i++) uf[i] = i;
    auto fnd = [&](int a) { while (uf[a] != a) { uf[a] = uf[uf[a]]; a = uf[a]; } return a; };
    vector<pair<float, pair<int, int> > > mst, extra; vector<char> in(nn, 0); vector<float> best(nn, 1e30f); vector<int> from(nn, 0); in[0] = 1;
    for (int j = 1; j < nn; j++) best[j] = hypotf(PX(j) - PX(0), PZ(j) - PZ(0));
    for (int it = 1; it < nn; it++) {
      int b = -1; for (int j = 0; j < nn; j++) if (!in[j] && (b < 0 || best[j] < best[b])) b = j;
      in[b] = 1; mst.push_back(make_pair(best[b], make_pair(from[b], b)));
      for (int j = 0; j < nn; j++) if (!in[j]) { float d = hypotf(PX(j) - PX(b), PZ(j) - PZ(b)); if (d < best[j]) { best[j] = d; from[j] = b; } }
    }
    float pl = c.loops <= 0 ? 0.f : c.loops == 1 ? .4f : .85f;   // how many loops (extra roads between near neighbours) on top of the spanning tree
    for (int i = 0; i < nn; i++) {
      vector<pair<float, int> > nb; for (int j = 0; j < nn; j++) if (j != i) nb.push_back(make_pair(hypotf(PX(j) - PX(i), PZ(j) - PZ(i)), j));
      sort(nb.begin(), nb.end());
      for (int q = 0; q < 3 && q < (int)nb.size(); q++) {
        int j = nb[q].second, a = min(i, j), b = max(i, j); bool dup = false;
        for (size_t e = 0; e < mst.size(); e++) if (min(mst[e].second.first, mst[e].second.second) == a && max(mst[e].second.first, mst[e].second.second) == b) dup = true;
        for (size_t e = 0; e < extra.size(); e++) if (extra[e].second.first == a && extra[e].second.second == b) dup = true;
        if (!dup && grnd() < pl) extra.push_back(make_pair(nb[q].first, make_pair(a, b)));
      }
    }
    sort(mst.begin(), mst.end()); sort(extra.begin(), extra.end());
    for (size_t e = 0; e < mst.size(); e++) {
      int a = mst[e].second.first, b = mst[e].second.second; float add = route(PX(a), PZ(a), PX(b), PZ(b), 0, idx[a], idx[b], 0);
      if (add < 0.f) add = route(PX(a), PZ(a), PX(b), PZ(b), 2, idx[a], idx[b], 0);
      if (add >= 0.f) uf[fnd(a)] = fnd(b);
    }
    for (size_t e = 0; e < extra.size(); e++) { int a = extra[e].second.first, b = extra[e].second.second; float add = route(PX(a), PZ(a), PX(b), PZ(b), 0, idx[a], idx[b], 0); if (add < 0.f) route(PX(a), PZ(a), PX(b), PZ(b), 2, idx[a], idx[b], 0); }
    for (int i = 1; i < nn; i++) if (fnd(i) != fnd(0)) {   // anything still cut off: try to hook it to its nearest connected neighbour
      int bj = -1; float bd = 1e30f; for (int j = 0; j < nn; j++) if (fnd(j) == fnd(0)) { float d = hypotf(PX(j) - PX(i), PZ(j) - PZ(i)); if (d < bd) { bd = d; bj = j; } }
      if (bj >= 0 && route(PX(i), PZ(i), PX(bj), PZ(bj), 2, idx[i], idx[bj], 0) >= 0.f) uf[fnd(i)] = fnd(bj); else WS.unlinked++;
    }
  }
  auto local2 = [&](const Plat& p, float lx, float lz, float& x, float& z) { float cy = cosf(p.yaw), sy = sinf(p.yaw); x = p.x + lx*cy + lz*sy; z = p.z - lx*sy + lz*cy; };
  vector<pair<int, unsigned char> > shut;   // route cells that are closed for one route, so that it cannot cut through a yard or a building
  auto shutWhere = [&](const Plat& p, float R, const std::function<bool(float, float, float)>& cond) {
    for (int j = max(0, (int)floorf((p.z - R - GO)/GC)); j <= min(GN - 1, (int)floorf((p.z + R - GO)/GC)); j++) for (int i = max(0, (int)floorf((p.x - R - GO)/GC)); i <= min(GN - 1, (int)floorf((p.x + R - GO)/GC)); i++) {
      float x = GO + (i + .5f)*GC, z = GO + (j + .5f)*GC, cy = cosf(p.yaw), sy = sinf(p.yaw), dx = x - p.x, dz = z - p.z; if (cond(dx*cy - dz*sy, dx*sy + dz*cy, rectSdf(p, x, z))) { shut.push_back(make_pair(j*GN + i, gOk[j*GN + i])); gOk[j*GN + i] = 0; } } };
  auto unshut = [&]() { for (size_t i = shut.size(); i-- > 0; ) gOk[shut[i].first] = shut[i].second; shut.clear(); };
  for (int k = 0; k < n; k++) if (plats[k].mon == 2) {   // the gas station: a straight road along its forecourt, joined to the road network at both ends
    const Plat& p = plats[k];
    Poly F; F.type = 0; for (float lx = -ST_RX - 4.f; lx <= ST_RX + 4.5f; lx += 2.f) { float x, z; local2(p, lx, ST_RZ, x, z); F.x.push_back(x); F.z.push_back(z); }
    size_t before = polys.size(); finalizePoly(F);
    for (int side = -1; side <= 1; side += 2) {
      float ex, ez, fx2, fz2; local2(p, side*ST_RX, ST_RZ, ex, ez); local2(p, side*(ST_RX + 16.f), ST_RZ, fx2, fz2);
      vector<pair<float, pair<float, float> > > cand;
      for (int pass = 0; pass < 2 && cand.empty(); pass++) {   // a road that lies ahead on this side; with nothing there, one that can be reached by turning off in front of the station
        auto add = [&](float x, float z) { float cy = cosf(p.yaw), sy = sinf(p.yaw), dx = x - p.x, dz = z - p.z, lx = dx*cy - dz*sy, lz = dx*sy + dz*cy;
          if (pass == 0 ? lx*side < ST_RX + 22.f : (lz < ST_RZ + 30.f || lx*side < -ST_RX)) return; cand.push_back(make_pair(hypotf(x - ex, z - ez), make_pair(x, z))); };
        for (size_t q = 0; q < before; q++) if (polys[q].type == 0) for (size_t a = 0; a < polys[q].x.size(); a += 3) if (!gPl[cellAt(polys[q].x[a], polys[q].z[a])]) add(polys[q].x[a], polys[q].z[a]);
        for (int i = 0; i < nn; i++) add(PX(i), PZ(i));   // (no road on this side: to an ordinary platform)
      }
      sort(cand.begin(), cand.end());
      shutWhere(p, ST_RX + 20.f, [&](float lx, float lz, float sdf) { return sdf < 1.5f || (lx*side < ST_RX - 5.f && fabsf(lz - ST_RZ) < 10.f && lx*side > -ST_RX - 8.f); });
      bool ok = false; float lx0 = 1e9f, lz0 = 1e9f; int tries = 0;
      for (size_t e = 0; e < cand.size() && !ok && tries < 6; e++) {
        float x = cand[e].second.first, z = cand[e].second.second; if (tries > 0 && hypotf(x - lx0, z - lz0) < 70.f) continue;
        lx0 = x; lz0 = z; tries++; int pb = gPl[cellAt(x, z)] - 1;
        float tail[2] = {ex, ez}; ok = route(x, z, fx2, fz2, 0, pb, k, 0, tail) >= 0.f || route(x, z, fx2, fz2, 2, pb, k, 0, tail) >= 0.f;   // the new road comes into the straight stretch from straight ahead
      }
      unshut();
    }
  }
  for (int k = 0; k < n; k++) if (plats[k].mon && plats[k].mon != 2) {   // the warehouse and the sphere: one trail from a road (or, with no road, from a platform) straight to the entrance
    const Plat& p = plats[k]; bool wh = p.mon == 1;
    vector<pair<float, pair<float, float> > > src;   // where a trail may start; never inside a platform (a trail cannot leave one)
    for (size_t q = 0; q < polys.size(); q++) if (polys[q].type == 0) for (size_t a = 0; a < polys[q].x.size(); a += 3) {
      float x = polys[q].x[a], z = polys[q].z[a]; if (!gPl[cellAt(x, z)]) src.push_back(make_pair(0.f, make_pair(x, z)));
    }
    if (src.empty()) for (int j = 0; j < n; j++) if (j != k) {   // no road at all: just outside the nearest platform, on the side of the monument
      float dx = p.x - plats[j].x, dz = p.z - plats[j].z, d = hypotf(dx, dz), R = hypotf(plats[j].hx, plats[j].hz) + 10.f; if (d < R + 1.f) continue;
      float x = plats[j].x + dx/d*R, z = plats[j].z + dz/d*R; if (!gPl[cellAt(x, z)]) src.push_back(make_pair(0.f, make_pair(x, z)));
    }
    bool ok = false;
    float gx[2], gz[2], ax[2], az[2]; int ng = wh ? 2 : 1;   // the entrances: the point where the trail ends and the point it comes straight from
    if (wh) for (int e = 0; e < 2; e++) { float sg = e ? -1.f : 1.f; local2(p, sg*WH_GATE, 0.f, gx[e], gz[e]); local2(p, sg*(p.hx + 9.f), 0.f, ax[e], az[e]); }
    else { local2(p, SPH_GX, SPH_GZ, gx[0], gz[0]); local2(p, SPH_GX, SPH_GZ + 13.f, ax[0], az[0]); }
    vector<pair<float, pair<int, int> > > order;   // (distance, (source, entrance)), nearest first
    for (size_t s2 = 0; s2 < src.size(); s2++) for (int e = 0; e < ng; e++) order.push_back(make_pair(hypotf(src[s2].second.first - ax[e], src[s2].second.second - az[e]), make_pair((int)s2, e)));
    sort(order.begin(), order.end());
    float lx0 = 1e9f, lz0 = 1e9f; int tries = 0, le = -1;
    for (size_t o = 0; o < order.size() && !ok && tries < 8; o++) {
      int e = order[o].second.second; float x = src[order[o].second.first].second.first, z = src[order[o].second.first].second.second;
      if (tries > 0 && e == le && hypotf(x - lx0, z - lz0) < 60.f) continue;
      lx0 = x; lz0 = z; le = e; tries++;
      float tail[2] = {gx[e], gz[e]};
      shutWhere(p, hypotf(p.hx, p.hz) + 4.f, [&](float, float, float sdf) { return sdf < 1.5f; });
      ok = route(x, z, ax[e], az[e], 1, k, -1, 1, tail) >= 0.f;
      if (!ok && tries >= 8) ok = route(x, z, ax[e], az[e], 2, k, -1, 1, tail) >= 0.f;
      unshut();
    }
    if (!ok && !src.empty()) WS.unlinked++;
  }
  makeTrails(POLY ? 0 : min(max(c.trails, 0), 40));
  for (size_t q = 0; q < polys.size(); q++) { if (polys[q].type == 0) { WS.nRoad++; WS.roadLen += polys[q].s.back(); } else { WS.nTrail++; WS.trailLen += polys[q].s.back(); } }
  pickSpawn();
  vector<float>().swap(gS); vector<float>().swap(gNz); vector<float>().swap(gRd); vector<float>().swap(gTd); vector<unsigned char>().swap(gOk); vector<unsigned char>().swap(gPl);
}
// ---- road mask: a 256x256 unit window around the player, 512x512 texels (RGBA = road, trail, platform, markings), sampled by the terrain shader ----
static const int RWN = 512; static const float RWS = 256.f;
static unsigned char rbuf[RWN*RWN*4]; static float rox = 1e9f, roz = 1e9f; static bool rAny = true;
static inline void roadT(float x, float z, int& t0, int& t1, int& t2);
static vector<int> rsOff;   // rsOff[q] = first stage of road / trail q; the last entry = the platform stage (the road mask is made in many small stages: 24 segments of a polyline, or its dashed centre line, or all platforms)
static void rsBuild() { rsOff.assign(polys.size() + 1, 0); int a = 0; for (size_t q = 0; q < polys.size(); q++) { rsOff[q] = a; int n = (int)polys[q].x.size(); a += max(1, (n - 1 + 23)/24) + (polys[q].type == 0 && n >= 8 ? 1 : 0); } rsOff[polys.size()] = a; }
static void rasterStage(unsigned char* rbuf, float rox, float roz, int st) {
  const float T = RWS/RWN, x1w = rox + RWS, z1w = roz + RWS;
  if (st >= rsOff.back()) {
  for (size_t q = 0; q < plats.size(); q++) {
    const Plat& p = plats[q]; if (p.mon >= 2) continue; float R = hypotf(p.hx, p.hz) + 3.f;
    if (p.x + R < rox || p.x - R > x1w || p.z + R < roz || p.z - R > z1w) continue;
    int i0 = max(0, (int)floorf((p.x - R - rox)/T)), i1 = min(RWN - 1, (int)ceilf((p.x + R - rox)/T)), j0 = max(0, (int)floorf((p.z - R - roz)/T)), j1 = min(RWN - 1, (int)ceilf((p.z + R - roz)/T));
    for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) {
      float sd = rectSdf(p, rox + (i + .5f)*T, roz + (j + .5f)*T), ss = fabsf(sd + .9f) - .3f; unsigned char* t = rbuf + (j*RWN + i)*4;
      unsigned char b = (unsigned char)(fminf(1.f, fmaxf(0.f, .5f - sd/2.4f))*255.f + .5f), m = (unsigned char)(fminf(1.f, fmaxf(0.f, .5f - ss*.5f))*255.f + .5f); if (b > t[2]) t[2] = b; if (sd < 1.8f) t[3] = m;
    }
  }
    return;
  }
  size_t q = upper_bound(rsOff.begin(), rsOff.end(), st) - rsOff.begin() - 1; int loc = st - rsOff[q];
  const Poly& P = polys[q]; bool road = P.type == 0; float hw = road ? RHW : THW, wr = road ? RSH : TSH, reach = hw + wr + .6f; int n = (int)P.x.size();
  int G = max(1, (n - 1 + 23)/24);
  if (loc < G) {
    int k0 = loc*24, k1 = min(n - 1, k0 + 24);
    for (int k = k0; k < k1; k++) {
      float ax = P.x[k], az = P.z[k], bx = P.x[k+1], bz = P.z[k+1];
      float mnx = fminf(ax, bx) - reach, mxx = fmaxf(ax, bx) + reach, mnz = fminf(az, bz) - reach, mxz = fmaxf(az, bz) + reach;
      if (mxx < rox || mnx > x1w || mxz < roz || mnz > z1w) continue;
      int i0 = max(0, (int)floorf((mnx - rox)/T)), i1 = min(RWN - 1, (int)ceilf((mxx - rox)/T)), j0 = max(0, (int)floorf((mnz - roz)/T)), j1 = min(RWN - 1, (int)ceilf((mxz - roz)/T));
      for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) {
        float d = segD(rox + (i + .5f)*T, roz + (j + .5f)*T, ax, az, bx, bz); if (d > reach) continue;
        unsigned char b = (unsigned char)(fminf(1.f, fmaxf(0.f, .5f - (d - hw)/(2*wr)))*255.f + .5f), *t = rbuf + (j*RWN + i)*4 + (road ? 0 : 1); if (b > *t) *t = b;
      }
    }
    return;
  }
  if (!road || n < 8) return;
    for (float s0 = 8.f; s0 + 5.f < P.s.back() - 8.f; s0 += 10.f) {   // dashed centre line, drawn as box distance fields so it stays crisp
      int a = 0, b = 0; while (a + 1 < n && P.s[a+1] < s0) a++; while (b + 1 < n && P.s[b+1] < s0 + 5.f) b++;
      float ta = (s0 - P.s[a])/fmaxf(P.s[a+1] - P.s[a], 1e-4f), tb = (s0 + 5.f - P.s[b])/fmaxf(P.s[b+1] - P.s[b], 1e-4f);
      float ax = P.x[a] + (P.x[a+1] - P.x[a])*ta, az = P.z[a] + (P.z[a+1] - P.z[a])*ta, bx = P.x[b] + (P.x[b+1] - P.x[b])*tb, bz = P.z[b] + (P.z[b+1] - P.z[b])*tb;
      float mx = (ax + bx)*.5f, mz = (az + bz)*.5f, L = hypotf(bx - ax, bz - az), ux = (bx - ax)/(L + 1e-6f), uz = (bz - az)/(L + 1e-6f), R = L*.5f + 1.5f;
      if (mx + R < rox || mx - R > x1w || mz + R < roz || mz - R > z1w) continue;
      int i0 = max(0, (int)floorf((mx - R - rox)/T)), i1 = min(RWN - 1, (int)ceilf((mx + R - rox)/T)), j0 = max(0, (int)floorf((mz - R - roz)/T)), j1 = min(RWN - 1, (int)ceilf((mz + R - roz)/T));
      for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) {
        float wx = rox + (i + .5f)*T - mx, wz = roz + (j + .5f)*T - mz, lx = wx*ux + wz*uz, lz = -wx*uz + wz*ux, qx = fabsf(lx) - L*.5f, qz = fabsf(lz) - .17f;
        float sd = hypotf(fmaxf(qx, 0.f), fmaxf(qz, 0.f)) + fminf(fmaxf(qx, qz), 0.f);
        unsigned char b2 = (unsigned char)(fminf(1.f, fmaxf(0.f, .5f - sd*.5f))*255.f + .5f), *t = rbuf + (j*RWN + i)*4 + 3; if (b2 > *t) *t = b2;
      }
    }
}
static int rsTotal() { return rsOff.back() + 1; }
static void rasterWindow(float cx, float cz) {   // the whole window at once (start of the game, teleports)
  rox = floorf(cx/32.f + .5f)*32.f - RWS*.5f; roz = floorf(cz/32.f + .5f)*32.f - RWS*.5f; memset(rbuf, 0, sizeof rbuf); rsBuild();
  for (int st = 0; st < rsTotal(); st++) rasterStage(rbuf, rox, roz, st);
}
static unsigned char rbuf2[RWN*RWN*4]; static int rps = -1; static float nox = 0, noz = 0;   // the next window, made in the background a few roads per frame, then swapped in
// ---- minimap (whole island, hill-shaded, with roads, trails and platforms) ----
static void mmLine(unsigned char* img, int M, float x0, float z0, float x1, float z1, float hw, float r, float g, float b, float a) {
  float k = (M - 1)/(2*WE), ax = (x0 + WE)*k, ay = (z0 + WE)*k, bx = (x1 + WE)*k, by = (z1 + WE)*k, R = hw + 1.5f;
  int i0 = max(0, (int)floorf(fminf(ax, bx) - R)), i1 = min(M - 1, (int)ceilf(fmaxf(ax, bx) + R)), j0 = max(0, (int)floorf(fminf(ay, by) - R)), j1 = min(M - 1, (int)ceilf(fmaxf(ay, by) + R));
  for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) {
    float cv = fminf(1.f, fmaxf(0.f, hw + .5f - segD((float)i, (float)j, ax, ay, bx, by)))*a; if (cv <= 0.f) continue;
    unsigned char* q = img + (j*M + i)*4; q[0] = (unsigned char)(q[0]*(1 - cv) + r*255*cv); q[1] = (unsigned char)(q[1]*(1 - cv) + g*255*cv); q[2] = (unsigned char)(q[2]*(1 - cv) + b*255*cv);
  }
}
// ---- map image: built in the background, a few milliseconds per frame (2048 x 2048), shown by the full-screen map in index.html ----
EM_JS(void, mapReset, (), { window.mapCanvas = null; window.MAPP = 0; });
EM_JS(void, mapProg, (float f, float ms), { window.MAPP = f; window.MAPT = ms; });
EM_JS(int, mapOpen, (), { return window.MAPOPEN | 0; });   // the full-screen map is open and waiting: the game has nothing else to show, so the picture gets most of the frame
static vector<unsigned char> mapBuf, mapLo; static vector<float> mapHb, mapDs, mapSl, mapRg; static int mapM = 0, mapG = 0, mapRow = 0, mapPh = 0, mapPoly = 0, mapUp = 0; static bool mapActive = false; static double mapT0 = 0;
static void mapStart() {
  mapReset(); mapM = POLY ? 1024 : 2048; mapG = mapM/2; mapBuf.assign((size_t)mapM*mapM*4, 0); mapLo.assign((size_t)mapG*mapG*4, 0); mapRow = 0; mapPh = 0; mapPoly = 0; mapUp = 0; mapActive = true; mapT0 = emscripten_get_now();
  // blurred heights (box of 7 cells = 28 units): the slope shown on the map comes from these, so fine surface noise does not turn into rock
  int N = GN; const int R = 3; vector<float> t((size_t)N*N); mapHb.assign((size_t)N*N, 0.f);
  for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) { float a = 0.f; for (int k = -R; k <= R; k++) a += gH[(size_t)j*N + min(max(i + k, 0), N - 1)]; t[(size_t)j*N + i] = a/(2*R + 1); }
  for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) { float a = 0.f; for (int k = -R; k <= R; k++) a += t[(size_t)min(max(j + k, 0), N - 1)*N + i]; mapHb[(size_t)j*N + i] = a/(2*R + 1); }
  // how far every cell of the sea is from the shore (two sweeps, straight and diagonal steps): the water gets darker with the distance, in soft bands round the islands
  mapDs.assign((size_t)N*N, 1e4f); float* D = mapDs.data(); const float d1 = GC, d2 = GC*1.41421f; for (size_t i = 0; i < mapDs.size(); i++) if (gH[i] > -.2f) D[i] = 0.f;
  for (int j = 1; j < N; j++) for (int i = 1; i < N - 1; i++) { float* q = D + (size_t)j*N + i; *q = fminf(*q, fminf(fminf(q[-1] + d1, q[-N] + d1), fminf(q[-N - 1] + d2, q[-N + 1] + d2))); }
  for (int j = N - 2; j >= 0; j--) for (int i = N - 2; i > 0; i--) { float* q = D + (size_t)j*N + i; *q = fminf(*q, fminf(fminf(q[1] + d1, q[N] + d1), fminf(q[N + 1] + d2, q[N - 1] + d2))); }
}
static const int MSD = 4, MSF = 5;   // the slow fields (biomes, forest, big patches) are worked out at every 4th point of the picture and blended in between
static void mapSlow(int k, int G) {   // one row of them
  const int n = (G - 1)/MSD + 2; if (mapSl.empty()) mapSl.assign((size_t)n*n*MSF, 0.f); float* q = mapSl.data() + (size_t)k*n*MSF; const float z = (k*MSD/(G - 1.f)*2 - 1)*WE;
  for (int i = 0; i < n; i++, q += MSF) { float x = (i*MSD/(G - 1.f)*2 - 1)*WE; bioParts(x, z, q[0], q[1]); q[2] = pn(x*.018f + 31.f, z*.018f - 17.f); q[3] = pn(x*.006f + 5.f, z*.006f + 9.f); q[4] = pn(x*.013f + 7.f, z*.013f + 3.f); }
}
static void mapHRow(int j, int G) {   // the heights of one row of the picture, as they are and smoothed: the last five rows are kept, so the slopes come from the neighbours
  if (mapRg.empty()) mapRg.assign((size_t)G*10, 0.f); float* a = mapRg.data() + (size_t)((j + 5) % 5)*2*G; const float z = (j/(G - 1.f)*2 - 1)*WE;
  for (int i = 0; i < G; i++) { float x = (i/(G - 1.f)*2 - 1)*WE; a[i] = sampG(gH, x, z); a[G + i] = sampG(mapHb, x, z); }
}
static void mapStep(float dt) {   // slices of a few ms per frame (a lot more while the map is open), in phases: ground (half size), enlarging, roads, platforms, upload
  if (!mapActive) return;
  double t0 = emscripten_get_now(); const int M = mapM, G = mapG; const float E = WE, bud = mapOpen() ? 10.f : dt < .0185f ? 3.f : dt < .03f ? 1.8f : 1.f;
  // the height field has a cell every 4 units, so the ground colours are worked out on a 1024 grid (every 4.3 units, as fine as the data) and enlarged to 2048 by bilinear blending: a quarter of the work
  if (mapPh == 0) while (mapRow < G && emscripten_get_now() - t0 < bud) {
    int j = mapRow++; float z = (j/(G - 1.f)*2 - 1)*E;
    if (j == 0) { for (int q = -2; q < 2; q++) mapHRow(q, G); mapSlow(0, G); } mapHRow(j + 2, G); if (j % MSD == 0) mapSlow(j/MSD + 1, G);
    const float *H1 = mapRg.data() + (size_t)((j + 5) % 5)*2*G, *H0 = mapRg.data() + (size_t)((j + 4) % 5)*2*G, *H2 = mapRg.data() + (size_t)((j + 6) % 5)*2*G, *B1 = H1 + G, *B0 = mapRg.data() + (size_t)((j + 3) % 5)*2*G + G, *B2 = mapRg.data() + (size_t)((j + 7) % 5)*2*G + G;
    const int sn = (G - 1)/MSD + 2; const float px1 = 2*E/(G - 1.f), sv = (j % MSD)/(float)MSD; const float *S0 = mapSl.data() + (size_t)(j/MSD)*sn*MSF, *S1 = S0 + sn*MSF;
    for (int i = 0; i < G; i++) {
      float x = (i/(G - 1.f)*2 - 1)*E, h = H1[i], r, g, b; const int im = max(i - 1, 0), ip = min(i + 1, G - 1), im2 = max(i - 2, 0), ip2 = min(i + 2, G - 1);
      const float su = (i % MSD)/(float)MSD, *sa_ = S0 + i/MSD*MSF, *sb_ = S1 + i/MSD*MSF; auto slow = [&](int f) { float a = sa_[f] + (sa_[f + MSF] - sa_[f])*su, b_ = sb_[f] + (sb_[f + MSF] - sb_[f])*su; return a + (b_ - a)*sv; };
      float dsh = h < -.1f ? sampG(mapDs, x, z) : 0.f; if (dsh > 370.f) { unsigned char* q = mapLo.data() + ((size_t)j*G + i)*4; q[0] = 14; q[1] = 55; q[2] = 74; q[3] = 255; continue; }   // the open sea
      float sh = 1.f; auto mx3 = [](float* c, float r_, float g_, float b_, float k_) { c[0] += (r_ - c[0])*k_; c[1] += (g_ - c[1])*k_; c[2] += (b_ - c[2])*k_; };
      float c[3] = {.36f, .62f, .60f};   // the sea: light turquoise in the shallows, blue-green by the shore, dark far out; the last colour is exactly the background of the page (#0e374a)
      if (h < -.1f) { float ds = dsh, wn = slow(4) - .5f, wm = ds < 140.f ? pn(x*.045f, z*.045f) - .5f : 0.f, dk = sst(14.f, 330.f, ds + wn*70.f), ed = fmaxf(fabsf(x), fabsf(z))/E;
        mx3(c, .16f, .43f, .49f, sst(.1f, 2.2f, -h)); mx3(c, .085f, .30f, .38f, sst(8.f, 95.f, ds + wm*26.f)); float gl = 1.f + (wn*.10f + wm*.05f)*(1.f - dk); for (float& v : c) v *= gl;
        mx3(c, 14/255.f, 55/255.f, 74/255.f, fmaxf(dk, sst(.88f, .97f, ed))); mx3(c, .78f, .88f, .85f, .5f*(1.f - sst(1.5f, 7.5f, ds))); }   // (a light line of surf along the shore)
      r = c[0]; g = c[1]; b = c[2];
      if (h > -.6f) {
        float hh = fmaxf(h, 0.f), d = slow(0), w = slow(1);
        float hb = B1[i], ks = 4.f/px1, Gx = (B1[ip2] - B1[im2])*ks, Gz = (B2[i] - B0[i])*ks, Gr = hypotf(Gx, Gz)/16.f, sl = 1.f - 1.f/sqrtf(1.f + Gr*Gr);   // slope of the smoothed ground
        float kd = sst(.2f, .8f, d), kw = sst(.6f, .9f, w), st = slow(2), cl = pn(x*.055f - 8.f, z*.055f + 12.f), big = slow(3);
        float wood = sst(.34f, .76f, st + (big - .5f)*.25f)*(1.f - .5f*sst(.5f, .9f, cl))*sst(1.5f, 4.f, h)*(1.f - sst(36.f, 56.f, h))*(1.f - sst(.12f, .3f, sl))*(1.f - kd);   // where the trees stand (the same noises as the plants)
        float L[3] = {.405f, .43f, .225f}; mx3(L, .475f, .455f, .275f, .75f*sst(.45f, .75f, big)); mx3(L, .55f, .46f, .31f, .35f*(1.f - sst(.2f, .42f, cl)));   // grass, drier here and there, bare earth
        mx3(L, .245f, .315f, .125f, .8f*wood); mx3(L, .745f, .635f, .44f, kd); mx3(L, .70f, .555f, .36f, .5f*kd*sst(.5f, .8f, st));                            // forest | desert, its darker dunes
        mx3(L, .845f, .885f, .915f, kw); mx3(L, .53f, .605f, .59f, .55f*wood*kw);                                                                                // snow, the taiga in it
        float rk = fmaxf(fmaxf(sst(.10f, .24f, sl), sst(38.f, 60.f, hh)*sst(.03f, .08f, sl)), .85f*sst(16.f, 34.f, hh)); rk *= 1.f - .35f*kw;                 // steep or high ground: bare rock
        mx3(L, .44f + .10f*kd, .425f + .03f*kd, .40f - .04f*kd, rk); mx3(L, .88f, .91f, .935f, sst(52.f, 72.f, hh + (cl - .5f)*22.f)*(1.f - kd));                 // grey, reddish in the desert; snow on the summits
        float sa = (1.f - sst(.9f, 2.4f, h))*(1.f - rk); mx3(L, .79f, .725f, .555f, sa); mx3(L, .64f, .57f, .42f, .6f*(1.f - sst(-.1f, .5f, h))*(1.f - rk));       // the beach, wet and darker at the water
        float gx = (H1[ip] - H1[im])*ks, gz = (H2[i] - H0[i])*ks, nx = -(gx*.55f + Gx*.45f*.5f)*.2f, nz = -(gz*.55f + Gz*.45f*.5f)*.2f, il = 1.f/sqrtf(nx*nx + 1.f + nz*nz);   // relief: the light falls from the upper left corner
        sh = 1.f + ((-.50f*nx + .74f - .45f*nz)*il - .74f)*1.35f + fmaxf(-.13f, fminf(.13f, (h - hb)*.03f)); sh = fmaxf(.42f, fminf(1.38f, sh));   // hollows darker, ridges lighter
        float kl = sst(-.5f, -.12f, h); for (int k = 0; k < 3; k++) L[k] *= sh; r += (L[0] - r)*kl; g += (L[1] - g)*kl; b += (L[2] - b)*kl; sh = 1.f;   // the shore line: a third of a metre of blending
      }
      unsigned char* q = mapLo.data() + ((size_t)j*G + i)*4; q[0] = (unsigned char)fminf(255.f, r*sh*255 + .5f); q[1] = (unsigned char)fminf(255.f, g*sh*255 + .5f); q[2] = (unsigned char)fminf(255.f, b*sh*255 + .5f); q[3] = 255;
    }
  }
  if (mapPh == 0) { if (mapRow < G) { mapProg((float)mapRow/G*.75f, 0.f); return; } mapPh = 4; mapRow = 0; return; }
  if (mapPh == 4) {   // enlarging, one row of the big picture at a time
    const float st = (G - 1.f)/(M - 1.f);
    while (mapRow < M && emscripten_get_now() - t0 < bud) {
      int J = mapRow++; float v = J*st; int j0 = min((int)v, G - 2); float fy = v - j0; const unsigned char* a = mapLo.data() + (size_t)j0*G*4, *c = a + (size_t)G*4; unsigned char* o = mapBuf.data() + (size_t)J*M*4;
      for (int I = 0; I < M; I++) {
        float u = I*st; int i0 = min((int)u, G - 2); float fx = u - i0; const unsigned char* p00 = a + i0*4, *p10 = p00 + 4, *p01 = c + i0*4, *p11 = p01 + 4;
        float w00 = (1 - fx)*(1 - fy), w10 = fx*(1 - fy), w01 = (1 - fx)*fy, w11 = fx*fy;
        float cc[3]; for (int k = 0; k < 3; k++) cc[k] = p00[k]*w00 + p10[k]*w10 + p01[k]*w01 + p11[k]*w11 + .5f;
        if (cc[0] > cc[2]*.86f) { unsigned hs = (unsigned)I*374761393u + (unsigned)J*668265263u; hs = (hs ^ (hs >> 13))*1274126177u; float gr = 1.f + ((float)((hs >> 16) & 255) - 127.f)*.00035f; for (float& v : cc) v = fminf(v*gr, 255.f); }   // land: a fine grain instead of a blur
        for (int k = 0; k < 3; k++) o[I*4 + k] = (unsigned char)cc[k];
        o[I*4 + 3] = 255;
      }
    }
    if (mapRow < M) { mapProg(.75f + .15f*mapRow/M, 0.f); return; }
    vector<unsigned char>().swap(mapLo); vector<float>().swap(mapDs); vector<float>().swap(mapSl); vector<float>().swap(mapRg); mapPh = 1; return;
  }
  unsigned char* img = mapBuf.data(); float k = (M - 1)/(2*E); int np = (int)polys.size();
  if (mapPh == 1) {
    while (mapPoly < 4*np && emscripten_get_now() - t0 < bud) {   // four rounds: the dark edge of the trails, the trails, the dark edge of the roads, the roads; one polyline at a time
      int q = mapPoly % np, rd = mapPoly/np; mapPoly++; if ((polys[q].type == 0) != (rd >= 2)) continue;
      const Poly& P = polys[q]; float w = rd == 0 ? 1.9f*k + .6f : rd == 1 ? 1.2f*k + .1f : rd == 2 ? 4.2f*k + .9f : 3.2f*k; static const float C[4][4] = {{.24f, .17f, .09f, .45f}, {.66f, .50f, .31f, .95f}, {.10f, .10f, .10f, .8f}, {.60f, .585f, .55f, 1.f}};
      for (int a = 0; a + 1 < (int)P.x.size(); a++) mmLine(img, M, P.x[a], P.z[a], P.x[a+1], P.z[a+1], fmaxf(w, .7f), C[rd][0], C[rd][1], C[rd][2], C[rd][3]);
    }
    if (mapPoly < 4*np) { mapProg(.9f + .05f*mapPoly/(4*np), 0.f); return; }
    int hs = max(5, (int)((POLY ? PLHX : 14.f)*k + .5f)), hv = POLY ? (int)(PLHZ*k + .5f) : hs;
    for (size_t q = 0; q < plats.size(); q++) {   // platforms: yellow squares with a dark outline; a monument: a soft tan patch in the shape of its yard (the page puts the badge and the name on top)
      if (plats[q].mon) continue;   // a monument: no patch on the map (the page draws the building seen from above, its badge and the name)
      int cx = (int)((plats[q].x + E)*k + .5f), cz = (int)((plats[q].z + E)*k + .5f);
      for (int dj = -hv; dj <= hv; dj++) for (int di = -hs; di <= hs; di++) {
        int ii = cx + di, jj = cz + dj; if (ii < 0 || jj < 0 || ii >= M || jj >= M) continue; unsigned char* t = img + ((size_t)jj*M + ii)*4; bool edge = abs(di) >= hs - 1 || abs(dj) >= hv - 1;
        t[0] = edge ? 20 : 255; t[1] = edge ? 20 : 205; t[2] = edge ? 24 : 30;
      }
    }
    mapPh = 2; return;
  }
  const int SR = 128; int n = min(SR, M - mapUp); mapStrip(img, M, E, mapUp, n); mapUp += n;   // upload: one strip per frame
  if (mapUp < M) { mapProg(.95f + .05f*mapUp/M, 0.f); return; }
  mapProg(1.f, (float)(emscripten_get_now() - mapT0));
  vector<unsigned char>().swap(mapBuf); vector<float>().swap(mapHb); mapActive = false;
}
// @@WORLD_END
static float rnd() { rs = rs * 1664525u + 1013904223u; return (rs >> 8) / 16777216.f; }
static void mul(float* o, const float* a, const float* b) {
  float t[16];
  for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { t[j*4+i] = 0; for (int k = 0; k < 4; k++) t[j*4+i] += a[k*4+i] * b[j*4+k]; }
  for (int i = 0; i < 16; i++) o[i] = t[i];
}
static void box(float x, float y, float z, float w, float h, float d, float r, float g, float b) {
  float x0 = x-w/2, x1 = x+w/2, y0 = y, y1 = y+h, z0 = z-d/2, z1 = z+d/2;
  float P[8][3] = {{x0,y0,z0},{x1,y0,z0},{x1,y1,z0},{x0,y1,z0},{x0,y0,z1},{x1,y0,z1},{x1,y1,z1},{x0,y1,z1}};
  static const int F[6][4] = {{0,1,2,3},{5,4,7,6},{4,0,3,7},{1,5,6,2},{3,2,6,7},{4,5,1,0}};
  static const float S[6] = {.7f,.7f,.8f,.8f,1.f,.5f};
  static const int k[6] = {0,1,2,0,2,3};
  for (int f = 0; f < 6; f++) for (int i = 0; i < 6; i++) { const float* p = P[F[f][k[i]]]; vb.push_back({p[0], p[1], p[2], r*S[f], g*S[f], b*S[f]}); }
}
static void disc(float cx, float cy, float rad, float r, float g, float b, int n = 16, float rot = 0) {
  auto Q = [&](float u, float v) { vb.push_back({u/W*2-1, 1-v/H*2, 0, r, g, b}); };
  for (int i = 0; i < n; i++) {
    float a0 = rot + i*6.2832f/n, a1 = rot + (i+1)*6.2832f/n;
    Q(cx, cy); Q(cx + rad*cosf(a0), cy + rad*sinf(a0)); Q(cx + rad*cosf(a1), cy + rad*sinf(a1));
  }
}
static GLuint streamVbo;   // the dynamic vertex buffer (sky, HUD, ghost)
static void flush(const float* m, const float* fog, float lit) {
  uMat(U_M, m); uV3(U_FOG, fog); uF(U_LIT, lit); txU = txOn; useTx();
  glBindBuffer(GL_ARRAY_BUFFER, streamVbo); glVertexAttribPointer(0, 3, GL_FLOAT, 0, 24, (void*)0); glVertexAttribPointer(1, 3, GL_FLOAT, 0, 24, (void*)12);
  glBufferData(GL_ARRAY_BUFFER, vb.size()*sizeof(V), vb.data(), GL_STREAM_DRAW);
  glDrawArrays(GL_TRIANGLES, 0, (GLsizei)vb.size()); vb.clear();
}
static void push(float& x, float& z, float x0, float z0, float x1, float z1) {
  float nx = fminf(fmaxf(x, x0), x1), nz = fminf(fmaxf(z, z0), z1), dx = x-nx, dz = z-nz, d = hypotf(dx, dz);
  if (d < .4f && d > 1e-4f) { x = nx + dx/d*.4f; z = nz + dz/d*.4f; }
}
static Blk ghost() {
  float fx = -sinf(yaw), fz = -cosf(yaw);
  Blk b = {roundf((px+fx*5)/4)*4, roundf((pz+fz*5)/4)*4, 4, 4, mode == 2};
  if (b.wall) { if (fabsf(fx) > fabsf(fz)) { b.x += fx > 0 ? 2 : -2; b.w = .4f; } else { b.z += fz > 0 ? 2 : -2; b.d = .4f; } }
  b.y = meshH(b.x, b.z);
  return b;
}
// ===================== building system (GLB pieces, ghost, snapping) =====================
struct Pc { int type; float x, y, z, yaw; int hinge; float open, tgt; int tier; int id; int lk; float ov, dec, hp; bool rot; int own; float stk, born; int frn; };   // stk: for how long a moving door has been held up by the player; born: when it was placed (liveT); frn: 1 somebody else placed it
static inline bool doorMoves(const Pc& d) { return fabsf(d.tgt - d.open) > .012f || fabsf(d.ov) > .12f; }   // it is still opening or closing
// hp: what is left of it (0 in a new one: pcAdd fills it up); dec: seconds without upkeep, rot: it has begun to rot; ov: how fast the door turns; lk: the lock of a door: 0 none, 1 unlocked (anybody can open it), 2 locked (only the one who hung it), own: who hung it (ME: the player on this device); id: a number of its own (the page keeps the contents of the wardrobes and furnaces under it); open / tgt: a door 0 closed .. 1 open and where it goes, a furnace: tgt = 1 it burns; type: 0 foundation 1 wall 2 doorway 3 window 4 half 5 low 6 ceiling 7 door 8 triangle foundation 9 triangle ceiling 10 double doorway; tier: 0 thatch 1 wood 2 stone 3 metal 4 high-quality metal
static vector<Pc> pcs; static const int ME = 1;
static inline bool lkMine(const Pc& d) { return d.own == ME; }
static inline bool lkLets(const Pc& d) { return d.lk != 2 || lkMine(d); }   // may the player open and close this door
static const float SC = .5f;   // model scale
static const float CSINK = .06f;   // a ceiling sits this much into the top of the walls: the round log of the wall top and the lifted rim of the thatch ceiling left a crack the sky showed through
static float CELLW = 3.f, FT = 4.2f, CT = .12f, DOORHW = .46f, DOORH = 1.98f, DPIV = .9189f;   // re-measured from the loaded models
static const int NT = 20, NS = 11, NK = NS*NT, NP = 21;   // NP: piece types; model kinds; model sets (0..4 = the tiers thatch / wood / stone / metal / high-quality metal with the kinds 0..10, 5 = the doors: 7 the door, 11 / 12 the right / left leaf of a double door, 13 the lock, 6 / 7 / 8 / 9 = wardrobe / furnace / sleeping bag / workbench with the kind 15, (7, 14) the fire of the furnace, (8, 14) the sack with what was thrown away, 10 = the iron doors: 7, 11, 12 like the wooden ones; 16 / 17 the two stairs, 18 / 19 what holds them up from the floor); (set, kind) = one model
static float WHT[NP] = {0, 2.72f, 2.72f, 2.72f, 1.25f, .9f, 0, 0, 0, 0, 2.72f, 0, 0, 0, 0, 0, 0, 0, 0, 3.325f, 3.325f}, FIT[NP] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, FITY[NP] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, HW[NP] = {1.8f, 1.36f, 1.36f, 1.36f, 1.3f, 1.3f, 1.65f, .5f, 1.5f, 1.5f, 1.36f, 1.36f, .5f, .5f, .5f, 0, 0, 0, 0, 1.5f, 1.5f};
static const int COST[NP] = {40, 20, 20, 20, 12, 8, 25, 0, 25, 12, 30, 0, 0, 0, 0, 0, 0, 0, 0, 30, 30};   // the plan price (wood; a door and a thing are crafted: placing one uses up the item, no wood); an upgrade costs COST * TMUL[tier] of the tier's material
static const int TMUL[5] = {1, 1, 2, 2, 1};   // wood (thatch is built from wood too), wood, stone, metal, high-quality metal
static const char* MN[NT] = {"foundation", "wall", "doorway", "window_wall", "half_wall", "low_wall", "ceiling", "door", "foundation_tri", "ceiling_tri", "double_doorway", "leaf_r", "leaf_l", "lock", "fire", "item", "stairs_u", "stairs_l", "legs_u", "legs_l"};   // the model names (the page's PN)
// piece types: 11 double door (the two leaves in a double doorway), 12 wardrobe, 13 furnace, 14 sleeping bag, 15 workbench (things stand on a floor; 18 is the lock in the hands), 19 / 20 the stairs: forward and back (U) / forward and to the right (L). A door of iron is a door (7, 11) with the tier 3; the item data is measured from the models
static inline bool isItemK(int t) { return t >= 12 && t <= 15; }
static inline bool isSolidK(int t) { return t == 12 || t == 13 || t == 15; }   // a thing one cannot walk through (a sleeping bag is walked over)
static inline bool isDoorK(int t) { return t == 7 || t == 11; }
static inline bool isStairK(int t) { return t == 19 || t == 20; }
static float IHX[4] = {.39f, .35f, .44f, .77f}, IHZ[4] = {.32f, .35f, 1.08f, .44f}, IHT[4] = {1.61f, 1.17f, .29f, 2.1f}, IFZ[4] = {0, 0, 0, 0};   // half sizes of the footprint (x, z) and the height of a wardrobe / furnace / sleeping bag / workbench
static float DBLH = 2.36f, LPV = 2.2126f;   // height of the leaves of a double door, the position of the hinges (model units)
static inline bool isWallK(int t) { return (t >= 1 && t <= 5) || t == 10; }
static inline bool isFloorK(int t) { return t == 0 || t == 8; }   // foundations
static inline bool isCeilK(int t) { return t == 6 || t == 9; }
static inline bool ironD(const Pc& p) { return isDoorK(p.type) && p.tier == 3; }
static inline int pgT(const Pc& p) { return ironD(p) ? (p.type == 7 ? 21 : 22) : p.type; }   // the number the page knows a piece by: an iron door is another thing than a wooden one
static int matK(int type, int tier) { return isDoorK(type) ? (tier == 3 ? 3 : 1) : type == 12 || type == 15 ? 1 : type == 13 ? 2 : type == 14 ? 0 : min(tier, 3); }   // what it sounds like: 0 thatch 1 wood 2 stone 3 metal
static inline bool isBaseK(int t) { return isFloorK(t) || isCeilK(t); }   // what one walks on
static inline bool isTriK(int t) { return t == 8 || t == 9; }
static const float ID4[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
static GLuint mVbo[NK], mIbo[NK], mTex[NS][6], dummyTex, rTex; static bool mTexOk[NS][6]; static int mCnt[NK]; static bool mReady = false; static int curSet = 1;
static inline int KI(int s, int m) { return s*NT + m; }
static inline int setOf(const Pc& p) { return isDoorK(p.type) ? (p.tier == 3 ? 10 : 5) : isItemK(p.type) ? 6 + (p.type - 12) : p.tier; }
static inline int kindOf(const Pc& p) { return isItemK(p.type) ? 15 : isStairK(p.type) ? p.type - 3 : p.type; }   // the model kind of a piece (a double door has two: 11 and 12)
static const char* gname(int s, int m) { static char b[4][40]; static int c = 0; char* r = b[c++ & 3]; snprintf(r, 40, "%d_%s", s, MN[m]); return r; }
static float boff = 0, brot = 0; static int dvar = 0, dvar2 = 0;   // how a door in the hands will open (the page's round arrow goes on to the next way): dvar 0..3 a single door: hinges on one side / the other, outwards / inwards; dvar2 0..1 a double door: outwards / inwards
struct Gh { bool on, ok; int type; float x, y, z, yaw; int hinge; char why[96]; int tier; float open; bool hm; };   // hm: the hammer's highlight of an existing piece
static Gh gh = {};
#define WHY(s) snprintf(gh.why, sizeof gh.why, "%s", s)
static void loc2w(const Pc& p, float lx, float lz, float& wx, float& wz) { float c = cosf(p.yaw), s = sinf(p.yaw); wx = p.x + lx*c + lz*s; wz = p.z - lx*s + lz*c; }
static void w2l(const Pc& p, float x, float z, float& lx, float& lz) { float c = cosf(p.yaw), s = sinf(p.yaw), dx = x - p.x, dz = z - p.z; lx = dx*c - dz*s; lz = dx*s + dz*c; }
static float triIn() { return CELLW*.288675f; }   // equilateral triangle with the side CELLW: centre -> middle of a side
static float triCi() { return CELLW*.577350f; }   // centre -> corner
static bool inTri(const Pc& t, float x, float z, float m) {   // the model frame of a triangle: apex -z, base +z
  float lx, lz; w2l(t, x, z, lx, lz); return lz <= triIn() + m && fabsf(lx) <= (lz + triCi())*.577350f + m*1.1547f;
}
static int pcEdges(const Pc& p, float (*e)[4]) {   // sides of a foundation / ceiling: e[k] = {middle x, middle z, outward normal x, z}; 4 for a square, 3 for a triangle
  static const float ax[3] = {0.f, .866025f, -.866025f}, az[3] = {1.f, -.5f, -.5f};
  bool tri = isTriK(p.type); int n = tri ? 3 : 4;
  for (int k = 0; k < n; k++) {
    float lx, lz, d; if (tri) { lx = ax[k]; lz = az[k]; d = triIn(); } else { lx = k == 0 ? 1.f : k == 1 ? -1.f : 0.f; lz = k == 2 ? 1.f : k == 3 ? -1.f : 0.f; d = CELLW*.5f; }
    float wx, wz, vx, vz; loc2w(p, lx*d, lz*d, wx, wz); loc2w(p, lx, lz, vx, vz);
    e[k][0] = wx; e[k][1] = wz; e[k][2] = vx - p.x; e[k][3] = vz - p.z;
  }
  return n;
}
static int pcPoly(const Pc& p, float (*v)[2]) {   // the corners of a foundation / ceiling in the world (x, z): 3 for a triangle, 4 for a square
  float h = CELLW*.5f;
  if (isTriK(p.type)) { const float lx[3] = {-h, h, 0.f}, lz[3] = {triIn(), triIn(), -triCi()}; for (int k = 0; k < 3; k++) loc2w(p, lx[k], lz[k], v[k][0], v[k][1]); return 3; }
  const float lx[4] = {-h, h, h, -h}, lz[4] = {-h, -h, h, h}; for (int k = 0; k < 4; k++) loc2w(p, lx[k], lz[k], v[k][0], v[k][1]); return 4;
}
static bool polyHit(const float (*a)[2], int na, const float (*b)[2], int nb, float eps) {   // do two convex polygons overlap by more than eps (sides that only touch do not count)
  for (int s = 0; s < 2; s++) { const float (*P)[2] = s ? b : a; int n = s ? nb : na;
    for (int i = 0; i < n; i++) { int j = (i + 1) % n; float nx = P[j][1] - P[i][1], nz = P[i][0] - P[j][0], l = hypotf(nx, nz); if (l < 1e-6f) continue; nx /= l; nz /= l;
      float a0 = 1e9f, a1 = -1e9f, b0 = 1e9f, b1 = -1e9f;
      for (int k = 0; k < na; k++) { float d = a[k][0]*nx + a[k][1]*nz; a0 = fminf(a0, d); a1 = fmaxf(a1, d); }
      for (int k = 0; k < nb; k++) { float d = b[k][0]*nx + b[k][1]*nz; b0 = fminf(b0, d); b1 = fmaxf(b1, d); }
      if (a1 <= b0 + eps || b1 <= a0 + eps) return false; } }
  return true;
}
static void pcItemPoly(const Pc& p, float (*v)[2]);
static void itemPoly(float x, float z, float yaw, float hx, float hz, float (*v)[2]) {   // the footprint of a thing (a rotated rectangle)
  static const float ux[4] = {-1, 1, 1, -1}, uz[4] = {-1, -1, 1, 1}; float c = cosf(yaw), s = sinf(yaw);
  for (int k = 0; k < 4; k++) { float lx = ux[k]*hx, lz = uz[k]*hz; v[k][0] = x + lx*c + lz*s; v[k][1] = z - lx*s + lz*c; }
}
static void pcItemPoly(const Pc& p, float (*v)[2]) { int it = p.type - 12; itemPoly(p.x, p.z, p.yaw, IHX[it], IHZ[it], v); }
static bool fitItem(const Pc& f, float& x, float& z, float yaw, float hx, float hz, float mg) {   // the footprint of a thing has to lie inside the floor f (mg from its sides): it is pushed in, false if it does not fit at all
  float F[4][2]; int nf = pcPoly(f, F); float cx = 0, cz = 0; for (int k = 0; k < nf; k++) { cx += F[k][0]; cz += F[k][1]; } cx /= nf; cz /= nf;
  float nx[4], nz[4];
  for (int i = 0; i < nf; i++) { int j = (i + 1) % nf; float dx = F[j][0] - F[i][0], dz = F[j][1] - F[i][1], l = hypotf(dx, dz), ax = dz/l, az = -dx/l; if (ax*(cx - F[i][0]) + az*(cz - F[i][1]) < 0) { ax = -ax; az = -az; } nx[i] = ax; nz[i] = az; }
  for (int it = 0; it < 10; it++) {
    float V[4][2]; itemPoly(x, z, yaw, hx, hz, V); bool ok = true;
    for (int i = 0; i < nf; i++) { float w = 1e9f; for (int k = 0; k < 4; k++) w = fminf(w, (V[k][0] - F[i][0])*nx[i] + (V[k][1] - F[i][1])*nz[i]);
      if (w < mg - .002f) { x += nx[i]*(mg - w); z += nz[i]*(mg - w); ok = false; } }
    if (ok) return true;
  }
  float V[4][2]; itemPoly(x, z, yaw, hx, hz, V);
  for (int i = 0; i < nf; i++) for (int k = 0; k < 4; k++) if ((V[k][0] - F[i][0])*nx[i] + (V[k][1] - F[i][1])*nz[i] < mg - .03f) return false;
  return true;
}
static bool onFloorPc(const Pc& r, float x, float z, float m) {   // is the point over the footprint of a foundation / ceiling
  if (isTriK(r.type)) return inTri(r, x, z, m);
  float lx, lz; w2l(r, x, z, lx, lz); return fabsf(lx) < CELLW*.5f + m && fabsf(lz) < CELLW*.5f + m;
}
static inline float edgeYaw(float nx, float nz) { return atan2f(-nx, -nz); }   // a piece standing on an edge faces outward with its -z side (the front)
static float topOf(const Pc& p) { return isFloorK(p.type) ? p.y + FT : isCeilK(p.type) ? p.y + CT : p.y + WHT[p.type]; }
static const float DANG = 1.55f, DHZ = .030f;   // the angle of an open door; the hinges stand this much in front of the middle of the leaf
static inline float leafPiv(int type) { return (type == 11 ? LPV*FIT[10] : DPIV*FIT[7])*SC; }   // from the middle of the opening to the hinges, metres
static void pcMat(float* M, const Pc& p, float* M2 = 0) {   // M2: the left leaf of a double door
  float s = SC, c = cosf(p.yaw), sn = sinf(p.yaw), sx = s*FIT[p.type], sz = (isFloorK(p.type) || isCeilK(p.type)) ? s*FIT[p.type] : s, mx = (p.type == 7 && p.hinge < 0) ? -1.f : 1.f;
  if (p.type == 11) sx = s*FIT[10];
  if (p.type == 7 || p.type == 11) {   // a leaf turns about its hinges: they are on the outer face at the side of the opening; it turns in metres and gets its size first, so it keeps its shape at every angle
    float B[16] = {c*mx, 0, -sn*mx, 0,  0, 1, 0, 0,  sn, 0, c, 0,  p.x, p.y, p.z, 1};
    for (int k = 0; k < (p.type == 11 && M2 ? 2 : 1); k++) { float g = k ? -1.f : 1.f, a = p.open*DANG, ca = cosf(a), sa = sinf(a)*g, X = g*leafPiv(p.type), Z = -DHZ;
      float R[16] = {ca*sx, 0, sa*sx, 0,  0, s, 0, 0,  -sa*sz, 0, ca*sz, 0,  X - ca*X + sa*Z, 0, Z - sa*X - ca*Z, 1}; mul(k ? M2 : M, B, R); }
    return;
  }
  float B[16] = {c*sx*mx, 0, -sn*sx*mx, 0,  0, s*FITY[p.type], 0, 0,  sn*sz, 0, c*sz, 0,  p.x, p.y, p.z, 1};
  for (int i = 0; i < 16; i++) M[i] = B[i];
}
static void lockMat(float* M, const float* D, int type, int side) {   // the lock on a door: D = the matrix of the (right) leaf; side 0 inside, 1 outside; under the knob
  float g = side ? -1.f : 1.f, w = 1.f/FIT[type == 11 ? 10 : 7], L[16] = {g*w, 0, 0, 0,  0, 1, 0, 0,  0, 0, g, 0,  (type == 11 ? .100f : -.438f)*2.f*w, 1.97f, g*.056f, 1}; mul(M, D, L);
}
static void bindSet(int s) {   // the building textures of one tier on the units 2..7
  curSet = s; for (int k = 0; k < 6; k++) { glActiveTexture(GL_TEXTURE2 + k); glBindTexture(GL_TEXTURE_2D, (mReady && mTexOk[s][k]) ? mTex[s][k] : dummyTex); }
  glActiveTexture(GL_TEXTURE0);
}
static void drawModel(int m, const float* M, bool sh) {   // m = KI(set, kind)
  if (!mCnt[m]) return;
  uMat(sh ? U_SMM : U_MM, M);
  glBindBuffer(GL_ARRAY_BUFFER, mVbo[m]); glVertexAttribPointer(0, 3, GL_FLOAT, 0, 24, (void*)0); glVertexAttribPointer(1, 3, GL_FLOAT, 0, 24, (void*)12);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mIbo[m]); glDrawElements(GL_TRIANGLES, mCnt[m], GL_UNSIGNED_SHORT, 0);
}
static void useStream() { glBindBuffer(GL_ARRAY_BUFFER, streamVbo); glVertexAttribPointer(0, 3, GL_FLOAT, 0, 24, (void*)0); glVertexAttribPointer(1, 3, GL_FLOAT, 0, 24, (void*)12); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); }
static void loadModels() {
  glGenTextures(NS*6, &mTex[0][0]);
  for (int q = 0; q < NS; q++) for (int k = 0; k < 6; k++) { glActiveTexture(GL_TEXTURE0); mTexOk[q][k] = texUp(mTex[q][k], q*6 + k) != 0; }
  glActiveTexture(GL_TEXTURE0); glGenBuffers(NK, mVbo); glGenBuffers(NK, mIbo);
  for (int q = 0; q < NS; q++) for (int m = 0; m < NT; m++) {
    if (!(q < 5 ? (m != 7 && m <= 10) || m >= 16 : q == 5 || q == 10 ? (m == 7 || (m >= 11 && m <= 13)) : (m == 15 || (q >= 7 && m == 14)))) continue;
    const char* nm = gname(q, m); int nv = glbN(nm, 0), ni = glbN(nm, 1); if (!nv || !ni) continue;
    vector<V> v(nv); vector<unsigned short> ix(ni); glbV(nm, (float*)v.data()); glbI(nm, ix.data()); int K = KI(q, m);
    glBindBuffer(GL_ARRAY_BUFFER, mVbo[K]); glBufferData(GL_ARRAY_BUFFER, nv*sizeof(V), v.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mIbo[K]); glBufferData(GL_ELEMENT_ARRAY_BUFFER, ni*2, ix.data(), GL_STATIC_DRAW); mCnt[K] = ni;
  }
  const int W1 = 1;   // the sizes of every piece are measured on the wood tier: all tiers share the grid
  if (mCnt[KI(W1, 0)]) { const char* n0 = gname(W1, 0); float tw = glbB(n0, 6), td = glbB(n0, 7); if (tw > .5f) { CELLW = 3.f; FIT[0] = CELLW/(fmaxf(tw, td)*SC); FT = glbB(n0, 4)*SC; } HW[0] = CELLW*.5f; }   // foundation 3 x 3 like in Rust (the model is 3.6 wide at this scale): only the footprint shrinks, the height stays
  for (int m = 1; m <= 6; m++) if (mCnt[KI(W1, m)]) {   // walls / ceiling are stretched to the foundation deck width
    const char* nm = gname(W1, m); float w = glbB(nm, 3) - glbB(nm, 0), f = CELLW/(w*SC); FIT[m] = fabsf(f - 1.f) > .03f ? fminf(f, 1.6f) : 1.f; HW[m] = w*SC*FIT[m]*.5f;
    if (m == 6) CT = glbB(nm, 4)*SC; else WHT[m] = glbB(nm, 4)*SC;
  }
  if (mCnt[KI(W1, 4)]) { float raw = glbB(gname(W1, 4), 4)*SC; WHT[4] = WHT[1]*.5f; if (raw > .1f) FITY[4] = WHT[4]/raw; }   // exactly half a wall: two half walls stacked are one storey and the ceilings on them line up with the others
  WHT[19] = WHT[20] = WHT[1] - CSINK + CT; FITY[19] = FITY[20] = WHT[19]/3.325f; HW[19] = HW[20] = CELLW*.5f;   // the stairs end on the top of the ceiling beside them (the models are 3.325 high)
  FIT[8] = FIT[0]; FIT[9] = FIT[6]; FIT[10] = FIT[2]; HW[8] = HW[9] = CELLW*.5f; HW[10] = HW[2]; WHT[10] = WHT[2];
  if (mCnt[KI(5, 7)]) { const char* nd = gname(5, 7); FIT[7] = FIT[2]; DOORHW = (glbB(nd, 3) - glbB(nd, 0))*SC*FIT[7]*.5f; DOORH = glbB(nd, 4)*SC; DPIV = glbB(nd, 8); }
  FIT[11] = FIT[10]; HW[11] = HW[10];
  if (mCnt[KI(5, 11)]) { const char* nl = gname(5, 11); LPV = glbB(nl, 8); DBLH = glbB(nl, 4)*SC; }
  for (int it = 0; it < 4; it++) if (mCnt[KI(6 + it, 15)]) { const char* ni = gname(6 + it, 15);   // wardrobe / furnace / sleeping bag: the footprint and the height of the model
    IHX[it] = fmaxf(fabsf(glbB(ni, 0)), fabsf(glbB(ni, 3)))*SC; IHZ[it] = fmaxf(fabsf(glbB(ni, 2)), fabsf(glbB(ni, 5)))*SC; IHT[it] = glbB(ni, 4)*SC; HW[12 + it] = fmaxf(IHX[it], IHZ[it]); }
  bindSet(W1); useStream(); mReady = true;
}
static void pushOBB(float& x, float& z, float cx, float cz, float yaw, float hx, float hz) {
  float c = cosf(yaw), s = sinf(yaw), dx = x - cx, dz = z - cz, lx = dx*c - dz*s, lz = dx*s + dz*c;
  float qx = fminf(fmaxf(lx, -hx), hx), qz = fminf(fmaxf(lz, -hz), hz), ex = lx - qx, ez = lz - qz, d = hypotf(ex, ez);
  if (d >= .4f) return;
  if (d > 1e-4f) { lx = qx + ex/d*.4f; lz = qz + ez/d*.4f; }
  else { float a = hx - fabsf(lx), b = hz - fabsf(lz); if (a < b) lx = (lx < 0 ? -1.f : 1.f)*(hx + .4f); else lz = (lz < 0 ? -1.f : 1.f)*(hz + .4f); }
  x = cx + lx*c + lz*s; z = cz - lx*s + lz*c;
}
static const float STEP = .6f;   // auto-step / mantle height
// ===================== spatial partitioning: building pieces and world nodes live in hash grids =====================
static bool shDirty = true;   // something that casts a shadow changed -> the cached shadow map must be redrawn
struct PcX { float c, s; alignas(16) float M[16]; float M2[16]; };   // per piece cache (SoA): cos/sin of the yaw and the model matrix (M2: the left leaf of a double door)
static vector<PcX> pcx; static unordered_map<long long, vector<int> > pgr; static vector<int> pdoor;   // 8x8 unit grid, door list (only doors animate)
static int pcId = 0, stN = 0;   // stN: how many stairs there are
static bool bldDirty = true;   // the pieces have changed: which of them make up one building has to be found out again
static void grassAt(float x, float z);
static float hpMax(const Pc& p) { static const float B[5] = {10.f, 250.f, 500.f, 1000.f, 2000.f}; return isDoorK(p.type) ? (p.tier == 3 ? 250.f : 200.f) : p.type == 12 ? 100.f : p.type == 13 ? 200.f : p.type == 14 ? 50.f : p.type == 15 ? 500.f : B[p.tier]; }   // as in Rust: thatch 10, wood 250, stone 500, metal 1000, high-quality metal 2000
static inline int hpN(const Pc& p) { return p.hp <= 0.f ? 0 : max(1, (int)ceilf(p.hp - .02f)); }   // what is left of it, as it is shown: a blow may take only a part of a point
static float hitPt(const Pc& p, int it) {   // what one blow takes from it. So many blows for one point of a wall: the torch and a wooden spear 8, the rock 7, a stone spear 6, stone tools 5, iron tools 3; a door is three times weaker than a wall, an iron one two times, a thing six times
  static const float N[20] = {5.f, 5.f, 3.f, 5.f, 3.f, 8.f, 6.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 7.f, 8.f, 8.f, 5.f}; return (isItemK(p.type) ? 6.f : isDoorK(p.type) ? (ironD(p) ? 2.f : 3.f) : 1.f)/N[it < 0 || it > 19 ? 0 : it];
}
static double liveT = 0.;   // seconds of play
static void pcAdd(const Pc& p) { bldDirty = true; if (isFloorK(p.type)) grassAt(p.x, p.z);
  int i = (int)pcs.size(); pcs.push_back(p); if (!pcs[i].id) pcs[i].id = ++pcId; if (pcs[i].hp <= 0.f) pcs[i].hp = hpMax(pcs[i]); if (pcs[i].born <= 0.f) pcs[i].born = (float)liveT + .001f; PcX x; x.c = cosf(p.yaw); x.s = sinf(p.yaw); pcMat(x.M, p, x.M2); pcx.push_back(x);
  pgr[ckey((int)floorf(p.x/8.f), (int)floorf(p.z/8.f))].push_back(i); if (isDoorK(p.type)) pdoor.push_back(i); if (isStairK(p.type)) stN++;
}
static void pcClear() { bldDirty = true; pcs.clear(); pcx.clear(); pgr.clear(); pdoor.clear(); stN = 0; }
static void pcNear(float x, float z, float r, vector<int>& out) {   // pieces whose centre lies within r of (x,z)
  out.clear(); if (pcs.empty()) return;
  int i0 = (int)floorf((x - r)/8.f), i1 = (int)floorf((x + r)/8.f), j0 = (int)floorf((z - r)/8.f), j1 = (int)floorf((z + r)/8.f);
  for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) { auto it = pgr.find(ckey(i, j)); if (it != pgr.end()) out.insert(out.end(), it->second.begin(), it->second.end()); }
}
struct PcView {   // range-for over a list of piece indices (keeps the old loop bodies unchanged)
  const vector<int>* ids;
  struct It { const int* p; const Pc& operator*() const { return pcs[*p]; } It& operator++() { ++p; return *this; } bool operator!=(const It& o) const { return p != o.p; } };
  It begin() const { return It{ids->data()}; } It end() const { return It{ids->data() + ids->size()}; }
};
static inline void w2lc(const Pc& p, float x, float z, float& lx, float& lz) {   // world -> local with the cached cos/sin
  const PcX& k = pcx[(size_t)(&p - pcs.data())]; float dx = x - p.x, dz = z - p.z; lx = dx*k.c - dz*k.s; lz = dx*k.s + dz*k.c;
}
// ---- the stairs: exactly one square floor; a flight up, a landing at half the height of a storey (as high as a half wall), a second flight to the top of the ceiling beside them: back the way he came (U) or to the right (L).
// In the frame of the piece he comes in at z = +1.5 and goes to -z. tools/make_stairs.py makes the models from the same numbers. Stairs may stand on other stairs (hinge < 0): then there is nothing under them ----
static const int SRN = 8; static const float SRU = 2.1f, SRL = 1.5f, STT = .36f, SLT = .27f;   // risers of a flight, the length of a flight (U, L), how thick a flight (from the line he walks on) and the landing are
struct StP { float x0, x1, z0, z1, y0; int dir; };   // a part of them: 0 the first flight, 1 the landing, 2 the second flight; dir: 0 flat, 1 / 2 / 3 it rises to -z / +z / +x
static StP stPart(const Pc& p, int k) { const float h = CELLW*.5f, m = WHT[19]*.5f; if (p.type == 19) { const float e = h - SRU; return k == 0 ? StP{-h, 0.f, e, h, 0.f, 1} : k == 1 ? StP{-h, h, -h, e, m, 0} : StP{0.f, h, e, h, m, 2}; }
  const float e = h - SRL; return k == 0 ? StP{-h, e, e, h, 0.f, 1} : k == 1 ? StP{-h, e, -h, e, m, 0} : StP{e, h, -h, e, m, 3}; }
static inline float stR() { return WHT[19]*.5f/SRN; }   // the height of a step
static inline float stRun(const Pc& p) { return p.type == 19 ? SRU : SRL; }
static inline float stS(const StP& a, float lx, float lz) { return a.dir == 1 ? a.z1 - lz : a.dir == 2 ? lz - a.z0 : a.dir == 3 ? lx - a.x0 : 0.f; }   // how far along the flight
static inline float stH(const Pc& p, const StP& a, float s) { return a.dir ? a.y0 + fminf((s/stRun(p)*(SRN - 1) + .5f)*stR(), SRN*stR()) : a.y0; }   // the height he walks at: a smooth line through the middle of the steps
static inline float stInv(const Pc& p, const StP& a, float h) { return ((h - a.y0)/stR() - .5f)*stRun(p)/(SRN - 1); }
static inline float stLow(const Pc& p, int k, const StP& a, float s) { return k < 2 && p.hinge > 0 ? 0.f : stH(p, a, s) - (a.dir ? STT : SLT); }   // the underside; what stands on a floor is closed down to it
static float stUp(const Pc& p, float lx, float lz, float reach, bool side = false) {   // the highest place of them at this point that is not above reach (-1e6: none). side: only the .2 m beside the flights: the body is wider than a point, and the doorway at the end of a flight is in the middle of the wall, half beside it
  float g = -1e6f; for (int k = 0; k < 3; k++) { StP a = stPart(p, k); const float e = side && a.dir ? .2f : .01f, ex = a.dir == 3 ? .01f : e, ez = a.dir == 3 ? e : .01f; if (lx < a.x0 - ex || lx > a.x1 + ex || lz < a.z0 - ez || lz > a.z1 + ez) continue; float y = stH(p, a, fmaxf(0.f, stS(a, lx, lz))); if (y <= reach) g = fmaxf(g, y); } return g;
}
static bool stOver(const Pc& p, const float (*A)[2], float y0, float y1) {   // do they meet an upright thing with the footprint A (4 corners) between the heights y0 and y1
  for (int i = 0; i <= 6; i++) for (int j = 0; j <= 6; j++) { float u = i/6.f, v = j/6.f, x = (A[0][0]*(1.f - u) + A[1][0]*u)*(1.f - v) + (A[3][0]*(1.f - u) + A[2][0]*u)*v, z = (A[0][1]*(1.f - u) + A[1][1]*u)*(1.f - v) + (A[3][1]*(1.f - u) + A[2][1]*u)*v, lx, lz; w2l(p, x, z, lx, lz);
    for (int k = 0; k < 3; k++) { StP a = stPart(p, k); if (lx < a.x0 + .02f || lx > a.x1 - .02f || lz < a.z0 + .02f || lz > a.z1 - .02f) continue; float s = stS(a, lx, lz); if (p.y + stLow(p, k, a, s) < y1 - .02f && p.y + stH(p, a, s) > y0 + .03f) return true; } }
  return false;
}
static bool strOn = false;   // he stands on stairs
static bool crS = false;   // the player is crouching (the button; under a ceiling too low to stand up he stays crouched, but he never crouches by himself)
static const float BHS = 1.8f, BHC = 1.35f;   // body height standing / crouched (what the head needs under a ceiling)
static inline float bodyH() { return crS ? BHC : BHS; }
// ---- the leaves of a door as they stand now: solid at every angle, and only they are «the door» for the crosshair ----
struct Leaf { float x, z, yaw, h; };   // the middle, the direction, half the length
static inline int leafN(const Pc& p) { return p.type == 11 ? 2 : 1; }
static Leaf leafAt(const Pc& p, int k, float open) {
  float g = p.type == 11 ? (k ? -1.f : 1.f) : p.hinge < 0 ? -1.f : 1.f, pv = leafPiv(p.type), h = p.type == 11 ? pv*.5f - .005f : pv - .012f, a = open*DANG, ca = cosf(a), sa = sinf(a); Leaf l;
  loc2w(p, g*(pv - h*ca - sa*DHZ), -DHZ - h*sa + ca*DHZ, l.x, l.z); l.yaw = p.yaw - g*a; l.h = h; return l;
}
static const float LEAFT = .05f;   // half the thickness
static bool leafTouch(const Leaf& l, float& x, float& z) { float ax = x, az = z; pushOBB(x, z, l.x, l.z, l.yaw, l.h, LEAFT); return x != ax || z != az; }
static inline bool leafTall(const Pc& p) { return py < p.y + (p.type == 11 ? DBLH : DOORH) - .05f && py + bodyH() > p.y + .05f; }   // is the body as high as the door
static bool leafCross(const Leaf& l, float ax, float az, float bx, float bz) {   // does the way from a to b go through the leaf
  float c = cosf(l.yaw), s = sinf(l.yaw), u0 = (ax - l.x)*c - (az - l.z)*s, v0 = (ax - l.x)*s + (az - l.z)*c, u1 = (bx - l.x)*c - (bz - l.z)*s, v1 = (bx - l.x)*s + (bz - l.z)*c;
  if (v0*v1 >= 0.f) return false; float t = v0/(v0 - v1); return fabsf(u0 + (u1 - u0)*t) < l.h + .05f;
}
static void collidePcs(float ox, float oz); static bool ugDeep(float feet);
static bool leavesTouch(const Pc& d, float a, float x, float z, float* nx = 0, float* nz = 0) { bool t = false; for (int k = 0; k < leafN(d); k++) if (leafTouch(leafAt(d, k, a), x, z)) t = true; if (nx) { *nx = x; *nz = z; } return t; }
static bool doorPush(const Pc& d, float a, float h) {   // the leaf wants to be at a, but he stands there: he steps back from the door (outside) or into the room; true: he gives way
  float ax = px, az = pz, lx, lz; w2l(d, px, pz, lx, lz); float g = d.type == 11 ? (lx < 0.f ? -1.f : 1.f) : d.hinge < 0 ? -1.f : 1.f;
  if (lx*g < leafPiv(d.type)) { float dir = lz < -.25f ? -1.f : 1.f, st = 5.5f*h, wx, wz; loc2w(d, lx, lz + dir*st, wx, wz); px = wx; pz = wz; collidePcs(ax, az); float nx, nz; w2l(d, px, pz, nx, nz); if ((nz - lz)*dir > st*.5f) return true; px = ax; pz = az; }
  float qx, qz; leavesTouch(d, a, px, pz, &qx, &qz); px = qx; pz = qz; collidePcs(ax, az); if (!leavesTouch(d, a, px, pz, &qx, &qz) || hypotf(qx - px, qz - pz) < .02f) return true;   // behind the door: aside
  px = ax; pz = az; return false;
}
static void doorStep(float dt) {   // a heavy wooden door: it gathers speed, goes a little too far and comes back, shuts with a bump; it moves the player aside and waits when he cannot give way. Doors at rest cost nothing
  for (int i : pdoor) { Pc& d = pcs[i]; if (d.ov == 0.f && fabsf(d.tgt - d.open) < 1e-3f) { d.stk = 0.f; continue; } const float o0 = d.open;
    bool near = leafTall(d) && !ugDeep(py) && hypotf(px - d.x, pz - d.z) < 3.f; float T = fminf(dt, .1f); int n = max(1, (int)ceilf(T*120.f)); float h = T/n;
    for (int q = 0; q < n; q++) {
      bool sh = d.tgt < .5f, lt = sh && d.open < .05f; float w = sh ? (lt ? 16.f : 5.6f) : 7.f, z = sh ? (lt ? .7f : .42f) : .74f, a = d.open, v = d.ov + (w*w*(d.tgt - a) - 2.f*z*w*d.ov)*h; a += v*h; bool bump = false;
      if (a < 0.f) { a = 0.f; bump = v < -.5f; v = v < -.35f ? -v*.2f : 0.f; }
      if (near && leavesTouch(d, a, px, pz)) { if (!doorPush(d, a, h)) { d.ov = 0.f; break; } if (leavesTouch(d, a, px, pz)) { d.ov = fminf(fmaxf(v, -1.2f), 1.2f); continue; } }
      d.open = a; d.ov = v; if (bump) sfx(ironD(d) ? 153 : 25); }
    d.stk = fabsf(d.open - o0) < 1e-4f ? d.stk + T : 0.f; if (fabsf(d.tgt - d.open) < 2e-3f && fabsf(d.ov) < .02f) { d.open = d.tgt; d.ov = 0.f; }
    pcMat(pcx[i].M, d, pcx[i].M2); shDirty = true; }
}
static vector<int> pnl;   // scratch lists (no allocation per frame)
static float dblHW(int tier) { static const float o[5] = {2.22f, 2.22f, 2.225f, 2.22f, 2.21f}; return o[tier < 0 ? 0 : tier > 4 ? 4 : tier]*SC*FIT[10]; }   // half width of the opening of a double doorway in each tier
static void pushTri(float& x, float& z, const Pc& p) {   // push the player out of a triangle foundation (distance .4 from its sides)
  float e[4][4]; pcEdges(p, e); float best = -1e9f; int bk = 0;
  for (int k = 0; k < 3; k++) { float d = (x - e[k][0])*e[k][2] + (z - e[k][1])*e[k][3]; if (d > best) { best = d; bk = k; } }
  if (best >= .4f) return;
  x += e[bk][2]*(.4f - best); z += e[bk][3]*(.4f - best);
}
static float headRoom(float x, float z, float feet, float m = .3f); static float lidY = 1e9f;   // lidY: the ceiling over the place he took off from
static void stPush(const Pc& p, float H) {   // the stairs as an obstacle: of every part the piece that is too high to step on and too low to pass under
  const float f = py - p.y, up = airS ? fmaxf(f + .05f, fminf(f + STEP, fminf(lidY - .02f, headRoom(px, pz, py) - H) - p.y)) : f + STEP; if (f >= WHT[19] - .05f || f + H <= 0.f) return;   // up: as high as he can step (in the air only where he can climb: see lidY)
  for (int k = 0; k < 3; k++) { StP a = stPart(p, k);
    if (!a.dir) { if (a.y0 <= up || stLow(p, k, a, 0.f) >= f + H) continue; }
    else { float L = stRun(p), s0 = fmaxf(0.f, stInv(p, a, up)), s1 = k == 0 && p.hinge > 0 ? L : fminf(L, stInv(p, a, f + H + STT)); if (s1 <= s0) continue;
      const float sc = fminf(s1, stInv(p, a, f + 1.25f));   // beside the steps that reach to his chest at most he stands close to them, half over them: or he could not get from the top of the stairs to the doorway, past the first steps of the stairs that stand on them
      if (sc > s0) { StP b = a; if (b.dir == 1) { b.z0 = a.z1 - sc; b.z1 -= s0; } else if (b.dir == 2) { b.z1 = a.z0 + sc; b.z0 += s0; } else { b.x1 = a.x0 + sc; b.x0 += s0; } float ex = b.dir == 3 ? 0.f : .35f, ez = .35f - ex, cx, cz; loc2w(p, (b.x0 + b.x1)*.5f, (b.z0 + b.z1)*.5f, cx, cz); pushOBB(px, pz, cx, cz, p.yaw, (b.x1 - b.x0)*.5f - ex, (b.z1 - b.z0)*.5f - ez); s0 = sc; if (s1 <= s0) continue; }
      if (a.dir == 1) { a.z0 = a.z1 - s1; a.z1 -= s0; } else if (a.dir == 2) { a.z1 = a.z0 + s1; a.z0 += s0; } else { a.x1 = a.x0 + s1; a.x0 += s0; } }
    float cx, cz; loc2w(p, (a.x0 + a.x1)*.5f, (a.z0 + a.z1)*.5f, cx, cz); pushOBB(px, pz, cx, cz, p.yaw, (a.x1 - a.x0)*.5f, (a.z1 - a.z0)*.5f); }
}
static float stairY(float x, float z, float y) {   // the stairs under his feet (-1e6: none)
  if (!stN) return -1e6f; static vector<int> l; pcNear(x, z, 3.f, l); float g = -1e6f; for (int i : l) { const Pc& p = pcs[i]; if (!isStairK(p.type)) continue; float lx, lz; w2lc(p, x, z, lx, lz); g = fmaxf(g, p.y + stUp(p, lx, lz, y - p.y, true)); } return g;
}
static bool wallAbove(const Pc& p, const vector<int>& ids) {   // does another wall stand on this one
  float top = topOf(p); for (int i : ids) { const Pc& r = pcs[i]; if (isWallK(r.type) && fabsf(r.x - p.x) < .3f && fabsf(r.z - p.z) < .3f && fabsf(r.y - top) < .2f) return true; }
  return false;
}
static bool topFree(const Pc& p, const vector<int>& ids) { return !wallAbove(p, ids) && topOf(p) + bodyH() <= headRoom(px, pz, topOf(p)) + .01f; }   // can he stand on the top of this wall (nothing built on it, and room for the body, as it is now, under the ceiling)
static void collidePcs(float ox, float oz) {   // ox, oz: where he was a frame ago
  pcNear(px, pz, 4.f, pnl); PcView nv = {&pnl}; float hh = CELLW*.5f; const float H = bodyH(); bool lf = false;
  for (const auto& p : nv) if (isDoorK(p.type) && leafTall(p)) { lf = true; for (int k = 0; k < leafN(p); k++) { Leaf l = leafAt(p, k, p.open); if (leafCross(l, ox, oz, px, pz)) { px = ox; pz = oz; } leafTouch(l, px, pz); } }   // the leaves of doors, shut, open or on the way
  for (const auto& p : nv) {
    float top = topOf(p);
    if (p.type == 0) { float lx, lz; w2lc(p, px, pz, lx, lz); if (py < top - STEP && fabsf(lx) < hh + .6f && fabsf(lz) < hh + .6f) pushOBB(px, pz, p.x, p.z, p.yaw, hh, hh); }
    else if (p.type == 8) { if (py < top - STEP && inTri(p, px, pz, .6f)) pushTri(px, pz, p); }
    else if (isCeilK(p.type)) {   // the edge of a ceiling at the height of his body stops him like a wall (it used to throw him down under it); one he can step onto, or is already under, does not. Nor can he step onto it when there is no room for him above it: he used to get into the edge and fall through
      if (py < top - .05f && py + H > p.y + .01f && onFloorPc(p, px, pz, .4f) && !onFloorPc(p, ox, oz, 0.f) && (py < top - STEP || top + H > headRoom(px, pz, top) + .01f)) { if (p.type == 9) pushTri(px, pz, p); else pushOBB(px, pz, p.x, p.z, p.yaw, hh, hh); } }
    else if (isWallK(p.type)) {
      if (py + H <= p.y + .1f || py >= top - .1f) continue;
      if (py >= top - STEP && (strOn || topFree(p, pnl))) continue;   // (from the stairs he goes over the wall of the lower storey, whatever stands on it: that stops him by itself); the top of a wall (a half wall as well as a whole one) can be climbed: from STEP below it he is no longer pushed away
      if (p.type == 10) { float ow = dblHW(p.tier), ph = (HW[10] - ow)*.5f, pc = ow + ph; for (int sg = -1; sg <= 1; sg += 2) { float cx, cz; loc2w(p, sg*pc, 0, cx, cz); pushOBB(px, pz, cx, cz, p.yaw, ph, .15f); } }
      else if (p.type == 2) { float ph = (HW[2] - DOORHW)*.5f, pc = DOORHW + ph; for (int sg = -1; sg <= 1; sg += 2) { float cx, cz; loc2w(p, sg*pc, 0, cx, cz); pushOBB(px, pz, cx, cz, p.yaw, ph, .15f); } }
      else pushOBB(px, pz, p.x, p.z, p.yaw, HW[p.type], .15f);
    }
    else if (isStairK(p.type)) stPush(p, H);
    else if (isSolidK(p.type)) { int it = p.type - 12; if (py < p.y + IHT[it] - STEP) pushOBB(px, pz, p.x, p.z, p.yaw, IHX[it], IHZ[it]); }   // a wardrobe / a furnace is solid (a sleeping bag is walked over)
  }
  if (lf) for (const auto& p : nv) if (isDoorK(p.type) && leafTall(p)) for (int k = 0; k < leafN(p); k++) {   // a wall has pushed him back into a leaf: he stays where he was (unless this gets him out of it), so he is never squeezed through
    Leaf l = leafAt(p, k, p.open); auto deep = [&](float x, float z) { float ax = x, az = z; leafTouch(l, x, z); return hypotf(x - ax, z - az); }; float dn = deep(px, pz);
    if (leafCross(l, ox, oz, px, pz) || (dn > .02f && dn >= deep(ox, oz) - 1e-4f)) { px = ox; pz = oz; } }
}
static bool wallCross(float ax, float az, float bx, float bz, float feet) {   // does the way from a to b lead through a wall, or into a foundation / the edge of a ceiling? (whatever pushes him - a rock, a tree, a falling trunk - it must not push him through the house)
  static vector<int> l; pcNear(ax, az, 4.5f + hypotf(bx - ax, bz - az), l); const float H = bodyH();
  for (int i : l) { const Pc& p = pcs[i]; float top = topOf(p);
    if (isWallK(p.type)) { if (feet + H <= p.y + .1f || feet >= top - .1f || (feet >= top - STEP && (strOn || !wallAbove(p, l)))) continue;
      float u0, v0, u1, v1; w2lc(p, ax, az, u0, v0); w2lc(p, bx, bz, u1, v1); if (v0*v1 >= 0.f) continue; float t = v0/(v0 - v1), u = fabsf(u0 + (u1 - u0)*t), ow = p.type == 10 ? dblHW(p.tier) : p.type == 2 ? DOORHW : 0.f; if (u < HW[p.type] && u >= ow) return true; }
    else if (isBaseK(p.type) && feet < top - STEP && feet + H > p.y + .01f && onFloorPc(p, bx, bz, -.02f) && !onFloorPc(p, ax, az, -.02f)) return true; }
  return false;
}
// ---- monuments: GPU buffers of the models + the collision lists that come with them ----
struct MonBuf { GLuint vbo, ibo; int n, tex; bool cut, inn, deep; };   // deep: part of the tunnel under the ground
struct MonSh { GLuint vbo, ibo; int n; float b[6]; };   // b: bounds in the monument's own space
struct MonM { bool ok = false; int stage = 0, next = 0; vector<MonBuf> b; vector<MonSh> sh; vector<GLuint> tex; vector<float> box, cyl, loot, lad, floor, ug; float R = 18.f, y0 = -1.5f, y1 = 9.f; size_t own = 0; };   // own: how much of box is the building itself, the crates come after it
static const int NPROP = 5;   // the loot that stands in the monuments: common, military, weapon, elite crate, recycler (models NMON.. ; separate objects)
static const float PROPH[NPROP][3] = {{.44f, .475f, .425f}, {.67f, .21f, .285f}, {.58f, .34f, .255f}, {.7f, .3f, .33f}, {1.06f, .78f, .49f}};   // half sizes (x, y, z)
static MonM MO[NMON + NPROP];
// A crate that was emptied is gone for a quarter of an hour, then it stands in its place again with new loot. What is in it is the page's business; the number of a crate says which one it is
static unordered_map<int, float> crGone; static const float CRBACK = 900.f;
static inline int crId(size_t plat, size_t i) { return 1000000 + (int)plat*1000 + (int)i; }
static inline bool crHid(size_t plat, size_t i) { return !crGone.empty() && crGone.count(crId(plat, i)) > 0; }
static const float DEG2RAD = .0174532925f;
static int ugP = -1; static float ugStand = 0.f;   // ugStand: the floor under his feet while he is in there (what is well above it is over his head)
static void monCollide() {   // walls, machines and crates of the models: the same push-out as for building walls; low things (up to a step) are walked over, and what hangs higher than the body (standing or crouched) is passed under
  const float H = bodyH();
  for (size_t q = 0; q < plats.size(); q++) {
    const Plat& p = plats[q]; if (!p.mon) continue; const MonM& m = MO[p.mon - 1]; if (m.box.empty() && m.cyl.empty()) continue;
    float dx = px - p.x, dz = pz - p.z; if (dx*dx + dz*dz > (m.R + 6.f)*(m.R + 6.f)) continue;
    float c = cosf(p.yaw), s = sinf(p.yaw), lx = dx*c - dz*s, lz = dx*s + dz*c, ly = py - p.h;
    for (size_t k = 0; k + 6 < m.box.size(); k += 7) {
      const float* b = &m.box[k]; float top = b[1] + b[4], bot = b[1] - b[4]; if (ly >= top - STEP || ly + H <= bot + .03f || (k >= m.own && crHid(q, (k - m.own)/7))) continue;
      if (ugP == (int)q && p.h + bot >= ugStand + 1.75f) continue;   // under the ground a car or a roof over his head stops the jump (ugCeil), it does not push him sideways
      float r = fmaxf(b[3], b[5]) * 1.5f + .6f; if (fabsf(lx - b[0]) > r || fabsf(lz - b[2]) > r) continue;
      pushOBB(px, pz, p.x + b[0]*c + b[2]*s, p.z - b[0]*s + b[2]*c, p.yaw + b[6]*DEG2RAD, b[3], b[5]);
    }
    for (size_t k = 0; k + 4 < m.cyl.size(); k += 5) {
      const float* b = &m.cyl[k]; if (ly >= b[4] - STEP || ly + H <= b[3] + .03f) continue;
      float ex = lx - b[0], ez = lz - b[1], R = b[2] + .4f, d2 = ex*ex + ez*ez; if (d2 >= R*R) continue;
      float d = sqrtf(d2), nx = d > 1e-4f ? ex/d : 1.f, nz = d > 1e-4f ? ez/d : 0.f, tx = b[0] + nx*R, tz = b[1] + nz*R;
      px = p.x + tx*c + tz*s; pz = p.z - tx*s + tz*c; lx = tx; lz = tz;
    }
  }
}
static float monOver(float x, float z, float feet, float m) {   // the underside of the lowest thing of a monument right over a crouching player (1e9: none): under a gate left ajar he can neither stand up nor jump
  float best = 1e9f; for (const Plat& p : plats) { if (!p.mon) continue; const MonM& o = MO[p.mon - 1]; float dx = x - p.x, dz = z - p.z; if (o.box.empty() || dx*dx + dz*dz > (o.R + 6.f)*(o.R + 6.f)) continue;
    float c = cosf(p.yaw), s = sinf(p.yaw), lx = dx*c - dz*s, lz = dx*s + dz*c;
    for (size_t k = 0; k + 6 < o.own; k += 7) { const float* b = &o.box[k]; float bot = p.h + b[1] - b[4], r = b[3] + b[5] + m; if (bot < feet + BHC - .05f || bot >= best || fabsf(lx - b[0]) > r || fabsf(lz - b[2]) > r) continue;
      float ca = cosf(b[6]*DEG2RAD), sa = sinf(b[6]*DEG2RAD), ex = lx - b[0], ez = lz - b[2]; if (fabsf(ex*ca - ez*sa) < b[3] + m && fabsf(ex*sa + ez*ca) < b[5] + m) best = bot; } }
  return best;
}
static float monSurface(float x, float z, float feet, float g) {   // top of the floor, steps, stairs and low crates under (x, z) that the player can reach
  for (size_t q = 0; q < plats.size(); q++) {
    const Plat& p = plats[q]; if (!p.mon) continue; const MonM& m = MO[p.mon - 1]; if (m.box.empty()) continue;
    float dx = x - p.x, dz = z - p.z; if (dx*dx + dz*dz > (m.R + 6.f)*(m.R + 6.f)) continue;
    float c = cosf(p.yaw), s = sinf(p.yaw), lx = dx*c - dz*s, lz = dx*s + dz*c, ly = feet - p.h;
    for (size_t k = 0; k + 6 < m.box.size(); k += 7) {
      const float* b = &m.box[k]; float top = b[1] + b[4]; if (top > ly + STEP || p.h + top <= g || (k >= m.own && crHid(q, (k - m.own)/7))) continue;
      float r = fmaxf(b[3], b[5]) * 1.5f + .1f; if (fabsf(lx - b[0]) > r || fabsf(lz - b[2]) > r) continue;
      float ca = cosf(b[6]*DEG2RAD), sa = sinf(b[6]*DEG2RAD), ex = lx - b[0], ez = lz - b[2], bx = ex*ca - ez*sa, bz = ex*sa + ez*ca;
      if (fabsf(bx) < b[3] && fabsf(bz) < b[5]) g = p.h + top;
    }
    for (size_t k = 0; k + 4 < m.cyl.size(); k += 5) {
      const float* b = &m.cyl[k]; if (b[4] > ly + STEP || p.h + b[4] <= g) continue;
      float ex = lx - b[0], ez = lz - b[1]; if (ex*ex + ez*ez < b[2]*b[2]) g = p.h + b[4];
    }
  }
  return g;
}
static bool monFloorAt(float x, float z) {   // does a monument's own floor cover this spot? (the floor mask of the model, 1 m cells)
  for (size_t q = 0; q < plats.size(); q++) {
    const Plat& p = plats[q]; if (!p.mon) continue; const MonM& m = MO[p.mon - 1]; if (m.floor.size() < 4) continue;
    float dx = x - p.x, dz = z - p.z; if (dx*dx + dz*dz > (m.R + 6.f)*(m.R + 6.f)) continue;
    float c = cosf(p.yaw), s = sinf(p.yaw); int nx = (int)m.floor[2], nz = (int)m.floor[3], i = (int)floorf(dx*c - dz*s - m.floor[0]), j = (int)floorf(dx*s + dz*c - m.floor[1]);
    if (i >= 0 && j >= 0 && i < nx && j < nz && m.floor[4 + j*nx + i] > .5f) return true;
  }
  return false;
}
// Under the ground of a monument (ug = opening x0, x1, z0, z1, tunnel area x0, x1, z0, z1, floor, ceiling; the station has a pit, a shaft and a tunnel). The player gets in only through the
// opening and stays "below" while he is inside the area and lower than the ground; there the floor comes from the model's boxes instead of the terrain.
static bool ugLocal(const Plat& p, float x, float z, float& lx, float& lz) { float c = cosf(p.yaw), s = sinf(p.yaw), dx = x - p.x, dz = z - p.z; lx = dx*c - dz*s; lz = dx*s + dz*c; return true; }
static void ugStep(float x, float z, float feet) {
  int was = ugP; ugP = -1;
  for (size_t q = 0; q < plats.size(); q++) {
    const Plat& p = plats[q]; if (!p.mon) continue; const vector<float>& u = MO[p.mon - 1].ug; if (u.size() < 10) continue;
    float lx, lz; ugLocal(p, x, z, lx, lz);
    bool hole = lx > u[0] && lx < u[1] && lz > u[2] && lz < u[3] && feet < p.h + .6f;
    bool below = was == (int)q && lx > u[4] - .5f && lx < u[5] + .5f && lz > u[6] - .5f && lz < u[7] + .5f && feet < p.h - .3f;
    if (hole || below) { ugP = (int)q; return; }
  }
}
static float ugFloorY() { return plats[ugP].h + MO[plats[ugP].mon - 1].ug[8] - .02f; }
static bool ugDeep(float feet) { return ugP >= 0 && ugP < (int)plats.size() && plats[ugP].mon && feet < plats[ugP].h - 2.f; }   // in the shaft or the tunnel: nothing of the surface reaches him
static float ugCeil(float x, float z, float feet) {   // the lowest thing over his head while he is under the ground: the roof of the tunnel, the car over the pit
  if (ugP < 0 || ugP >= (int)plats.size() || !plats[ugP].mon) return 1e9f;
  const Plat& p = plats[ugP]; const MonM& m = MO[p.mon - 1]; float lx, lz, best = 1e9f; ugLocal(p, x, z, lx, lz);
  for (size_t k = 0; k + 6 < m.box.size(); k += 7) {
    const float* b = &m.box[k]; float bot = p.h + b[1] - b[4]; if (bot < ugStand + 1.75f || bot >= best || bot <= feet + .3f) continue;
    float ca = cosf(b[6]*DEG2RAD), sa = sinf(b[6]*DEG2RAD), ex = lx - b[0], ez = lz - b[2];
    if (fabsf(ex*ca - ez*sa) < b[3] + .2f && fabsf(ex*sa + ez*ca) < b[5] + .2f) best = bot - .02f;
  }
  return best;
}
// Ladders of the monuments: walk into one pushing forward to take hold of it; forward climbs (down when looking down), back goes down, «jump» or a sideways push lets go.
static int ladP = -1; static size_t ladK = 0;
static bool ladderStep(float dt, bool ctl, float fwd, float side, bool jump, float gy, float ox, float oz) {   // true: the player hangs on a ladder (no gravity this frame)
  if (!ctl || ladP >= (int)plats.size() || (ladP >= 0 && !plats[ladP].mon)) ladP = -1;
  if (!ctl) return false;
  auto seg = [&](const Plat& p, const vector<float>& L, size_t k, float* o) {   // world: bottom, top, the place to step off
    float c = cosf(p.yaw), s = sinf(p.yaw); for (int e = 0; e < 3; e++) { const float* v = &L[k + 3*e]; o[3*e] = p.x + v[0]*c + v[2]*s; o[3*e + 1] = p.h + v[1]; o[3*e + 2] = p.z - v[0]*s + v[2]*c; } };
  float g[9];
  if (ladP >= 0 && jump) { ladP = -1; return false; }
  if (ladP < 0) {
    if (!(fwd > .3f)) return false;
    for (size_t q = 0; q < plats.size() && ladP < 0; q++) {
      const Plat& p = plats[q]; if (!p.mon) continue; const MonM& m = MO[p.mon - 1];
      float dx = px - p.x, dz = pz - p.z; if (m.lad.empty() || dx*dx + dz*dz > (m.R + 6.f)*(m.R + 6.f)) continue;
      for (size_t k = 0; k + 8 < m.lad.size(); k += 9) {
        seg(p, m.lad, k, g); float t = fminf(1.f, fmaxf(0.f, (py - g[1])/fmaxf(g[4] - g[1], .01f))), d = hypotf(px - g[0] - (g[3] - g[0])*t, pz - g[2] - (g[5] - g[2])*t);
        bool up = py > g[1] - .8f && py < g[4] - .35f && d < .75f && pitch > -.55f;                  // from below or from the side
        bool down = py >= g[4] - .35f && py < g[4] + 1.4f && d < .9f && pitch < -.55f;              // from the top: look down and walk onto it
        if (up || down) { ladP = (int)q; ladK = k; if (down) py = fminf(py, g[4] - .05f); break; }
      }
    }
    if (ladP < 0) return false;
  }
  const Plat& p = plats[ladP]; const vector<float>& L = MO[p.mon - 1].lad; if (ladK + 8 >= L.size()) { ladP = -1; return false; }
  seg(p, L, ladK, g);
  if (fabsf(side) > .75f && fabsf(fwd) < .35f) { ladP = -1; return false; }
  float dir = fwd > .2f ? (pitch < -.55f ? -1.f : 1.f) : fwd < -.2f ? -1.f : 0.f;
  py += dir*2.6f*dt;
  if (dir > 0 && py >= g[4]) {   // the top: the next piece of the same ladder, or step off
    float n[9]; bool more = false;
    for (size_t k = 0; k + 8 < L.size() && !more; k += 9) if (k != ladK) { seg(p, L, k, n); if (hypotf(n[0] - g[3], n[2] - g[5]) < .5f && fabsf(n[1] - g[4]) < .5f) { ladK = k; more = true; } }
    if (!more) { px = g[6]; py = g[7]; pz = g[8]; vy = 0; ladP = -1; return true; }
    seg(p, L, ladK, g);
  } else if (dir < 0 && py <= gy + .02f) { py = gy; ladP = -1; return false; }
  else if (dir < 0 && py <= g[1]) {   // the bottom of this piece: the one below it, or let go
    float n[9]; bool more = false;
    for (size_t k = 0; k + 8 < L.size() && !more; k += 9) if (k != ladK) { seg(p, L, k, n); if (hypotf(n[3] - g[0], n[5] - g[2]) < .5f && fabsf(n[4] - g[1]) < .5f) { ladK = k; more = true; } }
    if (!more) { py = g[1]; ladP = -1; return false; }
    seg(p, L, ladK, g);
  }
  float t = fminf(1.f, fmaxf(0.f, (py - g[1])/fmaxf(g[4] - g[1], .01f))), k = fminf(1.f, 9.f*dt);
  px = ox + (g[0] + (g[3] - g[0])*t - ox)*k; pz = oz + (g[2] + (g[5] - g[2])*t - oz)*k; vy = 0;
  return true;
}
static float headRoom(float x, float z, float feet, float m) {   // the underside of the lowest ceiling over (x, z) that is above the feet (1e9: none)
  static vector<int> hl; pcNear(x, z, 4.f, hl); PcView nv = {&hl}; float best = 1e9f;
  best = ugCeil(x, z, feet);
  for (const auto& p : nv) if (isCeilK(p.type) && p.y > feet + .3f && p.y < best && onFloorPc(p, x, z, m)) best = p.y; else if (isStairK(p.type)) { float lx, lz; w2l(p, x, z, lx, lz); for (int k = p.hinge > 0 ? 2 : 0; k < 3; k++) { StP a = stPart(p, k); if (lx < a.x0 - m || lx > a.x1 + m || lz < a.z0 - m || lz > a.z1 + m) continue; float y = p.y + stLow(p, k, a, fmaxf(0.f, stS(a, lx, lz) - m)); if (y > feet + .3f && y < best) best = y; } }   // (the underside of stairs too) (the head is round: .3 beyond the edge of the slab it already touches it, so on the top of a wall under the edge of a ceiling he has to crouch too)
  return best;
}
static float cliffTop(float x, float z); static float rkFloor(float x, float z, float y); static int floorTier(float x, float z, float y); static bool stoneAt(float x, float z, float y); static bool cliffIn(float x, float z, float y); static bool farOn = true; static float farK = 1.f;
static float surfaceY(float x, float z, float feet, float base) {
  static vector<int> sl; pcNear(x, z, 4.f, sl); PcView nv = {&sl}; float g = base, hh = CELLW*.5f, sg = -1e6f;   // sg: the place beside a flight of stairs, when there is nothing right under him
  for (const auto& p : nv) {
    if (p.type == 0) { float lx, lz; w2lc(p, x, z, lx, lz); float top = topOf(p); if (fabsf(lx) < hh + .01f && fabsf(lz) < hh + .01f && feet >= top - STEP) g = fmaxf(g, top); }
    else if (p.type == 6) { float lx, lz; w2lc(p, x, z, lx, lz); float top = topOf(p); if (fabsf(lx) < hh + .01f && fabsf(lz) < hh + .01f && feet >= top - STEP) g = fmaxf(g, top); }   // (from below the head stops at it, so it never catches him from underneath)
    else if (p.type == 8) { float top = topOf(p); if (feet >= top - STEP && inTri(p, x, z, .01f)) g = fmaxf(g, top); }
    else if (p.type == 9) { float top = topOf(p); if (inTri(p, x, z, .01f) && feet >= top - STEP) g = fmaxf(g, top); }
    else if (isStairK(p.type)) { float lx, lz; w2lc(p, x, z, lx, lz); g = fmaxf(g, p.y + stUp(p, lx, lz, feet + STEP - p.y)); sg = fmaxf(sg, p.y + stUp(p, lx, lz, feet + .3f - p.y, true)); }
    else if (isSolidK(p.type)) { int it = p.type - 12; float lx, lz; w2lc(p, x, z, lx, lz); float top = p.y + IHT[it]; if (fabsf(lx) < IHX[it] + .3f && fabsf(lz) < IHZ[it] + .3f && feet >= top - STEP) g = fmaxf(g, top); }
    else if (isWallK(p.type)) { float top = topOf(p); if (feet < top - STEP || top <= g) continue; float lx, lz; w2lc(p, x, z, lx, lz); if (fabsf(lx) < HW[p.type] + .3f && fabsf(lz) < .5f && !wallAbove(p, sl) && top + bodyH() <= headRoom(x, z, top) + .01f) g = top; }   // the top of any wall with nothing built on it is a place to stand (the body counts, not just a point: .15 of the wall + .35 of the player); under a ceiling only if the body, standing or crouched as it is, fits between
  }
  if (sg > g && g < feet - .9f) g = sg;
  if (feet > base - 2.f) g = fmaxf(g, rkFloor(x, z, feet + (airS ? .35f : .55f)));   // on a rock
  return monSurface(x, z, feet, g);
}
// ---- world nodes (trees, rocks, ore, bushes): 64x64 unit chunks in a hash grid, structure of arrays inside a chunk ----
static const int NCS = 64;
// Plants: one entry per model in models/tree_assets, in the order of NAMES in index.html. The node type of a plant is 20 + index.
enum { P_OAK1 = 20, P_OAK2, P_OAK3, P_BIRCHS, P_BIRCHT1, P_BIRCHT2, P_SPRS, P_SPRM, P_SPRT, P_BUSHT, P_BUSHW, P_BUSHH, P_BUSHD, P_SAG1, P_SAG2, P_BARREL, P_PEAR };
struct Sp { const char* nm; float rad; int kind; };   // rad: trunk collision radius at scale 1 (bushes: size of the soft zone) | kind: 0 tree (wood) | 1 bush (soft, nothing to harvest) | 2 cactus (water) | 3 cactus (wood)
static const int NSP = 17;
static const Sp SPC[NSP] = {
  {"oak_01", .75f, 0}, {"oak_02", .88f, 0}, {"oak_03", .6f, 0},
  {"birch_short_01", .34f, 0}, {"birch_tall_01", .36f, 0}, {"birch_tall_02", .36f, 0},
  {"spruce_small_01", .42f, 0}, {"spruce_mid_01", .5f, 0}, {"spruce_tall_01", .58f, 0},
  {"bush_tall_01", 1.f, 1}, {"bush_wide_01", 1.4f, 1}, {"bush_hedge_01", 1.5f, 1}, {"bush_dry_01", 1.f, 1},
  {"cactus_saguaro_01", .55f, 3}, {"cactus_saguaro_02", .6f, 3}, {"cactus_barrel_01", .55f, 2}, {"cactus_pear_01", .5f, 2}};
static void trLoadStep();   // uploads the plant models, defined with the plant runtime further down
static bool trDone();   // ... and whether all of them are uploaded
static void monLoadStep();   // takes over the monument models, defined with the platform props
static void fellStep(float dt);   // felled trees: defined with the plants
static void fellCollide();
static void streamWorld(bool force);   // defined with the streaming code further down
EM_JS(void, ldSet, (int b), { window.LDB = b; });   // what the game has finished loading (bits, see loadReport): the start menu's loading screen waits for it
static bool strBusy = true;   // streamWorld still had something to build this frame
static int ldFr = 0;   // frames drawn since the last piece was taken over
static int strQuiet = 0;      // frames in a row in which it had nothing left to do
struct Cell { unsigned vbo[2]; int n[2]; float y0, y1; signed char band; bool dirty, built; vector<float> cm; };   // cm: the instances of the rock models in it (17 floats: matrix, shape)
// one 32x32 static batch: [0] opaque, [1] alpha-tested
static bool instOk = false;
struct NChunk { int cx, cz, n, dead; bool mod; vector<float> x, z, y, t, sc, rt, sn; vector<int> type, hp;   // sc / rt / sn: scale, yaw and snow amount of a plant
    vector<signed char> cell; Cell c[4]; };
static unordered_map<long long, NChunk*> nchm;
struct DeadRef { NChunk* c; int i; }; static vector<DeadRef> deadList;   // harvested nodes waiting to respawn (event driven, nothing else is touched)
static int nodeHp(int ty) { if (ty >= 20) { int k = SPC[ty - 20].kind; return k == 1 ? 1 : k == 2 ? 3 : 5; } return ty == 1 || ty == 5 || ty == 6 ? 9 : 1; }
static void ndTurn(float x, float z, float& ca, float& sa);   // which way an ore boulder is turned (defined with its mesh)
static NChunk* ncFind(int cx, int cz) { auto it = nchm.find(ckey(cx, cz)); return it == nchm.end() ? 0 : it->second; }
static float polyD(const float (*v)[2], int n, float x, float z) {   // distance from a point to a convex polygon (0: inside)
  bool pos = false, neg = false; float b = 1e9f;
  for (int i = 0; i < n; i++) { const float *p = v[i], *q = v[(i + 1) % n]; float ex = q[0] - p[0], ez = q[1] - p[1], wx = x - p[0], wz = z - p[1], c = ex*wz - ez*wx, t = fminf(fmaxf((wx*ex + wz*ez)/(ex*ex + ez*ez), 0.f), 1.f); (c > 0.f ? pos : neg) = true; b = fminf(b, hypotf(wx - ex*t, wz - ez*t)); }
  return pos && neg ? b : 0.f;
}
static bool nodeIn(const float (*v)[2], int n, float m, int* ty = 0) {   // does a tree, a cactus or a boulder stand in this polygon (m: a little of it may)
  float x = 0.f, z = 0.f; for (int i = 0; i < n; i++) { x += v[i][0]/n; z += v[i][1]/n; } int cx = (int)floorf(x/NCS), cz = (int)floorf(z/NCS);
  for (int j = cz - 1; j <= cz + 1; j++) for (int i = cx - 1; i <= cx + 1; i++) { const NChunk* c = ncFind(i, j); if (!c) continue;
    for (int k = 0; k < c->n; k++) { int t = c->type[k]; if (c->hp[k] <= 0 || fabsf(c->x[k] - x) > 5.f || fabsf(c->z[k] - z) > 5.f || (t >= 20 && SPC[t - 20].kind == 1)) continue; float r = t >= 20 ? SPC[t - 20].rad*c->sc[k] : 1.25f; if (polyD(v, n, c->x[k], c->z[k]) < r - m) { if (ty) *ty = t; return true; } } }
  return false;
}
static bool builtOn(float x, float z, float r) {   // is something built here: what was cut down or broken does not grow back into a house
  static vector<int> l; pcNear(x, z, 5.5f, l); for (int i : l) if (isBaseK(pcs[i].type)) { float A[4][2]; int n = pcPoly(pcs[i], A); if (polyD(A, n, x, z) < r) return true; } return false;
}
static void nodeStep(float dt) {   // collision with the nodes around the player (3x3 chunks) + respawn timers
  int cx = (int)floorf(px/NCS), cz = (int)floorf(pz/NCS);
  for (int j = cz - 1; j <= cz + 1; j++) for (int i = cx - 1; i <= cx + 1; i++) {
    NChunk* c = ncFind(i, j); if (!c) continue;
    for (int k = 0; k < c->n; k++) {
      float nx = c->x[k], nz = c->z[k]; if (c->hp[k] <= 0 || fabsf(nx - px) > 3.f || fabsf(nz - pz) > 3.f) continue;   // cheap reject first: nothing farther than 3 can touch the player
      int ty = c->type[k];
      if (ty >= 20) { const Sp& sp = SPC[ty - 20]; float r = sp.rad*c->sc[k];
        if (sp.kind == 1) { float bx = px - nx, bz = pz - nz; if (bx*bx + bz*bz < r*r*.6f) inBush = true; }   // bushes are soft: walk through, the leaves rustle
        else { float dx = px - nx, dz = pz - nz, d2 = dx*dx + dz*dz, rr = r + .4f; if (d2 < rr*rr && d2 > 1e-8f) { float d = sqrtf(d2); px = nx + dx/d*rr; pz = nz + dz/d*rr; } } }   // a round trunk: a round collider
      else { float ca, sa; ndTurn(nx, nz, ca, sa); float dx = px - nx, dz = pz - nz, lx = dx*ca - dz*sa, lz = dx*sa + dz*ca, A = 1.52f, B = 1.2f, q = lx*lx/(A*A) + lz*lz/(B*B);   // ore boulder: an oval collider that turns with the mesh
        if (q < 1.f) { if (q > 1e-6f) { float f = 1.f/sqrtf(q); lx *= f; lz *= f; } else lx = A; px = nx + lx*ca + lz*sa; pz = nz - lx*sa + lz*ca; } }
    }
  }
  for (size_t q = 0; q < deadList.size();) {
    NChunk* c = deadList[q].c; int i = deadList[q].i;
    if ((c->t[i] -= dt) <= 0) { if (hypotf(c->x[i] - px, c->z[i] - pz) < 3.f || builtOn(c->x[i], c->z[i], 1.6f)) { c->t[i] = 5.f; q++; continue; }   // (nor right where the player stands)
      c->hp[i] = nodeHp(c->type[i]); c->c[c->cell[i]].dirty = true; c->dead--; deadList[q] = deadList.back(); deadList.pop_back(); shDirty = true; } else q++;
  }
}
struct Ray { float e[3], d[3]; };
static float rayD(const Ray& r, float sx, float sy, float sz) {   // distance from the view ray to a point (large if behind / too far)
  float vx = sx - r.e[0], vy = sy - r.e[1], vz = sz - r.e[2], t = vx*r.d[0] + vy*r.d[1] + vz*r.d[2];
  if (t < .3f || t > 11.f) return 1e9f;
  float cx = r.e[0] + r.d[0]*t - sx, cy = r.e[1] + r.d[1]*t - sy, cz = r.e[2] + r.d[2]*t - sz;
  return sqrtf(cx*cx + cy*cy + cz*cz) + .03f*t;
}
static float rayEdge(const Ray& r, float cx, float cy, float cz, float yaw, float hw, float& at) {   // how far from the crosshair the top edge of a wall is seen (the tangent of the angle); at: how far along the ray
  float ux = cosf(yaw), uz = -sinf(yaw), wx = r.e[0] - cx, wy = r.e[1] - cy, wz = r.e[2] - cz, b = r.d[0]*ux + r.d[2]*uz, dd = r.d[0]*wx + r.d[1]*wy + r.d[2]*wz, e = ux*wx + uz*wz, q = fminf(fmaxf((e - b*dd)/fmaxf(1.f - b*b, 1e-3f), -hw), hw);
  float vx = ux*q - wx, vy = -wy, vz = uz*q - wz; at = vx*r.d[0] + vy*r.d[1] + vz*r.d[2]; if (at < .2f) return 1e9f; return sqrtf(fmaxf(vx*vx + vy*vy + vz*vz - at*at, 0.f))/at;
}
static float rayArea(const Ray& r, float cx, float cz, float yaw, float y) {   // distance from the ray to a square cell (5 sample points)
  static const float o[5][2] = {{0, 0}, {.5f, 0}, {-.5f, 0}, {0, .5f}, {0, -.5f}};
  Pc e = {0, cx, 0, cz, yaw, 1, 0, 0}; float d = 1e9f, hh = CELLW*.5f;
  for (int i = 0; i < 5; i++) { float sx, sz; loc2w(e, o[i][0]*hh, o[i][1]*hh, sx, sz); d = fminf(d, rayD(r, sx, y, sz)); }
  return d;
}
static const int BPT[12] = {0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 19, 20};   // the page's plan list -> piece kind
static const float SPEARR = 2.f, TOOLR = 1.45f;   // how far a blow goes: as far as the thing in the hands is seen to go (its head comes out a good metre from the eye and the arms stretch the rest)
static inline float reachP(float R) { return R + .65f*fmaxf(0.f, -sinf(pitch)); }   // what lies at his feet he bends down to
static int hIdx = -1, hUp = -1; static bool hOk = false; static char hWhy[96];   // hammer: the piece under the crosshair (hUp: the one an improvement is for), does the chosen action work on it, if not why
EM_JS(void, htSet, (int t, int tier, int c, int ut, int utier, int uc), { window.HT = t < 0 ? null : [t, tier, c]; window.HU = ut < 0 ? null : [ut, utier, uc]; });
static int upHave(int t) { return t == 1 ? wood : t == 2 ? stone : t == 3 ? metal : t == 4 ? hqm : wood; }
static void upPay(int t, int c) { if (t == 1) wood -= c; else if (t == 2) stone -= c; else if (t == 3) metal -= c; else if (t == 4) hqm -= c; }
static const char* RESG[5] = {"дерева", "дерева", "камня", "металла", "МВК"};
static float boxHit(const Ray& r, const Pc& p, float cx, float y0, float y1, float cz, float hx, float hz); static float leafRayD(const Ray& r, const Pc& p);
static float stairRay(const Ray& r, const Pc& p, float* bx = 0) {   // the ray and the steps, as they look: one sees through under the flights that stand on posts. bx: the box that is hit (x, z of its middle, bottom, top, half sizes)
  const float h = CELLW*.5f, R = stR(); float best = 1e9f; if (boxHit(r, p, 0.f, -.3f, WHT[19], 0.f, h, h) > 1e8f) return best; const bool full = p.tier == 2 && p.hinge > 0;
  auto one = [&](float x0, float x1, float z0, float z1, float y0, float y1) { float cx = (x0 + x1)*.5f, cz = (z0 + z1)*.5f, hx = (x1 - x0)*.5f, hz = (z1 - z0)*.5f, d = boxHit(r, p, cx, y0, y1, cz, hx, hz); if (d < best) { best = d; if (bx) { bx[0] = cx; bx[1] = cz; bx[2] = y0; bx[3] = y1; bx[4] = hx; bx[5] = hz; } } };
  for (int k = 0; k < 3; k++) { StP a = stPart(p, k); if (!a.dir) { one(a.x0, a.x1, a.z0, a.z1, full ? 0.f : a.y0 - (p.tier == 0 ? .11f : .2f), a.y0); continue; } float t = stRun(p)/(SRN - 1);
    for (int i = 1; i < SRN; i++) { float y1 = a.y0 + i*R, y0 = k == 0 ? (full ? 0.f : fmaxf(0.f, y1 - R - .2f)) : y1 - R - .2f, s0 = (i - 1)*t, s1 = i*t; if (a.dir == 1) one(a.x0, a.x1, a.z1 - s1, a.z1 - s0, y0, y1); else if (a.dir == 2) one(a.x0, a.x1, a.z0 + s0, a.z0 + s1, y0, y1); else one(a.x0 + s0, a.x0 + s1, a.z0, a.z1, y0, y1); } }
  return best;
}
static float hamRay(const Ray& r, const Pc& p, float& hole) {   // how far along the view ray the piece itself is hit (1e9: not at all); hole: ... the opening of a doorway or a window is looked through
  hole = 1e9f; if (isStairK(p.type)) return stairRay(r, p); if (isDoorK(p.type)) return leafRayD(r, p); if (isItemK(p.type)) return boxHit(r, p, 0.f, 0.f, IHT[p.type - 12], 0.f, IHX[p.type - 12], IHZ[p.type - 12]);
  if (isWallK(p.type)) { const float T = .12f, w = HW[p.type], h = WHT[p.type]; float oh, y0 = 0.f, y1; if (p.type == 2) { oh = DOORHW; y1 = DOORH; } else if (p.type == 10) { oh = dblHW(p.tier); y1 = DBLH; } else if (p.type == 3) { oh = .75f; y0 = .8f; y1 = 2.4f; } else return boxHit(r, p, 0.f, 0.f, h, 0.f, w, T);
    hole = boxHit(r, p, 0.f, y0, y1, 0.f, oh, .02f); float m = (w + oh)*.5f, e = (w - oh)*.5f, d = fminf(boxHit(r, p, -m, 0.f, h, 0.f, e, T), boxHit(r, p, m, 0.f, h, 0.f, e, T)); d = fminf(d, boxHit(r, p, 0.f, y1, h, 0.f, oh, T)); if (y0 > 0.f) d = fminf(d, boxHit(r, p, 0.f, 0.f, y0, 0.f, oh, T)); return d; }
  float y1 = topOf(p) - p.y, hh = CELLW*.5f, y0 = isCeilK(p.type) ? fminf(0.f, y1 - .12f) : 0.f; if (!isTriK(p.type)) return boxHit(r, p, 0.f, y0, y1, 0.f, hh, hh);
  for (float t = 0.f; t < 6.f; t += .05f) { float y = r.e[1] + r.d[1]*t - p.y; if (y >= y0 && y <= y1 && onFloorPc(p, r.e[0] + r.d[0]*t, r.e[2] + r.d[2]*t, 0.f)) return t; } return 1e9f;
}
// ---- where he looks: every piece is placed by the point the crosshair is on ----
struct Aim { int kind, i; float t, x, y, z; };   // kind: 0 nothing near, 1 the ground, 2 the top of a floor / a ceiling (i), 3 a wall or a door (i), 4 a ceiling from below, 5 the side of a foundation
static Aim aimAt(const Ray& r, const vector<int>& ids, float far) {   // the first thing the view ray meets (through the openings of doorways and windows; furniture and stairs do not count)
  Aim a = {0, -1, far, 0.f, 0.f, 0.f};
  for (int i : ids) { const Pc& p = pcs[i]; if (isItemK(p.type) || isStairK(p.type)) continue; float d = 1e9f, ho; int k = 3;
    if (isBaseK(p.type)) { float top = topOf(p); k = 0; if (r.e[1] > top && r.d[1] < -1e-3f) { float t = (top - r.e[1])/r.d[1]; if (onFloorPc(p, r.e[0] + r.d[0]*t, r.e[2] + r.d[2]*t, 0.f)) { d = t; k = 2; } }
      if (!k) { d = hamRay(r, p, ho); k = isCeilK(p.type) ? (r.d[1] > 0.f && r.e[1] + r.d[1]*d < top - .08f ? 4 : 2) : 5; } }
    else d = hamRay(r, p, ho);
    if (d < a.t) { a.t = d; a.kind = k; a.i = i; } }
  auto under = [&](float t) { return r.e[1] + r.d[1]*t <= meshH(r.e[0] + r.d[0]*t, r.e[2] + r.d[2]*t); };
  for (float t = .4f, q = 0.f; t < a.t; q = t, t += .25f) if (under(t)) { float lo = q, hi = t; for (int k = 0; k < 7; k++) { float m = (lo + hi)*.5f; (under(m) ? hi : lo) = m; } if (hi < a.t) { a.t = hi; a.kind = 1; a.i = -1; } break; }
  a.x = r.e[0] + r.d[0]*a.t; a.y = r.e[1] + r.d[1]*a.t; a.z = r.e[2] + r.d[2]*a.t; return a;
}
static int doorFrame(const Pc& d) {   // the doorway a door hangs in
  static vector<int> l; pcNear(d.x, d.z, 1.f, l); for (int i : l) { const Pc& p = pcs[i]; if (p.type == (d.type == 11 ? 10 : 2) && fabsf(p.x - d.x) < .3f && fabsf(p.z - d.z) < .3f && fabsf(p.y - d.y) < .5f) return i; } return -1;
}
static int hammerPick(const Ray& rr, bool up, float* dist = 0) {   // the piece the crosshair is on: the first one the view ray meets. up: for an improvement things are looked through and a door means its doorway
  static vector<int> hl; pcNear(px, pz, 9.f, hl); int best = -1, bh = -1; float bd = 6.f, hd = 3.6f;
  for (int i : hl) { const Pc& p = pcs[i]; if (up && isItemK(p.type)) continue; int k = i; float ho, d = hamRay(rr, p, ho); if (d < bd) { if (up && isDoorK(p.type) && (k = doorFrame(p)) < 0) continue; bd = d; best = k; } if (ho < hd) { hd = ho; bh = i; } }
  const bool hl_ = bh >= 0 && (best < 0 || bd > hd + 1.2f); if (dist) *dist = hl_ ? hd : bd; return hl_ ? bh : best;   // looked through an opening and there is nothing close behind it: the doorway / the window wall is meant
}
// The piece under the mallet glows: grey while aimed, green when «improve» is hovered in the ring, red for «demolish»; a shimmering overlay that eases in and fades out (a few entries, so the old one can fade while a new one grows)
struct Hl { Pc p; float k, col[3]; bool live; };
static Hl hls[4];
static const float HLG[3] = {.82f, .85f, .9f}, HLU[3] = {.2f, 1.f, .3f}, HLR[3] = {1.f, .15f, .1f};
static bool hlSame(const Pc& a, const Pc& b) { return a.type == b.type && fabsf(a.x - b.x) < .02f && fabsf(a.y - b.y) < .02f && fabsf(a.z - b.z) < .02f; }
static Hl* hlFree() { Hl* b = &hls[0]; for (auto& h : hls) { if (h.k <= .005f && !h.live) return &h; if (!h.live && (b->live || h.k < b->k)) b = &h; } b->live = false; return b; }
static void hlFlash(const Pc& p, const float* col) {   // an action was done: the piece flashes once and fades away
  Hl* h = nullptr; for (auto& e : hls) if (e.k > .005f && hlSame(e.p, p)) { h = &e; break; }
  if (!h) h = hlFree();
  h->p = p; h->k = 1.f; h->live = false; memcpy(h->col, col, 12);
}
static void hlStep(float dt) {
  bool want = mode == 4 && hIdx >= 0 && hIdx < (int)pcs.size() && !invOpen;
  Hl* cur = nullptr; for (auto& h : hls) if (h.live) cur = &h;
  if (cur && (!want || !hlSame(cur->p, pcs[hIdx]))) { cur->live = false; cur = nullptr; }
  if (want && !cur) { cur = hlFree(); cur->p = pcs[hIdx]; cur->k = 0.f; cur->live = true; memcpy(cur->col, HLG, 12); }
  if (cur) {
    const Pc& p = pcs[hIdx]; cur->p = p; int hv = gk(21); const float* tc = HLG;
    if (hv == 6) tc = HLR; else if (hv == 7) tc = isDoorK(p.type) || isItemK(p.type) ? HLU : HLG; else if (hv >= 1 && hv <= 4 && !isDoorK(p.type) && !isItemK(p.type) && p.tier < hv) tc = HLU;
    float f = fminf(1.f, dt*9.f); for (int i = 0; i < 3; i++) cur->col[i] += (tc[i] - cur->col[i])*f;
  }
  for (auto& h : hls) { if (h.live) h.k = fminf(1.f, h.k + dt*4.f); else if (h.k > 0.f) h.k = fmaxf(0.f, h.k - dt*1.5f); }
  if (pcDbg()) { float k = 0.f; Hl* c2 = nullptr; for (auto& h : hls) if (h.live) c2 = &h; if (c2) { k = c2->k; hlInfo(1.f, k, c2->col[0], c2->col[1], c2->col[2]); } else hlInfo(0.f, (float)hIdx, (float)mode, (float)want, 0.f); }
}
static const char* pkWhy(const Pc& p, bool mal);
static int hSee = -1; static float hD = 9.f;   // the piece under the crosshair while the mallet is in his hands (it may be out of reach: then it only shows what is left of it); hD: how far it is
static void updHammer() {
  float cp = cosf(pitch); Ray rr = {{px, py + eyeH(), pz}, {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}};
  int a = gk(20), hv = gk(21), q, far; float dq = 9.f, du = 9.f; const float R = reachP(TOOLR); q = hammerPick(rr, false, &dq); hUp = hammerPick(rr, true, &du); hSee = q; const bool im = (hv ? hv : a) >= 1 && (hv ? hv : a) <= 4; hIdx = im ? hUp : q; far = hIdx >= 0 && (im ? du : dq) > R; if (far) hIdx = -1; hOk = false; hWhy[0] = 0; hD = im ? du : dq;
  { static int last[6] = {-9, 0, 0, 0, 0, 0}; int t[6] = {-1, 0, 0, -1, 0, 0}; if (q >= 0) { t[0] = pgT(pcs[q]); t[1] = pcs[q].tier; t[2] = COST[pcs[q].type]; } if (hUp >= 0) { t[3] = pgT(pcs[hUp]); t[4] = pcs[hUp].tier; t[5] = COST[pcs[hUp].type]; } if (memcmp(t, last, sizeof t)) { memcpy(last, t, sizeof t); htSet(t[0], t[1], t[2], t[3], t[4], t[5]); } }
  if (hIdx >= 0) {
    const Pc& p = pcs[hIdx];
    if (a >= 1 && a <= 4) {
      if (isDoorK(p.type)) snprintf(hWhy, sizeof hWhy, "Дверь не улучшается");
      else if (isItemK(p.type)) snprintf(hWhy, sizeof hWhy, "Предмет не улучшается");
      else if (p.tier >= a) snprintf(hWhy, sizeof hWhy, "Уже улучшено");
      else { if (upHave(a) < COST[p.type]*TMUL[a]) snprintf(hWhy, sizeof hWhy, "Не хватает %s", RESG[a]); else hOk = true; }
    } else if (a == 5) {
      if (isWallK(p.type) || p.type == 7 || isItemK(p.type) || isStairK(p.type)) hOk = true; else snprintf(hWhy, sizeof hWhy, "Эту деталь не повернуть");
    } else if (a == 6) { if (isDoorK(p.type) || isItemK(p.type)) snprintf(hWhy, sizeof hWhy, "Выбери «Подобрать»"); else hOk = true;
    } else if (a == 7) { const char* w = isDoorK(p.type) || isItemK(p.type) ? pkWhy(p, true) : "Подобрать можно дверь или вещь"; if (w) snprintf(hWhy, sizeof hWhy, "%s", w); else hOk = true; }
    else snprintf(hWhy, sizeof hWhy, "Выберите действие в меню киянки");
  } else snprintf(hWhy, sizeof hWhy, far ? "Подойди ближе" : "Наведите на постройку");
}
EM_JS(void, hpAim, (int type, int tier, int hp, int mx), { if (window.hpShow) window.hpShow(type, tier, hp, mx, 1); });
static void hamHp(bool on) {   // with the mallet in his hands he sees how much is left of whatever he looks at: a piece of a building, a door, a thing (type -1: he looks at nothing)
  static int last[4] = {-1, 0, 0, 0}; int t[4] = {-1, 0, 0, 0}; if (on && mode == 4 && hSee >= 0 && hSee < (int)pcs.size()) { const Pc& p = pcs[hSee]; t[0] = pgT(p); t[1] = p.tier; t[2] = hpN(p); t[3] = (int)hpMax(p); }
  if (memcmp(t, last, sizeof t)) { memcpy(last, t, sizeof t); hpAim(t[0], t[1], t[2], t[3]); }
}
static int stairBad(const Pc& s, int self) {   // what is in the way of stairs there: 0 nothing, 1 furniture, 2 the player, 3 a ceiling over them, 4 other stairs
  static vector<int> l; pcNear(s.x, s.z, 5.f, l); float C[4][2]; pcPoly(s, C);
  for (int i : l) { if (i == self) continue; const Pc& q = pcs[i]; float B[4][2];
    if (isCeilK(q.type) && q.y > s.y + .3f && q.y < s.y + WHT[19] + .2f) { int n = pcPoly(q, B); if (polyHit(C, 4, B, n, .08f)) return 3; }
    else if (isStairK(q.type) && fabsf(q.y - s.y) < WHT[19] - .3f) { pcPoly(q, B); if (polyHit(C, 4, B, 4, .08f)) return 4; }
    else if (isItemK(q.type)) { pcItemPoly(q, B); if (stOver(s, B, q.y, q.y + IHT[q.type - 12])) return 1; } }
  float P[4][2]; itemPoly(px, pz, s.yaw, .3f, .3f, P); return stOver(s, P, py + STEP, py + bodyH()) ? 2 : 0;
}
static const char* stairWhy(int b) { return b == 1 ? "Мешает мебель" : b == 2 ? "Отойди: ты стоишь на этом месте" : b == 3 ? "Мешает потолок: над лестницей нужен проём" : "Здесь уже лестница"; }
static int usePick(); static int ghDoor = -1;   // the lock in the hands: the door it goes on
static void lockAim() {
  int i = usePick(); gh.on = gh.ok = false; gh.type = 18; gh.why[0] = 0; ghDoor = -1;
  if (i < 0 || !isDoorK(pcs[i].type)) { gh.on = true; gh.y = -1e4f; WHY("Наведите на дверь"); return; }
  gh.on = true; if (pcs[i].lk) { gh.y = -1e4f; WHY("Замок уже стоит"); return; } gh.ok = true; gh.y = pcs[i].y; ghDoor = i;
}
static bool foreignAt(float x, float z, float m = 20.f);
static void updGhost() {
  float ev9 = gf(9), ev10 = gf(10); int g8 = gk(8), sel = mode == 1 ? ((g8 >= 1 && g8 <= 12) ? BPT[g8 - 1] : -1) : mode == 2 || mode == 11 ? 7 : mode == 5 || mode == 12 ? 11 : (mode >= 6 && mode <= 8) ? 12 + mode - 6 : mode == 9 ? 18 : mode == 10 ? 15 : -1;
  gh.on = false; gh.hm = false; gh.tier = mode == 11 || mode == 12 ? 3 : 0; gh.open = 0.f; hSee = -1; if (!mReady || ugDeep(py)) return;
  if (mode == 4) { updHammer(); return; }
  if (sel < 0) return;
  if (sel == 18) { lockAim(); return; }
  static int srot = 0;   // the extra turn of the stairs, in quarters
  static float irot = 0.f;   // the extra turn of a thing (a quarter per tap) on top of «its front towards the player»
  if (isFloorK(sel)) { boff = fminf(fmaxf(boff + ev9*.25f, -3.f), 6.f); brot += ev10*.2618f; } else if (sel == 7 && ev10 > .5f) dvar = (dvar + 1) & 3; else if (sel == 11 && ev10 > .5f) dvar2 ^= 1; else if (isItemK(sel)) irot += ev10*1.5707963f; else if (isStairK(sel)) srot = (srot + (int)(ev10 + .5f)) & 3;
  gh.on = true; gh.ok = false; gh.type = sel; gh.hinge = dvar == 1 || dvar == 2 ? -1 : 1; if (isDoorK(sel)) gh.open = .30f; gh.why[0] = 0; gh.yaw = brot;
  static vector<int> nlist; pcNear(px, pz, 22.f, nlist); PcView nearPcs = {&nlist};   // only the pieces around the player take part
  float cp = cosf(pitch); Ray rr = {{px, py + eyeH(), pz}, {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}};
  Aim am = aimAt(rr, nlist, 10.f); bool hit = am.kind == 1 || am.kind == 2; float ax = am.x, ay = am.y, az = am.z; gh.x = ax; gh.y = ay; gh.z = az;
  static float stk[3] = {1e9f, 0.f, 0.f}; auto stuck = [&](float x, float y, float z) { return fabsf(stk[0] - x) < .05f && fabsf(stk[1] - y) < .05f && fabsf(stk[2] - z) < .05f ? .08f : 0.f; };   // the place taken a moment ago is left a little later: no flicker on the border between two
  float hh = CELLW*.5f, vx = -sinf(yaw), vz = -cosf(yaw); bool okp = false;
  auto edgeC = [&](float d, float nx, float nz, float near) { float f = nx*vx + nz*vz; return d < near ? d : f > .2f ? fminf(d/f, d + 1.5f) : d + 1.5f; };   // the edge the look would reach first if it went on along the floor; any other one only when he looks right at it (within «near» of it)
  if (isFloorK(sel)) {   // the free cell beside a foundation the crosshair is on (on the grass there, or on the deck it would have); looking at a foundation: the cell at the nearest edge of it; anywhere else: free
    bool tri = sel == 8; float inr = tri ? triIn() : hh; const Pc* nb = 0; float bd = 1e9f, sd = 1e9f, bx = 0, bz = 0, byw = 0; bool inCell = false;
    // a candidate foundation (a square or a triangle) must not cover any other one: polygons are compared, so a triangle cannot go into a square (and back)
    auto floorBlocked = [&](float cx, float cz, float cyaw, float eps) {
      Pc c = {sel, cx, 0, cz, cyaw, 1, 0, 0}; float A[4][2]; int na = pcPoly(c, A);
      for (const auto& q : nearPcs) if (isFloorK(q.type) && hypotf(q.x - cx, q.z - cz) < 6.f) { float B[4][2]; int nbv = pcPoly(q, B); if (polyHit(A, na, B, nbv, eps)) return true; }
      return false;
    };
    bool flat = am.kind == 0 || (am.kind == 1 && hypotf(ax - px, az - pz) > 6.5f);   // he looks far away: the first free cell on the way there
    for (const auto& p : nearPcs) if (isFloorK(p.type) && hypotf(p.x - px, p.z - pz) < 14.f) {
      float e[4][4]; int ne = pcEdges(p, e); float top = p.y + FT, tq = rr.d[1] < -.02f && rr.e[1] > top ? (top - rr.e[1])/rr.d[1] : 1e9f;
      for (int k = 0; k < ne; k++) {
        float wx = e[k][0] + e[k][2]*inr, wz = e[k][1] + e[k][3]*inr, yw = edgeYaw(e[k][2], e[k][3]), A[4][2]; if (floorBlocked(wx, wz, yw, .08f)) continue;
        Pc c = {sel, wx, 0, wz, yw, 1, 0, 0}; int na = pcPoly(c, A); float cd = hypotf(wx - ax, wz - az), dr = ((wx - ax)*vx + (wz - az)*vz)/fmaxf(cd, .1f), sc = 1e9f, dp = am.kind ? polyD(A, na, ax, az) : 1e9f;
        bool on = am.kind == 2 || am.kind == 3 || am.kind == 5;   // he looks at the building itself
        if (am.kind == 1 && dp < .01f) sc = .04f*cd;
        else if (!on && tq < fminf(am.t + .01f, 9.f)) { float qx = rr.e[0] + rr.d[0]*tq, qz = rr.e[2] + rr.d[2]*tq, dq = polyD(A, na, qx, qz); if (dq < .01f) sc = .5f + .04f*hypotf(wx - qx, wz - qz); }
        if (sc > 1e8f && on && dp < (e[k][2]*vx + e[k][3]*vz > .35f ? 3.1f : 1.6f)) sc = 2.f + edgeC(dp, e[k][2], e[k][3], .75f) - .1f*dr + (&p == &pcs[am.i] ? 0.f : 1.5f);
        if (sc > 1e8f && am.kind == 1 && dp < .8f) sc = 2.f + dp;
        if (sc > 1e8f && flat && polyD(A, na, px, pz) > .01f) for (float t = .4f; t < 6.5f; t += .15f) if (polyD(A, na, px + vx*t, pz + vz*t) < .01f) { sc = 4.f + .1f*t; break; }
        float s2 = dp < 2.4f ? 9.f + dp : 1e9f; sc -= stuck(wx, p.y, wz);
        if (sc < bd) { bd = sc; inCell = true; nb = &p; bx = wx; bz = wz; byw = yw; } if (!inCell && s2 < sd) { sd = s2; nb = &p; bx = wx; bz = wz; byw = yw; }
      }
      if (!tri && p.type == 0 && am.kind == 1 && bd > .5f) for (int k = 0; k < 4; k++) {   // the grass beyond a corner: a foundation in line with the others
        float wx, wz, A[4][2]; loc2w(p, k & 1 ? CELLW : -CELLW, k & 2 ? CELLW : -CELLW, wx, wz); Pc c = {sel, wx, 0, wz, p.yaw, 1, 0, 0}; int na = pcPoly(c, A); if (polyD(A, na, ax, az) > .01f || floorBlocked(wx, wz, p.yaw, .08f)) continue;
        bd = .5f; inCell = true; nb = &p; bx = wx; bz = wz; byw = p.yaw; }
    }
    if (!inCell && am.kind == 1 && !(nb && floorBlocked(ax, az, brot, .02f))) nb = 0;   // on free ground: where he looks, turned as he likes
    bool snap = nb != 0;
    if (!snap && !hit) { WHY("Слишком далеко"); return; }
    float x = snap ? bx : ax, z = snap ? bz : az, yw = snap ? byw : brot, mx = -1e9f, mn = 1e9f; Pc t = {sel, x, 0, z, yw, 1, 0, 0};
    for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) { float wx, wz; loc2w(t, i*CELLW*.25f, j*CELLW*.25f, wx, wz); if (tri && !inTri(t, wx, wz, .05f)) continue; float h = meshH(wx, wz); mx = fmaxf(mx, h); mn = fminf(mn, h); }
    float top = snap ? nb->y + FT : mx + .25f + boff, lo = mx + .15f, hi = mn + FT;
    gh.x = x; gh.z = z; gh.yaw = yw; gh.y = top - FT; if (snap) { stk[0] = x; stk[1] = gh.y; stk[2] = z; } else stk[0] = 1e9f;
    bool ov = floorBlocked(x, z, yw, snap ? .08f : .02f); float A[4][2]; int na = pcPoly(t, A), nt = 0;
    if (ov) WHY("Здесь занято"); else if (foreignAt(gh.x, gh.z)) WHY("Чужая территория: здесь строить нельзя"); else if (mn < -.1f) WHY("В воде"); else if (top < lo - .001f) WHY("Фундамент в земле"); else if (top > hi + .001f) WHY("Слишком высоко: ножки не достают"); else if (cliffIn(gh.x, gh.z, top + .4f)) WHY("Мешает скала"); else if (nodeIn(A, na, .1f, &nt)) WHY(nt >= 20 ? "Мешает дерево" : "Мешает камень"); else okp = true;
  } else if (isWallK(sel)) {
    // like in Rust: he looks down at the floor in front of him and the wall stands at the near edge, he looks up across the floor and it goes to the far one. The point on the floor decides;
    // when the view goes over the floor (or to the sky), the last edge it crosses. Looked at a wall: the place on top of it
    struct Sk { float x, z, yw, top, n[2]; int own; bool occ, stack; }; static vector<Sk> sk; sk.clear(); float H = WHT[sel];
    auto sock = [&](float wx, float wz, float yw, float top, float nx, float nz, int own, bool stack) {
      bool occ = false; for (const auto& q : nearPcs) if (isWallK(q.type) && fabsf(q.x - wx) < .4f && fabsf(q.z - wz) < .4f && q.y < top + H - .2f && top < q.y + WHT[q.type] - .2f) { occ = true; break; }
      sk.push_back(Sk{wx, wz, yw, top, {nx, nz}, own, occ, stack}); };
    for (int i : nlist) { const Pc& s = pcs[i]; if (!isBaseK(s.type) || hypotf(s.x - px, s.z - pz) > 14.f) continue; float top = isFloorK(s.type) ? s.y + FT : s.y + CT, ee[4][4]; int ne = pcEdges(s, ee); for (int k = 0; k < ne; k++) sock(ee[k][0], ee[k][1], edgeYaw(ee[k][2], ee[k][3]), top, ee[k][2], ee[k][3], i, false); }
    for (const auto& w : nearPcs) if (isWallK(w.type) && hypotf(w.x - px, w.z - pz) < 14.f) {   // on top of a wall (a ceiling lying there has its own sides, a bit higher)
      float top = w.y + WHT[w.type]; bool lid = false;
      for (const auto& c : nearPcs) if (isCeilK(c.type) && fabsf(topOf(c) - top) < .3f && hypotf(c.x - w.x, c.z - w.z) < CELLW*.6f && onFloorPc(c, w.x, w.z, .1f)) { lid = true; break; }
      if (!lid) sock(w.x, w.z, w.yaw, top, 0.f, 0.f, -1, true);
    }
    int b = -1, oc = -1; auto cross = [&](const Sk& k, float ext) {   // where the view goes through the place of a whole wall there (1e9: past it)
      float c = cosf(k.yw), s = sinf(k.yw), v0 = (rr.e[0] - k.x)*s + (rr.e[2] - k.z)*c, dv = rr.d[0]*s + rr.d[2]*c; if (fabsf(dv) < 1e-4f) return 1e9f; float t = -v0/dv; if (t < .45f || t > 7.5f) return 1e9f;
      float u = (rr.e[0] + rr.d[0]*t - k.x)*c - (rr.e[2] + rr.d[2]*t - k.z)*s, y = rr.e[1] + rr.d[1]*t; return fabsf(u) < hh + .05f && y > k.top - .02f && y < k.top + WHT[1] + ext ? t : 1e9f; };
    auto over = [&](float ext) {   // the edge the view crosses before it ends: of the floors below the eye the last one, of those above it the first one; on top of a wall: the nearest
      int lo = -1, up = -1, stc = -1; float tl = 0.f, tu = 1e9f, ts = 1e9f; for (size_t i = 0; i < sk.size(); i++) { const Sk& k = sk[i]; if (k.occ || (ext > 0.f && k.top > rr.e[1])) continue; float t = cross(k, ext); if (t > am.t - .12f) continue;
        t += k.top <= rr.e[1] && rr.d[1] < .25f ? stuck(k.x, k.top, k.z) : -stuck(k.x, k.top, k.z);
        if (k.stack) { if (t < ts) { ts = t; stc = (int)i; } } else if (k.top <= rr.e[1] && rr.d[1] < .25f) { if (t > tl) { tl = t; lo = (int)i; } } else if (t < tu) { tu = t; up = (int)i; } }
      return stc >= 0 ? stc : lo >= 0 ? lo : up; };
    auto edgeD = [&](const Sk& k, float& ex, float& ez) { float c = cosf(k.yw), s = sinf(k.yw), u = fminf(fmaxf((ax - k.x)*c - (az - k.z)*s, -hh), hh); ex = k.x + u*c; ez = k.z - u*s; return hypotf(ax - ex, az - ez); };
    auto nearest = [&](int own, float lim, float near) {   // the edge nearest to the point he looks at: right in front of him when he looks down, the far one from the middle of the floor on, never one behind his back
      float bd = lim, od = 1e9f; for (size_t i = 0; i < sk.size(); i++) { const Sk& k = sk[i]; if (k.stack || (own >= 0 && k.own != own)) continue; float ex, ez, d = edgeD(k, ex, ez); if ((ex - px)*vx + (ez - pz)*vz < .1f && d > .3f) continue; if (own < 0 && fabsf(k.top - ay) > 2.f) continue;
        d = edgeC(d, k.n[0], k.n[1], near); if (k.occ) { if (d < od) { od = d; oc = (int)i; } } else { d -= stuck(k.x, k.top, k.z); if (d < bd) { bd = d; b = (int)i; } } }
      if (b >= 0 && bd > od + .6f) b = -1; };   // he points at a wall that is already there: no jumping to some other side
    if (am.kind == 2) { nearest(am.i, 4.1f, isTriK(pcs[am.i].type) ? .4f : .75f); }
    else if (am.kind == 3) {   // on top of the wall he looks at; or the free edge in front of it
      const Pc w = pcs[am.i]; float bt = 1e9f; for (size_t i = 0; i < sk.size(); i++) { const Sk& k = sk[i]; if (fabsf(k.x - w.x) > .4f || fabsf(k.z - w.z) > .4f) continue; if (k.occ) { if (ay > k.top - .1f && ay < k.top + WHT[1]) oc = (int)i; continue; } float d = k.top - ay; if (d > -.4f && d < bt) { bt = d; b = (int)i; } }
      bool low = w.type == 4 || w.type == 5; if (b >= 0 && bt > (low ? 1.5f : .8f)) { int f = over(0.f); if (f >= 0) b = f; else if (bt > 1.25f) b = -1; } else if (b < 0) b = over(0.f);
    } else { b = over(0.f); if (b < 0) b = over(4.f); if (b < 0 && (am.kind == 1 || am.kind == 5)) nearest(am.kind == 5 ? am.i : -1, 1.4f, 1.4f); }
    if (b < 0 && oc < 0) {   // the view goes a little past everything: the nearest place to it
      float bd = 1.2f; for (size_t i = 0; i < sk.size(); i++) { const Sk& k = sk[i]; if ((k.x - px)*vx + (k.z - pz)*vz < .2f) continue; float best = 1e9f, tb = 0.f, c = cosf(k.yw), s = sinf(k.yw);
        for (float t = .5f; t <= 7.5f; t += .2f) { float x = rr.e[0] + rr.d[0]*t - k.x, y = rr.e[1] + rr.d[1]*t, z = rr.e[2] + rr.d[2]*t - k.z, ox = fmaxf(fabsf(x*c - z*s) - hh, 0.f), lz = x*s + z*c, oy = y < k.top ? k.top - y : y > k.top + H ? y - k.top - H : 0.f, d = sqrtf(ox*ox + oy*oy + lz*lz) + .02f*t; if (d < best) { best = d; tb = t; } }
        if (tb > am.t + .4f || best >= bd) continue; bd = best; if (k.occ) { oc = (int)i; b = -1; } else { b = (int)i; oc = -1; } } }
    if (b >= 0) { const Sk& k = sk[b]; gh.x = stk[0] = k.x; gh.y = stk[1] = k.top; gh.z = stk[2] = k.z; gh.yaw = k.yw; okp = true; }
    else { stk[0] = 1e9f; if (oc >= 0) { const Sk& k = sk[oc]; gh.x = k.x; gh.y = k.top; gh.z = k.z; gh.yaw = k.yw; WHY("Здесь уже стена"); } else WHY("Наведите на край фундамента"); }
  } else if (isCeilK(sel)) {   // on top of the wall whose upper edge is at the crosshair (walls of several heights: the one he looks at, not the lowest one the view passes); else the cell at the height of the walls (or beside a ceiling) the view goes through, else what is seen nearest to the crosshair
    float inr = sel == 9 ? triIn() : hh, bd = 1e9f, od = 1e9f, ox = 0.f, oy = 0.f, oz = 0.f, ow = 0.f; bool found = false, hang = false, ost = false;
    auto cand = [&](float x, float z, float yw, float y0, const Pc* w, bool side) {
      float sc = 1e9f, yp = rr.d[1] < 0.f ? y0 + CT : y0, t = fabsf(rr.d[1]) < .01f ? 1e9f : (yp - rr.e[1])/rr.d[1]; Pc c = {sel, x, y0, z, yw, 1, 0, 0}; float A[4][2]; int na = pcPoly(c, A);
      if (t > .25f && t < fminf(am.t + .1f, 9.f)) { float qx = rr.e[0] + rr.d[0]*t, qz = rr.e[2] + rr.d[2]*t, d = polyD(A, na, qx, qz), l = hypotf(x - qx, z - qz); if (d < .01f) sc = .42f + .05f*t + .04f*l; else if (d < 1.6f) sc = 4.f + 2.5f*fminf(d/t, 1.f) + .02f*t - .3f*((x - qx)*vx + (z - qz)*vz)/fmaxf(l, .1f); }   // (a low place right before his eyes is seen much farther off than a high one, though both may be half a metre away from the ray)
      if (w) { float at, g = rayEdge(rr, w->x, y0 + CSINK, w->z, w->yaw, hh*.95f, at); if (g < .15f && at < am.t + .45f) { bool far = rr.d[1] < 0.f && t > at; sc = fminf(sc, .08f + 2.f*g + (side != far ? 0.f : .25f)); } }
      if (w && am.kind == 3 && fabsf(w->x - pcs[am.i].x) < .4f && fabsf(w->z - pcs[am.i].z) < .4f && y0 + CSINK - ay > -.3f && y0 + CSINK - ay < 1.75f) sc = fminf(sc, .35f + .35f*(y0 + CSINK - ay) + (side ? 0.f : .5f));
      if (sc > 1e8f) { float d = rayArea(rr, x, z, yw, y0); if (w) for (int k = -1; k <= 1; k++) { float wx, wz; loc2w(*w, k*hh*.65f, 0, wx, wz); d = fminf(d, .1f + rayD(rr, wx, w->y + WHT[w->type], wz)); } d += side ? 0.f : .7f; if (d < 2.1f) sc = 8.f + d; }
      if (sc > 1e8f) return; if (y0 < py + BHS && y0 + CT > py + STEP && polyD(A, na, px, pz) < .3f) sc += 3.f;   // rather not through his own body: a low ceiling goes over the other side of the half wall
      bool occ = false; for (const auto& q : nearPcs) if (isCeilK(q.type) && fabsf(q.y - y0) < .5f && ((sel == 9 || q.type == 9) ? hypotf(q.x - x, q.z - z) < .9f : (fabsf(q.x - x) < CELLW*.3f && fabsf(q.z - z) < CELLW*.3f))) { occ = true; break; }
      bool st = false; if (!occ) for (const auto& q : nearPcs) if (isStairK(q.type) && y0 > q.y + .3f && y0 < q.y + WHT[19] + .2f) { float B[4][2]; pcPoly(q, B); if (polyHit(A, na, B, 4, .08f)) { occ = st = true; break; } }   // the way up stays open
      if (occ) { if (sc < od) { od = sc; ost = st; ox = x; oy = y0; oz = z; ow = yw; } return; }
      sc -= stuck(x, y0, z); if (sc < bd) { bd = sc; found = true; gh.x = x; gh.z = z; gh.yaw = yw; gh.y = y0; } };
    for (const auto& w : nearPcs) {
      if (hypotf(w.x - px, w.z - pz) > 14.f) continue;
      if (isWallK(w.type)) {   // a wall socket: the ceiling lies on the top of that wall (on a half / low wall at its own height), and only over a floor that exists (no ceiling hanging in the air outside the house)
        float s_ = sinf(w.yaw), c_ = cosf(w.yaw), y0 = w.y + WHT[w.type] - CSINK, base = w.y; int ps = ((px - w.x)*s_ + (pz - w.z)*c_ > 0) ? 1 : -1;
        for (int n = 0; n < 8; n++) { bool under = false; for (const auto& q : nearPcs) if (isWallK(q.type) && fabsf(q.x - w.x) < .3f && fabsf(q.z - w.z) < .3f && fabsf(q.y + WHT[q.type] - base) < .2f) { base = q.y; under = true; break; } if (!under) break; }   // the walls under it: the floor of the room is at the bottom of the stack
        for (int sg = -1; sg <= 1; sg += 2) {
          float x = w.x + sg*s_*inr, z = w.z + sg*c_*inr, yw = sel == 9 ? edgeYaw(sg*s_, sg*c_) : w.yaw; bool sup = false;
          for (const auto& q : nearPcs) if (isBaseK(q.type) && topOf(q) > base - .3f && topOf(q) < w.y + .3f && onFloorPc(q, x, z, 0.f)) { sup = true; break; }
          if (!sup) { hang = true; continue; } cand(x, z, yw, y0, &w, sg == ps);
        }
      } else if (isCeilK(w.type)) { float e[4][4]; int ne = pcEdges(w, e); for (int k = 0; k < ne; k++) cand(e[k][0] + e[k][2]*inr, e[k][1] + e[k][3]*inr, edgeYaw(e[k][2], e[k][3]), w.y, 0, true); }
    }
    if (found && bd > od + 6.5f) found = false;
    if (found) { stk[0] = gh.x; stk[1] = gh.y; stk[2] = gh.z; } else stk[0] = 1e9f;
    if (!found && od < 1e8f) { gh.x = ox; gh.y = oy; gh.z = oz; gh.yaw = ow; WHY(ost ? "Над лестницей нужен проём" : "Здесь уже потолок"); } else if (!found) WHY(hang ? "Потолок ставится над комнатой" : "Наведите на верх стены или потолка");
    else { bool furn = false; { Pc c = {sel, gh.x, gh.y, gh.z, gh.yaw, 1, 0, 0}; float A[4][2]; int na = pcPoly(c, A); for (const auto& q : nearPcs) if (isItemK(q.type) && q.y < gh.y && q.y + IHT[q.type - 12] > gh.y + .02f) { float B[4][2]; pcItemPoly(q, B); if (polyHit(A, na, B, 4, .02f)) furn = true; } }
      if (furn) WHY("Мешает мебель"); else okp = true; }
  } else if (isStairK(sel)) {   // on a square floor, the one he looks at (or the last one the view goes over); or on top of other stairs, when the hole over them is open. The first step is on his side
    struct So { float x, z, yw, top; bool st, occ; }; static vector<So> so; so.clear(); const float HS = WHT[19]; auto cell = [](const Pc& q, const So& s) { return fabsf(q.x - s.x) < .4f && fabsf(q.z - s.z) < .4f; };
    for (const auto& q : nearPcs) { if ((q.type != 0 && q.type != 6 && !isStairK(q.type)) || hypotf(q.x - px, q.z - pz) > 12.f) continue; So s = {q.x, q.z, q.yaw, topOf(q), isStairK(q.type), false}; bool shut = false;
      for (const auto& o : nearPcs) { if (isStairK(o.type) && cell(o, s) && fabsf(o.y - s.top) < HS - .3f) s.occ = true; if (s.st && isCeilK(o.type) && cell(o, s) && fabsf(topOf(o) - s.top) < .3f) shut = true; } if (!shut) so.push_back(s); }
    int any = -1, fr = -1; const bool tri = am.kind == 2 && isTriK(pcs[am.i].type); const float end = am.kind == 2 || am.kind == 3 ? fminf(am.t + .05f, 7.5f) : fminf(am.t, 5.f);
    for (float t = .25f;; t += .08f) { const bool last = t >= end; if (last) t = end; float x = rr.e[0] + rr.d[0]*t, y = rr.e[1] + rr.d[1]*t, z = rr.e[2] + rr.d[2]*t;
      for (size_t i = 0; i < so.size(); i++) { const So& s = so[i]; if (y < s.top - .06f || y > s.top + HS - .1f) continue; float c = cosf(s.yw), n = sinf(s.yw), dx = x - s.x, dz = z - s.z; if (fabsf(dx*c - dz*n) > hh || fabsf(dx*n + dz*c) > hh) continue; any = (int)i; if (!s.occ) fr = (int)i; }
      if (last) break; }
    if (any >= 0 && so[any].occ && fr >= 0 && so[fr].st && fabsf(so[fr].x - so[any].x) < .4f && fabsf(so[fr].z - so[any].z) < .4f) any = fr;   // he looks down through the hole over the lower stairs
    if (tri || any < 0) { gh.y = -1e4f; WHY(tri ? "Лестница ставится только на квадратный пол" : "Наведите на квадратный фундамент или пол"); }
    else { const So& s = so[any]; gh.x = s.x; gh.z = s.z; gh.y = s.top; gh.yaw = s.yw + (roundf((yaw - s.yw)/1.5707963f) + srot)*1.5707963f; gh.hinge = s.st ? -1 : 1; Pc c = {sel, gh.x, gh.y, gh.z, gh.yaw, gh.hinge, 0, 0}; int b = s.occ ? 4 : stairBad(c, -1); if (b) WHY(stairWhy(b)); else okp = true; }
  } else if (isItemK(sel)) {   // a wardrobe / a furnace / a sleeping bag: on the floor of a foundation or a ceiling, where the crosshair is; kept inside the cell, its front to the player
    int it = sel - 12; float hx = IHX[it], hz = IHZ[it], ht = IHT[it]; const Pc* fl = 0;
    if (am.kind == 2) fl = &pcs[am.i];
    if (!fl) WHY("Ставьте на пол постройки");
    else {
      float x = ax, z = az, yw = roundf(yaw/.2618f)*.2618f + 3.14159265f*IFZ[it] + irot, top = topOf(*fl);
      bool fit = fitItem(*fl, x, z, yw, hx, hz, .16f); gh.x = x; gh.z = z; gh.y = top; gh.yaw = yw;
      float A[4][2]; itemPoly(x, z, yw, hx, hz, A); bool occ = false, low = false, str = false;
      for (const auto& q : nearPcs) {
        if (isItemK(q.type) && fabsf(q.y - top) < .3f) { float B[4][2]; pcItemPoly(q, B); if (polyHit(A, 4, B, 4, .02f)) occ = true; }
        else if (isStairK(q.type) && stOver(q, A, top, top + ht)) str = true;
        else if (isCeilK(q.type) && q.y > top + .05f && q.y < top + ht + .02f) { float B[4][2]; int nbv = pcPoly(q, B); if (polyHit(A, 4, B, nbv, 0.f)) low = true; }
      }
      if (!fit) WHY("Не помещается"); else if (occ) WHY("Здесь занято"); else if (str) WHY("Мешает лестница"); else if (low) WHY("Не влезает под потолок"); else okp = true;
    }
  } else if (sel == 11) {   // the leaves of a double door: into a double doorway
    float bd = 1.8f; bool found = false;
    for (const auto& d : nearPcs) if (d.type == 10 && hypotf(d.x - px, d.z - pz) < 16.f) {
      bool has = false; for (const auto& q : nearPcs) if (q.type == 11 && fabsf(q.x - d.x) < .3f && fabsf(q.z - d.z) < .3f && fabsf(q.y - d.y) < .5f) has = true; if (has) continue;
      float dd = fminf(rayD(rr, d.x, d.y + DBLH*.5f, d.z), rayD(rr, d.x, d.y + DBLH*.9f, d.z)); { float ho, h1 = hamRay(rr, d, ho); h1 = fminf(h1, ho); dd = h1 < am.t + .4f ? .05f*h1 : dd + .6f; } if (dd < bd) { bd = dd; found = true; gh.x = d.x; gh.y = d.y; gh.z = d.z; gh.yaw = d.yaw + (dvar2 ? 3.14159265f : 0.f); }
    }
    if (found) okp = true; else { int k = usePick(); bool on = k >= 0 && isDoorK(pcs[k].type); WHY(on ? "Здесь уже стоит дверь" : "Наведите на двойной проём"); if (on) gh.y = -1e4f; }   // no red door in front of the one that already hangs there
  } else {
    float bd = 1.8f; bool found = false;
    for (const auto& d : nearPcs) if (d.type == 2 && hypotf(d.x - px, d.z - pz) < 16.f) {
      bool has = false; for (const auto& q : nearPcs) if (q.type == 7 && fabsf(q.x - d.x) < .3f && fabsf(q.z - d.z) < .3f && fabsf(q.y - d.y) < .5f) has = true; if (has) continue;
      float dd = fminf(rayD(rr, d.x, d.y + DOORH*.5f, d.z), rayD(rr, d.x, d.y + DOORH*.9f, d.z)); { float ho, h1 = hamRay(rr, d, ho); h1 = fminf(h1, ho); dd = h1 < am.t + .4f ? .05f*h1 : dd + .6f; } if (dd < bd) { bd = dd; found = true; gh.x = d.x; gh.y = d.y; gh.z = d.z; gh.yaw = d.yaw + (dvar >= 2 ? 3.14159265f : 0.f); }
    }
    if (found) okp = true; else { int k = usePick(); bool on = k >= 0 && isDoorK(pcs[k].type); WHY(on ? "Здесь уже стоит дверь" : "Наведите на дверной проём"); if (on) gh.y = -1e4f; }
  }
  if (okp && wood < COST[sel]) { WHY("Не хватает дерева"); okp = false; }
  gh.ok = okp;   // the reason (gh.why) is only shown when the player presses the action button
}
// ---- dust puffs (a piece is placed / upgraded / demolished): soft round sprites that spread out, rise, thin out and fade; drawn in drawDust() ----
struct Dust { float x, y, z, vx, vy, vz, age, life, d0, d1, a0, cr, cg, cb, g; };   // g > 0: a drop of sea spray (gravity, no drag)
static vector<Dust> dust;
static const float DUSTC[5][3] = {{.76f, .68f, .48f}, {.74f, .60f, .42f}, {.72f, .72f, .70f}, {.68f, .71f, .76f}, {.62f, .65f, .70f}};   // thatch, wood, stone, metal, high-quality metal
static void dustOne(float x, float y, float z, float ox, float oz, float spd, float up, int tier) {
  if (dust.size() > 600) return;
  float a = rnd()*6.2832f, j = spd*.5f*rnd(), sp = spd*(.35f + .65f*rnd()); const float* c = DUSTC[tier < 0 ? 0 : tier > 4 ? 4 : tier]; float br = .86f + .28f*rnd();
  Dust d; d.x = x; d.y = y; d.z = z; d.vx = ox*sp + cosf(a)*j; d.vz = oz*sp + sinf(a)*j; d.vy = up*(.3f + .9f*rnd());
  d.age = 0; d.life = .9f + rnd()*.9f; d.d0 = .7f + rnd()*.6f; d.d1 = d.d0*(2.3f + rnd()*1.4f); d.a0 = .36f + .24f*rnd(); d.cr = c[0]*br; d.cg = c[1]*br; d.cb = c[2]*br; d.g = 0.f;
  dust.push_back(d);
}
static void dustPiece(const Pc& p, int kind) {   // kind: 0 placed, 1 upgraded, 2 demolished
  float spd = kind == 2 ? 2.4f : kind == 1 ? 1.6f : 1.3f, up = kind == 2 ? 1.5f : 1.f; int tier = isDoorK(p.type) ? matK(p.type, p.tier) : p.tier, ex = kind == 2 ? 10 : 0;
  if (isWallK(p.type) || isDoorK(p.type)) {   // along the width, over the height; blown out to both sides of the wall
    float hw = HW[p.type], hh = p.type == 7 ? DOORH : p.type == 11 ? DBLH : WHT[p.type]; int n = (isDoorK(p.type) ? 10 : (int)(20 + 10*hw)) + ex;
    for (int i = 0; i < n; i++) { float lx = (rnd()*2.f - 1.f)*hw, ly = rnd()*hh, lz = (rnd()*2.f - 1.f)*.2f, wx, wz; loc2w(p, lx, lz, wx, wz); float sg = lz > 0 ? 1.f : -1.f;
      dustOne(wx, p.y + ly, wz, sinf(p.yaw)*sg, cosf(p.yaw)*sg, spd, up, tier); }
  } else if (isStairK(p.type)) {   // along the steps
    for (int i = 0; i < 34 + ex*2; i++) { StP a = stPart(p, i % 5 == 4 ? 1 : i & 1 ? 2 : 0); float lx = a.x0 + (a.x1 - a.x0)*rnd(), lz = a.z0 + (a.z1 - a.z0)*rnd(), wx, wz; loc2w(p, lx, lz, wx, wz); float b = rnd()*6.2832f; dustOne(wx, p.y + stH(p, a, stS(a, lx, lz)) - .25f*rnd(), wz, cosf(b), sinf(b), spd, up, tier); }
  } else {   // a foundation / a ceiling: across the footprint, out from its middle; a foundation also at its foot
    float R = HW[p.type]*.95f; bool fl = isFloorK(p.type); int n = (fl ? 28 : 20) + ex*2;
    for (int i = 0; i < n; i++) { float a = rnd()*6.2832f, r = R*(.45f + .6f*rnd()), ca = cosf(a), sa = sinf(a), y;
      if (fl) y = (i & 1) ? p.y + FT - rnd()*1.1f : p.y + .2f + rnd()*1.4f; else y = p.y + (rnd() - .3f)*.5f;
      dustOne(p.x + ca*r, y, p.z + sa*r, ca, sa, spd, up, tier); }
  }
}
static void dustTick(float dt) {
  if (dust.empty()) return; dt = fminf(dt, .05f); float k = expf(-1.7f*dt); size_t w = 0;
  for (size_t i = 0; i < dust.size(); i++) { Dust d = dust[i]; d.age += dt; if (d.age >= d.life) continue;
    if (d.g > 0.f) { d.vy -= d.g*dt; d.x += d.vx*dt; d.y += d.vy*dt; d.z += d.vz*dt; if (d.vy < 0.f && d.y < -.22f) continue; dust[w++] = d; continue; }   // a drop of spray: flies and falls back into the sea
    d.vx *= k; d.vz *= k; d.vy = d.vy*k + .3f*dt; d.x += d.vx*dt; d.y += d.vy*dt; d.z += d.vz*dt; dust[w++] = d; }
  dust.resize(w);
}
// ---- the ocean of the "Дикий берег" project (physics.cpp, engine.ts): a 160 x 160 wave grid (cells of 0.1, a window of 16 units that wraps round) stirred by steps and splashes, spray, wading, floating ----
static const float WL = -.2f;   // the sea level of this world
static const int RN = 160;
static float rpH[RN*RN], rpV[RN*RN]; static unsigned char rpB[RN*RN]; static float rpAcc = 0.f, rpAct = 0.f; static bool rpClr = false; static float wetK = 0.f; static bool wetMv = false;   // wetK: 0 on dry ground .. 1 in water 1.55 deep (the archive's `wet`)
static GLuint mrTex = 0, mrFbo = 0, mrRb = 0, swTex = 0; static int mrW = 0, mrH = 0;   // the mirror picture of the sea (unit 11) and the swell texture (unit 12)
EM_JS(void, rpInfo, (float a, int n), { window.RPI = [a, n]; });   // test hook: biggest wave height of the grid, number of drops of spray
static inline int rpWrap(int a) { a %= RN; return a < 0 ? a + RN : a; }
static void rpDisturb(float x, float z, float pw) {   // disturb(): an 11 x 11 bump, k = 1 - (i*i + j*j)/26, goes into the speed of the cells
  if (!rpOn) return;
  int cx = (int)floorf(x*10.f), cz = (int)floorf(z*10.f);
  for (int j = -5; j <= 5; j++) for (int i = -5; i <= 5; i++) { float k = 1.f - (i*i + j*j)/26.f; if (k > 0.f) rpV[rpWrap(cz + j)*RN + rpWrap(cx + i)] += pw*k*k; }
  rpAct = 5.f;
}
static void splashDrop(float x, float z, float vx, float vy, float vz) {   // a drop of spray (the archive: size .025, colour 0xdbffff, opacity .72, gravity 9)
  if (dust.size() > 400) return;
  Dust d; d.x = x; d.y = WL; d.z = z; d.vx = vx; d.vy = vy; d.vz = vz; d.g = 9.f; d.age = 0.f; d.d0 = .03f; d.d1 = .026f; d.a0 = 1.f; d.cr = .86f; d.cg = 1.f; d.cb = 1.f;
  d.life = fmaxf(.08f, 2.f*vy/9.f); dust.push_back(d);
}
static void stepSplash(float x, float z, bool big, bool run) {   // the ring and the spray of a step (15 + 14 * run drops) or of a fall into the water (72 drops)
  rpDisturb(x, z, big ? .66f : .22f + (run ? .11f : 0.f));
  int n = big ? 72 : 15 + (run ? 14 : 0);
  for (int i = 0; i < n; i++) { float a = rnd()*6.28f, r = .8f + rnd()*1.9f; splashDrop(x + sinf(a)*.35f, z + cosf(a)*.35f, sinf(a)*r, rnd()*(big ? 4.f : 2.5f), cosf(a)*r); }
}
static inline float anz(float x, float z) {   // the archive's value noise on a 256 x 256 grid
  static float grid[256*256]; static bool ok = false;
  if (!ok) { unsigned sd = 128; for (int k = 0; k < 256*256; k++) { sd = sd*1664525u + 1013904223u; grid[k] = sd/4294967296.f; } ok = true; }
  int i = (int)floorf(x), j = (int)floorf(z); float u = x - i, w = z - j; u *= u*(3.f - 2.f*u); w *= w*(3.f - 2.f*w);
  auto f = [&](int a, int b) { return grid[(a & 255) + 256*(b & 255)]; };
  return (f(i, j)*(1.f - u) + f(i + 1, j)*u)*(1.f - w) + (f(i, j + 1)*(1.f - u) + f(i + 1, j + 1)*u)*w;
}
static void oceanInit() {   // the textures of the sea: the baked swell (the archive's texture(): eight octaves of the grid noise, tileable), the wave grid, an empty mirror
  static unsigned char sw[512*512*4]; vector<float> hv(512*512);
  for (int j = 0; j < 512; j++) for (int i = 0; i < 512; i++) { float h = 0.f, a = .49f;
    for (int n = 4; n <= 512; n *= 2) { float x = i*(float)n/512.f, y = j*(float)n/512.f; int a0 = (int)x, b0 = (int)y, a1 = (a0 + 1) % n, b1 = (b0 + 1) % n; float u = x - a0, w = y - b0; u *= u*(3.f - 2.f*u); w *= w*(3.f - 2.f*w);
      float k = (anz((float)a0, (float)b0)*(1.f - u) + anz((float)a1, (float)b0)*u)*(1.f - w) + (anz((float)a0, (float)b1)*(1.f - u) + anz((float)a1, (float)b1)*u)*w;   // the lattice repeats every n cells: the texture tiles without seams
      h += k*a; a *= .55f; }
    hv[j*512 + i] = fminf(h*237.f, 255.f); sw[(j*512 + i)*4] = (unsigned char)hv[j*512 + i];
    float f = 0.f, g = 1.f;   // the land noise of the island project (world.ts): five octaves, the biggest features 1 unit of its argument (16 units across the texture)
    for (int o = 0; o < 5; o++, g *= .57f) { int per = 16 << o; float x = i*(float)(1 << o)/32.f, y = j*(float)(1 << o)/32.f, u = x - floorf(x), w = y - floorf(y); int a = (int)x % per, b = (int)y % per, a1 = (a + 1) % per, b1 = (b + 1) % per;
      f += g*((1.f - w)*((1.f - u)*anz((float)a, (float)b) + u*anz((float)a1, (float)b)) + w*((1.f - u)*anz((float)a, (float)b1) + u*anz((float)a1, (float)b1))); }
    float v2 = f/2.185f*255.f; sw[(j*512 + i)*4 + 3] = (unsigned char)(v2 > 255.f ? 255.f : v2); }
  auto sb = [](float v) { return (unsigned char)(v < 0.f ? 0.f : v > 255.f ? 255.f : v + .5f); };
  for (int j = 0; j < 512; j++) for (int i = 0; i < 512; i++) {   // G, B: the slope of R, per texel, times 8 around 128
    sw[(j*512 + i)*4 + 1] = sb(128.f + (hv[j*512 + ((i + 1) & 511)] - hv[j*512 + ((i + 511) & 511)])*4.f);
    sw[(j*512 + i)*4 + 2] = sb(128.f + (hv[((j + 1) & 511)*512 + i] - hv[((j + 511) & 511)*512 + i])*4.f); }
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glGenTextures(1, &swTex); glActiveTexture(GL_TEXTURE12); glBindTexture(GL_TEXTURE_2D, swTex); glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 512, 512, 0, GL_RGBA, GL_UNSIGNED_BYTE, sw); glGenerateMipmap(GL_TEXTURE_2D);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
  static unsigned char z0[(RN+2)*(RN+2)*3]; memset(z0, 128, sizeof z0);
  glGenTextures(1, &rpTex); glActiveTexture(GL_TEXTURE10); glBindTexture(GL_TEXTURE_2D, rpTex); glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, RN+2, RN+2, 0, GL_RGB, GL_UNSIGNED_BYTE, z0);   // not a power of two: clamped; the shader wraps the coordinate itself and a border of one texel repeats the far side
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
  glGenTextures(1, &mrTex); glActiveTexture(GL_TEXTURE11); glBindTexture(GL_TEXTURE_2D, mrTex); unsigned char e4[16] = {0}; glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, e4);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glActiveTexture(GL_TEXTURE0);
}
static void rockTexInit() {   // the stone of the cliffs and mountains (unit 14), tileable: broken faces of three sizes with sharp edges and cracks between them. R, G: slope, B: how deep the point lies (dark in the cracks), A: tone
  const int N = 512; vector<float> H(N*N), T(N*N), W(N*N); vector<unsigned char> o(N*N*4);
  auto hh = [](int a, int b, int s) { return vn(a*57 + s*131 + 9, b*91 + s*17 + 5); };
  auto tn = [&](float x, float y, int per, int s) { int i = (int)floorf(x), j = (int)floorf(y); float u = x - i, v = y - j; u *= u*(3.f - 2.f*u); v *= v*(3.f - 2.f*v); int i0 = ((i % per) + per) % per, j0 = ((j % per) + per) % per, i1 = (i0 + 1) % per, j1 = (j0 + 1) % per;
    return (hh(i0, j0, s)*(1.f - u) + hh(i1, j0, s)*u)*(1.f - v) + (hh(i0, j1, s)*(1.f - u) + hh(i1, j1, s)*u)*v; };
  static const int PX[3] = {5, 13, 31}, PY[3] = {4, 9, 23}; static const float AM[3] = {1.f, .42f, .17f};
  for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { float u = (x + .5f)/N, v = (y + .5f)/N, h = 0.f, t = 0.f;
    float wx = (tn(u*9.f, v*9.f, 9, 1) - .5f)*.05f + (tn(u*31.f, v*31.f, 31, 2) - .5f)*.016f, wy = (tn(u*9.f, v*9.f, 9, 3) - .5f)*.05f + (tn(u*31.f, v*31.f, 31, 4) - .5f)*.016f;
    for (int k = 0; k < 3; k++) { float X = (u + wx)*PX[k], Y = (v + wy)*PY[k]; int ci = (int)floorf(X), cj = (int)floorf(Y); float b1 = -1e9f, b2 = -1e9f, id = 0.f;
      for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { int a = ((ci + i) % PX[k] + PX[k]) % PX[k], b = ((cj + j) % PY[k] + PY[k]) % PY[k]; float rx = X - (ci + i + .15f + .7f*hh(a, b, 10 + k)), ry = Y - (cj + j + .15f + .7f*hh(a, b, 20 + k));
        float q = (hh(a, b, 30 + k) - .5f)*.7f + (hh(a, b, 40 + k) - .5f)*1.3f*rx + (hh(a, b, 50 + k) - .5f)*1.3f*ry - .85f*(rx*rx + ry*ry); if (q > b1) { b2 = b1; b1 = q; id = hh(a, b, 60 + k); } else if (q > b2) b2 = q; }
      float cr = 1.f - sst(0.f, k == 2 ? .16f : .07f, b1 - b2), on = k == 2 ? .22f : (k ? .6f : .8f)*sst(.5f, .72f, tn(u*7.f + k, v*7.f, 7, 70 + k)); h += AM[k]*(b1 - .3f*cr*on); t += (id - .5f)*(k == 0 ? .3f : k == 1 ? .26f : .2f) - cr*on*(k == 0 ? .3f : .22f); }
    float g1 = tn(u*64.f, v*64.f, 64, 5), g2 = tn(u*150.f, v*150.f, 150, 6), g3 = tn(u*12.f, v*12.f, 12, 7), g4 = tn(u*28.f, v*28.f, 28, 8); h += (g1 - .5f)*.12f + (g2 - .5f)*.07f + fabsf(g4 - .5f)*.3f; H[y*N + x] = h; T[y*N + x] = .5f + t + (g1 - .5f)*.2f + (g2 - .5f)*.22f + (g3 - .5f)*.3f; }
  { vector<float> A = H; for (int pass = 0; pass < 2; pass++) { const int R = 9; for (int y = 0; y < N; y++) { float s = 0.f; for (int k = -R; k <= R; k++) s += A[y*N + ((k + N) & (N - 1))]; for (int x = 0; x < N; x++) { W[y*N + x] = s/(2*R + 1); s += A[y*N + ((x + R + 1) & (N - 1))] - A[y*N + ((x - R + N) & (N - 1))]; } }
      for (int x = 0; x < N; x++) { float s = 0.f; for (int k = -R; k <= R; k++) s += W[((k + N) & (N - 1))*N + x]; for (int y = 0; y < N; y++) { A[y*N + x] = s/(2*R + 1); s += W[((y + R + 1) & (N - 1))*N + x] - W[((y - R + N) & (N - 1))*N + x]; } } } W.swap(A); }
  auto ub = [](float v) { return (unsigned char)(fminf(fmaxf(v, 0.f), 1.f)*255.f + .5f); };
  for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { float dx = H[y*N + ((x + 1) & (N - 1))] - H[y*N + ((x + N - 1) & (N - 1))], dy = H[((y + 1) & (N - 1))*N + x] - H[((y + N - 1) & (N - 1))*N + x], cv = H[y*N + x] - W[y*N + x];
    unsigned char* q = &o[(y*N + x)*4]; q[0] = ub(.502f + dx*3.4f); q[1] = ub(.502f + dy*3.4f); q[2] = ub(.5f + cv*(cv < 0.f ? 2.4f : 1.f)); q[3] = ub(T[y*N + x] + cv*.5f); }
  glGenTextures(1, &rkTex); glActiveTexture(GL_TEXTURE0 + 14); glBindTexture(GL_TEXTURE_2D, rkTex); glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, N, N, 0, GL_RGBA, GL_UNSIGNED_BYTE, o.data()); glGenerateMipmap(GL_TEXTURE_2D);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
  if (emscripten_webgl_enable_extension(emscripten_webgl_get_current_context(), "EXT_texture_filter_anisotropic")) glTexParameteri(GL_TEXTURE_2D, 0x84FE, 2);   // seen at a slant the stone stays sharp
  glActiveTexture(GL_TEXTURE0);
}
static void rpUpload() {   // R: height, G, B: its slope over .04 units (times 4); a border of one texel copied from the opposite side, so that filtering has no seam where the window wraps
  static unsigned char t[(RN+2)*(RN+2)*3];
  for (int j = 0; j < RN+2; j++) { int y = (j + RN - 1) % RN, ym = (y + RN - 1) % RN, yp = (y + 1) % RN;
    for (int i = 0; i < RN+2; i++) { int x = (i + RN - 1) % RN, xm = (x + RN - 1) % RN, xp = (x + 1) % RN; unsigned char* o = t + (j*(RN+2) + i)*3;
      float gx = 128.f + (rpH[y*RN + xp] - rpH[y*RN + xm])*80.f, gz = 128.f + (rpH[yp*RN + x] - rpH[ym*RN + x])*80.f;
      o[0] = rpB[y*RN + x]; o[1] = (unsigned char)(gx < 0.f ? 0.f : gx > 255.f ? 255.f : gx); o[2] = (unsigned char)(gz < 0.f ? 0.f : gz > 255.f ? 255.f : gz); } }
  glActiveTexture(GL_TEXTURE10); glBindTexture(GL_TEXTURE_2D, rpTex); glPixelStorei(GL_UNPACK_ALIGNMENT, 1); glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, RN+2, RN+2, GL_RGB, GL_UNSIGNED_BYTE, t); glPixelStorei(GL_UNPACK_ALIGNMENT, 4); glActiveTexture(GL_TEXTURE0); }
static void rpTick(float dt) {   // wave(): 45 steps a second, the grid is cleared beyond 73 cells from the player
  if (!rpOn) return;
  if (rpAct <= 0.f) { if (rpClr) { rpClr = false; memset(rpB, 128, sizeof rpB); rpUpload(); } return; }
  rpAct -= dt; rpAcc += fminf(dt, .1f); int steps = 0, pcx = (int)floorf(px*10.f), pcz = (int)floorf(pz*10.f);
  if (rpAct <= 0.f) { memset(rpH, 0, sizeof rpH); memset(rpV, 0, sizeof rpV); rpClr = true; return; }
  while (rpAcc > 1.f/45.f && steps < 3) { rpAcc -= 1.f/45.f; steps++;
    for (int j = 0; j < RN; j++) { int r0 = j*RN, rm = ((j + RN - 1) % RN)*RN, rpp = ((j + 1) % RN)*RN;
      for (int i = 0; i < RN; i++) { int im = i ? i - 1 : RN - 1, ip = i + 1 < RN ? i + 1 : 0, o = r0 + i; float lap = rpH[r0 + im] + rpH[r0 + ip] + rpH[rm + i] + rpH[rpp + i] - 4.f*rpH[o]; rpV[o] = (rpV[o] + .34f*lap - .012f*rpH[o])*.976f; } }
    for (int j = 0; j < RN; j++) { int b = rpWrap(j - pcz + 80) - 80; for (int i = 0; i < RN; i++) { int o = j*RN + i, a = rpWrap(i - pcx + 80) - 80;
      if (a*a + b*b > 5400) { rpH[o] = 0.f; rpV[o] = 0.f; } else rpH[o] += rpV[o]; } }
  }
  if (steps) { float mx = 0.f; for (int o = 0; o < RN*RN; o++) { float v = 128.f + rpH[o]*100.f; rpB[o] = (unsigned char)(v < 0.f ? 0.f : v > 255.f ? 255.f : v); mx = fmaxf(mx, fabsf(rpH[o])); }
    rpUpload(); if (pcDbg()) rpInfo(mx, (int)dust.size()); }
}
static inline int putSnd(int t, int tier = 0) { return isDoorK(t) && tier == 3 ? (t == 7 ? 155 : 156) : t == 7 ? 82 : t == 11 ? 83 : t == 12 ? 84 : t == 13 ? 85 : t == 14 ? 86 : t == 15 ? 151 : 1; }   // put up: every thing has its own sound, the pieces of a building share one
static inline int offSnd(int t, int tier = 0) { return isDoorK(t) && tier == 3 ? 76 : t == 13 ? 75 : t == 14 ? 78 : 80; }   // taken away again: as in the hand (stone, cloth, a heavy wooden thing)
static void lockPut(Pc& d) { if (d.lk) { hintTo("Замок уже стоит"); return; } d.lk = 2; d.own = ME; itemUsed(18); sfx(35); hintTo("Замок заперт: открыть дверь можешь только ты"); }   // the key lock from the inventory goes on the door and is locked at once
static bool doorToggle(Pc& d) { if (!lkLets(d)) { hintTo("Дверь заперта: ключ у хозяина"); sfx(23); return false; }
  if (doorMoves(d) && d.stk < .25f) return false;   // first it opens or closes to the end (unless he stands in its way: then it may go back)
  d.stk = 0.f; d.tgt = d.tgt > .5f ? 0.f : 1.f; sfx(d.tgt > .5f ? (ironD(d) ? 152 : 18) : 24); return true; }
static void place() {
  if (!gh.on) return;
  if (!gh.ok) { if (gh.why[0]) hintTo(gh.why); return; }
  if (gh.type == 18) { if (ghDoor >= 0 && ghDoor < (int)pcs.size()) lockPut(pcs[ghDoor]); return; }
  Pc np = {gh.type, gh.x, gh.y, gh.z, gh.yaw, gh.hinge, gh.open, 0.f, isDoorK(gh.type) ? gh.tier : 0}; const bool thg = isDoorK(np.type) || isItemK(np.type); if (thg) np.hp = fmaxf(.5f, hpMax(np)*fminf(1.f, itemUsed(pgT(np)))); pcAdd(np); wood -= COST[gh.type]; sfx(putSnd(gh.type, np.tier)); shDirty = true; dustPiece(np, 0); if (thg) { pcPlaced(pcs.back().id, pgT(np), np.x, np.z); }   // everything is built from thatch first (tier 0); the hammer upgrades it
}
static void pcRebuild(const vector<char>& dead) {   // drop the pieces marked dead and rebuild the lists / grid
  vector<Pc> keep; keep.reserve(pcs.size()); for (size_t i = 0; i < pcs.size(); i++) if (!dead[i]) keep.push_back(pcs[i]);
  pcClear(); for (const Pc& q : keep) pcAdd(q); shDirty = true;
}
static float takeK(Pc& p) { p.hp = fmaxf(.5f, p.hp - (.5f + 2.5f*rnd())); return p.hp/hpMax(p); }   // taken off its place it loses half a point .. three points: what is left of it, 0 .. 1
static void demolish(int idx) {   // removes the piece and everything that no longer has a support: the support is counted from the foundations up, so pieces cannot hold each other in the air
  size_t n = pcs.size(); vector<char> ok(n, 0); bool ch = true; float hh = CELLW*.5f;
  for (size_t i = 0; i < n; i++) ok[i] = (int)i != idx && isFloorK(pcs[i].type);
  auto same = [](const Pc& a, const Pc& b) { return fabsf(a.x - b.x) < .3f && fabsf(a.z - b.z) < .3f && fabsf(a.y - b.y) < .5f; };
  while (ch) { ch = false;
    for (size_t i = 0; i < n; i++) { if (ok[i] || (int)i == idx) continue; const Pc& q = pcs[i]; bool sup = false;
      for (size_t j = 0; j < n && !sup; j++) { if (!ok[j]) continue; const Pc& r = pcs[j];
        if (q.type == 7) sup = r.type == 2 && same(r, q);
        else if (q.type == 11) sup = r.type == 10 && same(r, q);
        else if (isStairK(q.type)) sup = (r.type == 0 || r.type == 6 || isStairK(r.type)) && fabsf(topOf(r) - q.y) <= .3f && fabsf(r.x - q.x) < .4f && fabsf(r.z - q.z) < .4f;
        else if (isItemK(q.type)) sup = (isFloorK(r.type) || isCeilK(r.type)) && fabsf(topOf(r) - q.y) <= .3f && onFloorPc(r, q.x, q.z, .05f);
        else if (isWallK(q.type)) {
          if (isWallK(r.type)) sup = fabsf(r.x - q.x) < .3f && fabsf(r.z - q.z) < .3f && fabsf(r.y + WHT[r.type] - q.y) < .2f;
          else if ((isFloorK(r.type) || isCeilK(r.type)) && fabsf(topOf(r) - q.y) <= .4f) { float e[4][4]; int ne = pcEdges(r, e); for (int k = 0; k < ne; k++) if (hypotf(e[k][0] - q.x, e[k][1] - q.z) < .6f) sup = true; } }
        else if (isCeilK(q.type)) {
          if (isWallK(r.type)) sup = fabsf(r.y + WHT[r.type] - CSINK - q.y) < .4f && hypotf(r.x - q.x, r.z - q.z) < hh + .5f;
          else if (isCeilK(r.type)) sup = fabsf(r.y - q.y) < .3f && hypotf(r.x - q.x, r.z - q.z) < CELLW*1.2f; } }
      if (sup) { ok[i] = 1; ch = true; } } }
  vector<char> dead(n, 0); for (size_t i = 0; i < n; i++) { dead[i] = !ok[i]; if (dead[i] && isFloorK(pcs[i].type)) grassAt(pcs[i].x, pcs[i].z); }
  { int nd = 0; for (size_t i = 0; i < n && nd < 8; i++) if (dead[i]) { dustPiece(pcs[i], 2); nd++; } }
  for (size_t i = 0; i < n; i++) if (dead[i] && (isDoorK(pcs[i].type) || isItemK(pcs[i].type))) { pcGone(pcs[i].id, pgT(pcs[i]), takeK(pcs[i])); if (pcs[i].lk && lkMine(pcs[i])) pcGone(pcs[i].id, 18); }
  pcRebuild(dead);
}
static bool turnItem(int i) {   // a thing turns a quarter (or a half, when a quarter does not fit); it stays on its floor and out of the other things
  Pc& p = pcs[i]; int it = p.type - 12; const Pc* fl = 0; for (const Pc& q : pcs) if ((isFloorK(q.type) || isCeilK(q.type)) && fabsf(topOf(q) - p.y) <= .3f && onFloorPc(q, p.x, p.z, .05f)) { fl = &q; break; }
  for (int k = 1; k < 4; k++) { float x = p.x, z = p.z, yw = p.yaw + k*1.5707963f, A[4][2]; if (fl && !fitItem(*fl, x, z, yw, IHX[it], IHZ[it], .16f)) continue; itemPoly(x, z, yw, IHX[it], IHZ[it], A); bool occ = false;
    for (const Pc& q : pcs) if (&q != &p && isItemK(q.type) && fabsf(q.y - p.y) < .3f) { float B[4][2]; pcItemPoly(q, B); if (polyHit(A, 4, B, 4, .02f)) occ = true; } else if (isStairK(q.type) && hypotf(q.x - x, q.z - z) < 4.f && stOver(q, A, p.y, p.y + IHT[it])) occ = true;
    if (occ) continue;
    p.x = x; p.z = z; p.yaw = yw; pcx[i].c = cosf(yw); pcx[i].s = sinf(yw); pcMat(pcx[i].M, p, pcx[i].M2); shDirty = true; return true; }
  return false;
}
static void hammerAct() {
  int a = gk(20);
  if (hIdx < 0 || hIdx >= (int)pcs.size()) { hintTo(hWhy[0] ? hWhy : "Наведите на постройку"); return; }
  if (!hOk) { hintTo(hWhy[0] ? hWhy : "Нельзя"); sfx(5); return; }
  Pc& p = pcs[hIdx];
  if (a >= 1 && a <= 4) {
    upPay(a, COST[p.type]*TMUL[a]); p.tier = a; p.dec = 0.f; p.rot = false; p.hp = hpMax(p); bldDirty = true; shDirty = true; sfx(10 + a); dustPiece(p, 1); hlFlash(p, HLU);
  } else if (a == 5) {
    auto turn = [&](int i, float dy, int dh) { Pc& q = pcs[i]; q.yaw += dy; q.hinge *= dh; pcx[i].c = cosf(q.yaw); pcx[i].s = sinf(q.yaw); pcMat(pcx[i].M, q, pcx[i].M2); };
    if (p.type == 7) turn(hIdx, 0.f, -1);
    else if (isItemK(p.type)) { if (!turnItem(hIdx)) { hintTo("Не помещается"); sfx(5); return; } }
    else if (isStairK(p.type)) { int k = 1, b = 0, b1 = 0; for (; k < 4; k++) { Pc q = p; q.yaw += k*1.5707963f; b = stairBad(q, hIdx); if (k == 1) b1 = b; if (!b) break; } if (b) { hintTo(stairWhy(b1)); sfx(5); return; } turn(hIdx, k*1.5707963f, 1); }   // a quarter at a time
    else { turn(hIdx, 3.14159265f, 1); float ox = p.x, oy = p.y, oz = p.z;
      if (p.type == 2 || p.type == 10) for (int j : pdoor) { const Pc& d = pcs[j]; if (fabsf(d.x - ox) < .3f && fabsf(d.z - oz) < .3f && fabsf(d.y - oy) < .5f) turn(j, 3.14159265f, 1); } }
    shDirty = true; sfx(putSnd(p.type, p.tier));
  } else if (a == 7) { pkAsk(p.id, pgT(p));
  } else if (a == 6) { int mk = matK(p.type, p.tier); hlFlash(p, HLR); demolish(hIdx); hIdx = -1; sfx(31 + mk); }
}
static bool wpStep(float dt, bool att, float mv); static void wpClear(); static float bmHurt = 9.f;   // what he holds: see «weapons and tools in the hands»; bmHurt: how long ago an explosion hurt the player
static int wpHeld();
static void act();   // harvesting: defined after the plant runtime (it needs the models' trunks)
static void t3Step(float dt);   // the loose pieces of the big stone: defined with its mesh
static void useAct();   // the «Использовать» button: a door, a drink
EM_JS(void, benchNear, (int on), { window.BNC = on; });   // a workbench stands near him: crafting is twice as fast
static void benchStep(float dt) { static float t = 0.f; static int on = 0; t -= dt; if (t > 0.f) return; t = .4f; int o = 0; if (mReady && !ugDeep(py)) { static vector<int> l; pcNear(px, pz, 4.f, l); for (int i : l) if (pcs[i].type == 15 && hypotf(pcs[i].x - px, pcs[i].z - pz) < 4.f && fabsf(pcs[i].y - py) < 2.f) o = 1; } if (o != on) { on = o; benchNear(o); } }
static void furnStep(float dt) {   // smoke over the furnaces that burn
  static float t = 0.f; t -= dt; if (t > 0.f) return; t = gqLo ? .5f : .22f;
  float fd = 12.f; if (!ugDeep(py)) for (const Pc& p : pcs) if (p.type == 13 && p.tgt > .5f) fd = fminf(fd, hypotf(hypotf(p.x - px, p.z - pz), p.y - py)); fd = 1.f - fd/12.f; static float fl = 0.f; if (fd != fl) { fl = fd; fireSnd(.7f*fd*fd); }
  for (const Pc& p : pcs) if (p.type == 13 && p.tgt > .5f && hypotf(p.x - px, p.z - pz) < 45.f && dust.size() < 300) { Dust d; float a = rnd()*6.2832f, g = .26f + .12f*rnd(); d.x = p.x + cosf(a)*.06f; d.z = p.z + sinf(a)*.06f; d.y = p.y + IHT[1] - .04f; d.vx = cosf(a)*.10f; d.vz = sinf(a)*.10f; d.vy = .95f + .4f*rnd(); d.age = 0.f; d.life = 1.7f + .9f*rnd(); d.d0 = .20f; d.d1 = .75f + .3f*rnd(); d.a0 = .30f + .12f*rnd(); d.cr = d.cg = d.cb = g; d.g = 0.f; dust.push_back(d); }
}
static EM_BOOL tc(int type, const EmscriptenTouchEvent* e, void*) {
  for (int i = 0; i < e->numTouches; i++) {
    const auto& t = e->touches[i]; if (!t.isChanged) continue;
    float x = t.targetX*K, y = t.targetY*K; int id = t.identifier;
    if (type == EMSCRIPTEN_EVENT_TOUCHSTART) { if (x < W*.5f && st.id < 0) st = {id, x, y, x, y}; else if (lk.id < 0) lk = {id, x, y, x, y}; }
    else if (type == EMSCRIPTEN_EVENT_TOUCHMOVE) {
      if (id == st.id) { st.x = x; st.y = y; }
      else if (id == lk.id) { yaw -= (x-lk.x)/K*.006f; pitch = fminf(fmaxf(pitch - (y-lk.y)/K*.006f, -1.4f), 1.4f); lk.x = x; lk.y = y; }
    } else { if (id == st.id) st.id = -1; if (id == lk.id) lk.id = -1; }
  }
  return EM_TRUE;
}
// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Player model: models/player.bin = Human_Rust.fbx + the clips of Animations/Anim_human converted by tools/fbx2player.py (65 bones, skin weights, 6 clips).
// Bones are stored as rotation + translation (no scale), so the vertex shader skins with two vec4 per bone. The file is fetched by the page (window.PLB).
EM_JS(int, plyN, (), { return window.PLB ? window.PLB.byteLength : 0; });
EM_JS(void, plyCopy, (unsigned char* dst), { HEAPU8.set(new Uint8Array(window.PLB), dst); });
EM_JS(int, plyRect, (float* o), { var r = window.PLR; if (!r) return 0; for (var i = 0; i < 4; i++) HEAPF32[(o >> 2) + i] = r[i]; return 1; });
EM_JS(float, todHook, (), { return window.TOD === undefined ? -1.0 : +window.TOD; });   // test hook: window.TOD = 0..1 pins the time of day (0 sunrise, .25 noon, .5 sunset, .75 midnight)
EM_JS(int, plyForce, (), { return window.PLA === undefined ? -1 : window.PLA | 0; });
EM_JS(int, plyTpv, (), { return window.TPV ? 1 : 0; });
EM_JS(int, dbgFlags, (), { return window.DBG | 0; });   // test hook: bit 1 = no clouds, 2 = no grass, 4 = no terrain, 8 = no plants, 16 = no rocks / pieces, 32 = no water, 64 = no shadows, 128 = shadow map not redrawn, 256 = no monument models (find out what a frame costs)
static int dbgF = 0;
EM_JS(void, plyInfo, (int nv, int ni, int nb, int nc), { window.PLI = [nv, ni, nb, nc]; });
enum { PB_ARML = 15, PB_NECK = 38, PB_ARMR = 42 };   // joints of the model: the left upper arm (.. 37 its fingers), the neck (.. 40 the head), the right upper arm (.. 64)
struct PlyBone { int par; float q[4], t[3], iq[4], it[3]; };
struct PlyClip { char name[17]; int nF, fps, nT; vector<unsigned char> tb; vector<short> rot; vector<float> tr; };
static struct Ply {
  bool ready = false, tried = false; GLuint vbo = 0, ibo = 0, prog = 0; int nB = 0, nV = 0, nI = 0, rng[6] = {0,0,0,0,0,0};
  int nL = 0, lr[3][6] = {}; GLuint lbo = 0;   // the lighter versions of him (5900, 2560 and 1000 triangles instead of 53000): lists of indices into the same vertices, [first, count] for the skin, the eyes and the shorts
  vector<PlyBone> b; vector<PlyClip> c; GLint uHid = -1, uMvp = -1, uBn = -1, uCol = -1, uLd = -1, uE4 = -1, uTl = -1, uOfe = -1, uSc = -1, uShm = -1, uSs = -1, uLm = -1, uOf = -1, uYaw = -1;
  int cur = -1, prv = -1, idle = 0, walk = 0, run = 0, jump = 0, cr = -1, crw = -1, em[4] = {-1, -1, -1, -1}, sl[2] = {-1, -1}; float tc = 0, tp = 0, bl = 1;   // em: the emote clips (wave, macarena, silly, sit)
} ply;
EM_JS(void, emoteInfo, (int v), { if (window.emoteState) window.emoteState(v); });
static float slRnd() { static unsigned r = 2463534242u ^ (unsigned)emscripten_get_now(); r = r*1664525u + 1013904223u; return (r >> 8)/16777216.f; }   // its own random stream: the world generator's one is not disturbed
EM_JS(void, sleepInfo, (int v), { if (window.sleepState) window.sleepState(v); });   // the page: 1 = show "tap to wake up", 0 = hide
EM_JS(void, deathInfo, (int v, int secs, int cause, int dx, int dz), { if (window.deathState) window.deathState(v, secs, cause, dx/10, dz/10); });   // the page: the death screen (v = 1 show / 0 hide), seconds lived, 1 hunger / 2 thirst, the place of the death (metres x 10)
EM_JS(int, sleepOk, (), { return (window.MENU && !window.FPSRUN && typeof window.sleepState === 'function') ? 1 : 0; });   // the game is started from the menu: it begins asleep (pages opened with ?seed= for tests do not)
EM_JS(int, killHook, (), { var v = window.KILL | 0; window.KILL = 0; return v; });   // test hook: window.KILL = 1 kills the player
static int slp = -1;     // -1 not started | 0 awake | 1 asleep (lying, the camera beside the sleeper) | 2 waking up (the camera rises into the eyes) | 3 dead (death screen)
static float slK = 0.f, slDk = 0.f, slT = 0.f, slNext = 15.f, slYaw = 0.f, slWake = 0.f, aliveT = 0.f; static int slAnim = 0, deathCause = 0;   // slK: 0..1 camera in the lying view | slDk: 0..1 the dead view (higher, further) | slT / slNext: the next switch of the sleeping clip
static int emote = 0; static float emK = 0.f;   // emote: 0 none, 1..4 = the clip being played (the page's menu); emK: 0..1 blend of the camera into the third person view
// ---- doors and things under the crosshair: the page shows the button «Открыть» (tap: open, hold: the round menu) ----
static float boxHit(const Ray& r, const Pc& p, float cx, float y0, float y1, float cz, float hx, float hz) {   // the view ray against a box in the frame of a piece: the distance, 1e9 = past it
  float o[3], d[3], c = cosf(p.yaw), s = sinf(p.yaw), dx = r.e[0] - p.x, dz = r.e[2] - p.z; o[0] = dx*c - dz*s - cx; o[2] = dx*s + dz*c - cz; o[1] = r.e[1] - p.y - (y0 + y1)*.5f; d[0] = r.d[0]*c - r.d[2]*s; d[2] = r.d[0]*s + r.d[2]*c; d[1] = r.d[1];
  float h[3] = {hx, (y1 - y0)*.5f, hz}, a = 0.f, b = 1e9f; for (int k = 0; k < 3; k++) { if (fabsf(d[k]) < 1e-6f) { if (fabsf(o[k]) > h[k]) return 1e9f; continue; } float u = (-h[k] - o[k])/d[k], v = (h[k] - o[k])/d[k]; a = fmaxf(a, fminf(u, v)); b = fminf(b, fmaxf(u, v)); } return a <= b ? a : 1e9f;
}
static float cylHit(const Ray& r, const Pc& p, float y0, float y1, float R) {   // the ray and an upright cylinder on the piece: the distance, 1e9 = past it
  float ox = r.e[0] - p.x, oz = r.e[2] - p.z, a = r.d[0]*r.d[0] + r.d[2]*r.d[2], b = ox*r.d[0] + oz*r.d[2], c = ox*ox + oz*oz - R*R, t0 = 0.f, t1 = 1e9f;
  if (a < 1e-6f) { if (c > 0.f) return 1e9f; } else { float D = b*b - a*c; if (D < 0.f) return 1e9f; D = sqrtf(D); t0 = (-b - D)/a; t1 = (-b + D)/a; }
  float y = r.e[1] - p.y; if (fabsf(r.d[1]) < 1e-5f) { if (y < y0 || y > y1) return 1e9f; } else { float u = (y0 - y)/r.d[1], v = (y1 - y)/r.d[1]; t0 = fmaxf(t0, fminf(u, v)); t1 = fminf(t1, fmaxf(u, v)); }
  return t1 < 0.f || t0 > t1 ? 1e9f : fmaxf(t0, 0.f);
}
static float pcRayD(const Ray& r, const Pc& p) {   // how far along the ray a wall (not its opening), a floor, a ceiling or the stairs are hit; 1e9: it is not
  if (isStairK(p.type)) return stairRay(r, p);
  if (isWallK(p.type)) { float lx, lz, c = cosf(p.yaw), s = sinf(p.yaw), dz = r.d[0]*s + r.d[2]*c; w2l(p, r.e[0], r.e[2], lx, lz); if (fabsf(dz) < 1e-4f) return 1e9f; float t = -lz/dz; if (t < 0.f) return 1e9f; float x = lx + (r.d[0]*c - r.d[2]*s)*t, y = r.e[1] + r.d[1]*t - p.y; if (fabsf(x) > HW[p.type] || y < 0.f || y > WHT[p.type]) return 1e9f;
    if (p.type == 2 && fabsf(x) < DOORHW && y < DOORH) return 1e9f; if (p.type == 10 && fabsf(x) < dblHW(p.tier) && y < DBLH) return 1e9f; if (p.type == 3 && fabsf(x) < .75f && y > .8f && y < 2.4f) return 1e9f; return t; }
  if (isFloorK(p.type) || isCeilK(p.type)) { float t = fabsf(r.d[1]) < 1e-4f ? -1.f : (topOf(p) - r.e[1])/r.d[1]; if (t > 0.f && t < 12.f && onFloorPc(p, r.e[0] + r.d[0]*t, r.e[2] + r.d[2]*t, 0.f)) return t; }
  return 1e9f;
}
static float leafRayD(const Ray& r, const Pc& p) { float d = 1e9f; for (int j = 0; j < leafN(p); j++) { Leaf l = leafAt(p, j, p.open); Pc q = {}; q.x = l.x; q.y = p.y; q.z = l.z; q.yaw = l.yaw; d = fminf(d, boxHit(r, q, 0.f, 0.f, p.type == 11 ? DBLH : DOORH, 0.f, l.h + .02f, .06f)); } return d; }   // only the leaf itself, as it stands now
static float pickD = 2.9f;   // how far the thing found by usePick is (2.9: nothing was found)
static int usePick() { pickD = 2.9f;   // the door / thing the player looks at, near enough and not behind a wall; -1 = none
  if (!mReady || ugDeep(py)) return -1; static vector<int> l; pcNear(px, pz, 5.f, l); float cp = cosf(pitch); Ray r = {{px, py + eyeH(), pz}, {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}}; int best = -1; float bd = 2.9f;
  for (int i : l) { const Pc& p = pcs[i]; float d = 1e9f;
    if (isItemK(p.type)) { int it = p.type - 12; if (it == 1) { static const float C[5][3] = {{0.f, .52f, .45f}, {.52f, .88f, .385f}, {.88f, 1.04f, .31f}, {1.04f, 1.27f, .21f}, {1.27f, 1.41f, .265f}}; for (auto& c : C) d = fminf(d, cylHit(r, p, c[0], c[1], c[2])); }   // the furnace follows its shape: next to the neck there is only air
      else if (it == 0) d = fminf(boxHit(r, p, 0.f, 0.f, IHT[0] - .06f, 0.f, IHX[0] - .035f, IHZ[0] - .04f), boxHit(r, p, 0.f, IHT[0] - .08f, IHT[0], 0.f, IHX[0], IHZ[0]));   // the wardrobe under its cornice
      else d = boxHit(r, p, 0.f, 0.f, IHT[it] + .03f, 0.f, IHX[it], IHZ[it]); }
    else if (isDoorK(p.type)) d = leafRayD(r, p);
    if (d < bd) { bd = d; best = i; } }
  if (best < 0) return -1;
  for (int i : l) if (i != best && bd >= .3f && pcRayD(r, pcs[i]) < bd - .15f) return -1;   // a wall, a floor or a ceiling in between
  pickD = bd; return best;
}
static float bagTop = -1e9f;   // the top of the bag he lies in
static void bagWake(const Pc& p) {   // after a death he comes to in the bag p
  px = p.x; pz = p.z; py = p.y + .02f; moveReset(); yaw = p.yaw; spYaw = p.yaw; pitch = 0.f; slp = 1; slK = 1.f; slDk = 0.f; slYaw = p.yaw - 1.5707963f; bagTop = p.y + IHT[2]*.62f; slT = 0.f; slNext = 10.f + 20.f*slRnd(); slAnim = 0; sleepInfo(1);
}
// ---- what the player throws away: a little sack flies out of his hands and lies on the ground for ten minutes. The page keeps what is in it under the number of the sack (negative: pieces have positive ones) ----
static inline float mixf(float a, float b, float k) { return a + (b - a)*k; }
struct Drop { int id; float x, y, z, yaw, x0, y0, z0, t, life, vy, chk; };
static vector<Drop> drops; static const float DROPT = 600.f;
static float dropY(float x, float z, float feet) { return surfaceY(x, z, feet, ugP >= 0 ? ugFloorY() : meshH(x, z)); }
static void dropAdd(int id) {
  float fx = -sinf(yaw), fz = -cosf(yaw), D = monFloorAt(px, pz) || ugP >= 0 ? .9f : 1.55f; Ray r = {{px, py + .9f, pz}, {fx, 0.f, fz}}; static vector<int> l; pcNear(px, pz, 5.f, l);
  for (int i : l) { const Pc& p = pcs[i]; float d = isDoorK(p.type) ? leafRayD(r, p) : pcRayD(r, p); if (isSolidK(p.type)) d = boxHit(r, p, 0.f, 0.f, IHT[p.type - 12], 0.f, IHX[p.type - 12], IHZ[p.type - 12]); D = fminf(D, d - .28f); }   // it does not fly through a wall, a shut door or a wardrobe
  D = fmaxf(D, 0.f); Drop q = {}; q.id = id; q.x = px + fx*D + .10f*(rnd() - .5f); q.z = pz + fz*D + .10f*(rnd() - .5f); q.y = dropY(q.x, q.z, py + .25f); q.yaw = rnd()*6.2832f; q.x0 = px + fx*.25f; q.y0 = py + (crS ? .8f : 1.15f); q.z0 = pz + fz*.25f; drops.push_back(q); sfx(26);
}
static void dropStep(float dt) {
  for (size_t i = 0; i < drops.size();) { Drop& q = drops[i]; q.life += dt; if (q.life > DROPT) { pcGone(q.id, 16); shDirty = true; drops.erase(drops.begin() + i); continue; }
    if (q.t < 1.f) { q.t = fminf(1.f, q.t + dt/.42f); shDirty = true; }
    else if ((q.chk -= dt) <= 0.f || q.vy < 0.f) { q.chk = .5f; if (hypotf(q.x - px, q.z - pz) < 9.f && ugP < 0) { float g = dropY(q.x, q.z, q.y + .1f); if (g < q.y - .03f) { q.vy -= 12.f*dt; q.y = fmaxf(g, q.y + q.vy*fminf(dt, .05f)); if (q.y <= g) q.vy = 0.f; shDirty = true; } else { q.y = g; q.vy = 0.f; } } }   // the floor under it was taken away: it falls
    i++; }
}
static void dropMat(const Drop& q, float* M) { float k = q.t, e = 1.f - (1.f - k)*(1.f - k), c = cosf(q.yaw + (1.f - k)*3.f)*SC, s = sinf(q.yaw + (1.f - k)*3.f)*SC, x = mixf(q.x0, q.x, e), z = mixf(q.z0, q.z, e), y = k >= 1.f ? q.y : mixf(q.y0, q.y, k*k) + .5f*k*(1.f - k);
  float A[16] = {c, 0, -s, 0,  0, SC, 0, 0,  s, 0, c, 0,  x, y, z, 1}; memcpy(M, A, 64); }
static int dropPick(float bd) {   // the sack he looks at, nearer than bd
  if (drops.empty() || !mReady) return -1; float cp = cosf(pitch); Ray r = {{px, py + eyeH(), pz}, {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}}; int best = -1;
  for (size_t i = 0; i < drops.size(); i++) { const Drop& q = drops[i]; if (q.t < 1.f || hypotf(q.x - px, q.z - pz) > 3.2f) continue; Pc c = {}; c.x = q.x; c.y = q.y; c.z = q.z; float d = cylHit(r, c, -.1f, .6f, .42f); if (d < bd) { bd = d; best = (int)i; } }
  if (best >= 0) { static vector<int> l; pcNear(px, pz, 5.f, l); for (int i : l) { const Pc& p = pcs[i]; if ((isDoorK(p.type) ? leafRayD(r, p) : pcRayD(r, p)) < bd - .05f) return -1; } }
  return best;
}
static int cratePick(float bd, int& kind) {   // the crate of a monument he looks at, nearer than bd and not behind a wall: its number, 0 = none
  if (!mReady) return 0; float cp = cosf(pitch); Ray r = {{px, py + eyeH(), pz}, {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}}; int best = 0;
  for (size_t q = 0; q < plats.size(); q++) { const Plat& p = plats[q]; if (!p.mon) continue; const MonM& m = MO[p.mon - 1]; if (!m.ok || hypotf(p.x - px, p.z - pz) > m.R + 4.f) continue; float c = cosf(p.yaw), s = sinf(p.yaw);
    auto at = [&](const float* b) { Pc o = {}; o.x = p.x + b[0]*c + b[2]*s; o.z = p.z - b[0]*s + b[2]*c; o.y = p.h + b[1]; return o; };
    for (size_t i = 0; i + 4 < m.loot.size(); i += 5) { int t = (int)m.loot[i]; if (t < 0 || t > 3 || crHid(q, i/5)) continue; Pc o = at(&m.loot[i + 1]); o.yaw = p.yaw + m.loot[i + 4]*DEG2RAD; if (hypotf(o.x - px, o.z - pz) > 3.4f || fabsf(o.y - py) > 3.f) continue;
      float d = boxHit(r, o, 0.f, -.02f, 2.f*PROPH[t][1] + .04f, 0.f, PROPH[t][0] + .03f, PROPH[t][2] + .03f); if (d >= bd) continue; float mx = o.x, my = o.y + PROPH[t][1], mz = o.z; bool wall = false;
      for (size_t k = 0; k + 6 < m.own && !wall; k += 7) { const float* b = &m.box[k]; Pc w = at(b); w.yaw = p.yaw + b[6]*DEG2RAD; if (hypotf(w.x - px, w.z - pz) > hypotf(b[3], b[5]) + 4.f) continue;
        float ex = mx - w.x, ez = mz - w.z, ca = cosf(w.yaw), sa = sinf(w.yaw); if (fabsf(ex*ca - ez*sa) < b[3] && fabsf(ex*sa + ez*ca) < b[5] && fabsf(my - w.y) < b[4]) continue;   // (a shelf the crate stands in hides nothing)
        if (boxHit(r, w, 0.f, -b[4], b[4], 0.f, b[3], b[5]) < d - .12f) wall = true; }
      if (!wall) { bd = d; best = crId(q, i/5); kind = t; } } }
  return best;
}
static void crateStep(float dt) {
  for (auto it = crGone.begin(); it != crGone.end();) { it->second -= dt*upkX(); int q = (it->first - 1000000)/1000; if (it->second <= 0.f && (q >= (int)plats.size() || hypotf(plats[q].x - px, plats[q].z - pz) > 25.f || it->second < -120.f)) { pcGone(it->first, 17); shDirty = true; it = crGone.erase(it); } else ++it; }   // (not under the eyes of the player, unless he stays for long)
}
// ---- what a building eats and how it rots, as in Rust: a wardrobe with enough wood, stone and metal keeps the whole building; without one its pieces rot little by little. The time runs only while the game is being played ----
struct Bld { vector<int> cup; int n = 0; float c[5] = {0, 0, 0, 0, 0}, left = 1e9f; bool ok = false, rot = false; };
static vector<Bld> blds; static vector<int> pcB;   // the buildings; the building of every piece
static const float RGR = 300.f, RTK = 60.f, RTKC = 90.f, RLS[5] = {2.f, 3.f, 5.f, 6.f, 7.f};   // a piece without upkeep begins to rot after exactly 5 minutes, then it loses a few points every minute (with a wardrobe that stands empty every minute and a half): thatch 2, wood 3, stone 5, metal 6, high-quality metal 7
static inline bool isBlockK(int t) { return !isDoorK(t) && !isItemK(t); }
static void bldCalc() {
  size_t n = pcs.size(); vector<int> f(n); for (size_t i = 0; i < n; i++) f[i] = (int)i; auto root = [&](int i) { while (f[i] != i) i = f[i] = f[f[i]]; return i; }; static vector<int> l;
  auto base = [](const Pc& p) { return isWallK(p.type) || isStairK(p.type) ? p.y : topOf(p); };
  for (size_t i = 0; i < n; i++) { const Pc& p = pcs[i]; pcNear(p.x, p.z, CELLW*1.1f, l); for (int j : l) { const Pc& q = pcs[j]; if (j == (int)i || !isBlockK(q.type)) continue; bool on;
      if (isBlockK(p.type)) on = j > (int)i && hypotf(p.x - q.x, p.z - q.z) < CELLW*1.06f && fabsf(base(p) - base(q)) < 2.95f; else if (isItemK(p.type)) on = isBaseK(q.type) && fabsf(topOf(q) - p.y) < .3f && onFloorPc(q, p.x, p.z, .05f); else on = isWallK(q.type) && hypotf(p.x - q.x, p.z - q.z) < .3f && fabsf(p.y - q.y) < .5f;
      if (on) f[root((int)i)] = root(j); } }
  blds.clear(); pcB.assign(n, -1); vector<int> id(n, -1); for (size_t i = 0; i < n; i++) { int r = root((int)i); if (id[r] < 0) { id[r] = (int)blds.size(); blds.push_back(Bld()); } pcB[i] = id[r]; Bld& b = blds[id[r]]; const Pc& p = pcs[i];
    if (p.type == 12) b.cup.push_back(p.id); if (isBlockK(p.type)) { b.n++; b.c[p.tier < 1 ? 1 : p.tier] += COST[p.type]*TMUL[p.tier]; } }
  string s; for (Bld& b : blds) { if (b.cup.empty() || !b.n) continue; int k = b.n; float fr = (min(k, 15)*.10f + min(max(k - 15, 0), 35)*.15f + min(max(k - 50, 0), 75)*.20f + max(k - 125, 0)*.333f)/k;   // the bigger the house, the more it eats: 10 % of its price in 24 hours for the first 15 pieces, then 15, 20 and 33 %
    char t[96]; if (!s.empty()) s += '|'; for (size_t q = 0; q < b.cup.size(); q++) { snprintf(t, sizeof t, q ? ",%d" : "%d", b.cup[q]); s += t; } snprintf(t, sizeof t, ";%d", b.n); s += t; for (int q = 1; q < 5; q++) { snprintf(t, sizeof t, ";%d", (int)ceilf(b.c[q]*fr - .001f)); s += t; } }
  static string last = "-"; if (s != last) { last = s; upkInfo(s.c_str()); } bldDirty = false;
}
static bool foreignAt(float x, float z, float m) {   // the ground round a monument belongs to somebody else: nothing is built there
  for (const Plat& p : plats) { if (!p.mon) continue; float c = cosf(p.yaw), s = sinf(p.yaw), dx = x - p.x, dz = z - p.z, lx = fabsf(dx*c - dz*s) - p.hx, lz = fabsf(dx*s + dz*c) - p.hz; if (hypotf(fmaxf(lx, 0.f), fmaxf(lz, 0.f)) < m) return true; }
  return false;
}
static void upkStep(float dt) {
  static float t = 0.f, sayT = 0.f; static int lst = -1, lcup = 0; t += fminf(dt, .25f); if (t < .25f) return; float d = t*upkX(); sayT += t; t = 0.f; if (bldDirty) bldCalc();
  static float mt = 0.f; mt += d; bool mend = mt >= 20.f; if (mend) mt = 0.f;   // a building that is kept mends itself
  for (Bld& b : blds) { b.ok = b.rot = false; b.left = 1e9f; for (int c : b.cup) if (upkOk(c)) b.ok = true; }
  int fall = -1; for (size_t i = 0; i < pcs.size(); i++) { Pc& p = pcs[i]; if (!isBlockK(p.type)) continue; Bld& b = blds[pcB[i]]; float tk = b.cup.empty() ? RTK : RTKC, ls = RLS[p.tier];
    if (b.ok) { p.dec = 0.f; p.rot = false; if (mend) p.hp = fminf(hpMax(p), p.hp + ls*2.f); continue; }
    p.dec += d; while (p.dec >= RGR) { p.rot = true; p.hp = fmaxf(p.hp - ls, .01f); p.dec -= tk; }
    if (p.rot) { b.left = b.rot ? fminf(b.left, RGR - p.dec + (ceilf(p.hp/ls) - 1.f)*tk) : RGR - p.dec + (ceilf(p.hp/ls) - 1.f)*tk; b.rot = true; } else if (!b.rot) b.left = fminf(b.left, RGR - p.dec);   // until the first piece falls | until it begins
    if (p.hp < .05f && (fall < 0 || p.y > pcs[fall].y)) fall = (int)i; }
  int st = 0, cup = 0, secs = 0; static vector<int> l; if (foreignAt(px, pz)) st = 3;
  else if (!ugDeep(py)) { float bd = 7.f; int k = -1; pcNear(px, pz, bd, l); for (int i : l) { const Pc& p = pcs[i]; if (!isBlockK(p.type) || p.y > py + 7.f || topOf(p) < py - 7.f) continue; float e = hypotf(p.x - px, p.z - pz); if (e < bd) { bd = e; k = i; } } if (k >= 0) { const Bld& b = blds[pcB[k]]; st = b.cup.empty() ? 0 : b.ok ? 1 : b.rot ? 2 : 4;   // (no wardrobe, no message)
      cup = b.cup.empty() ? 0 : b.cup[0]; secs = (int)fminf(b.left, 1e7f); } }
  if (st != lst || cup != lcup || ((st == 2 || st == 4) && sayT >= 1.f)) { lst = st; lcup = cup; sayT = 0.f; bldNote(st, secs, cup); }
  if (fall >= 0) { bool near = hypotf(pcs[fall].x - px, pcs[fall].z - pz) < 45.f; int mk = matK(pcs[fall].type, pcs[fall].tier); hIdx = -1; demolish(fall); if (near) sfx(31 + mk); }   // one piece at a time, the highest first
}
// ---- taking a door or a thing along: for ten minutes after it was placed by hand, later with the mallet: he has to keep looking at it until the bar is full. What somebody else has placed he can take only where his own wardrobe stands ----
static const float PKH = 600.f, PKT = 4.5f; static struct { int id; float t, off; } pkg = {0, 0.f, 0.f};
static bool cupMine(const Pc& p) { if (bldDirty) bldCalc(); int b = pcB[&p - &pcs[0]]; if (b < 0) return false; for (int c : blds[b].cup) for (const Pc& q : pcs) if (q.id == c && !q.frn) return true; return false; }
static const char* pkWhy(const Pc& p, bool mal) {   // why he cannot take it, 0: he can
  if (p.lk && !lkMine(p)) return "На двери чужой замок"; if (p.frn && !cupMine(p)) return "Чужое: сначала поставь здесь свой шкаф";
  return mal ? 0 : p.frn ? "Чужое забирают киянкой" : liveT - p.born > PKH ? "Прошло 10 минут: возьми киянку" : 0;
}
static inline int pkState(const Pc& p) { return p.frn ? (cupMine(p) ? 3 : 2) : liveT - p.born > PKH ? 1 : 0; }
static void pkStop() { if (pkg.id) { pkg.id = 0; pkInfo(-1.f, 0); } }
static void pcTake(int k) { Pc& p = pcs[k]; dustPiece(p, 0); int lk0 = p.lk, id0 = p.id, of0 = offSnd(p.type, p.tier), ty0 = pgT(p); float c0 = takeK(p); pcGone(id0, ty0, c0); if (lk0) pcGone(id0, 18); vector<char> dead(pcs.size(), 0); dead[k] = 1; pcRebuild(dead); hIdx = -1; sfx(of0); }
static bool pkStep(float dt, int i) {   // i: what the crosshair is on; true: it was taken away just now
  if (!pkg.id) return false; bool on = i >= 0 && pcs[i].id == pkg.id; if (mode != 4 || slp != 0 || invOpen) { pkStop(); return false; }
  if (!on) { if ((pkg.off += dt) > .35f) { pkStop(); hintTo("Не отводи прицел, пока полоска не заполнится"); } return false; } pkg.off = 0.f; if (const char* w = pkWhy(pcs[i], true)) { pkStop(); hintTo(w); return false; }
  pkg.t += dt; if (pkg.t >= PKT) { pkStop(); hlFlash(pcs[i], HLU); pcTake(i); return true; } pkInfo(pkg.t/PKT, pgT(pcs[i])); return false;
}
static void useStep(float dt) {   // every frame: what the crosshair is on goes to the page, what was chosen there is done
  static int last[4] = {0, 0, 0, 0}; int i = slp == 0 && !emote ? usePick() : -1, dk = slp == 0 && !emote ? dropPick(i >= 0 ? pickD : 2.9f) : -1; if (dk >= 0) i = -1; int ck = 0, cr = slp == 0 && !emote && i < 0 && dk < 0 ? cratePick(2.9f, ck) : 0, id = i >= 0 ? pcs[i].id : dk >= 0 ? drops[dk].id : cr, st = cr ? ck : i >= 0 && pcs[i].tgt > .5f ? 1 : 0, lk = i >= 0 && pcs[i].lk ? pcs[i].lk + (lkMine(pcs[i]) ? 0 : 4) : 0, pk = i >= 0 ? pkState(pcs[i]) : 0; if (id != last[0] || st != last[1] || lk != last[2] || pk != last[3]) { last[0] = id; last[1] = st; last[2] = lk; last[3] = pk; useInfo(id, i >= 0 ? pgT(pcs[i]) : dk >= 0 ? 16 : cr ? 17 : 0, st, lk, pk); }
  if (pkStep(dt, i)) i = -1;
  static bool bsy = false; bool bs = i >= 0 && isDoorK(pcs[i].type) && doorMoves(pcs[i]) && pcs[i].stk < .25f; if (bs != bsy) { bsy = bs; useBusy(bs); }
  int c[2]; while (useCmd(c)) { if (c[1] == 13) { dropAdd(c[0]); continue; }   // thrown away
    if (c[1] == 15) { if (c[0] >= 1000000) { crGone[c[0]] = CRBACK; shDirty = true; last[1] = -1; sfx(26); } continue; }   // a crate was emptied
    if (c[1] == 14) { for (size_t j = 0; j < drops.size(); j++) if (drops[j].id == c[0]) { drops.erase(drops.begin() + j); shDirty = true; last[1] = -1; sfx(26); break; } continue; }   // a sack was picked up
    int k = -1; for (size_t j = 0; j < pcs.size(); j++) if (pcs[j].id == c[0]) { k = (int)j; break; } if (k < 0) continue; Pc& p = pcs[k]; bool dr = isDoorK(p.type), it = isItemK(p.type); last[1] = -1;
    if (c[1] == 1 && dr) doorToggle(p);
    else if (c[1] == 4 && (dr || it)) { if (!pkWhy(p, false)) { pkStop(); pcTake(k); break; }   // by hand, at once
      if (const char* w = pkWhy(p, mode == 4)) { hintTo(w); sfx(p.lk && !lkMine(p) ? 23 : 5); } else if (pkg.id != p.id) { pkg.id = p.id; pkg.t = pkg.off = 0.f; pkInfo(0.f, pgT(p)); } }
    else if ((c[1] == 5 || c[1] == 6) && p.type == 13) { p.tgt = c[1] == 5 ? 1.f : 0.f; sfx(c[1] == 5 ? 20 : 21); }
    else if (c[1] == 8 && dr) sfx(ironD(p) ? 154 : 19);
    else if (c[1] == 9 && dr) lockPut(p);
    else if (c[1] == 10 && dr && p.lk == 1 && lkMine(p)) { p.lk = 2; sfx(22); hintTo("Заперто: открыть дверь можешь только ты"); }   // (the door stays as it is: open or shut)
    else if (c[1] == 11 && dr && p.lk == 2 && lkMine(p)) { p.lk = 1; sfx(22); hintTo("Отперто: дверь может открыть любой"); }
    else if (c[1] == 12 && dr && p.lk && lkMine(p)) { p.lk = 0; pcGone(p.id, 18); sfx(76); } }
}
static void qmul(const float* a, const float* b, float* o) {
  o[0] = a[3]*b[0] + a[0]*b[3] + a[1]*b[2] - a[2]*b[1]; o[1] = a[3]*b[1] - a[0]*b[2] + a[1]*b[3] + a[2]*b[0];
  o[2] = a[3]*b[2] + a[0]*b[1] - a[1]*b[0] + a[2]*b[3]; o[3] = a[3]*b[3] - a[0]*b[0] - a[1]*b[1] - a[2]*b[2];
}
static void qrot(const float* q, const float* v, float* o) {   // v + 2 u x (u x v + w v)
  float cx = q[1]*v[2] - q[2]*v[1] + q[3]*v[0], cy = q[2]*v[0] - q[0]*v[2] + q[3]*v[1], cz = q[0]*v[1] - q[1]*v[0] + q[3]*v[2];
  o[0] = v[0] + 2*(q[1]*cz - q[2]*cy); o[1] = v[1] + 2*(q[2]*cx - q[0]*cz); o[2] = v[2] + 2*(q[0]*cy - q[1]*cx);
}
static void plyPose(int clip, float t, float* Q, float* T);
static void plyLoad() {
  if (ply.tried) return;
  int n = plyN(); if (n < 200) return;
  ply.tried = true;
  vector<unsigned char> d(n); plyCopy(d.data()); const unsigned char* p = d.data(); size_t o = 4;
  if (memcmp(p, "PLY1", 4)) return;
  unsigned h[4]; memcpy(h, p + o, 16); o += 16; memcpy(ply.rng, p + o, 24); o += 24;
  ply.nV = h[0]; ply.nI = h[1]; ply.nB = h[2]; int nC = h[3];
  if (ply.nB < 1 || ply.nB > 66 || ply.nV < 1 || ply.nV > 65535) return;
  ply.b.resize(ply.nB);
  for (int i = 0; i < ply.nB; i++) { PlyBone& b = ply.b[i]; memcpy(&b.par, p + o, 4); memcpy(b.q, p + o + 4, 16); memcpy(b.t, p + o + 20, 12); memcpy(b.iq, p + o + 32, 16); memcpy(b.it, p + o + 48, 12); o += 60; }
  glGenBuffers(1, &ply.vbo); glBindBuffer(GL_ARRAY_BUFFER, ply.vbo); glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)ply.nV*24, p + o, GL_STATIC_DRAW); o += (size_t)ply.nV*24;
  glGenBuffers(1, &ply.ibo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ply.ibo); glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)ply.nI*2, p + o, GL_STATIC_DRAW); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
  o += (size_t)ply.nI*2 + (ply.nI & 1)*2;
  for (int c = 0; c < nC; c++) {
    PlyClip k; memcpy(k.name, p + o, 16); k.name[16] = 0; unsigned u[4]; memcpy(u, p + o + 16, 16); o += 32; k.nF = u[0]; k.fps = u[1]; k.nT = u[3];
    k.tb.assign(p + o, p + o + k.nT); o += k.nT + ((4 - k.nT % 4) % 4);
    k.rot.resize((size_t)k.nF*ply.nB*4); memcpy(k.rot.data(), p + o, k.rot.size()*2); o += k.rot.size()*2;
    k.tr.resize((size_t)k.nT*k.nF*3); if (k.nT) memcpy(k.tr.data(), p + o, k.tr.size()*4); o += k.tr.size()*4;
    if (!strcmp(k.name, "idle")) ply.idle = c; else if (!strcmp(k.name, "walk")) ply.walk = c; else if (!strcmp(k.name, "run")) ply.run = c; else if (!strcmp(k.name, "jump")) ply.jump = c; else if (!strcmp(k.name, "crouch")) ply.cr = c; else if (!strcmp(k.name, "crwalk")) ply.crw = c;
    else if (!strcmp(k.name, "wave")) ply.em[0] = c; else if (!strcmp(k.name, "macarena")) ply.em[1] = c; else if (!strcmp(k.name, "silly")) ply.em[2] = c; else if (!strcmp(k.name, "sit")) ply.em[3] = c; else if (!strcmp(k.name, "sleep1")) ply.sl[0] = c; else if (!strcmp(k.name, "sleep2")) ply.sl[1] = c;
    ply.c.push_back(k);
  }
  if (o + 8 <= d.size() && !memcmp(p + o, "LOD1", 4)) { int nl; memcpy(&nl, p + o + 4, 4); size_t h = o + 8, q = h + (size_t)nl*24; if (nl == 3 && q <= d.size()) { memcpy(ply.lr, p + h, 72); size_t m = 0; for (auto& l : ply.lr) for (int k = 0; k < 3; k++) m = max(m, (size_t)(l[k*2] + l[k*2 + 1]));
      if (q + m*2 <= d.size()) { ply.nL = 3; glGenBuffers(1, &ply.lbo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ply.lbo); glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)m*2, p + q, GL_STATIC_DRAW); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); } } }
  if (ply.jump > 0 && ply.idle >= 0 && ply.nB == 65) {   // the clip flings both arms overhead (in first person the hands fly across the screen): bones 14..37 and 41..64 are the arms, they keep a fifth of that swing
    PlyClip& k = ply.c[ply.jump]; const PlyClip& id = ply.c[ply.idle];
    for (int f = 0; f < k.nF; f++) for (int b = 14; b < 65; b++) if (b <= 37 || b >= 41) {
      short* r = &k.rot[((size_t)f*65 + b)*4]; const short* r0 = &id.rot[(size_t)b*4]; float dt = 0.f, q[4], l = 0.f;
      for (int i = 0; i < 4; i++) dt += (float)r[i]*r0[i];
      for (int i = 0; i < 4; i++) { q[i] = r0[i]*.8f + (dt < 0.f ? -.2f : .2f)*r[i]; l += q[i]*q[i]; }
      l = 32767.f/sqrtf(l + 1e-6f); for (int i = 0; i < 4; i++) r[i] = (short)lroundf(q[i]*l); } }
  if (ply.jump > 0 && ply.idle >= 0 && !ply.c[ply.jump].tr.empty()) {
    auto low = [&](int clip, int f) {   // the lowest joint of the pose of frame f
      static float Q[80*4], T[80*3], Gq[80*4], Gt[80*3]; plyPose(clip, (f + .001f)/ply.c[clip].fps, Q, T); float m = 1e9f;
      for (int i = 0; i < ply.nB; i++) { int par = ply.b[i].par;
        if (par < 0) { memcpy(&Gq[i*4], &Q[i*4], 16); memcpy(&Gt[i*3], &T[i*3], 12); }
        else { qmul(&Gq[par*4], &Q[i*4], &Gq[i*4]); float r[3]; qrot(&Gq[par*4], &T[i*3], r); for (int k = 0; k < 3; k++) Gt[i*3 + k] = Gt[par*3 + k] + r[k]; }
        m = fminf(m, Gt[i*3 + 1]); }
      return m; };
    PlyClip& k = ply.c[ply.jump]; float rest = low(ply.idle, 0); vector<float> off(k.nF); for (int f = 0; f < k.nF; f++) off[f] = low(ply.jump, f) - rest;
    for (int j = 0; j < k.nT; j++) if (ply.b[k.tb[j]].par < 0) for (int f = 0; f < k.nF; f++) k.tr[((size_t)j*k.nF + f)*3 + 1] -= off[f];
  }
  const char* vs = "attribute vec3 p;attribute vec3 n;attribute vec4 bi;attribute vec4 bw;uniform mat4 mvp;uniform vec4 bn[132];uniform vec2 ya;uniform mat4 lm;uniform vec3 of;varying vec3 vn;varying vec4 vl;varying float vz;"
    "vec3 rt(vec4 q,vec3 v){vec3 u=q.xyz;return v+2.*cross(u,cross(u,v)+q.w*v);}"
    "void main(){vec3 pp=vec3(0.),nn=vec3(0.);for(int i=0;i<4;i++){float w=bw[i];int b=int(bi[i]+.5)*2;vec4 q=bn[b];vec4 t=bn[b+1];pp+=w*(rt(q,p*(1.-t.w))+t.xyz);nn+=w*rt(q,n);}"   // t.w = 1: all that hangs on this bone is drawn together into one point (the head in first person)
    "vn=vec3(ya.x*nn.x+ya.y*nn.z,nn.y,-ya.y*nn.x+ya.x*nn.z);gl_Position=mvp*vec4(pp,1.);vz=gl_Position.z*.5+.5;vl=lm*vec4(ya.x*pp.x+ya.y*pp.z+of.x,pp.y+of.y,-ya.y*pp.x+ya.x*pp.z+of.z,1.);}";
  const char* fs = "precision highp float;varying vec3 vn;varying vec4 vl;varying float vz;uniform float hid;uniform float tl;uniform vec3 ofe;uniform vec3 col;uniform vec3 ld;uniform vec4 e4;uniform vec3 sc;uniform float shm;uniform float ss;uniform sampler2D sm;"
    "float up(vec4 c){return dot(c,vec4(1.,1./255.,1./65025.,1./16581375.));}"
    "float sc1(vec2 u,float z){return z>up(texture2D(sm,u))?0.:1.;}"
    "float shb(vec2 q,float z){vec2 t=q*2048.-.5,f=fract(t),b=(floor(t)+.5)*.00048828125;float a=sc1(b,z),c=sc1(b+vec2(.00048828125,0.),z),d=sc1(b+vec2(0.,.00048828125),z),e=sc1(b+vec2(.00048828125),z);return mix(mix(a,c,f.x),mix(d,e,f.x),f.y);}"
    "float shd(float bs){vec3 q=vl.xyz/vl.w*.5+.5;if(q.x<0.||q.x>1.||q.y<0.||q.y>1.||q.z>1.)return 1.;float z=q.z-bs,r=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))*6.2832;vec2 o=vec2(cos(r),sin(r))*.0011,o2=vec2(-o.y,o.x);float s=(shb(q.xy,z)*2.+shb(q.xy+o,z)+shb(q.xy-o,z)+shb(q.xy+o2,z)+shb(q.xy-o2,z))/6.;return mix(1.,s,1.-smoothstep(.8,1.,max(abs(q.x-.5),abs(q.y-.5))*2.));}"
    "void main(){if(hid>.5&&!gl_FrontFacing)discard;if(shm>.5){vec4 e=fract((vz-.0035)*vec4(1.,255.,65025.,16581375.));e-=e.yzww*vec4(1./255.,1./255.,1./255.,0.);gl_FragColor=e;return;}"   // the same program writes the depth (packed like the world casters) into the sun's shadow map; .0035 (= .5 m) closer to the light, so the shadow starts at his feet in spite of the bias of the ground shader
    "vec3 n=normalize(vn);float dl=dot(n,ld),dif=max(dl,0.),hm=.5+.5*n.y,nt=e4.y;float sh=ss>.5?shd(.0065+.004*(1.-dif)):1.;"   // the same lighting as the ground: sun colour and strength, shadows of trees / walls, cold dim ambient at night, a little moon light
    "vec3 amb=(.22+.3*hm)*mix(vec3(.9,.95,1.1),vec3(.5,.65,1.25),nt)*mix(e4.x,.62,nt);"
    "vec3 c=col*(amb+e4.z*dif*sh*sc+vec3(.45,.55,.95)*.5*max(-dl,0.)*nt);c*=mix(vec3(1.),vec3(1.,.78,.58),e4.w*.8);if(tl>.001){float q=max(0.,vz*2.-1.);c+=col*vec3(1.7,1.,.45)*(.45+.55*max(0.,dot(n,normalize(vec3(-ofe.x,.3,-ofe.z)+1e-4))))*tl*mix(.12,1.,e4.y)*(1.-smoothstep(6.,23.,q))*1.5/(1.+q*q*.05);}gl_FragColor=vec4(c,1.);}";
  ply.prog = glCreateProgram(); glAttachShader(ply.prog, sh(GL_VERTEX_SHADER, vs)); glAttachShader(ply.prog, sh(GL_FRAGMENT_SHADER, fs));
  glBindAttribLocation(ply.prog, 0, "p"); glBindAttribLocation(ply.prog, 1, "n"); glBindAttribLocation(ply.prog, 2, "bi"); glBindAttribLocation(ply.prog, 3, "bw"); glLinkProgram(ply.prog);
  ply.uMvp = glGetUniformLocation(ply.prog, "mvp"); ply.uBn = glGetUniformLocation(ply.prog, "bn[0]"); ply.uCol = glGetUniformLocation(ply.prog, "col");
  ply.uLd = glGetUniformLocation(ply.prog, "ld"); ply.uE4 = glGetUniformLocation(ply.prog, "e4"); ply.uTl = glGetUniformLocation(ply.prog, "tl"); ply.uOfe = glGetUniformLocation(ply.prog, "ofe"); ply.uSc = glGetUniformLocation(ply.prog, "sc"); ply.uShm = glGetUniformLocation(ply.prog, "shm"); ply.uSs = glGetUniformLocation(ply.prog, "ss");
  ply.uLm = glGetUniformLocation(ply.prog, "lm"); ply.uOf = glGetUniformLocation(ply.prog, "of"); ply.uYaw = glGetUniformLocation(ply.prog, "ya"); ply.uHid = glGetUniformLocation(ply.prog, "hid"); glUseProgram(ply.prog); glUniform1i(glGetUniformLocation(ply.prog, "sm"), 1);
  glBindBuffer(GL_ARRAY_BUFFER, streamVbo);
  ply.ready = true; plyInfo(ply.nV, ply.nI, ply.nB, nC);
}
static void plyPlay(int c) {   // switch clip with a short cross-fade
  if (c < 0 || c >= (int)ply.c.size() || c == ply.cur) return;
  ply.prv = ply.cur; ply.tp = ply.tc; ply.cur = c; ply.tc = 0; ply.bl = ply.prv < 0 ? 1.f : 0.f;
}
static void plyPose(int clip, float t, float* Q, float* T) {   // local rotation (x,y,z,w) of every bone + local translation of every bone at time t
  const PlyClip& c = ply.c[clip]; int nB = ply.nB;
  float ft = t*c.fps; int f0 = (int)floorf(ft); float a = ft - f0; f0 = ((f0 % c.nF) + c.nF) % c.nF; int f1 = (f0 + 1) % c.nF;
  for (int i = 0; i < nB; i++) {
    const short* r0 = &c.rot[((size_t)f0*nB + i)*4]; const short* r1 = &c.rot[((size_t)f1*nB + i)*4]; float q0[4], q1[4], dt = 0;
    for (int k = 0; k < 4; k++) { q0[k] = r0[k]/32767.f; q1[k] = r1[k]/32767.f; dt += q0[k]*q1[k]; }
    float sg = dt < 0 ? -1.f : 1.f, l = 0, q[4];
    for (int k = 0; k < 4; k++) { q[k] = q0[k]*(1 - a) + sg*q1[k]*a; l += q[k]*q[k]; }
    l = 1.f/sqrtf(l + 1e-12f); for (int k = 0; k < 4; k++) Q[i*4 + k] = q[k]*l;
    for (int k = 0; k < 3; k++) T[i*3 + k] = ply.b[i].t[k];
  }
  for (int j = 0; j < c.nT; j++) { int b = c.tb[j]; const float* A = &c.tr[((size_t)j*c.nF + f0)*3]; const float* B = &c.tr[((size_t)j*c.nF + f1)*3]; for (int k = 0; k < 3; k++) T[b*3 + k] = A[k]*(1 - a) + B[k]*a; }
}
static bool wpOn = false; static float wpCam[2] = {0.f, 0.f};   // wpOn: the arms of a weapon are on the screen (the body underneath shows only its legs); wpCam: what the clip in the hands does to the camera (up, left)
static float plyGq[80*4], plyGt[80*3];   // global rotation / position of every joint (model space), left by plyBones
static float plyNk = 0.f;   // how far ahead of his feet the neck of the player is now
struct PlyAn { int cur, prv; float tc, tp, bl, side, kick; };   // what a figure is doing: its clip and the one it is coming from, as in Ply. side: he walks sideways and still looks ahead (-1 to his right .. 1 to his left)
static void plyBones(float* out, const PlyAn* an = 0) {   // 2 vec4 per bone: skinning rotation (x,y,z,w) and translation; an = 0: the player himself
  int nB = ply.nB; static float Qa[80*4], Ta[80*3], Qb[80*4], Tb[80*3]; float* Gq = plyGq; float* Gt = plyGt;
  const PlyAn a_ = an ? *an : PlyAn{ply.cur, ply.prv, ply.tc, ply.tp, ply.bl, 0.f, 0.f};
  auto turn = [&](int i, float deg) { float h = deg*.00872665f*a_.side, y[4] = {0.f, sinf(h), 0.f, cosf(h)}, q[4]; qmul(y, &Gq[i*4], q); memcpy(&Gq[i*4], q, 16); };   // a joint turns about the vertical, everything that hangs on it goes along
  plyPose(a_.cur, a_.tc, Qa, Ta);
  if (a_.bl < 1.f && a_.prv >= 0) {
    plyPose(a_.prv, a_.tp, Qb, Tb); float w = a_.bl*a_.bl*(3.f - 2.f*a_.bl);
    for (int i = 0; i < nB; i++) {
      float dt = 0; for (int k = 0; k < 4; k++) dt += Qa[i*4 + k]*Qb[i*4 + k]; float sg = dt < 0 ? -1.f : 1.f, l = 0, q[4];
      for (int k = 0; k < 4; k++) { q[k] = Qb[i*4 + k]*sg*(1 - w) + Qa[i*4 + k]*w; l += q[k]*q[k]; }
      l = 1.f/sqrtf(l + 1e-12f); for (int k = 0; k < 4; k++) Qa[i*4 + k] = q[k]*l;
      for (int k = 0; k < 3; k++) Ta[i*3 + k] = Tb[i*3 + k]*(1 - w) + Ta[i*3 + k]*w;
    }
  }
  for (int i = 0; i < nB; i++) {
    const PlyBone& b = ply.b[i];
    if (b.par < 0) { memcpy(&Gq[i*4], &Qa[i*4], 16); memcpy(&Gt[i*3], &Ta[i*3], 12); }
    else { qmul(&Gq[b.par*4], &Qa[i*4], &Gq[i*4]); float r[3]; qrot(&Gq[b.par*4], &Ta[i*3], r); for (int k = 0; k < 3; k++) Gt[i*3 + k] = Gt[b.par*3 + k] + r[k]; }
    if (a_.side != 0.f) { if (i == 0) turn(i, 42.f); else if (i == 1 || i == 6) turn(i, 40.f); else if (i >= 11 && i <= 13) turn(i, -14.f); }
    if (a_.kick != 0.f && i >= 11 && i <= 13) { float h = -.11f*a_.kick, x[4] = {sinf(h), 0.f, 0.f, cosf(h)}, q[4]; qmul(x, &Gq[i*4], q); memcpy(&Gq[i*4], q, 16); }   // (hit: the chest is thrown back)
    // sideways: the hips and the legs go where he walks, the back turns the chest and the head to the front again
    float r[3]; qmul(&Gq[i*4], b.iq, &out[i*8]); qrot(&Gq[i*4], b.it, r);
    out[i*8 + 4] = Gt[i*3] + r[0]; out[i*8 + 5] = Gt[i*3 + 1] + r[1]; out[i*8 + 6] = Gt[i*3 + 2] + r[2]; out[i*8 + 7] = 0.f;
  }
  if (!an && nB == 65) plyNk = Gt[PB_NECK*3 + 2];
}
static float torchW = 0.f;   // how much light the torch in the hands gives to the world now
struct PlyEnv { float lit, nt, si, tw, sc[3]; bool shadows, hide; };   // light on the model: the same numbers the world shader works out from the sun
static float shLM[16];
static bool frBall(float x, float y, float z, float r);
static void plyDraw(const float* VP, float ox, float oy, float oz, float ang, const float* ld, const PlyEnv& E, bool shadowPass = false, const PlyAn* an = 0, int lod = -1, bool flat = false) {   // model space: metres, y up, the face looks along +z. an: another figure, lod: a lighter version of him; flat: only his shadow, pressed onto level ground (right after he was drawn: the same pose)
  if (!ply.ready || (!an && ply.cur < 0)) return; if (ply.nL <= lod) lod = -1;
  static float bn[132*4]; if (!flat) plyBones(bn, an);
  if (E.hide && !shadowPass && !flat) { bool vis = false; float cc = cosf(ang), ss = sinf(ang);   // first person: the whole body without the head; while the hands hold something their arms are the ones of wpDraw
    for (int i = 0; i < ply.nB; i++) { const int to = i >= PB_NECK && i <= 40 ? PB_NECK : !wpOn ? -1 : i >= PB_ARML && i <= 37 ? PB_ARML : i >= PB_ARMR ? PB_ARMR : -1; if (to >= 0) { memcpy(&bn[i*8 + 4], &plyGt[to*3], 12); bn[i*8 + 7] = 1.f; continue; }
      if (vis) continue; const float R = i <= 14 || i == 41 ? .24f : .14f; float x = cc*plyGt[i*3] + ss*plyGt[i*3 + 2] + ox, y = plyGt[i*3 + 1] + oy, z = -ss*plyGt[i*3] + cc*plyGt[i*3 + 2] + oz; vis = frBall(x, y, z, R); }
    if (!vis) return; }
  float c = cosf(ang), s = sinf(ang), Mo[16] = {c,0,-s,0, 0,1,0,0, s,0,c,0, ox,oy,oz,1}, M[16];
  if (flat) { float kx = ld[0]/ld[1], kz = ld[2]/ld[1], Sh[16] = {1,0,0,0, -kx,0,-kz,0, 0,0,1,0, kx*oy,oy + .02f,kz*oy,1}, B[16]; mul(B, VP, Sh); mul(M, B, Mo); } else mul(M, VP, Mo);
  glUseProgram(ply.prog); curV = -1;
  glUniformMatrix4fv(ply.uMvp, 1, 0, M); glUniform4fv(ply.uBn, ply.nB*2, bn); glUniform2f(ply.uYaw, c, s); glUniform3fv(ply.uLd, 1, ld); { const float e4[4] = {E.lit, E.nt, E.si, E.tw}; glUniform4fv(ply.uE4, 1, e4); glUniform1f(ply.uTl, torchW); glUniform3f(ply.uOfe, ox - px, 0.f, oz - pz); } glUniform3fv(ply.uSc, 1, E.sc); glUniform1f(ply.uShm, shadowPass ? 1.f : 0.f); glUniform1f(ply.uSs, E.shadows ? 1.f : 0.f); glUniformMatrix4fv(ply.uLm, 1, 0, shLM); glUniform3f(ply.uOf, ox, oy, oz); glUniform1f(ply.uHid, E.hide ? 1.f : 0.f);
  glBindBuffer(GL_ARRAY_BUFFER, ply.vbo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, lod < 0 ? ply.ibo : ply.lbo); const int* rg = lod < 0 ? ply.rng : ply.lr[lod];
  glEnableVertexAttribArray(2); glEnableVertexAttribArray(3);
  glVertexAttribPointer(0, 3, GL_FLOAT, 0, 24, (void*)0); glVertexAttribPointer(1, 3, GL_BYTE, GL_TRUE, 24, (void*)12);
  glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_FALSE, 24, (void*)16); glVertexAttribPointer(3, 4, GL_UNSIGNED_BYTE, GL_TRUE, 24, (void*)20);
  static const float col[3][3] = {{.86f, .62f, .5f}, {.1f, .09f, .12f}, {.4f, .41f, .44f}};   // skin, eyes, underwear (the textures of the model are not in the repository)
  if (flat) { glUniform3f(ply.uCol, 0.f, 0.f, 0.f); glDrawElements(GL_TRIANGLES, rg[1] + rg[3] + rg[5], GL_UNSIGNED_SHORT, (void*)(size_t)(rg[0]*2)); }
  else for (int m = 0; m < 3; m++) { if ((m == 1 && E.hide) || !rg[m*2 + 1]) continue;   // first person: no eyes
    glUniform3fv(ply.uCol, 1, col[m]); glDrawElements(GL_TRIANGLES, rg[m*2 + 1], GL_UNSIGNED_SHORT, (void*)(size_t)(rg[m*2]*2)); }
  glDisableVertexAttribArray(2); glDisableVertexAttribArray(3);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); useTx(); useStream();
}
static float plyPJ[64];
static void plyJoints(float ox, float oy, float oz, float ang, bool on) {   // 16 joints of the body in world space for the shadow in the ground shader (w of the first = 1: valid)
  static const int J[16] = {0, 38, 39, 40, 1, 2, 3, 6, 7, 8, 15, 16, 17, 42, 43, 44};
  if (!on || !ply.ready || ply.cur < 0) { plyPJ[3] = 0.f; uSet(U_PJ, plyPJ, 64); return; }
  static float bn[132*4]; plyBones(bn); float c = cosf(ang), s = sinf(ang);
  for (int i = 0; i < 16; i++) { const float* g = &plyGt[J[i]*3]; plyPJ[i*4] = c*g[0] + s*g[2] + ox; plyPJ[i*4 + 1] = g[1] + oy; plyPJ[i*4 + 2] = -s*g[0] + c*g[2] + oz; plyPJ[i*4 + 3] = 1.f; }
  uSet(U_PJ, plyPJ, 64);
}
// ---- the training ground: figures to try the weapons on. Some stand, some walk from side to side and look at the firing line all the time. Behind them stands a wall of all five materials, it mends itself ----
EM_JS(void, tgtInfo, (float d), { if (window.tgtShow) window.tgtShow(d); });   // how far the figure under the crosshair is (metres, -1: none)
EM_JS(void, botInfo, (int i, float x, float y, float z, float v, float side, int clip, float hp), { (window.BOTS = window.BOTS || [])[i] = [x, y, z, v, side, clip, hp]; });   // test hook (only while window.PCD is set)
struct Bot { float x, z, x0, x1, sp, v, dir, wait; PlyAn a; float hp, back, dead, kick; };   // x0..x1: how far he walks, sp: how fast (0: he stands), v: his speed now, dir: where to
static vector<Bot> bots; static vector<Pc> polPc; static bool polOn = false; static float polT = 0.f; static const float BOTH = 1.82f, BOTHP = 100.f;
static void botsNew() {   // after a new world
  bots.clear(); polPc.clear(); polOn = false; polT = 0.f; if (!POLY) return;
  static const float B[11][5] = {{10, -6.5f, 0, 0, 0}, {10, 0, 0, 0, 0}, {10, 6.5f, 0, 0, 0}, {20, -11.f, 0, 0, 0}, {20, -5.f, 5.f, 1.55f, 1}, {20, 11.f, 0, 0, 0}, {30, -13.f, -2.5f, 2.3f, 1}, {30, 2.5f, 13.f, 1.75f, -1}, {50, -7.f, 0, 0, 0}, {50, -12.5f, 12.5f, 2.6f, -1}, {50, 7.f, 0, 0, 0}};   // distance, x (from, to), speed, the way he starts
  int k = 0; for (auto& q : B) { Bot b = {}; b.sp = q[3]; b.x0 = q[1]; b.x1 = q[2]; b.x = b.sp > 0.f ? (q[1] + q[2])*.5f : q[1]; b.z = PLZ0 - q[0] - (k == 9 ? 1.6f : 0.f); b.dir = q[4]; b.a = {-1, -1, k*1.37f, 0.f, 1.f, 0.f, 0.f}; b.hp = BOTHP; bots.push_back(b); k++; }
}
static void polyBuild() {   // the firing line: a low wall to shoot over (the middle is open), and the wall at the far end; once the models are there
  float w = CELLW, y = PLH + .1f; auto put = [&](int t, float x, float h, float z, int tier) { Pc q = {t, x, h, z, 0.f, 1, 0.f, 0.f, tier}; pcAdd(q); polPc.push_back(pcs.back()); };
  for (int i = -2; i <= 2; i++) { put(0, i*w, y - FT, PLZ0 + w*.5f, 2); if (i) put(5, i*w, y, PLZ0, 2); }
  for (int i = 0; i < 10; i++) { float x = (i - 4.5f)*w, z = PLZ0 - 54.f; put(0, x, y - FT, z - w*.5f, i/2); put(1, x, y, z, i/2); }
  polOn = true; shDirty = true;
}
static void polyStep(float dt) {
  if (!polOn) { if (!mReady) return; polyBuild(); }
  if ((polT += dt) > 5.f) { polT = 0.f;   // what was damaged mends, what was broken comes back when nobody stands there
    for (Pc& p : pcs) { p.hp = fminf(hpMax(p), p.hp + hpMax(p)*.05f); p.dec = 0.f; p.rot = false; }
    for (const Pc& q : polPc) { bool is = false; for (const Pc& p : pcs) if (fabsf(p.x - q.x) < .3f && fabsf(p.z - q.z) < .3f && fabsf(p.y - q.y) < .5f) { is = true; break; } if (!is && hypotf(px - q.x, pz - q.z) > 4.f) { Pc n = q; n.id = 0; n.hp = 0.f; pcAdd(n); shDirty = true; } } }
  if (!ply.ready) return; static vector<int> l;
  for (Bot& b : bots) {
    int want = ply.idle; b.kick *= expf(-9.f*dt); b.a.kick = b.kick;
    if (b.hp <= 0.f) {   // shot: he falls, lies for a while and gets up again
      b.v = 0.f; b.a.side *= expf(-6.f*dt); if ((b.dead += dt) > 4.f && hypotf(px - b.x, pz - b.z) > .7f) { b.hp = BOTHP; b.dead = 0.f; b.wait = .8f; } else want = ply.sl[0] >= 0 ? ply.sl[0] : ply.idle; }
    else if (b.hp < BOTHP && (b.back += dt) > 6.f) b.hp = BOTHP;   // left alone he is as good as new
    if (b.sp > 0.f && b.hp > 0.f) {
      if (b.wait > 0.f) b.wait -= dt;
      bool end = b.dir > 0.f ? b.x > b.x1 : b.x < b.x0;
      if (!end && fabsf(py - PLH) < 1.8f && fabsf(pz - b.z) < .7f && (px - b.x)*b.dir > 0.f && (px - b.x)*b.dir < .95f) end = true;   // the player or a wall is in the way: he turns round
      if (!end && mReady) { Ray r = {{b.x, PLH + 1.f, b.z}, {b.dir, 0.f, 0.f}}; pcNear(b.x, b.z, 3.2f, l); for (int i : l) if ((isDoorK(pcs[i].type) ? leafRayD(r, pcs[i]) : pcRayD(r, pcs[i])) < .7f) { end = true; break; } }
      if (end && b.wait <= 0.f) { b.dir = -b.dir; b.wait = .5f; }
      float to = b.dir*b.sp, st = 5.f*dt; b.v += fminf(fmaxf(to - b.v, -st), st); b.x += b.v*dt;
      float sd = fminf(fmaxf(b.v/(.6f*b.sp), -1.f), 1.f); b.a.side += (sd - b.a.side)*fminf(1.f, dt*9.f); if (fabsf(b.v) > .3f) want = ply.walk; }
    if (b.a.cur != want) { b.a.prv = b.a.cur; b.a.tp = b.a.tc; if (b.a.cur >= 0) b.a.tc = 0.f; b.a.cur = want; b.a.bl = b.a.prv < 0 ? 1.f : 0.f; }
    b.a.tc += dt*(want == ply.walk ? fmaxf(fabsf(b.v), .5f)/1.55f : 1.f); b.a.tp += dt; b.a.bl = fminf(1.f, b.a.bl + dt/(b.hp <= 0.f ? .5f : b.a.prv >= 0 && b.a.prv == ply.sl[0] ? .9f : .25f));   // (the feet of the clip go over the ground at 1.55 m/s)
  }
  if (pcDbg()) for (size_t i = 0; i < bots.size(); i++) botInfo((int)i, bots[i].x, PLH, bots[i].z, bots[i].v, bots[i].a.side, bots[i].a.cur, bots[i].hp);
}
static void botsPush(float& x, float& z) {   // they are solid
  if (!POLY || fabsf(py - PLH) > BOTH - .05f) return;
  for (const Bot& b : bots) { if (b.hp <= 0.f) continue; float dx = x - b.x, dz = z - b.z, d = hypotf(dx, dz); const float R = .6f; if (d < R) { if (d < 1e-3f) { dz = 1.f; d = 1.f; } x = b.x + dx/d*R; z = b.z + dz/d*R; } }
}
static void botsAim(float dt) {   // the distance to the figure he looks at goes to the page, ten times a second
  static float t = 0.f, last = -1.f; if ((t += dt) < .1f) return; t = 0.f; float d = 1e9f;
  if (POLY && ply.ready && slp == 0 && !invOpen) { float cp = cosf(pitch); Ray r = {{px, py + eyeH(), pz}, {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}}; for (const Bot& b : bots) { if (b.hp <= 0.f) continue; Pc c = {}; c.x = b.x; c.y = PLH; c.z = b.z; d = fminf(d, cylHit(r, c, 0.f, BOTH, .3f)); }
    if (d < 1e8f) { static vector<int> l; for (float q = 0.f; q < d; q += 6.f) { pcNear(r.e[0] + r.d[0]*q, r.e[2] + r.d[2]*q, 5.f, l); for (int i : l) if (pcRayD(r, pcs[i]) < d - .05f) { d = 1e9f; break; } } } }
  d = d > 1e8f ? -1.f : floorf(d*10.f + .5f)/10.f; if (d != last) { last = d; tgtInfo(d); }
}
static void botsDraw(const float* VP, const float* ld, PlyEnv E) {
  if (!POLY || !ply.ready || (dbgF & 512)) return; static int sb = -1; if (sb < 0) { GLint n = 0; glGetIntegerv(GL_STENCIL_BITS, &n); sb = n; } E.hide = false;
  for (const Bot& b : bots) { if (b.a.cur < 0) continue; float d = hypotf(b.x - px, b.z - pz); bool see = frBall(b.x, PLH + .9f, b.z, 1.05f), sh = E.shadows && sb > 0 && ld[1] > .12f && d < 70.f && frBall(b.x - ld[0]/ld[1]*.9f, PLH, b.z - ld[2]/ld[1]*.9f, .6f + .9f*hypotf(ld[0], ld[2])/ld[1]); if (!see && !sh) continue;
    glEnable(GL_DEPTH_TEST); plyDraw(VP, b.x, PLH, b.z, 0.f, ld, E, false, &b.a, d < 9.f ? 0 : d < 26.f ? 1 : 2);
    if (sh) {   // his shadow: the same pose pressed onto the yard along the sun; the stencil keeps every spot from getting dark twice
      glEnable(GL_STENCIL_TEST); glStencilFunc(GL_EQUAL, 0, 255); glStencilOp(GL_KEEP, GL_KEEP, GL_INCR); glEnable(GL_BLEND); glBlendColor(.5f, .53f, .6f, 1.f); glBlendFunc(GL_ZERO, GL_CONSTANT_COLOR); glDepthMask(GL_FALSE); glEnable(GL_POLYGON_OFFSET_FILL); glPolygonOffset(-1.f, -2.f);
      plyDraw(VP, b.x, PLH, b.z, 0.f, ld, E, false, &b.a, d < 12.f ? 1 : 2, true);
      glDisable(GL_POLYGON_OFFSET_FILL); glDepthMask(GL_TRUE); glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA); glDisable(GL_BLEND); glDisable(GL_STENCIL_TEST); } }
}
static void plyInventory() {   // the player stands in the inventory screen: drawn into the rectangle the page reserved for him (window.PLR, fractions of the canvas)
  float r[4]; if (!ply.ready || !plyRect(r)) return;
  int vx = (int)(r[0]*W), vw = (int)(r[2]*W), vh = (int)(r[3]*H), vy = H - (int)(r[1]*H) - vh; if (vw < 8 || vh < 8) return;
  glEnable(GL_SCISSOR_TEST); glScissor(vx, vy, vw, vh); glClear(GL_DEPTH_BUFFER_BIT); glViewport(vx, vy, vw, vh); glEnable(GL_DEPTH_TEST);
  float a = (float)vw/vh, f = fminf(4.35f, 4.7f*a/.62f), n = .1f, fa = 30.f, Pm[16] = {f/a,0,0,0, 0,f,0,0, 0,0,(fa+n)/(n-fa),-1, 0,0,2*fa*n/(n-fa),0};
  float V[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,-.92f,-4.7f,1}, VP[16]; mul(VP, Pm, V);
  float ld[3] = {-.45f, .55f, .7f}; float l = sqrtf(ld[0]*ld[0] + ld[1]*ld[1] + ld[2]*ld[2]); for (int k = 0; k < 3; k++) ld[k] /= l;
  { PlyEnv E = {1.35f, 0.f, 1.f, 0.f, {.95f, .9f, .8f}, false}; plyDraw(VP, 0.f, 0.f, 0.f, -.28f, ld, E); }
  glDisable(GL_DEPTH_TEST); glDisable(GL_SCISSOR_TEST); glViewport(0, 0, W, H);
}
// ---- ore deposits: stone (node type 1), metal (5) and sulfur (6) boulders in small groups. A 35 unit lattice decides where a group may be (rocky hill country and the
// feet of the mountains are favoured, open ground gets a few too, the desert and the snow are rich in sulfur / metal), pure function of the seed so every chunk agrees. ----
static const float OCS = 35.f;
static float rockyAt(float x, float z) {   // 0..1: rocky hill patches and the mountain massifs (same noise fields as the terrain)
  if (POLY) return 0.f;
  float hil = sst(.3f, .72f, pn(x*.0045f - 9, z*.0045f + 13)), patch = sst(.55f, .74f, pn(x*.017f + 3, z*.017f))*(.35f + .65f*hil);
  float ux = .8f*x - .6f*z, uz = .6f*x + .8f*z;
  float wx = ux + (pn(x*.006f + 3, z*.006f) - .5f)*120.f + (pn(uz*.017f, ux*.017f + 3) - .5f)*30.f, wz = uz + (pn(x*.006f, z*.006f + 8) - .5f)*120.f + (pn(ux*.017f + 9, uz*.017f) - .5f)*30.f;
  float reg = pn(wx*.0022f + 17, wz*.0022f - 5)*.55f + pn(wz*.0031f - 3, wx*.0031f + 29)*.3f + pn(wx*.013f, wz*.013f + 21)*.15f;
  return fmaxf(patch, sst(.5f, .72f, reg));
}
static float cliffTopG(float x, float z);
static int oreCell(int i, int j, float* ox, float* oz, int* ot) {   // boulders of lattice cell (i, j): up to 4, returns the count
  if (POLY) { static const float P[4][3] = {{-24.f, 33.f, 1}, {-25.f, 27.f, 5}, {-24.f, 21.f, 6}, {-25.f, 15.f, 1}}; int n = 0; for (auto& q : P) if ((int)floorf(q[0]/OCS) == i && (int)floorf(q[1]/OCS) == j) { ox[n] = q[0]; oz[n] = q[1]; ot[n++] = (int)q[2]; } return n; }   // the training ground: stone, metal, sulfur, stone beside the firing line
  float cx = (i + .12f + .76f*vn(i*7 + 1, j*13 + 4))*OCS, cz = (j + .12f + .76f*vn(i*11 + 5, j*3 + 9))*OCS;
  float sl, h = meshH(cx, cz, &sl); if (h < 3.2f || h > 78.f || hypotf(cx - spX, cz - spZ) < 16.f) return 0;
  float bio = biomeAt(cx, cz), rk = rockyAt(cx, cz), p = .46f + .34f*rk + (bio > .3f ? .08f : 0.f);
  if (vn(i*131 + 7, j*197 + 3) > p) return 0;
  int want = 1 + (int)(vn(i*17 + 2, j*5 + 8)*2.6f), n = 0;
  for (int k = 0; k < want*4 && n < want; k++) {
    float a = vn(i*23 + k*7, j*31 + k*3)*6.2832f, d = k ? 3.4f + 5.f*vn(i*5 + k*13, j*19 + k*11) : 0.f, x = cx + cosf(a)*d, z = cz + sinf(a)*d, s2;
    float hh = meshH(x, z, &s2); if (hh < 2.8f || s2 > .4f || blockedAt(x, z) || hypotf(x - spX, z - spZ) < 8.f || cliffTopG(x, z) > hh + .2f) continue;   // (not inside one of the big rocks: another place is tried)
    bool near = false; for (int q = 0; q < n; q++) if (hypotf(x - ox[q], z - oz[q]) < 4.f) near = true; if (near) continue;
    float q = vn(i*41 + k*3, j*29 + k*17), bi = biomeAt(x, z);
    int t = bi > 1.3f ? (q < .38f ? 1 : q < .76f ? 5 : 6) : bi > .3f ? (q < .28f ? 1 : q < .5f ? 5 : 6) : rk > .5f ? (q < .42f ? 1 : q < .82f ? 5 : 6) : (q < .72f ? 1 : q < .92f ? 5 : 6);
    ox[n] = x; oz[n] = z; ot[n] = t; n++;
  }
  return n;
}
struct OreC { float x[4], z[4]; int t[4], n; };
static unordered_map<long long, OreC> oreCache;   // every lattice cell is asked for by up to four neighbouring chunks: computed once
static int oreCellC(int i, int j, float* ox, float* oz, int* ot) {
  auto it = oreCache.find(ckey(i, j)); if (it == oreCache.end()) { OreC o; o.n = oreCell(i, j, o.x, o.z, o.t); it = oreCache.emplace(ckey(i, j), o).first; }
  const OreC& o = it->second; for (int k = 0; k < o.n; k++) { ox[k] = o.x[k]; oz[k] = o.z[k]; ot[k] = o.t[k]; } return o.n;
}
static void impStep(); static float clNX = 1e9f; static float cliffTop(float x, float z); static void landWalk(float dt, float& wx, float& wz); static void landOut(float dt); static void landStep(float ox, float oz); static float landY(float x, float z, float y); static float rkCeil(float x, float z, float y);
EM_JS(void, ppNote, (float x, float z, float y), { var a = window.PP || (window.PP = new Float32Array(3)); a[0] = x; a[1] = z; a[2] = y; });   // the position of the player for the page (the map)
// ---- snow imprints: steps, landings and felled trees press the snow in; the dent is then filled in again by drifting snow (faster in a snowfall) ----
// A 1024 x 1024 torus of 3 cm cells around the player (30.7 m); the ground shader reads it from unit 9 (8 bit: 128 = flat, below = pushed up, above = pressed in).
static const int DMN = 1024, DMB = DMN/8; static const float DMC = .03f;
static float dmH[DMN*DMN];   // > 0 pressed in, < 0 pushed up (the soft rim round a dent)
static unsigned char dmB[DMN*DMN]; static GLuint dmTex = 0;
static unsigned dmLive = 0, dmUp = 0;   // bit per band of 64 rows: has something in it / has to be uploaded
static float dmBT[8], dmClk = 0.f, wxT = 0.f, wox = 0.f, woz = 0.f; static int dmCx = 0, dmCz = 0, dmBand = 0; static bool dmInit = false;
EM_JS(float, snwHook, (float d), { return window.SNW !== undefined ? +window.SNW : d; });   // test hook: window.SNW = snowfall 0..1 (forced)
EM_JS(float, dmsK, (), { return window.DMS ? +window.DMS : 1; });   // test hook: window.DMS = how many times faster the dents fill in
EM_JS(void, snwOut, (float i, int live), { window.SNI = i; window.DML = live; });
static float snowAt(float x, float z) { return sst(1.2f, 1.8f, 2.f*bioW(x, z)); }   // the same ramp as the ground shader's snow zone
static void dmTouch(int row) { int b = (row & (DMN - 1))/DMB; dmUp |= 1u << b; if (!(dmLive & (1u << b))) { dmLive |= 1u << b; dmBT[b] = dmClk; } }
static void dmClearCol(int i) { int c = i & (DMN - 1); for (int r = 0; r < DMN; r++) if (dmH[r*DMN + c] != 0.f) { dmH[r*DMN + c] = 0.f; dmUp |= 1u << (r/DMB); } }
static void dmClearRow(int j) { int r = j & (DMN - 1); float* p = dmH + r*DMN; for (int c = 0; c < DMN; c++) if (p[c] != 0.f) { memset(p, 0, DMN*sizeof(float)); dmUp |= 1u << (r/DMB); break; } }
static void dmReset() { memset(dmH, 0, sizeof dmH); memset(dmB, 128, sizeof dmB); dmLive = 0; dmUp = 0xffu; dmInit = false; }
static void dmShift(float x, float z) {   // the window follows the player: the rows / columns that fall out of it (and come in at the other edge of the torus) are wiped
  int cx = (int)floorf(x/DMC), cz = (int)floorf(z/DMC);
  if (!dmInit) { dmCx = cx; dmCz = cz; dmInit = true; return; }
  int dx = cx - dmCx, dz = cz - dmCz;
  if (abs(dx) >= DMN/2 || abs(dz) >= DMN/2) { memset(dmH, 0, sizeof dmH); dmUp = 0xffu; }
  else { for (int s = 1; s <= dx; s++) dmClearCol(dmCx + s + DMN/2 - 1); for (int s = 1; s <= -dx; s++) dmClearCol(dmCx - s - DMN/2);
         for (int s = 1; s <= dz; s++) dmClearRow(dmCz + s + DMN/2 - 1); for (int s = 1; s <= -dz; s++) dmClearRow(dmCz - s - DMN/2); }
  dmCx = cx; dmCz = cz;
}
static void dmStamp(float x, float z, float dx, float dz, float hl, float hw, float depth) {   // an oriented ellipse (dx, dz = its long axis), half length hl, half width hw, with a soft rim
  float R = fmaxf(hl, hw)*1.75f + DMC; int i0 = (int)floorf((x - R)/DMC), i1 = (int)floorf((x + R)/DMC), j0 = (int)floorf((z - R)/DMC), j1 = (int)floorf((z + R)/DMC);
  if (i1 - i0 > 200 || j1 - j0 > 200) return;
  float il = 1.f/hl, iw = 1.f/hw;
  for (int j = j0; j <= j1; j++) { bool tch = false; float* row = dmH + (j & (DMN - 1))*DMN;
    for (int i = i0; i <= i1; i++) {
      float rx = (i + .5f)*DMC - x, rz = (j + .5f)*DMC - z, a = (rx*dx + rz*dz)*il, b = (-rx*dz + rz*dx)*iw, q = sqrtf(a*a + b*b); if (q > 1.75f) continue;
      float v = ((1.f - sst(.3f, 1.f, q)) - .25f*sst(.9f, 1.15f, q)*(1.f - sst(1.2f, 1.75f, q)))*depth, &c = row[i & (DMN - 1)];
      if (v > 0.f) { if (v > c) { c = v; tch = true; } } else if (v < 0.f && c <= 0.f && v < c) { c = v; tch = true; } }
    if (tch) dmTouch(j); }
}
static void snowSteps(float x, float z, float ox, float oz, float y, float gy, bool jmp, float mag, float dt) {   // called every frame by update(): footprints, take-off and landing
  dmShift(x, z);
  static float airT = 0.f, dist = 0.f; static int foot = 0;
  bool grd = y <= gy + .05f; float sn = snowAt(x, z), mv = hypotf(x - ox, z - oz);
  if (mv > 2.f) { dist = 0.f; airT = 0.f; return; }   // a teleport
  if (!grd) airT += dt; else { if (airT > .16f && sn > .78f) dmStamp(x, z, 0.f, 1.f, .36f, .3f, 1.f); airT = 0.f; }   // landing: both feet at once
  if (jmp && sn > .78f) dmStamp(x, z, 0.f, 1.f, .28f, .2f, .8f);
  if (grd && mv > 1e-4f) { dist += mv; float step = runOn ? 1.05f : .78f;
    if (dist >= step) { dist -= step; if (sn > .78f) { float hx = (x - ox)/mv, hz = (z - oz)/mv; foot ^= 1; float sd = foot ? .11f : -.11f, ca = .9928f, sa = foot ? .12f : -.12f, dx = hx*ca - hz*sa, dz = hz*ca + hx*sa, cx = x - hz*sd, cz = z + hx*sd;
      dmStamp(cx + dx*.07f, cz + dz*.07f, dx, dz, .125f, .08f, .85f); dmStamp(cx - dx*.1f, cz - dz*.1f, dx, dz, .085f, .06f, .8f); } } }   // a boot print: the ball of the foot and the heel
}
static void dmFell(float x, float z, bool tree) {   // a tree (or cactus) goes down: its root and the trunk lying away from the player press the snow in; a boulder breaks: one round dent
  if (snowAt(x, z) < .78f) return;
  dmShift(px, pz);
  float dx = x - px, dz = z - pz, l = hypotf(dx, dz) + 1e-4f; dx /= l; dz /= l;
  if (tree) { dmStamp(x, z, dx, dz, .5f, .5f, 1.f); dmStamp(x + dx*1.9f, z + dz*1.9f, dx, dz, 1.9f, .32f, .9f); }
  else dmStamp(x, z, dx, dz, .8f, .8f, .7f);
}
static void update(float dt) {
  PROF_SCOPE(1);
  { int d[8]; if (rdGet(d)) { wood = max(0, wood + d[0]); stone = max(0, stone + d[1]); metal = max(0, metal + d[2]); sulfur = max(0, sulfur + d[3]); hqm = max(0, hqm + d[4]); mOre = max(0, mOre + d[5]); sOre = max(0, sOre + d[6]); hOre = max(0, hOre + d[7]); } }
  { int r[8]; if (rsGet(r)) { wood = r[0]; stone = r[1]; metal = r[2]; sulfur = r[3]; hqm = r[4]; mOre = r[5]; sOre = r[6]; hOre = r[7]; } static int lastN = -1; if ((int)pcs.size() != lastN) { lastN = (int)pcs.size(); pcInfo(lastN); } if (pcDbg()) dustInfo((int)dust.size()); 
  if (pcDbg()) { for (int i : pdoor) dbgDoor(pcs[i].id, pcs[i].open); pyInfo(py, vy, py + eyeH(), crS ? 1 : 0, px, pz); pmInfo(WHT[1], WHT[4], WHT[5], FT, CT); { float a[9]; while (mReady && paGet(a)) { if (a[0] < 0.f) { pcClear(); continue; } Pc q = {(int)a[0], a[1], a[2], a[3], a[4], a[5] > 9.f ? -1 : 1, 0.f, 0.f, (int)a[5] % 10}; q.hp = a[6]; q.frn = a[8] > 0.f; if (a[7] > 0.f) { q.lk = (int)a[7]; q.own = ME + 1; } pcAdd(q); shDirty = true; } } static int dc = 0; if (++dc % 20 == 0) { for (size_t i = 0; i < pcs.size(); i++) pcDump((int)i, pcs[i].type, pcs[i].x, pcs[i].y, pcs[i].z, pcs[i].yaw, pcs[i].tier, pcs[i].open, pcs[i].hp); if (pcs.empty()) pcDump(0, -1, 0, 0, 0, 0, 0, 0, 0); } }
  }

  { float t[8]; if (tpGet(t)) {   // [x, z, yaw, pitch] = go there | [bioMin, bioMax, hMin, yaw, 1, pitch] = go to the first spot with a good stand of plants in that biome range
      if (t[4] > 1.5f && t[4] < 2.5f) { for (size_t q = 0; q < polys.size(); q++) if (polys[q].type == 0 && polys[q].x.size() > 12) {   // 2 = onto the first road, looking along it
          size_t k = polys[q].x.size()/2; float dx = polys[q].x[k + 1] - polys[q].x[k], dz = polys[q].z[k + 1] - polys[q].z[k]; t[0] = polys[q].x[k]; t[1] = polys[q].z[k]; t[2] = atan2f(-dx, -dz); t[3] = t[5]; break; }
        t[4] = 0.f; }
      else if (t[4] > 3.5f && t[4] < 4.5f) { bool hit = false;   // 4 = at the foot of the nearest high mountain wall, looking up at it
        for (float r = 60.f; r < WE*.9f && !hit; r += 14.f) for (float a = 0.f; a < 6.28f && !hit; a += .09f) { float x = r*cosf(a), z = r*sinf(a), h = hgt(x, z); if (h < 42.f) continue;
          float gx = hgt(x + 3.f, z) - hgt(x - 3.f, z), gz = hgt(x, z + 3.f) - hgt(x, z - 3.f), gl = hypotf(gx, gz); if (gl < 2.2f) continue;
          float dd = t[6] > 1.f ? t[6] : 24.f, bx = x - gx/gl*dd, bz = z - gz/gl*dd; if (hgt(bx, bz) < (dd > 40.f ? 2.f : 20.f) || hgt(bx, bz) > h - 14.f) continue;
          t[0] = bx; t[1] = bz; t[2] = atan2f(-gx, -gz); t[3] = t[5]; hit = true; }
        if (!hit) { t[0] = px; t[1] = pz; t[2] = yaw; t[3] = pitch; }
        t[4] = 0.f; }
      else if (t[4] > 4.5f && t[4] < 5.5f) { bool hit = false;   // 5 = on the beach in front of a sea cliff, looking at it
        for (float r = 60.f; r < WE*.95f && !hit; r += 6.f) for (float a = 0.f; a < 6.28f && !hit; a += .05f) { float x = r*cosf(a), z = r*sinf(a), h = hgt(x, z); if (h < -.1f || h > 1.6f) continue;
          float ix = x - cosf(a)*14.f, iz = z - sinf(a)*14.f; if (hgt(ix, iz) < 9.f || hgt(x + cosf(a)*14.f, z + sinf(a)*14.f) > .5f) continue;
          t[0] = x; t[1] = z; t[2] = atan2f(cosf(a), sinf(a)); t[3] = t[5]; hit = true; }
        if (!hit) { t[0] = px; t[1] = pz; t[2] = yaw; t[3] = pitch; }
        t[4] = 0.f; }
      else if (t[4] > 5.5f && t[4] < 6.5f) { float bd = 1e9f, bx = 0.f, bz = 0.f; int cx6 = (int)floorf(px/NCS), cz6 = (int)floorf(pz/NCS);   // 6 = 3.2 units in front of the nearest saguaro of the loaded chunks, looking at it
        for (int j = cz6 - 2; j <= cz6 + 2; j++) for (int i = cx6 - 2; i <= cx6 + 2; i++) { NChunk* c = ncFind(i, j); if (!c) continue;
          for (int k = 0; k < c->n; k++) { int ty = c->type[k]; if (ty < 20 || c->hp[k] <= 0 || SPC[ty - 20].kind != 3) continue; float d = hypotf(c->x[k] - px, c->z[k] - pz); if (d < bd) { bd = d; bx = c->x[k]; bz = c->z[k]; } } }
        if (bd < 1e8f) { float dx = bx - px, dz = bz - pz, l = hypotf(dx, dz) + 1e-6f; t[0] = bx - dx/l*3.2f; t[1] = bz - dz/l*3.2f; t[2] = atan2f(-dx, -dz); t[3] = t[5]; } else { t[0] = px; t[1] = pz; t[2] = yaw; t[3] = pitch; }
        t[4] = 0.f; }
      else if (t[4] > 6.5f && t[4] < 7.5f) { float bd = 1e9f, bx = 0.f, bz = 0.f; int cx7 = (int)floorf(px/NCS), cz7 = (int)floorf(pz/NCS);   // 7 = in the middle of the nearest bush of the loaded chunks (t[5]: pitch, t[3]: yaw)
        for (int j = cz7 - 2; j <= cz7 + 2; j++) for (int i = cx7 - 2; i <= cx7 + 2; i++) { NChunk* c = ncFind(i, j); if (!c) continue;
          for (int k = 0; k < c->n; k++) { int ty = c->type[k]; if (ty < 20 || c->hp[k] <= 0 || SPC[ty - 20].kind != 1) continue; float d = hypotf(c->x[k] - px, c->z[k] - pz); if (d < bd) { bd = d; bx = c->x[k]; bz = c->z[k]; } } }
        if (bd < 1e8f) { t[0] = bx; t[1] = bz; t[2] = t[3]; t[3] = t[5]; } else { t[0] = px; t[1] = pz; t[2] = yaw; t[3] = pitch; }
        t[4] = 0.f; }
      else if (t[4] > 7.5f && t[4] < 8.5f) { float bd = 1e9f, bx = 0.f, bz = 0.f; int cx8 = (int)floorf(px/NCS), cz8 = (int)floorf(pz/NCS);   // 8 = 2.2 units south of the nearest whole tree of the loaded chunks, looking at it (t[5]: pitch)
        for (int j = cz8 - 2; j <= cz8 + 2; j++) for (int i = cx8 - 2; i <= cx8 + 2; i++) { NChunk* c = ncFind(i, j); if (!c) continue;
          for (int k = 0; k < c->n; k++) { int ty = c->type[k]; if (ty < 20 || c->hp[k] <= 0 || SPC[ty - 20].kind != 0) continue; float d = hypotf(c->x[k] - px, c->z[k] - pz); if (d < bd) { bd = d; bx = c->x[k]; bz = c->z[k]; } } }
        if (bd < 1e8f) { t[0] = bx; t[1] = bz + 2.2f; t[2] = 0.f; t[3] = t[5]; } else { t[0] = px; t[1] = pz; t[2] = yaw; t[3] = pitch; }
        t[4] = 0.f; }
      else if (t[4] > 2.5f && t[4] < 3.5f) { int want = (int)t[0], nth = (int)t[2]; float di = t[1] > 0.f ? t[1] : 7.f; bool hit = false;   // 3 = to the nearest ore deposit with a boulder of type t[0] (1 stone, 5 metal, 6 sulfur), t[1] (7) units away, looking at it; t[2]: how many to pass over
        for (int ring = 0; ring < 30 && !hit; ring++) for (int j = -ring; j <= ring && !hit; j++) for (int i = -ring; i <= ring && !hit; i++) { if (max(abs(i), abs(j)) != ring) continue;
          float ox[4], oz[4]; int ot[4], n = oreCell(i, j, ox, oz, ot); for (int k = 0; k < n && !hit; k++) if (ot[k] == want && cliffTopG(ox[k], oz[k]) < meshH(ox[k], oz[k]) + .2f && nth-- <= 0) { t[0] = ox[k] + di; t[1] = oz[k]; t[2] = 1.5708f; t[3] = t[5] != 0.f ? t[5] : -.12f; hit = true; } }
        if (!hit) { t[0] = px; t[1] = pz; t[2] = yaw; t[3] = pitch; }
        t[4] = 0.f; }
      if (t[4] > .5f) { bool hit = false; for (float r = 40.f; r < WE*.9f && !hit; r += 14.f) for (float a = 0.f; a < 6.28f && !hit; a += .09f) { float x = r*cosf(a), z = r*sinf(a), h = hgt(x, z), b = biomeAt(x, z);
          if (b >= t[0] && b <= t[1] && h >= t[2] && h < (t[6] > 0.f ? t[6] : 25.f) && fabsf(hgt(x + 3.f, z) - h) < .6f && fabsf(hgt(x, z + 3.f) - h) < .6f && fabsf(hgt(x - 3.f, z) - h) < .6f && fabsf(hgt(x, z - 3.f) - h) < .6f && !blockedAt(x, z) && (t[6] > 0.f || (pn(x*.018f + 31.f, z*.018f - 17.f) > .6f && pn(x*.055f - 8.f, z*.055f + 12.f) < .6f))) { t[0] = x; t[1] = z; t[2] = t[3]; t[3] = t[5]; hit = true; } }
        if (!hit) { t[0] = px; t[1] = pz; t[2] = yaw; t[3] = pitch; } }
      px = t[0]; pz = t[1]; yaw = t[2]; pitch = t[3]; streamWorld(true); clNX = 1e9f; py = fmaxf(meshH(px, pz), cliffTop(px, pz)); if (t[7] > .5f) py = t[7]; moveReset(); tpInfo(px, pz, py, biomeAt(px, pz));
      { static int hist[48]; memset(hist, 0, sizeof hist); int cx = (int)floorf(px/NCS), cz = (int)floorf(pz/NCS);
        for (int j = cz - 1; j <= cz + 1; j++) for (int i = cx - 1; i <= cx + 1; i++) { NChunk* c = ncFind(i, j); if (!c) continue; for (int k = 0; k < c->n; k++) { float dx = c->x[k] - px, dz = c->z[k] - pz; if (dx*dx + dz*dz < 6400.f && c->type[k] < 48) hist[c->type[k]]++; } }
        tpHist(hist, 48); } } }
  static bool mld = false; if (!mld && gk(11)) { loadModels(); mld = true; }
  { static int last = -1; int b = (mReady ? 1 : 0) | (trDone() ? 2 : 0) | (strQuiet >= 12 ? 4 : 0);   // 1 = building pieces uploaded, 2 = plant models uploaded, 4 = the ground around the player is completely built
    bool mo = true; for (int k = 0; k < NMON + NPROP; k++) if (!MO[k].ok && monRdy(k)) mo = false; if (mo) b |= 8; if (ldFr > 3) b |= 16;   // 8 = monument models uploaded (one that never finished parsing is the page's business), 16 = the world has been drawn a few times with all of it
    if (b != last) { last = b; ldSet(b); } }
  { PROF_SCOPE(23); doorStep(dt); trLoadStep(); impStep(); monLoadStep(); } { PROF_SCOPE(24); mapStep(dt); }
  inBush = false; { float th_ = todHook(); if (th_ >= 0.f) tod = th_; else { tod += dt*(sinf(tod*6.2832f) > 0.f ? .5f/2700.f : .5f/900.f); if (tod > 1) tod -= 1; } } cd -= dt;
  if (immOn()) { hp = food = thirst = 100.f; } else if (slp == 0) {
  food -= dt*(100.f/7200.f); thirst = fmaxf(0.f, thirst - dt*(100.f/5400.f));   // full to empty: food in two hours, water in an hour and a half
  if (food <= 0 || thirst <= 0) { food = fmaxf(food, 0.f); hp -= dt*2; } else if (food > 50 && thirst > 50 && hp < 100) hp = fminf(100, hp + dt*2); }
  if (slp < 0) {   // the very first frame: the game starts asleep, like joining a server in Rust
    slp = 0; if (sleepOk() && !immOn()) { slp = 1; slK = 1.f; slYaw = yaw + 3.14159265f; slT = 0.f; slNext = 10.f + 20.f*slRnd(); slAnim = 0; sleepInfo(1); } }
  if (slp > 0 && slp != 3 && immOn()) { slp = 0; slK = 0.f; sleepInfo(0); }   // the FPS test mode: awake at once
  if (slp == 0 && killHook()) hp = 0.f;
  if (slp == 0 || slp == 2) aliveT += dt;
  if (slp == 0 && hp <= 0) {   // dead: the camera rises above the body, the death screen fades in
    deathCause = bmHurt < 1.5f ? 3 : thirst <= 0 ? 2 : 1; slp = 3; slK = fmaxf(slK, 0.f); slDk = 0.f; slYaw = yaw + 3.14159265f; if (emote) { emote = 0; emoteInfo(0); } deathInfo(1, (int)aliveT, deathCause, (int)floorf(px*10.f + .5f), (int)floorf(pz*10.f + .5f)); }
  if (slp != 1 && slp != 2) bagTop = -1e9f;
  if (slp == 1 && gk(15)) { slp = 2; slWake = 0.f; sleepInfo(0); }   // a tap on the page: wake up
  if (slp == 3 && gk(16)) {   // the respawn button of the death screen
    hp = 100; food = 100; thirst = 100; wood = stone = metal = sulfur = hqm = 1000; mOre = sOre = hOre = 0; const Pc* bg = 0; { int b = bagPick(); for (const Pc& q : pcs) if (b && q.id == b && q.type == 14) bg = &q; }
    if (bg) { px = bg->x; pz = bg->z; streamWorld(true); aliveT = 0.f; deathInfo(0, 0, 0, 0, 0); bagWake(*bg); }   // in the sleeping bag that was chosen
    else { nextSpawn(); px = spX; pz = spZ; yaw = spYaw; pitch = 0; streamWorld(true); py = meshH(px, pz); moveReset(); aliveT = 0.f;
    slp = 1; slK = 1.f; slDk = 0.f; slYaw = yaw + 3.14159265f; slT = 0.f; slNext = 10.f + 20.f*slRnd(); slAnim = 0; deathInfo(0, 0, 0, 0, 0); sleepInfo(1); } }
  if (slp == 1) { slT += dt; if (slT > slNext) { slT = 0.f; slNext = 10.f + 20.f*slRnd(); slAnim = slRnd() < .5f ? 0 : 1; } }   // the sleeper switches between the two lying clips every 10..30 s
  if (slp == 1 || slp == 3) { slK = fminf(1.f, slK + dt/(slp == 3 ? 1.6f : .6f)); slDk = fmaxf(0.f, fminf(1.f, slDk + (slp == 3 ? dt/2.5f : -dt/.6f))); }
  if (slp == 1 || slp == 3) { static float sy_ = 0.f, swA = 1.f; sy_ += dt; swA += ((slp == 3 ? 0.f : 1.f) - swA)*fminf(2.5f*dt, 1.f); yaw = slYaw + .1f*swA*sinf(sy_*.13f); pitch = -.5f - .35f*slDk; }   // the camera hardly sways while he sleeps and stands still when he is dead (no turning round the body)
  if (slp == 2) {   // waking: the camera glides up into the eyes and turns to the way he is facing
    slWake += dt; slK = fmaxf(0.f, 1.f - slWake/1.9f); float w = 1.f - slK; w = w*w*(3.f - 2.f*w);
    float dy = spYaw - yaw; while (dy > 3.14159265f) dy -= 6.2831853f; while (dy < -3.14159265f) dy += 6.2831853f; yaw += dy*fminf(1.f, dt*3.f*(.3f + w)); pitch += (0.f - pitch)*fminf(1.f, dt*3.f*(.3f + w));
    if (slK <= 0.f) { slp = 0; slK = 0.f; } }
  invOpen = slp != 0 ? false : gk(13);
  float sx = invOpen ? 0.f : gf(3), sy = invOpen ? 0.f : gf(4), lkx = gf(5), lky = gf(6);
  if (slp == 1 && (hypotf(sx, sy) > .3f || fabsf(lkx) + fabsf(lky) > 10.f || gpk(0) || gpk(1))) { slp = 2; slWake = 0.f; sleepInfo(0); }   // the stick, a swipe, jump or strike also wake him (an old cached page has no «tap to wake up» screen)
  { bool cr = gk(17) && slp == 0 && !invOpen; if (!cr && slp == 0) if (crS ? fminf(headRoom(px, pz, py), ugP < 0 ? monOver(px, pz, py, .4f) : 1e9f) - py < BHS - .02f : !airS && headRoom(px, pz, py, 0.f) - py < BHS - .02f) cr = true; crS = cr;   // under a ceiling too low to stand he stays crouched when the button is let go (or when the ceiling was built over his head); walking up to one never makes him crouch: standing he stops at its edge
    crK += ((cr ? 1.f : 0.f) - crK)*fminf(dt*9.f, 1.f); if (crK < .002f && !cr) crK = 0.f;
    float cm = hypotf(sx, sy);
    if (cr && cm > .5f) { sx *= .5f/cm; sy *= .5f/cm; }   // crouched: a slow walk
    runOn = !cr && gk(18) && cm > .12f && slp == 0 && !invOpen;
    if (runOn) { sx /= cm; sy /= cm; } }   // the run button: full speed whenever the stick is pushed; without it the stick only walks
  if (slp > 0) { sx = sy = lkx = lky = 0.f; }   // asleep / waking / dead: no control
  if (slp == 0 && !invOpen) { yaw -= lkx*.006f; pitch = fminf(fmaxf(pitch - lky*.006f, -1.4f), 1.4f); }
  float fx = -sinf(yaw), fz = -cosf(yaw), rx = cosf(yaw), rz = -sinf(yaw), sp = 5.f*(runOn ? 1.4f : 1.f)*(1.f - .43f*wetK)*(runOn ? 1.f - .38f*sst(.5f, .95f, jFat) : 1.f);   // wading in the sea: up to 43% slower when the water is a unit deep
  float ox = px, oz = pz;
  {   // on the ground he goes where the stick says at once; in the air he keeps the speed of the take-off and only steers it
    float wx = (fx*-sy + rx*sx)*sp, wz = (fz*-sy + rz*sx)*sp;
    if (!airS) { landWalk(dt, wx, wz); hvx = wx; hvz = wz; }
    else if (wx*wx + wz*wz > .01f) { float dx = wx - hvx, dz = wz - hvz, d = hypotf(dx, dz), st = AIRACC*dt; if (d <= st) { hvx = wx; hvz = wz; } else { hvx += dx/d*st; hvz += dz/d*st; } }
    px += hvx*dt; pz += hvz*dt; }
  bool deep = ugDeep(py);   // in the tunnel under a monument: trees, rocks and buildings above do not push him
  { PROF_SCOPE(20); nodeStep(dt); fellStep(dt); t3Step(dt); if (!deep) fellCollide(); } { PROF_SCOPE(21); ppNote(px, pz, py); }
  { PROF_SCOPE(22); if (!deep) { for (auto& b : blks) if (b.wall) push(px, pz, b.x-b.w/2, b.z-b.d/2, b.x+b.w/2, b.z+b.d/2);
  collidePcs(ox, oz); } monCollide(); } if (POLY) botsPush(px, pz);
  if (!deep && ugP < 0) { landStep(ox, oz); landOut(dt); }
  if (!deep && ugP < 0 && wallCross(ox, oz, px, pz, py)) { px = ox; pz = oz; }
  if (hgt(px, pz) < -3.4f) { px = ox; pz = oz; }   // he wades and swims out until the sea is 3 m deep (the edge of his swimming water)
  if (airS && dt > 1e-4f) { float ax = (px - ox)/dt, az = (pz - oz)/dt; if (ax*ax + az*az < hvx*hvx + hvz*hvz - .01f) { hvx = ax; hvz = az; } }   // the speed a wall stops is lost
  ugStep(px, pz, py);
  float tm = ugP >= 0 ? ugFloorY() : meshH(px, pz), gy = surfaceY(px, pz, py, tm); if (gy < WL - 1.2f && ugP < 0) gy = WL - 1.2f; ugStand = gy;   // deep water carries him: he floats with the water at his chest
  bool jb = gk(1), lad = ladderStep(dt, slp == 0 && !invOpen, -sy, sx, jb, gy, ox, oz), jmp = false;
  float py0 = py, Hc = crS ? BHC : BHS, vyIn = vy;
  { static bool wasLad = false; jbufT = jb ? .15f : jbufT - dt;   // pressed a little before landing: he still jumps
    if (lad || wasLad || invOpen || slp != 0) jbufT = coyT = 0.f; wasLad = lad; }
  landT = fminf(landT + dt, 9.f);
  if (!airS || lad) lidY = headRoom(px, pz, py, .395f);   // the ceiling over the place he takes off from stays over him until he lands: crouched on a half wall under the edge of a ceiling he used to jump out past the edge and up onto the roof
  if (lad) { airS = false; hvx = hvz = 0.f; }
  else {
    if (!airS && vy > .5f) { airS = true; airT = 0.f; }   // thrown up from outside (a falling tree)
    if (!airS && gy < py - .35f - (natOn ? 2.2f*fminf(hypotf(px - ox, pz - oz), .5f) : strOn ? 1.1f*fminf(hypotf(px - ox, pz - oz), .5f) : 0.f)) { airS = true; airT = 0.f; vy = 0.f; coyT = .1f; }   // walked off an edge: he falls, and for a moment can still jump
    if (sldOn && !airS) jbufT = 0.f;   // nothing to push off from on a slope he slides down
    if (!airS) jFat = fmaxf(0.f, jFat - dt/JREST);
    if (jbufT > 0.f && (!airS || coyT > 0.f)) { vy = jV0 = JUMPV*(runOn ? sqrtf(fmaxf(.2f, 1.f - .89f*jFat)) : 1.f); if (runOn) jFat = fminf(1.f, jFat + .45f); airS = true; airT = 0.f; jbufT = coyT = 0.f; jmp = true; dipV -= .5f; }
    if (airS) {
      airT += dt; coyT -= dt;
      float g = vy > 0.f ? GUP : GDN; py += vy*dt - .5f*g*dt*dt; vy = fmaxf(vy - g*dt, -30.f);   // the exact path: the same height at any frame rate
      if (py < tm) py = tm;   // never under the ground itself
      if (py <= gy && vy <= 2.5f) {   // on the ground, or (near the top of the jump and after it) a ledge within reach
        bool up = gy > py + .02f && gy > tm + .45f;
        if (!up || (gy < lidY && gy + Hc <= headRoom(px, pz, gy) + .01f)) {   // (a ceiling over the ledge: only crouched, so «jump and crouch» is the way through the hole over a half wall)
          float hit = fmaxf(-vy, 0.f); if (up) eyeS -= gy - py;   // climbing up: the eye follows smoothly, no jerk
          py = gy; vy = 0.f; airS = false;
          if (hit > 2.5f) { dipV -= fminf(hit, 14.f)*.45f; landT = 0.f; sfx(40); } } }
    } else {   // on his feet: follows the ground; a step up or down is eased for the eye
      float d = gy - py; if (fabsf(d) > .14f && fabsf(d) < .75f && !(strOn && fabsf(d) < .12f + 1.1f*hypotf(px - ox, pz - oz) && fabsf(stairY(px, pz, gy + .05f) - gy) < .02f)) eyeS -= d; py = gy; vy = 0.f; }   // (on stairs the line he walks on is smooth already)
  }
  if (py > py0) { float hr = fminf(fminf(headRoom(px, pz, py0), lidY), ugP < 0 ? fminf(rkCeil(px, pz, py0 + 1.f), crS && !lad ? monOver(px, pz, py0, .3f) : 1e9f) : 1e9f); if (hr < 1e8f && py + Hc > hr) { py = fmaxf(fmaxf(hr - Hc, py0), airS ? tm : gy); if (vy > 0) vy = 0; } }   // the head hits the ceiling: it stops the way up, it never throws him down
  { const float K = 14.f; float e = expf(-K*dt), c = dipV + K*dipY; dipY = (dipY + c*dt)*e; dipV = (dipV - K*c*dt)*e;   // the landing spring (critically damped)
    eyeS = fminf(fmaxf(eyeS, -.75f), .75f)*expf(-12.f*dt); }
  natOn = !airS && !lad && ugP < 0 && py <= landY(px, pz, py + .05f) + .03f; strOn = stN > 0 && !airS && !lad && ugP < 0 && fabsf(stairY(px, pz, py + .05f) - py) < .03f; if (airS || lad) { sldOn = false; sldX = sldZ = 0.f; }
  { static float last = 0.f; float f = runOn ? jFat : 0.f; if (fabsf(f - last) > .025f || (f <= 0.f && last > 0.f)) { last = f; jmpInfo(f); } }   // only a runner gets tired; walking or standing every jump is a full one
  snowSteps(px, pz, ox, oz, py, gy, jmp, hypotf(sx, sy), dt);
  {   // the sea (the "Дикий берег" project): wading slows him down (wetK), every step stirs a ring .68 ahead and throws spray, a fall into the water is a big splash
    static float wT = 0.f; bool inW = py <= WL + .01f && ugP < 0, mvg = hypotf(px - ox, pz - oz) > .001f;
    wetK = fminf(fmaxf((WL - meshH(px, pz))/1.55f, 0.f), 1.f); wetMv = inW && mvg;
    float imp = (ugP < 0 && py0 > WL && py <= WL) ? -(vyIn - GDN*dt) : 0.f;
    wT -= dt;
    if (inW && ((mvg && wT <= 0.f) || imp > 1.f)) { wT = .24f - (runOn ? .1f : 0.f);
      float dx = fx*-sy + rx*sx, dz = fz*-sy + rz*sx, l = hypotf(dx, dz); if (l > 1e-4f) { dx /= l; dz /= l; } else dx = dz = 0.f;
      stepSplash(px + dx*.68f, pz + dz*.68f, imp > 1.f, runOn); }
  }
  if (ply.ready) {   // animation state of the player model: idle / walk / run / jump (the inventory always shows idle)
    float mg = hypotf(sx, sy); bool air = airS && (vy > 1.f || airT > .12f);
    int rq = gk(14);   // the page's animation menu: 1..4 = play that emote, -1 = the X button
    if (emote && (rq < 0 || invOpen || mg > .12f || jmp || air || gk(0))) { emote = 0; emoteInfo(0); }   // the emote holds until the player moves, jumps, strikes or presses X
    else if (rq > 0 && rq <= 4 && ply.em[rq - 1] >= 0 && !invOpen && !air && mg <= .12f) { emote = rq; emoteInfo(rq); ply.tc = 0.f; }
    int want = (slp > 0 && ply.sl[slAnim] >= 0 && !(slp == 2 && slWake > .3f)) ? ply.sl[slAnim] : invOpen ? ply.idle : emote ? ply.em[emote - 1] : (air || (landT < .3f && mg <= .12f && crK < .5f)) ? ply.jump : crK > .5f ? (mg > .12f ? (ply.crw >= 0 ? ply.crw : ply.walk) : (ply.cr >= 0 ? ply.cr : ply.idle)) : runOn ? ply.run : mg > .12f ? ply.walk : ply.idle, fo = plyForce(); if (fo >= 0) want = fo;
    plyPlay(want); ply.tc += dt; ply.tp += dt; ply.bl = fminf(1.f, ply.bl + dt/(want == ply.jump ? .12f : .2f));
    if (ply.cur == ply.jump && fo < 0) {   // the pose of the jump follows the jump itself (the clip is 2.4 s with its own run-up): push off .84, top 1.13, coming down 1.42, landing 1.46..1.82
      if (airS) ply.tc = vy > 0.f ? .84f + .29f*(1.f - fminf(vy/jV0, 1.f)) : 1.13f + .29f*fminf(-vy/JUMPV, 1.f);
      else ply.tc = 1.46f + fminf(landT, .36f); }
  } else plyLoad();
  emK = fminf(1.f, fmaxf(0.f, emK + (emote ? 1.f : -1.f)*dt/.4f));
  if (emote && emK >= 1.f && slp == 0) pitch = fminf(fmaxf(pitch, -1.1f), -.14f);   // fully behind him: the look-around stays in the range the camera uses (no dead zone when dragging back)
  { float mag = hypotf(sx, sy), b2 = biomeAt(px, pz); bool grd = !airS;   // audio is event driven: the JS side is only called when something changed
    int rt0, rt1, rt2; roadT(px, pz, rt0, rt1, rt2);   // asphalt of a road or the yard of a monument / platform = concrete (surface 3); trails stay dirt
    int a0 = ugDeep(py) ? 1 : (rt0 > 150 || rt2 > 150 || monFloorAt(px, pz)) ? 3 : b2 > 1.3f ? 2 : (b2 > .5f || gy < 1.6f) ? 1 : 0, a1 = (mag > .12f && grd) ? (runOn ? 2 : 1) : 0, a2 = inBush ? 1 : 0, a4 = jmp ? 1 : 0;
    static int l0 = -1, l1 = -1, l2 = -1, l4 = -1; static float lt = -9.f;
    if (a0 != l0 || a1 != l1 || a2 != l2 || a4 != l4 || fabsf(tod - lt) > .002f) { l0 = a0; l1 = a1; l2 = a2; l4 = a4; lt = tod; aud(a0, a1, a2, tod, a4); }
    static float sd = .55f; float mv = fminf(hypotf(px - ox, pz - oz), .5f);   // the steps: one event for every stride (longer at a run, short when he sneaks): 42..45 on grass / sand / snow / stone and concrete, 46..49 the same when he sneaks; 52..56 on a building of thatch / wood / stone / metal / HQM, 57..61 when he sneaks
    if (!a1) sd = grd ? .55f : .25f; else if (wetK < .4f && !lad) { sd += mv/(.9f + .21f*mv/fmaxf(dt, 1e-3f)); if (sd >= 1.f) { sd = fminf(sd - 1.f, .5f); int ft = ugP < 0 ? floorTier(px, pz, py) : -1;
      if (ft >= 0) sfx((crK > .5f ? 57 : 52) + ft); else sfx((crK > .5f ? 46 : 42) + (ugP < 0 && ((gy > tm + .3f && !natOn) || stoneAt(px, pz, py)) ? 3 : a0)); } } }
  { PROF_SCOPE(25); mode = gk(2); updGhost(); hamHp(slp == 0 && !invOpen && !emote); hlStep(dt); }
  { bool at = gk(0) != 0; if (!wpStep(dt, at, hypotf(sx, sy)) && at && cd <= 0 && !invOpen && slp == 0) act(); }
  { bool ub = gk(19); if (ub && cd <= 0 && !invOpen && slp == 0) useAct(); }
  { liveT += fminf(dt, .25f)*upkX(); useStep(dt); crateStep(dt); dropStep(dt); if (POLY) { polyStep(dt); botsAim(dt); } else upkStep(dt); furnStep(dt); benchStep(dt); }
}
static float rockD(float dx, float dy, float dz, int sd, float rough) {
  float s = (float)(sd & 1023);
  float a = (pn(dx*1.6f + s, dy*1.6f) + pn(dy*1.6f + 7, dz*1.6f + s) + pn(dz*1.6f + 3, dx*1.6f + s*.5f))/3.f - .5f, b = pn(dx*4.2f + s*.3f, dz*4.2f + dy*3.f) - .5f, st = pn(dy*4.f + s, 3.f) - .5f;
  return 1.f + rough*(a*1.2f + b*.4f + st*.3f);
}
struct RB { float x, y, z, rx, ry, rz, rough; int seed, mat; float cy, sy, ct, st, g, b; const float* pl; int np; float shx, shy, shz; int cut; };   // cy/sy: yaw, ct/st: tilt; pl: half-spaces of an angular rock (np = 0: lumpy ore boulder); g, b: extra vertex colour channels; sh: centre of the piece (halves of a split rock), cut: the plane of the crack
static float rockP(const float* v, const RB& o, int* win) {   // angular rock: the sphere is cut by a few planes (a convex lump with flat faces, like a broken piece of a cliff)
  float r = 1.3f; int w = -1; for (int k = 0; k < o.np; k++) { const float* p = o.pl + k*4; float d = v[0]*p[0] + v[1]*p[1] + v[2]*p[2]; if (d > .04f) { float q = p[3]/d; if (q < r) { r = q; w = k; } } } *win = w; return r;
}
static vector<float>* rcol = 0;   // when set, rtri collects world positions (3 per vertex) instead of emitting vertices
static void rtri(const RB& o, const float* a, const float* b, const float* c, int lev) {
  if (lev > 0) {
    float ab[3] = {a[0]+b[0], a[1]+b[1], a[2]+b[2]}, bc[3] = {b[0]+c[0], b[1]+c[1], b[2]+c[2]}, ca[3] = {c[0]+a[0], c[1]+a[1], c[2]+a[2]};
    float* m3[3] = {ab, bc, ca};
    for (int k = 0; k < 3; k++) { float l = sqrtf(m3[k][0]*m3[k][0] + m3[k][1]*m3[k][1] + m3[k][2]*m3[k][2]); for (int i = 0; i < 3; i++) m3[k][i] /= l; }
    rtri(o, a, ab, ca, lev-1); rtri(o, ab, b, bc, lev-1); rtri(o, ca, bc, c, lev-1); rtri(o, ab, bc, ca, lev-1); return;
  }
  const float* v[3] = {a, b, c};
  for (int i = 0; i < 3; i++) {
    int win = -1; float wv = sinf(v[i][0]*12.f + v[i][2]*3.f + v[i][1]*6.f), d = o.np ? rockP(v[i], o, &win)*(1.f + .055f*wv) : 1.f + .17f*wv;   // a stone of the island project: a dodecahedron, every corner pushed out or in by up to 17%
    float ox = (v[i][0]*d + o.shx)*o.rx, oy = fmaxf((v[i][1]*d + o.shy)*o.ry, -.48f*o.ry), oz = (v[i][2]*d + o.shz)*o.rz;
    float y1 = oy*o.ct - oz*o.st, z1 = oy*o.st + oz*o.ct;   // tilt about x, then yaw about y
    float wx = o.x + ox*o.cy + z1*o.sy, wy = o.y + y1, wz = o.z - ox*o.sy + z1*o.cy;
    if (rcol) { rcol->push_back(wx); rcol->push_back(wy); rcol->push_back(wz); }   // the hit test of an ore boulder asks for the triangles instead of drawing them
    else tv(wx, wy, wz, 10.f*(o.mat + 1) + .9f, (o.cut >= 0 && win == o.cut) ? 2.f : o.g, o.b);   // g = 2: inside a crack (dark)
  }
}
static const float T_ = 1.618034f, R_ = .618034f, DV[20][3] = {{-1,-1,-1},{-1,-1,1},{-1,1,-1},{-1,1,1},{1,-1,-1},{1,-1,1},{1,1,-1},{1,1,1},{0,-R_,-T_},{0,-R_,T_},{0,R_,-T_},{0,R_,T_},{-R_,-T_,0},{-R_,T_,0},{R_,-T_,0},{R_,T_,0},{-T_,0,-R_},{T_,0,-R_},{-T_,0,R_},{T_,0,R_}};   // the dodecahedron of three.js (DodecahedronGeometry(1, 0)): 20 corners, 12 pentagons = 36 triangles
static const int DF[36][3] = {{3,11,7},{3,7,15},{3,15,13},{7,19,17},{7,17,6},{7,6,15},{17,4,8},{17,8,10},{17,10,6},{8,0,16},{8,16,2},{8,2,10},{0,12,1},{0,1,18},{0,18,16},{6,10,2},{6,2,13},{6,13,15},{2,16,18},{2,18,3},{2,3,13},{18,1,9},{18,9,11},{18,11,3},{4,14,12},{4,12,0},{4,0,8},{11,9,5},{11,5,19},{11,19,7},{19,5,14},{19,14,4},{19,4,17},{1,12,14},{1,14,5},{1,5,9}};
static void blobR(const RB& o0, int lev) {
  float U[20][3];
  for (int i = 0; i < 20; i++) { float l = sqrtf(DV[i][0]*DV[i][0] + DV[i][1]*DV[i][1] + DV[i][2]*DV[i][2]); for (int k = 0; k < 3; k++) U[i][k] = DV[i][k]/l; }
  RB o = o0; o.y += .4f*o.ry;
  for (int f = 0; f < 36; f++) rtri(o, U[DF[f][0]], U[DF[f][1]], U[DF[f][2]], lev);
}
static void blob(float x, float y, float z, float rx, float ry, float rz, int seed, int mat, float rough, int lev) {   // one fused displaced icosphere
  float yw = (float)(seed & 1023)*2.399f; RB o = {x, y, z, rx*1.16f, ry, rz*.84f, rough, seed, mat, cosf(yw), sinf(yw), 1.f, 0.f, 0.f, 0.f, 0, 0, 0.f, 0.f, 0.f, -1}; blobR(o, lev);   // a stone is turned at random and squashed 1.16 x .84 in plan, as in the island project
}
// ---- ore nodes (node types 1 stone, 5 metal ore, 6 sulfur ore): a squat, angular boulder, as in Rust. It is one solid cut into 16 stones that fit together exactly (the cells of a
// Voronoi diagram, every cell with its own slightly shifted outer planes, so the skin is stepped and not one smooth hull); lumps of ore are stuck in the skin.
// The stones belong to three levels: the crown and the flanks (7), the shell under them (5), the foot (4). 9 blows, three for each level: the first two only crack the level (its stones
// work loose and splinters fly), the third one breaks it and all its stones fall down. What is left is a smaller boulder with fresh faces. The state follows from the hit points alone.
// A few shapes are made at the start; every boulder is one of them, turned and scaled. ----
static const int NDK = 8, NDC = 16; static const float NH = 1.34f;   // shapes, stones in one, height
static inline int t3Tier(int hp) { return hp > 6 ? 2 : hp > 3 ? 1 : 0; }   // the level that is being broken
static inline int ndLev(int ch) { return ch < 4 ? 0 : ch < 9 ? 1 : 2; }
static float ndR(int sd, int a, int b) { return vn(sd*37 + a*11 + b*101 + 7, sd + a*53 - b*29); }
static inline int ndSeed(float x, float z) { return (int)(x*7) ^ (int)(z*13); }
static void ndTurn(float x, float z, float& ca, float& sa) { float yaw = ndR(ndSeed(x, z), 1, 1)*6.2832f; ca = cosf(yaw); sa = sinf(yaw); }
struct NdT { float v[9]; signed char ch, nb, kind, big, a[3], en; };   // a: how deep in a crack each corner is (40 the bottom), or -40 on the worn edge between two flat parts | en: the stone across the crack at this edge, -1 none | kind 0 skin | 1 the rounded edge of a crack (always seen) | 2 a face inside the boulder (seen when the stone nb next to it is gone or loose) | 3 a lump of ore | 4 the underside | 5 the side of a step in the skin (seen while both stones stand firm)
struct NdS { vector<NdT> t[3], core[3]; float c[NDC][3]; }; static NdS ndS[NDK]; static bool ndOk = false;   // core[L]: the dark inside behind the cracks while the levels up to L stand: one closed body, so nothing can be seen through the boulder | t[0]: with rounded edges, t[1]: plain (farther away and for flying stones), t[2]: plain and without cracks (far away)
static float ndH(int s, int a, int b) { unsigned h = s*374761393u + a*668265263u + b*2246822519u + 977u; h = (h ^ (h >> 13))*1274126177u; h ^= h >> 16; h *= 2654435761u; return ((h ^ (h >> 15)) & 0xffff)/65535.f; }
struct NdP { float n[3], d; int nb; };   // a plane n*p <= d; nb: the stone behind it, -1 open air, -2 the ground
static int ndFace(const vector<NdP>& P, int i, float (*o)[3]) {   // the polygon of plane i of the convex solid
  const float* n = P[i].n; float a[3] = {0.f, 1.f, 0.f}; if (fabsf(n[1]) > .8f) { a[0] = 1.f; a[1] = 0.f; }
  float u[3] = {a[1]*n[2] - a[2]*n[1], a[2]*n[0] - a[0]*n[2], a[0]*n[1] - a[1]*n[0]}, l = sqrtf(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]); for (int k = 0; k < 3; k++) u[k] /= l;
  float w[3] = {n[1]*u[2] - n[2]*u[1], n[2]*u[0] - n[0]*u[2], n[0]*u[1] - n[1]*u[0]}, A[40][3], B[40][3]; int m = 4; static const float S[4][2] = {{-6, -6}, {6, -6}, {6, 6}, {-6, 6}};
  for (int q = 0; q < 4; q++) for (int k = 0; k < 3; k++) A[q][k] = n[k]*P[i].d + u[k]*S[q][0] + w[k]*S[q][1];
  for (size_t j = 0; j < P.size() && m; j++) { if ((int)j == i) continue; const NdP& p = P[j]; int r = 0;
    for (int q = 0; q < m && r < 38; q++) { const float *v0 = A[q], *v1 = A[(q + 1) % m]; float d0 = v0[0]*p.n[0] + v0[1]*p.n[1] + v0[2]*p.n[2] - p.d, d1 = v1[0]*p.n[0] + v1[1]*p.n[1] + v1[2]*p.n[2] - p.d;
      if (d0 <= 0.f) { for (int k = 0; k < 3; k++) B[r][k] = v0[k]; r++; }
      if ((d0 < 0.f && d1 > 0.f) || (d0 > 0.f && d1 < 0.f)) { float t = d0/(d0 - d1); for (int k = 0; k < 3; k++) B[r][k] = v0[k] + (v1[k] - v0[k])*t; r++; } }
    m = r; memcpy(A, B, sizeof(float)*3*m); }
  int r = 0; for (int q = 0; q < m; q++) { const float *v0 = A[q], *v1 = A[(q + 1) % m]; if (fabsf(v0[0] - v1[0]) + fabsf(v0[1] - v1[1]) + fabsf(v0[2] - v1[2]) > .004f) { for (int k = 0; k < 3; k++) o[r][k] = v0[k]; r++; } }
  return r < 3 ? 0 : r;
}
static void ndMake(int s) {
  NdS& N = ndS[s]; float S[NDC][3]; const float A = 1.2f, B = .96f, Y0 = .16f; auto R = [&](int a, int b) { return ndH(s + 3, a, b); };
  for (int i = 0; i < NDC; i++) {   // the centres of the stones
    int L = ndLev(i); float an, r, y;
    if (L == 0) { an = (i + .35f + .5f*R(i, 1))*1.5708f; r = .32f + .14f*R(i, 2); y = .1f + .14f*R(i, 3); }
    else if (i == 4) { an = R(i, 1)*6.2832f; r = .1f*R(i, 2); y = .6f + .1f*R(i, 3); }
    else if (L == 1) { an = (i - 5 + .2f + .6f*R(i, 1))*1.5708f + .6f; r = .5f + .12f*R(i, 2); y = .44f + .16f*R(i, 3); }
    else if (i < 12) { an = (i - 9 + .25f + .5f*R(i, 1))*2.0944f + s; r = .34f + .16f*R(i, 2); y = .92f + .16f*R(i, 3); }
    else { an = (i - 12 + .15f + .7f*R(i, 1))*1.5708f + 1.1f; r = .84f + .1f*R(i, 2); y = .22f + .22f*R(i, 3); }
    S[i][0] = cosf(an)*r*A; S[i][1] = y*NH/1.25f; S[i][2] = sinf(an)*r*B;
  }
  vector<NdP> H;   // the planes of the hull: three rings and a cap, touching an ellipsoid with a flat foot
  auto hp = [&](float an, float el, int q) { NdP p; p.n[0] = cosf(an)*cosf(el); p.n[1] = sinf(el); p.n[2] = sinf(an)*cosf(el); float C = NH - Y0; p.d = (sqrtf(A*A*p.n[0]*p.n[0] + C*C*p.n[1]*p.n[1] + B*B*p.n[2]*p.n[2])*(.8f + .27f*R(q, 7))) + p.n[1]*Y0; p.nb = -1; H.push_back(p); };
  for (int i = 0; i < 7; i++) hp((i + .7f*R(i, 11))*.8976f, -.12f + .34f*R(i, 12), 20 + i);
  for (int i = 0; i < 6; i++) hp((i + .8f*R(i, 13))*1.0472f + .4f, .5f + .35f*R(i, 14), 40 + i);
  for (int i = 0; i < 3; i++) hp((i + .8f*R(i, 15))*2.0944f, 1.02f + .3f*R(i, 16), 60 + i);
  for (int lod = 0; lod < 3; lod++) N.t[lod].clear(); for (auto& c : N.core) c.clear(); static vector<NdP> PA[NDC];
  for (int i = 0; i < NDC; i++) {
    vector<NdP> P; for (size_t q = 0; q < H.size(); q++) { NdP p = H[q]; p.d += (R(i*40 + (int)q, 21) - .5f)*.18f; P.push_back(p); }
    for (int j = 0; j < NDC; j++) if (j != i) { NdP p; float l = 0.f; for (int k = 0; k < 3; k++) { p.n[k] = S[j][k] - S[i][k]; l += p.n[k]*p.n[k]; } l = sqrtf(l); p.d = 0.f; for (int k = 0; k < 3; k++) { p.n[k] /= l; p.d += p.n[k]*(S[i][k] + S[j][k])*.5f; } p.nb = j; P.push_back(p); }
    { NdP g = {{0.f, -1.f, 0.f}, .38f, -2}; P.push_back(g); }
    PA[i] = P;
    struct Fc { int n, p; float v[40][3]; }; static vector<Fc> F; F.clear(); float cc[3] = {0, 0, 0}; int cn = 0;
    for (size_t q = 0; q < P.size(); q++) { Fc f; f.p = (int)q; f.n = ndFace(P, (int)q, f.v); if (!f.n) continue; F.push_back(f); for (int e = 0; e < f.n; e++) { for (int k = 0; k < 3; k++) cc[k] += f.v[e][k]; cn++; } }
    for (int k = 0; k < 3; k++) { cc[k] /= max(cn, 1); N.c[i][k] = cc[k]; }
    auto onSkin = [&](const float* v) { for (const NdP& p : P) if (p.nb == -1 && fabsf(v[0]*p.n[0] + v[1]*p.n[1] + v[2]*p.n[2] - p.d) < .006f) return true; return false; };
    auto tri = [&](int lod, const float* a, const float* b, const float* c, int nb, int kind, int big = 1, int a0 = 0, int a1 = 0, int a2 = 0, int en = -1) { NdT t; t.a[0] = (signed char)a0; t.a[1] = (signed char)a1; t.a[2] = (signed char)a2; t.en = (signed char)en; for (int k = 0; k < 3; k++) { t.v[k] = a[k]; t.v[3 + k] = b[k]; t.v[6 + k] = c[k]; } t.ch = (signed char)i; t.nb = (signed char)nb; t.kind = (signed char)kind; t.big = (signed char)big; N.t[lod].push_back(t); };
    { vector<NdP> Z = P; for (size_t q = 0; q < H.size(); q++) Z[q].d = H[q].d; for (size_t q = 0; q < Z.size(); q++) if (Z[q].nb != -2) { float V[40][3]; int m = ndFace(Z, (int)q, V); for (int e = 1; e + 1 < m; e++) tri(2, V[0], V[e], V[e + 1], Z[q].nb, Z[q].nb < 0 ? 0 : 2); } }   // from afar: all stones cut by the same hull, so no steps and no slits between them
    for (size_t fi = 0; fi < F.size(); fi++) {
      const Fc& f = F[fi]; const NdP& p = P[f.p]; float O[40][3], Q[40][3], fc[3] = {0, 0, 0}; int kind = p.nb == -1 ? 0 : p.nb == -2 ? 4 : 2;
      for (int e = 0; e < f.n; e++) for (int k = 0; k < 3; k++) fc[k] += f.v[e][k]/f.n;
      float rad = 0.f; for (int e = 0; e < f.n; e++) rad += hypotf(hypotf(f.v[e][0] - fc[0], f.v[e][1] - fc[1]), f.v[e][2] - fc[2])/f.n;
      for (int e = 0; e < f.n; e++) { const float* v = f.v[e]; float d = 0.f, g = 0.f; for (int k = 0; k < 3; k++) { d += (v[k] - cc[k])*(v[k] - cc[k]); g += (v[k] - fc[k])*(v[k] - fc[k]); } d = sqrtf(d) + 1e-5f; g = sqrtf(g) + 1e-5f;
        float a = fminf(.036f, d*.12f), b = fminf(.075f, g*.28f); for (int k = 0; k < 3; k++) { O[e][k] = v[k] + (cc[k] - v[k])/d*a; Q[e][k] = v[k] + (fc[k] - v[k])/g*b - p.n[k]*.004f; } }   // O: the corner rounded off (the same for every face that meets there), Q: the edge of the flat part
      float mid[3], bu = (ndH(s*31 + i, (int)fi, 31) - .4f)*.26f*fminf(rad, .5f); for (int k = 0; k < 3; k++) mid[k] = fc[k] + p.n[k]*bu;   // no face is quite flat
      for (int e = 0; e < f.n; e++) { int g = (e + 1) % f.n; bool sk = kind == 2 && onSkin(f.v[e]) && onSkin(f.v[g]); int ks = sk ? 1 : kind, en = -1;
        if (kind == 0) for (const NdP& h : P) if (h.nb >= 0) { float d0 = -h.d, d1 = -h.d; for (int k = 0; k < 3; k++) { d0 += f.v[e][k]*h.n[k]; d1 += f.v[g][k]*h.n[k]; } if (fabsf(d0) < .006f && fabsf(d1) < .006f) en = h.nb; }
        const int o = sk ? 22 : kind == 2 ? 40 : en >= 0 ? 22 : -40, i_ = kind == 2 ? 40 : 0;   // the outer and the inner side of the rounded edge
        tri(0, O[e], O[g], Q[g], p.nb, ks, 1, o, o, i_, en); tri(0, O[e], Q[g], Q[e], p.nb, ks, 1, o, i_, i_, en); tri(0, mid, Q[e], Q[g], p.nb, kind, 1, i_, i_, i_); if (e && g) tri(1, O[0], O[e], O[g], p.nb, kind); }
      if (kind == 2) for (size_t q = 0; q < H.size(); q++) {   // where the skin of this stone stands further out than that of the next one: the side of that step
        NdP c = H[q]; c.d += (R(p.nb*40 + (int)q, 21) - .5f)*.18f; float far_ = -9.f; for (int e = 0; e < f.n; e++) far_ = fmaxf(far_, f.v[e][0]*c.n[0] + f.v[e][1]*c.n[1] + f.v[e][2]*c.n[2] - c.d); if (far_ < .01f) continue;
        vector<NdP> Z = P; for (int k = 0; k < 3; k++) c.n[k] = -c.n[k]; c.d = -c.d + .06f; Z.push_back(c); float V[40][3]; int m = ndFace(Z, f.p, V); for (int e = 1; e + 1 < m; e++) for (int lod = 0; lod < (far_ > .035f ? 2 : 1); lod++) tri(lod, V[0], V[e], V[e + 1], p.nb, 5, 1, 22, 22, 22); }
      if (kind == 0 && rad > .17f && fc[1] > .06f && ndH(s*31 + i, (int)fi, 33) < .55f) {   // lumps of ore in the skin
        float a[3] = {0.f, 1.f, 0.f}; if (fabsf(p.n[1]) > .8f) { a[0] = 1.f; a[1] = 0.f; } float u[3] = {a[1]*p.n[2] - a[2]*p.n[1], a[2]*p.n[0] - a[0]*p.n[2], a[0]*p.n[1] - a[1]*p.n[0]}, l = sqrtf(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]); for (int k = 0; k < 3; k++) u[k] /= l;
        float w[3] = {p.n[1]*u[2] - p.n[2]*u[1], p.n[2]*u[0] - p.n[0]*u[2], p.n[0]*u[1] - p.n[1]*u[0]}; int nl = 1 + (int)(1.99f*ndH(s*31 + i, (int)fi, 34)); float a0 = ndH(s*31 + i, (int)fi, 35)*6.2832f;
        for (int q = 0; q < nl; q++) { int hs = s*977 + i*61 + (int)fi*7 + q; float sz = (q ? .055f : .125f) + .07f*ndH(hs, 1, 36), rr = q ? sz + .1f + .06f*ndH(hs, 2, 36) : rad*.2f*ndH(hs, 2, 36), aa = a0 + q*2.3f, c0[3]; for (int k = 0; k < 3; k++) c0[k] = fc[k] + (u[k]*cosf(aa) + w[k]*sinf(aa))*rr + p.n[k]*(bu - sz*.28f);
          vector<NdP> G; for (int e = 0; e < 7; e++) { float an = (e + .7f*ndH(hs, e, 37))*(e < 5 ? 1.2566f : 3.1416f), el = e < 5 ? .12f + .3f*ndH(hs, e, 38) : .8f + .5f*ndH(hs, e, 38), ce = cosf(el), se = sinf(el); NdP g; g.d = sz*(e < 5 ? .8f + .55f*ndH(hs, e, 39) : .55f + .3f*ndH(hs, e, 39)); g.nb = -1;
            for (int k = 0; k < 3; k++) { g.n[k] = (u[k]*cosf(an) + w[k]*sinf(an))*ce + p.n[k]*se; g.d += g.n[k]*c0[k]; } G.push_back(g); }
          { NdP g; g.nb = -2; g.d = sz*.3f; for (int k = 0; k < 3; k++) { g.n[k] = -p.n[k]; g.d += g.n[k]*c0[k]; } G.push_back(g); }
          for (int far_ = 0; far_ < (q ? 1 : 2); far_++) { if (far_) G.erase(G.begin() + 6);   // from afar only the big ones, a little plainer
            for (int e = 0; e < 7 - far_; e++) { float V[40][3]; int m = ndFace(G, e, V); for (int k = 1; k + 1 < m; k++) for (int lod = far_; lod < (far_ ? 3 : 1); lod++) tri(lod, V[0], V[k], V[k + 1], -1, 3, sz > .15f ? 2 : 1); } } } }
    }
  }
  for (int L = 0; L < 3; L++) {   // the core: the stones a little smaller. Of the faces between two of them only the side of a step is made, the rest is never seen
    static vector<NdP> C[NDC]; for (int i = 0; i < NDC; i++) if (ndLev(i) <= L) { C[i] = PA[i]; for (NdP& p : C[i]) if (p.nb == -1) p.d -= .085f; else if (p.nb >= 0 && ndLev(p.nb) > L) p.d -= .08f; }
    auto put = [&](const vector<NdP>& Q, int q, int i) { float v[40][3]; int m = ndFace(Q, q, v); for (int e = 1; e + 1 < m; e++) { NdT t = NdT(); memcpy(t.v, v[0], 12); memcpy(t.v + 3, v[e], 12); memcpy(t.v + 6, v[e + 1], 12); t.ch = (signed char)i; N.core[L].push_back(t); } };
    for (int i = 0; i < NDC; i++) if (ndLev(i) <= L) for (size_t q = 0; q < C[i].size(); q++) { const int nb = C[i][q].nb; if (nb == -2) continue; if (nb == -1 || ndLev(nb) > L) { put(C[i], (int)q, i); continue; }
      float v[40][3]; int m = ndFace(C[i], (int)q, v); for (const NdP& z : C[nb]) { if (z.nb == -2 || (z.nb >= 0 && ndLev(z.nb) <= L)) continue; float f = -9.f; for (int e = 0; e < m; e++) f = fmaxf(f, v[e][0]*z.n[0] + v[e][1]*z.n[1] + v[e][2]*z.n[2] - z.d); if (f < .002f) continue;
        vector<NdP> Z = C[i]; NdP c = z; for (int k = 0; k < 3; k++) c.n[k] = -c.n[k]; c.d = -c.d + .002f; Z.push_back(c); put(Z, (int)q, i); } }
  }
}
struct Node { float x, y, z, ca, sa, sx, sy; int k; };
static void ndShape(float x, float y, float z, int sd, Node& n) { if (!ndOk) { ndOk = true; for (int s = 0; s < NDK; s++) ndMake(s); } n.x = x; n.y = y; n.z = z; ndTurn(x, z, n.ca, n.sa); n.k = (int)(ndR(sd, 2, 5)*7.99f); n.sx = .93f + .16f*ndR(sd, 3, 5); n.sy = .9f + .18f*ndR(sd, 4, 5); }
static inline void ndW(const Node& n, const float* p, float* o) { float x = p[0]*n.sx, z = p[2]*n.sx; o[0] = n.x + x*n.ca + z*n.sa; o[1] = n.y + p[1]*n.sy; o[2] = n.z - x*n.sa + z*n.ca; }
static float t3Frand() { static unsigned s = 2463534242u; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (s & 0xffffff)/16777216.f; }
static inline float ndMat(int ty, bool snow) { return 10.f*((snow ? 8 : 0) + (ty == 5 ? 1 : ty == 6 ? 2 : 0) + 1) + .9f; }
// flag (vc.g): 1 weathered skin, 2 inside a crack, 3 fresh break; vc.b: 1 = a lump of ore
static void ndBake(float x, float y, float z, int ty, int hp, bool snow, int lod) {
  Node n; ndShape(x, y, z, ndSeed(x, z), n); const NdS& N = ndS[n.k]; float mr = ndMat(ty, snow); int L = t3Tier(hp), b = 3 - (hp - L*3);   // b: blows that the level has taken
  float sh[NDC][3][3]; bool ls[NDC]; for (int i = 0; i < NDC; i++) { ls[i] = b > 0 && ndLev(i) == L; }
  if (b > 0) for (int i = 0; i < NDC; i++) if (ls[i]) { float a = (ndH(n.k + 5, i, b) - .5f)*.1f*b, c = cosf(a), s = sinf(a), k = 1.f - .022f*b; float d = hypotf(N.c[i][0], N.c[i][2]) + .2f; sh[i][0][0] = c*k; sh[i][0][1] = s*k; sh[i][0][2] = N.c[i][0]/d*.022f*b; sh[i][1][0] = -s*k; sh[i][1][1] = c*k; sh[i][1][2] = L == 2 ? .006f*b : 0.f; sh[i][2][0] = k; sh[i][2][1] = 0.f; sh[i][2][2] = N.c[i][2]/d*.022f*b; }   // a loose stone: a little smaller, a little turned, a little further out
  for (int pass = 0; pass < 2; pass++) for (const NdT& t : N.t[b ? 0 : lod]) {   // the outermost first (lumps, skin, the core last): what lies behind is then not coloured in vain
    if ((t.kind == 3) == (pass > 0) || ndLev(t.ch) > L || t.kind == 4 || (t.kind == 3 && lod > 1 && t.big < 2)) continue;
    bool gone = t.nb >= 0 && ndLev(t.nb) > L, loose = ls[t.ch] || (t.nb >= 0 && ls[t.nb]); if (t.kind == 2 ? !gone && !loose : t.kind == 5 && (gone || loose)) continue;
    float g = t.kind == 0 || t.kind == 3 ? 1.f : gone ? 3.f : 2.f, w[3]; const bool eg = t.en >= 0 && ndLev(t.en) > L;   // (the stone across the crack has fallen: this edge is a worn one now)
    for (int i = 0; i < 3; i++) { const float* p = t.v + i*3; float q[3];
      if (ls[t.ch]) { const float* c = N.c[t.ch]; float dx = p[0] - c[0], dy = p[1] - c[1], dz = p[2] - c[2]; const float (*m)[3] = sh[t.ch]; q[0] = c[0] + m[0][0]*dx + m[0][1]*dy + m[0][2]; q[1] = c[1] + m[1][0]*dx + m[1][1]*dy + m[1][2]; q[2] = c[2] + m[2][0]*dz + m[2][2]; p = q; }
      ndW(n, p, w); if (rcol) { rcol->push_back(w[0]); rcol->push_back(w[1]); rcol->push_back(w[2]); } else tv(w[0], w[1], w[2], mr, g, t.kind == 3 ? 1.f : gone ? 0.f : eg && t.a[i] > 0 ? -.3f : t.a[i]*.01f); }
  }
  if (!rcol && (lod < 2 || b)) for (const NdT& t : N.core[L]) for (int i = 0; i < 3; i++) { float w[3]; ndW(n, t.v + i*3, w); tv(w[0], w[1], w[2], mr, 2.f, .4f); }
}
struct Shard { float p[3], v[3], q[4], w[3], age, rad, nx, nz, hold, top, hold2, top2; bool rest; vector<V> m; };   // m: the triangles about the centre | hold / top (and 2): the tiers left under it
static vector<Shard> shards;
static void shardAdd(const vector<V>& tri, const float* vel, float spin, float nx, float nz, float hold, float top, float hold2 = 0.f, float top2 = -1e9f) {
  if (tri.empty()) return; if (shards.size() >= 130) shards.erase(shards.begin());
  Shard s = Shard(); float cx = 0, cy = 0, cz = 0; for (const V& v : tri) { cx += v.x; cy += v.y; cz += v.z; } cx /= tri.size(); cy /= tri.size(); cz /= tri.size();
  s.m = tri; float rr = 0; for (V& v : s.m) { v.x -= cx; v.y -= cy; v.z -= cz; rr += sqrtf(v.x*v.x + v.y*v.y + v.z*v.z); } s.rad = fmaxf(rr/s.m.size(), .03f);
  s.p[0] = cx; s.p[1] = cy; s.p[2] = cz; for (int e = 0; e < 3; e++) { s.v[e] = vel[e]; s.w[e] = (t3Frand() - .5f)*spin; } s.q[3] = 1.f; s.nx = nx; s.nz = nz; s.hold = hold; s.top = top; s.hold2 = hold2; s.top2 = top2;
  shards.push_back(s);
}
static void t3Step(float dt) {
  for (size_t i = 0; i < shards.size();) {
    Shard& s = shards[i]; s.age += dt;
    if (s.age > 6.5f) { shards.erase(shards.begin() + i); continue; }
    i++;
    if (s.age > 4.5f) { s.p[1] -= .4f*s.rad*2.f*dt + .06f*dt; continue; }   // sinking into the ground
    if (s.rest) continue;
    for (int sub = 0; sub < 3; sub++) {
      float h = dt/3.f; s.v[1] -= 15.f*h; for (int e = 0; e < 3; e++) s.p[e] += s.v[e]*h;
      { float q[4] = {s.w[0]*h*.5f, s.w[1]*h*.5f, s.w[2]*h*.5f, 1.f}, o[4]; qmul(q, s.q, o); float l = sqrtf(o[0]*o[0] + o[1]*o[1] + o[2]*o[2] + o[3]*o[3]); for (int e = 0; e < 4; e++) s.q[e] = o[e]/l; }
      float mn = 1e9f, ax = 1e9f, bx = -1e9f, az = 1e9f, bz = -1e9f; static vector<float> rot; rot.resize(s.m.size()*3);
      for (size_t k = 0; k < s.m.size(); k++) { float* r = &rot[k*3]; qrot(s.q, &s.m[k].x, r); mn = fminf(mn, r[1]); }
      for (size_t k = 0; k < s.m.size(); k++) if (rot[k*3 + 1] < mn + .03f) { ax = fminf(ax, rot[k*3]); bx = fmaxf(bx, rot[k*3]); az = fminf(az, rot[k*3 + 2]); bz = fmaxf(bz, rot[k*3 + 2]); }   // the corners it stands on
      float rx = fminf(fmaxf(0.f, ax), bx), rz = fminf(fmaxf(0.f, az), bz);   // the nearest point of that support to its weight (0 when the weight is above it)
      float dx = s.p[0] - s.nx, dz = s.p[2] - s.nz, d = hypotf(dx, dz);
      float keep = d < s.hold && s.p[1] + mn < s.top ? s.hold : s.p[1] + mn < s.top2 && d < s.hold2 ? s.hold2 : 0.f;
      if (keep > 0.f && d > 1e-4f) { float push = fminf(keep - d, 2.5f*h); s.p[0] += dx/d*push; s.p[2] += dz/d*push; s.v[0] += dx/d*6.f*h; s.v[2] += dz/d*6.f*h; }   // it slides off what is left of the stone
      float gy = meshH(s.p[0], s.p[2]);
      if (s.p[1] + mn < gy) {
        s.p[1] = gy - mn; if (s.v[1] < 0.f) s.v[1] = s.v[1] < -1.3f ? -s.v[1]*.3f : 0.f;
        float fr = fmaxf(1.f - 4.5f*h, 0.f); s.v[0] *= fr; s.v[2] *= fr;
        float k = 30.f/(s.rad*s.rad + .02f); s.w[0] += -rz*k*h; s.w[2] += rx*k*h;   // its weight turns it about the corners it rests on until it lies on a face
        float fw = fmaxf(1.f - 4.f*h, 0.f); for (int e = 0; e < 3; e++) s.w[e] *= fw;
        if (s.age > .6f && s.v[0]*s.v[0] + s.v[2]*s.v[2] < .06f && s.w[0]*s.w[0] + s.w[1]*s.w[1] + s.w[2]*s.w[2] < .5f) { s.rest = true; break; }
      }
    }
  }
}
static void t3Draw() {
  for (const Shard& s : shards) {
    float dx = s.p[0] - px, dz = s.p[2] - pz; if (dx*dx + dz*dz > 3600.f) continue;
    for (const V& v : s.m) { float r[3]; qrot(s.q, &v.x, r); tv(s.p[0] + r[0], s.p[1] + r[1], s.p[2] + r[2], v.r, v.g, v.b); }
  }
}
static void t3Chips(const float* hit, const float* d, float mr, float g, int count, float nx, float nz) {   // splinters spray back from the place of the blow
  for (int c = 0; c < count; c++) {
    float r = .035f + .05f*t3Frand(), P[4][3]; for (int k = 0; k < 4; k++) for (int e = 0; e < 3; e++) P[k][e] = hit[e] - d[e]*.08f + (k == e ? r : -r*.35f) + (t3Frand() - .5f)*r;
    static const int F[4][3] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}}; vector<V> tri;
    for (int f = 0; f < 4; f++) for (int k = 0; k < 3; k++) tri.push_back({P[F[f][k]][0], P[F[f][k]][1], P[F[f][k]][2], mr, g, 0.f});
    float vel[3] = {-d[0]*(.6f + 1.6f*t3Frand()) + (t3Frand() - .5f)*2.2f, 1.f + 2.f*t3Frand(), -d[2]*(.6f + 1.6f*t3Frand()) + (t3Frand() - .5f)*2.2f};
    shardAdd(tri, vel, 18.f, nx, nz, 0.f, -1e9f);
  }
}
static bool t3Lite() { return gqLo || gqSh; }
static void t3Knock(NChunk* c, int k, const float* o, const float* d, float bt) {   // the blow (from hp = c->hp before it is counted): splinters; the third one of a level brings all its stones down
  float x = c->x[k], y = c->y[k], z = c->z[k]; int hp = c->hp[k], L = t3Tier(hp), ty = c->type[k]; float mr = ndMat(ty, biomeAt(x, z) > 1.3f);
  float hit[3] = {o[0] + d[0]*bt, o[1] + d[1]*bt, o[2] + d[2]*bt}; t3Chips(hit, d, mr, 3.f, 7, x, z); if ((hp - 1) % 3) return;
  Node n; ndShape(x, y, z, ndSeed(x, z), n); const NdS& N = ndS[n.k];
  for (int i = 0; i < NDC; i++) if (ndLev(i) == L) {
    float cw[3], top = L == 2 ? y + NH*.66f : L == 1 ? y + NH*.34f : -1e9f; ndW(n, N.c[i], cw); float am = atan2f(cw[2] - z, cw[0] - x);
    for (int part = 0; part < 2; part++) {   // the stone itself (a little smaller than the place it leaves: its edges crumble) and a small lump off it
      vector<V> tri; float f = part ? .2f + .14f*t3Frand() : .64f + .16f*t3Frand(), w[3], of[3] = {0, 0, 0}; if (part) for (int e = 0; e < 3; e++) of[e] = (t3Frand() - .5f)*.35f;
      for (const NdT& t : N.t[part || t3Lite()]) if (t.ch == i && t.kind != 5 && (t.kind != 3 || !part)) for (int q = 0; q < 3; q++) { ndW(n, t.v + q*3, w); tri.push_back({cw[0] + (w[0] - cw[0])*f + of[0], cw[1] + (w[1] - cw[1])*f + of[1], cw[2] + (w[2] - cw[2])*f + of[2], mr, t.kind == 0 || t.kind == 3 ? 1.f : 3.f, t.kind == 3 ? 1.f : 0.f}); }
      if (tri.empty()) continue;
      float a = am + (t3Frand() - .5f)*(part ? 2.f : .5f), sp = (L ? 1.f : .6f) + (part ? 1.6f : .8f)*t3Frand(), vel[3] = {cosf(a)*sp, (part ? 1.6f : .5f) + 1.3f*t3Frand(), sinf(a)*sp};
      shardAdd(tri, vel, part ? 14.f : 6.f, x, z, L ? .8f : 0.f, top, L > 1 ? .9f : 0.f, L > 1 ? y + NH*.34f : -1e9f);
    }
  }
}
// ---- the big rocks (as the cliff and formation models of Rust): six shapes made once at the start, each a clump of blocks cut by planes, with broken layers and cracks, in three levels of
// detail; thousands of instances (turned, scaled, sunk into the slope) stand on the steep flanks of the mountains, along the sea cliffs and as lone formations on the rocky hills.
// Their tops are solid ground: a height map of every shape is the collision (cliffTop). ----
static const int CLK = 6, CLL = 3, CHN = 48; static const float CHR = 1.9f;   // shapes, levels of detail, height map: CHN x CHN cells over +-CHR (model units)
struct ClPart { GLuint vbo, ibo; int n; }; static ClPart CLP[CLK][CLL]; static vector<float> clH[CLK]; static float clBB[CLK][3]; static vector<V> clTri[CLK]; static bool clOk = false;   // clBB: half width, top, half depth; clTri: the coarse shape as triangles (small stones are baked from it)
struct ClShape { int np[4], nb; float pl[4][16][4]; float w, h, d; int sd; };
static float clR(const ClShape& S, const float* v) {   // distance from the centre to the skin in the direction v
  float best = 0.f;
  for (int b = 0; b < S.nb; b++) { float in = 0.f, out = 1e9f; for (int k = 0; k < S.np[b]; k++) { const float* p = S.pl[b][k]; float dn = v[0]*p[0] + v[1]*p[1] + v[2]*p[2]; if (dn > 1e-4f) out = fminf(out, p[3]/dn); else if (dn < -1e-4f) in = fmaxf(in, p[3]/dn); else if (p[3] < 0.f) out = -1.f; }
    if (out > in && out > best) best = out; }
  best = fminf(best, 2.2f); float x = v[0]*best, y = v[1]*best, z = v[2]*best, s = (float)S.sd, sid = 1.f - v[1]*v[1];   // sid: 1 on the walls, 0 on top
  float tl = x*.22f - z*.13f, ly = (y + tl + .1f*pn(x*1.3f + s, z*1.3f))*4.3f, li = floorf(ly), lf = ly - li;   // sloping layers: every one is pushed out or in a little, with a groove between them
  float a = vn((int)li + S.sd*3, 5) - .5f, b2 = vn((int)li + 1 + S.sd*3, 5) - .5f, off = a + (b2 - a)*sst(.8f, 1.f, lf), gv = 1.f - sst(0.f, .12f, fabsf(lf - .9f));
  float an = atan2f(z, x)*2.6f + .35f*pn(y*2.1f + s, 3.f) + s, ai = floorf(an), af = an - ai, c1 = vn((int)ai + 40 + S.sd, 9) - .5f, c2 = vn((int)ai + 41 + S.sd, 9) - .5f, col = c1 + (c2 - c1)*sst(.86f, 1.f, af), cg = 1.f - sst(0.f, .09f, fabsf(af - .93f));   // upright blocks between cracks
  float n1 = (pn(x*2.7f + s, y*2.7f + z*1.9f) + pn(z*2.7f - s, y*2.3f - x*1.7f))*.5f - .5f, n2 = (pn(x*6.5f + y*4.f, z*6.5f + s) + pn(y*6.5f, x*5.f - z*5.f + s))*.5f - .5f;
  return best*(1.f + sid*(.13f*off + .12f*col - .05f*gv - .07f*cg) + .17f*n1 + .075f*n2);
}
static void clShape(ClShape& S, int k) {
  static const float D[CLK][3] = {{1.f, 1.2f, .8f}, {.9f, 1.4f, .72f}, {1.5f, .95f, .72f}, {1.35f, 1.15f, .7f}, {.66f, 1.6f, .62f}, {1.25f, .78f, 1.05f}};   // two blocks, two walls, a needle, a hump
  S.w = D[k][0]; S.h = D[k][1]; S.d = D[k][2]; S.sd = k*37 + 11; S.nb = k == 5 ? 3 : 4; int q = S.sd*7; auto R = [&]() { q++; return vn(q*13 + 5, q*7 + 3); };
  for (int b = 0; b < S.nb; b++) {   // the body and smaller blocks leaning on it
    float m = b ? .5f + .22f*R() : 1.f, ca = b ? R()*6.2832f : 0.f, cr = b ? .55f + .2f*R() : 0.f, cx = cosf(ca)*cr*S.w, cz = sinf(ca)*cr*S.d, cy = 0.f, hh = b ? S.h*(.42f + .45f*R()) : S.h, w = S.w*m, d = S.d*m; int n = 0;
    int ns = 6 + (int)(R()*2.99f); float a0 = R()*6.2832f;
    for (int i = 0; i < ns; i++) { float a = a0 + (i + .5f*(R() - .5f))*6.2832f/ns, lean = -.04f + .27f*R(), nx = cosf(a), nz = sinf(a), dist = sqrtf(nx*nx*w*w + nz*nz*d*d)*(.8f + .22f*R()), l = sqrtf(1.f + lean*lean); float* p = S.pl[b][n++]; p[0] = nx/l; p[1] = lean/l; p[2] = nz/l; p[3] = dist/l + cx*p[0] + cy*p[1] + cz*p[2]; }
    for (int i = 0; i < 2; i++) { float a = R()*6.2832f, t = .1f + .28f*R(), l = sqrtf(1.f + t*t); float* p = S.pl[b][n++]; p[0] = cosf(a)*t/l; p[1] = 1.f/l; p[2] = sinf(a)*t/l; p[3] = hh*(i ? 1.06f : .98f)/l + cx*p[0] + cz*p[2]; }   // the top: two planes at a slant
    for (int i = 0; i < 5; i++) { float a = R()*6.2832f, t = .7f + .9f*R(), l = sqrtf(1.f + t*t), nx = cosf(a), nz = sinf(a), e = sqrtf(nx*nx*w*w + nz*nz*d*d); float* p = S.pl[b][n++]; p[0] = nx*t/l; p[1] = 1.f/l; p[2] = nz*t/l; p[3] = (e*t*(.62f + .2f*R()) + hh*.72f)/l + cx*p[0] + cz*p[2]; }   // corners broken off
    S.np[b] = n;
  }
}
static void clMesh(const ClShape& S, int n, vector<V>& v, vector<unsigned short>& ix) {   // five sides of a cube blown up to the skin (the underside is in the ground)
  v.clear(); ix.clear(); static const int F[5][9] = {{1,0,0, 0,0,-1, 0,1,0}, {-1,0,0, 0,0,1, 0,1,0}, {0,0,1, 1,0,0, 0,1,0}, {0,0,-1, -1,0,0, 0,1,0}, {0,1,0, 1,0,0, 0,0,-1}};   // axis, u, v
  auto dir = [](const int* f, float a, float b, float* o) { a = tanf(a*.7853982f); b = tanf(b*.7853982f); for (int k = 0; k < 3; k++) o[k] = f[k] + f[3 + k]*a + f[6 + k]*b; float l = sqrtf(o[0]*o[0] + o[1]*o[1] + o[2]*o[2]); for (int k = 0; k < 3; k++) o[k] /= l; };
  for (int f = 0; f < 5; f++) { int b0 = (int)v.size();
    for (int j = 0; j <= n; j++) for (int i = 0; i <= n; i++) {
      float d[3], lo = f < 4 ? -.62f : -1.f, vv = lo + (1.f - lo)*j/n; dir(F[f], 2.f*i/n - 1.f, vv, d); float r = clR(S, d);
      float ax[3] = {fabsf(d[1]) < .9f ? 0.f : 1.f, fabsf(d[1]) < .9f ? 1.f : 0.f, 0.f}, t[3] = {ax[1]*d[2] - ax[2]*d[1], ax[2]*d[0] - ax[0]*d[2], ax[0]*d[1] - ax[1]*d[0]}, tl = sqrtf(t[0]*t[0] + t[1]*t[1] + t[2]*t[2]); for (int k = 0; k < 3; k++) t[k] /= tl;
      float s[3] = {d[1]*t[2] - d[2]*t[1], d[2]*t[0] - d[0]*t[2], d[0]*t[1] - d[1]*t[0]}, P[4][3], avg = 0.f; const float E = .03f;   // the normal comes from the skin itself, so every level of detail is lit the same
      for (int q = 0; q < 4; q++) { const float* e = q < 2 ? t : s; float sg = (q & 1) ? -E : E, u[3]; for (int k = 0; k < 3; k++) u[k] = d[k] + e[k]*sg; float l = sqrtf(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]); for (int k = 0; k < 3; k++) u[k] /= l; float rr = clR(S, u); for (int k = 0; k < 3; k++) P[q][k] = u[k]*rr; }
      for (int q = 0; q < 8; q++) { float ca = cosf(q*.7854f)*.17f, sa = sinf(q*.7854f)*.17f, u[3]; for (int k = 0; k < 3; k++) u[k] = d[k] + t[k]*ca + s[k]*sa; float l = sqrtf(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]); for (int k = 0; k < 3; k++) u[k] /= l; avg += clR(S, u)/8.f; }
      float a[3], b[3], N[3]; for (int k = 0; k < 3; k++) { a[k] = P[0][k] - P[1][k]; b[k] = P[2][k] - P[3][k]; } N[0] = a[1]*b[2] - a[2]*b[1]; N[1] = a[2]*b[0] - a[0]*b[2]; N[2] = a[0]*b[1] - a[1]*b[0];
      float l = sqrtf(N[0]*N[0] + N[1]*N[1] + N[2]*N[2]) + 1e-9f, sg = N[0]*d[0] + N[1]*d[1] + N[2]*d[2] < 0.f ? -1.f : 1.f, y = d[1]*r, ao = fminf(1.f, fmaxf(.3f, 1.f - 2.6f*fmaxf(0.f, avg/r - 1.f)))*(.55f + .45f*sst(-.35f, .35f, y));   // in the cracks and at the foot it is darker
      for (int k = 0; k < 3; k++) N[k] *= sg*ao/l; V q = {d[0]*r, y, d[2]*r, N[0], N[1], N[2]}; if (f < 4 && j == 0) { q.x *= .9f; q.z *= .9f; q.y -= 1.3f; } v.push_back(q); }   // (the lowest row goes far down: on a steep wall the foot of the rock must not hang in the air)
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) { unsigned short a = b0 + j*(n + 1) + i, b = a + 1, c = a + n + 2, d = a + n + 1, t[6] = {a, b, c, a, c, d}; ix.insert(ix.end(), t, t + 6); } }
}
// The same triangles as on the screen are what the player walks on and bumps into: for every shape they are sorted into squares of the plan, and a question about a point looks only at the few triangles over it.
static const int RKN = 24; static struct { vector<float> p; vector<unsigned short> t, l; vector<int> o; } rkG[CLK];   // p: corners (x, y, z), t: triangles facing outwards, o / l: the triangles of every square
static void rkBins(int k, const vector<V>& v, const vector<unsigned short>& ix) {
  auto& G = rkG[k]; G.p.clear(); for (const V& a : v) { G.p.push_back(a.x); G.p.push_back(a.y); G.p.push_back(a.z); } G.t = ix; vector<vector<unsigned short> > b(RKN*RKN); const float C = 2.f*CHR/RKN;
  for (size_t t = 0; t + 2 < ix.size(); t += 3) { const V &a = v[ix[t]], &d = v[ix[t + 1]], &c = v[ix[t + 2]]; auto cl = [&](float f) { return min(RKN - 1, max(0, (int)floorf((f + CHR)/C))); };
    int i0 = cl(fminf(a.x, fminf(d.x, c.x))), i1 = cl(fmaxf(a.x, fmaxf(d.x, c.x))), j0 = cl(fminf(a.z, fminf(d.z, c.z))), j1 = cl(fmaxf(a.z, fmaxf(d.z, c.z))); for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) b[j*RKN + i].push_back((unsigned short)(t/3)); }
  G.o.assign(1, 0); G.l.clear(); for (auto& q : b) { G.l.insert(G.l.end(), q.begin(), q.end()); G.o.push_back((int)G.l.size()); }
}
static void clInit() {
  static const int LN[CLL] = {18, 9, 5}; vector<V> v; vector<unsigned short> ix;
  for (int k = 0; k < CLK; k++) { ClShape S; clShape(S, k); clBB[k][0] = clBB[k][1] = clBB[k][2] = 0.f;
    for (int l = 0; l < CLL; l++) { clMesh(S, LN[l], v, ix); ClPart& q = CLP[k][l]; glGenBuffers(1, &q.vbo); glBindBuffer(GL_ARRAY_BUFFER, q.vbo); glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)v.size()*sizeof(V), v.data(), GL_STATIC_DRAW); glGenBuffers(1, &q.ibo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, q.ibo); glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)ix.size()*2, ix.data(), GL_STATIC_DRAW); q.n = (int)ix.size();
      if (l == 0) { rkBins(k, v, ix); for (const V& a : v) { clBB[k][0] = fmaxf(clBB[k][0], fabsf(a.x)); clBB[k][1] = fmaxf(clBB[k][1], a.y); clBB[k][2] = fmaxf(clBB[k][2], fabsf(a.z)); }
        clH[k].assign(CHN*CHN, -9.f); const float C = 2.f*CHR/CHN;   // the height map: the highest triangle over the middle of every cell
        for (size_t t = 0; t + 2 < ix.size(); t += 3) { const V &a = v[ix[t]], &b = v[ix[t + 1]], &c = v[ix[t + 2]]; float D = (b.x - a.x)*(c.z - a.z) - (c.x - a.x)*(b.z - a.z); if (fabsf(D) < 1e-9f) continue;
          int i0 = max(0, (int)((fminf(a.x, fminf(b.x, c.x)) + CHR)/C - .5f)), i1 = min(CHN - 1, (int)((fmaxf(a.x, fmaxf(b.x, c.x)) + CHR)/C + .5f)), j0 = max(0, (int)((fminf(a.z, fminf(b.z, c.z)) + CHR)/C - .5f)), j1 = min(CHN - 1, (int)((fmaxf(a.z, fmaxf(b.z, c.z)) + CHR)/C + .5f));
          for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) { float x = -CHR + (i + .5f)*C, z = -CHR + (j + .5f)*C, u = ((x - a.x)*(c.z - a.z) - (c.x - a.x)*(z - a.z))/D, w = ((b.x - a.x)*(z - a.z) - (x - a.x)*(b.z - a.z))/D; if (u < -.001f || w < -.001f || u + w > 1.001f) continue; float y = a.y + (b.y - a.y)*u + (c.y - a.y)*w; float& o = clH[k][j*CHN + i]; o = fmaxf(o, y); } } } }
    clMesh(S, 3, v, ix); clTri[k].clear(); for (unsigned short i : ix) clTri[k].push_back(v[i]); }
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); clOk = true;
}
struct Cliff { float x, y, z, yaw, s, sy, bio, c, sn; int k; }; static float farH(float x, float z);
static const float CLS = 15.f, CLB = 90.f, CLR = 420.f;   // lattice, block of the cache (6 x 6 cells), how far they are drawn
static bool cliffCell(int i, int j, Cliff& o) {   // the big rock of lattice cell (i, j), if there is one: a pure function of the seed
  if (POLY) return false;
  float x = (i + .1f + .8f*vn(i*31 + 7, j*17 + 3))*CLS, z = (j + .1f + .8f*vn(i*13 + 1, j*37 + 9))*CLS, u0 = vn(i*71 + 9, j*53 + 5), u1 = vn(i*11 + 4, j*83 + 1), u2 = vn(i*5 + 21, j*7 + 60), u3 = vn(i*43 + 2, j*3 + 77);
  if (fabsf(x) > WE || fabsf(z) > WE) return false; float h = farH(x, z); if (h < 1.2f) return false;
  float ry = rockyAt(x, z); if (u0 > .9f || (ry < .05f && u0 > .02f && h < 8.f && cliffAt(x, z) < .1f)) return false;   // most of the plains end here
  h = hgt(x, z); float gx = (hgt(x + 5.f, z) - hgt(x - 5.f, z))*.1f, gz = (hgt(x, z + 5.f) - hgt(x, z - 5.f))*.1f, sl = hypotf(gx, gz), s, p; bool wall = sl > .5f; int k;
  if (wall) { p = sst(.5f, 1.05f, sl)*.9f*sst(2.f, 7.f, h); s = (3.6f + 5.2f*u1*u1)*(1.f + .55f*sst(14.f, 50.f, h)); k = u2 < .3f ? 2 : u2 < .58f ? 3 : u2 < .8f ? 0 : u2 < .95f ? 1 : 5; }
  else { p = .010f + .2f*sst(.55f, .95f, ry)*(1.f - sst(.25f, .5f, sl)*.5f); s = 1.7f + 4.6f*u1*u1*u1 + (ry > .6f ? 1.f*u3 : 0.f); k = u2 < .25f ? 0 : u2 < .4f ? 1 : u2 < .5f ? 4 : u2 < .72f ? 5 : u2 < .86f ? 2 : 3; if (h < 3.f) return false; }
  if (u0 > p || (h > 7.f && finAt(x, z, h))) return false;
  float R = s*1.35f + 1.5f; if (hypotf(x - spX, z - spZ) < R + 14.f || blockedAt(x, z)) return false;
  for (size_t q = 0; q < spawns.size(); q++) if (fabsf(spawns[q].x - x) < R + 10.f && fabsf(spawns[q].z - z) < R + 10.f) return false;
  for (int q = 0; q < 12; q++) { float a = q*.5236f; if (blockedAt(x + cosf(a)*R, z + sinf(a)*R) || blockedAt(x + cosf(a)*R*.5f, z + sinf(a)*R*.5f)) return false; }   // roads, trails, monuments stay clear
  o.x = x; o.z = z; o.k = k; o.s = s; o.sy = s*(.85f + .4f*u3); o.bio = biomeV(x, z);
  if (wall) { o.yaw = atan2f(-gx, -gz) + (u3 - .5f)*.7f; o.y = h - fminf(sl, 1.6f)*.42f*s - .1f*s; }   // the front looks down the slope, the back is buried in it
  else { o.yaw = u3*6.2832f; float lo = h; for (int q = 0; q < 6; q++) lo = fminf(lo, hgt(x + cosf(q*1.047f)*s*.7f, z + sinf(q*1.047f)*s*.7f)); o.y = lo - .12f*s; }
  o.c = cosf(o.yaw); o.sn = sinf(o.yaw); return true;
}
struct ClBlk { vector<Cliff> v; float y0, y1; }; static unordered_map<long long, ClBlk> clm; static vector<Cliff> clNear; static float clNZ = 1e9f;
static const ClBlk& clGet(int i, int j) {
  auto it = clm.find(ckey(i, j)); if (it != clm.end()) return it->second; ClBlk& b = clm[ckey(i, j)]; b.y0 = 1e9f; b.y1 = -1e9f; const int n = (int)(CLB/CLS + .5f);
  for (int q = 0; q < n; q++) for (int r = 0; r < n; r++) { Cliff c; if (cliffCell(i*n + r, j*n + q, c)) { b.v.push_back(c); b.y0 = fminf(b.y0, c.y - 2.2f*c.sy); b.y1 = fmaxf(b.y1, c.y + clBB[c.k][1]*c.sy); } }
  return b;
}
static void clJobOff(); static void clClear() { clJobOff(); clm.clear(); clNear.clear(); clNX = 1e9f; }
static float clTopOf(const Cliff& g, float x, float z) {   // height of the rock over (x, z); far below everything beside it
  float dx = x - g.x, dz = z - g.z, R = CHR*g.s; if (dx*dx + dz*dz > R*R*1.2f) return -1e6f;
  float lx = (dx*g.c - dz*g.sn)/g.s, lz = (dx*g.sn + dz*g.c)/g.s, fx = (lx + CHR)*(CHN/(2.f*CHR)) - .5f, fz = (lz + CHR)*(CHN/(2.f*CHR)) - .5f; int i = (int)floorf(fx), j = (int)floorf(fz); if (i < 0 || j < 0 || i >= CHN - 1 || j >= CHN - 1) return -1e6f;
  const float* H = clH[g.k].data() + j*CHN + i; float u = fx - i, v = fz - j, a = H[0], b = H[1], c = H[CHN], d = H[CHN + 1], hi = fmaxf(fmaxf(a, b), fmaxf(c, d)); if (hi < -5.f) return -1e6f;
  a = fmaxf(a, -.8f); b = fmaxf(b, -.8f); c = fmaxf(c, -.8f); d = fmaxf(d, -.8f); return g.y + g.sy*((a*(1 - u) + b*u)*(1 - v) + (c*(1 - u) + d*u)*v);
}
static float cliffTopG(float x, float z) {   // ... of all rocks, anywhere in the world (used when plants and ore are placed)
  if (!clOk) return -1e6f; float t = -1e6f; const float M = 24.f; int i0 = (int)floorf((x - M)/CLB), i1 = (int)floorf((x + M)/CLB), j0 = (int)floorf((z - M)/CLB), j1 = (int)floorf((z + M)/CLB);
  for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) { const ClBlk& b = clGet(i, j); for (const Cliff& g : b.v) if (fabsf(g.x - x) < M && fabsf(g.z - z) < M) t = fmaxf(t, clTopOf(g, x, z)); }
  return t;
}
EM_JS(void, clNote, (int reset, float x, float y, float z, float s, float top), { if (reset > 1) { window.CLP = top; return; } if (reset || !window.CLF) window.CLF = []; if (!reset) window.CLF.push([x, y, z, s, top]); });   // test hook: the big rocks around the player
static float cliffTop(float x, float z) {   // ... near the player (a short list, renewed when he has walked 12 units)
  if (!clOk) return -1e6f;
  if (fabsf(px - clNX) > 12.f || fabsf(pz - clNZ) > 12.f) { clNX = px; clNZ = pz; clNear.clear(); const float M = 46.f; int i0 = (int)floorf((px - M)/CLB), i1 = (int)floorf((px + M)/CLB), j0 = (int)floorf((pz - M)/CLB), j1 = (int)floorf((pz + M)/CLB);
    for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) { const ClBlk& b = clGet(i, j); for (const Cliff& g : b.v) if (fabsf(g.x - px) < M && fabsf(g.z - pz) < M) clNear.push_back(g); } 
    if (pcDbg()) { clNote(1, 0.f, 0.f, 0.f, 0.f, 0.f); for (const Cliff& g : clNear) clNote(0, g.x, g.y, g.z, g.s, g.y + clBB[g.k][1]*g.sy); } }
  float t = -1e6f; for (const Cliff& g : clNear) t = fmaxf(t, clTopOf(g, x, z)); return t;
}
static bool cliffIn(float x, float z, float y) { for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) if (cliffTop(x + i*.7f, z + j*.7f) > y) return true; return false; }   // does a big rock stand up through a 2.8 x 2.8 square at height y?
// ---- decorative angular rocks: big chunks (solid, many are split by a real crack) on the mountain flanks, boulders standing in the shallows under the sea cliffs, a few on
// rocky hills, plus a fine scree of small stones on the slopes. Jittered lattices, pure functions of the seed (the plants of ncGen keep off the big ones, cellBuild bakes
// them into the 32x32 batches, cragStep makes the big ones solid). ----
static const float RSC = 6.f, RS2 = 3.f;
struct Crag { float x, z, y, r, rx, ry, rz, yaw, tilt; int seed; bool solid, split, slab; };
static void cragSink(Crag& c) {   // the rock stands on the lowest point under it, so the uphill side is buried in the slope
  float q = .7f*sqrtf(c.rx*c.rz), x = c.x, z = c.z, yy = meshH(x, z); yy = fminf(yy, fminf(fminf(meshH(x + q, z), meshH(x - q, z)), fminf(meshH(x, z + q), meshH(x, z - q))));
  c.y = yy - .1f*c.ry;
}
static void cragFill(Crag& c, float x, float z, float r, int sd, bool tall) {
  float u2 = vn(sd*3 + 1, sd + 8), u3 = vn(sd + 2, sd*5 + 3), u4 = vn(sd*7 + 4, sd + 1);
  c.x = x; c.z = z; c.r = r; c.seed = sd; c.rx = r*(1.f + .5f*u2); c.ry = r*((tall ? .8f : .6f) + .5f*u3); c.rz = r*(.85f + .5f*u4);
  c.yaw = vn(sd + 6, sd*2 + 9)*6.2832f; c.tilt = (vn(sd*11 + 5, sd + 3) - .5f)*.7f; c.solid = r > .8f; c.split = r > 1.5f && vn(sd*13 + 5, sd + 2) < .55f; c.slab = false;
  cragSink(c);
}
static int cragCell(int i, int j, Crag* out) {   // 0..2 big rocks of lattice cell (i, j)
  if (POLY) return 0;
  float u0 = vn(i*61 + 3, j*47 + 11); if (u0 > .62f) return 0;
  float x = (i + .1f + .8f*vn(i*17 + 5, j*29 + 2))*RSC, z = (j + .1f + .8f*vn(i*7 + 9, j*13 + 21))*RSC;
  if (hypotf(x - spX, z - spZ) < 7.f) return 0;
  float sl, h = meshH(x, z, &sl); if (h < -2.2f || h > 130.f) return 0;
  float u1 = vn(i*23 + 1, j*41 + 7), dens, r; bool tall = false;
  if (h < 2.4f) {   // the shore: boulders in the shallows below the sea cliffs, hardly any on the other coasts
    float rr = hypotf(x, z); if (rr < 20.f) return 0;
    float up = meshH(x - x/rr*9.f, z - z/rr*9.f) - h; dens = cliffAt(x, z)*sst(3.f, 8.f, up)*(h < -1.f ? .7f : 1.f)*.6f + .012f; r = 1.3f + 2.2f*u1*u1; tall = true;
  } else {
    float ry = rockyAt(x, z); dens = fmaxf(fmaxf(ry*sst(.18f, .5f, sl)*sst(4.f, 14.f, h)*.6f, sst(.6f, .85f, ry)*.07f*(1.f - sst(.2f, .5f, sl))), sst(.3f, .7f, sl)*sst(3.f, 9.f, h)*.3f);   // flanks of the massifs (a few on the rocky hills)
    r = (.65f + 1.3f*u1*u1)*(1.f + .8f*sst(.35f, .7f, sl)*sst(8.f, 26.f, h));   // about the size of a person; only the real mountain flanks carry bigger chunks
  }
  if (u0 > dens*.62f || blockedAt(x, z)) return 0;
  int n = 0, sd = i*131 + j*7 + 5; cragFill(out[n++], x, z, r, sd, tall);
  if (!tall && sl > .3f && r > 1.5f && vn(i*5 + 2, j*3 + 9) < .4f) {   // a long slab lying along the contour, split lengthways by a real crack
    float gx = meshH(x + 1.5f, z) - meshH(x - 1.5f, z), gz = meshH(x, z + 1.5f) - meshH(x, z - 1.5f), l = hypotf(gx, gz);
    if (l > .3f) { Crag& c = out[0]; c.yaw = atan2f(-gx/l, -gz/l); c.tilt = 0.f; c.rx *= 1.8f; c.rz *= .6f; c.ry *= 1.1f; c.slab = c.split = true; cragSink(c); return 1; }   // local x (the long side) runs along the contour: (cos yaw, -sin yaw) = (-gz, gx)/l
  }
  if (r > 1.9f && vn(i*3 + 8, j*5 + 1) < .6f) {   // a smaller twin next to a big one
    float a = vn(i*9 + 2, j*2 + 6)*6.2832f, x2 = x + cosf(a)*r*1.6f, z2 = z + sinf(a)*r*1.6f;
    if (!blockedAt(x2, z2) && meshH(x2, z2) > -2.2f) cragFill(out[n++], x2, z2, r*.55f, sd + 3, tall);
  }
  return n;
}
static bool screeCell(int i, int j, Crag& out) {   // a small stone of the fine lattice (no collision)
  float u0 = vn(i*79 + 13, j*53 + 7); if (u0 > .5f) return false;
  float x = (i + .1f + .8f*vn(i*19 + 3, j*31 + 8))*RS2, z = (j + .1f + .8f*vn(i*37 + 1, j*23 + 5))*RS2;
  float sl, h = meshH(x, z, &sl); if (h < 2.f || h > 130.f || hypotf(x - spX, z - spZ) < 7.f) return false;
  float ry = rockyAt(x, z), dens = fmaxf(fmaxf(ry*sst(.22f, .6f, sl)*sst(4.f, 14.f, h), sst(.5f, .8f, ry)*.45f), sst(.28f, .65f, sl)*sst(3.f, 9.f, h)*.85f);
  if (u0 > dens*.28f || blockedAt(x, z)) return false;
  float u1 = vn(i*29 + 7, j*17 + 3); cragFill(out, x, z, .14f + .4f*u1*u1, i*57 + j*13 + 9, false); out.solid = out.split = false; return true;
}
static void cragsIn(float x0, float z0, float x1, float z1, vector<Crag>& v, bool small = false) {   // rocks whose centre lies inside the box
  for (int j = (int)floorf(z0/RSC) - 1; j <= (int)floorf(z1/RSC) + 1; j++) for (int i = (int)floorf(x0/RSC) - 1; i <= (int)floorf(x1/RSC) + 1; i++) {
    Crag cg[2]; int n = cragCell(i, j, cg); for (int k = 0; k < n; k++) if (cg[k].x >= x0 && cg[k].x < x1 && cg[k].z >= z0 && cg[k].z < z1) v.push_back(cg[k]); }
  if (small) for (int j = (int)floorf(z0/RS2); j <= (int)floorf(z1/RS2); j++) for (int i = (int)floorf(x0/RS2); i <= (int)floorf(x1/RS2); i++) {
    Crag c; if (screeCell(i, j, c) && c.x >= x0 && c.x < x1 && c.z >= z0 && c.z < z1) v.push_back(c); }
}
static void cragBake(const Crag& g, int lev) {   // one big rock: the island project's deformed dodecahedron (36 flat faces); a slab is a row of three, a big split rock has a smaller one leaning on it
  (void)lev;
  int mat = 3 + (biomeAt(g.x, g.z) > 1.3f ? 8 : 0); float tint = vn(g.seed + 3, 9)*.99f + (biomeV(g.x, g.z) > .45f ? 2.f : 0.f), cy = cosf(g.yaw), sy = sinf(g.yaw);
  auto lump = [&](float ox, float oz, float rx, float ry, float rz, float turn, int sd) {
    RB o = {g.x + ox*cy + oz*sy, g.y, g.z - ox*sy + oz*cy, rx, ry, rz, 0.f, sd, mat, cosf(g.yaw + turn), sinf(g.yaw + turn), cosf(g.tilt), sinf(g.tilt), 1.f, tint, 0, 0, 0.f, 0.f, 0.f, -1}; blobR(o, 0); };
  if (g.slab) { for (int k = -1; k <= 1; k++) { float u = vn(g.seed + 11, k + 5); lump(k*.56f*g.rx, (u - .5f)*.25f*g.rz, .44f*g.rx, g.ry*(.62f + .3f*u), g.rz, (u - .5f)*.7f, g.seed + k); } return; }
  lump(0.f, 0.f, .9f*g.rx, .84f*g.ry, .9f*g.rz, 0.f, g.seed);
  if (g.split) lump(.72f*g.rx, .2f*g.rz, .5f*g.rx, .55f*g.ry, .55f*g.rz, 1.3f, g.seed + 3);
}
// how a rock about the size of a person is made of the shapes of the big rocks (a split one has a smaller one leaning on it): f(shape, x, z, size x, y, z, cos, sin of the turn)
template <class F> static void cragParts(const Crag& g, F f) {
  static const int KS[8] = {5, 0, 3, 5, 2, 1, 5, 0};
  auto put = [&](int k, float ox, float oz, float rx, float ry, float rz, float turn) { float a = g.yaw + turn, cy = cosf(g.yaw), sy = sinf(g.yaw); f(k, g.x + ox*cy + oz*sy, g.z - ox*sy + oz*cy, 1.08f*rx/clBB[k][0], 1.2f*ry/clBB[k][1], 1.08f*rz/clBB[k][2], cosf(a), sinf(a)); };
  int k = g.slab ? 2 + (g.seed & 1) : KS[(g.seed*5 + 3) & 7]; put(k, 0.f, 0.f, g.rx, g.ry*(k == 1 ? 1.5f : 1.15f), g.rz, 0.f); if (g.split && !g.slab) put(5, .72f*g.rx, .2f*g.rz, .55f*g.rx, .6f*g.ry, .6f*g.rz, 1.3f);
}
// ---- the land under the feet: the ground and the rocks, as in Rust. Up to 50 degrees he walks, up to 60 he still gets up slowly, on anything steeper he slides down; the speed is measured along the slope, so a mountain never makes him faster ----
struct RkI { float x, y, z, c, s, sx, sy, sz, R; int k; }; static vector<RkI> rkNear; static float rkCx = 1e9f, rkCz = 1e9f; static unsigned rkSd = ~0u; static bool rkWas = false;
static void rkGather() {   // the rocks within a few metres of the player, renewed when he has walked 3
  if (!clOk) return; if (fabsf(px - rkCx) < 3.f && fabsf(pz - rkCz) < 3.f && rkSd == SD && rkWas && clNX < 1e8f) return;
  cliffTop(px, pz); rkCx = px; rkCz = pz; rkSd = SD; rkWas = true; rkNear.clear(); const float M = 12.f;
  for (const Cliff& g : clNear) { float R = CHR*g.s; if (hypotf(g.x - px, g.z - pz) < R + M) { RkI r = {g.x, g.y, g.z, g.c, g.sn, g.s, g.sy, g.s, R*R, g.k}; rkNear.push_back(r); } }
  static vector<Crag> cg; cg.clear(); cragsIn(px - M - 6.f, pz - M - 6.f, px + M + 6.f, pz + M + 6.f, cg);
  for (const Crag& g : cg) if (g.r > .55f) cragParts(g, [&](int k, float x, float z, float X, float Y, float Z, float c, float sn) { float R = CHR*fmaxf(X, Z); if (hypotf(x - px, z - pz) < R + M) { RkI r = {x, g.y, z, c, sn, X, Y, Z, R*R, k}; rkNear.push_back(r); } });
}
template <class F> static inline void rkOver(float x, float z, F f) {   // every skin of a rock over or under the point: f(height, true: one comes out of the stone going up, which rock)
  for (const RkI& r : rkNear) { float dx = x - r.x, dz = z - r.z; if (dx*dx + dz*dz > r.R) continue;
    const float lx = (dx*r.c - dz*r.s)/r.sx, lz = (dx*r.s + dz*r.c)/r.sz, C = RKN/(2.f*CHR); int i = (int)floorf((lx + CHR)*C), j = (int)floorf((lz + CHR)*C); if (i < 0 || j < 0 || i >= RKN || j >= RKN) continue;
    const auto& G = rkG[r.k]; const float* P = G.p.data();
    for (int q = G.o[j*RKN + i], e = G.o[j*RKN + i + 1]; q < e; q++) { const unsigned short* t = &G.t[G.l[q]*3]; const float *a = P + t[0]*3, *b = P + t[1]*3, *c = P + t[2]*3;
      float D = (b[0] - a[0])*(c[2] - a[2]) - (c[0] - a[0])*(b[2] - a[2]); if (fabsf(D) < 1e-9f) continue; float u = ((lx - a[0])*(c[2] - a[2]) - (c[0] - a[0])*(lz - a[2]))/D, w = ((b[0] - a[0])*(lz - a[2]) - (lx - a[0])*(b[2] - a[2]))/D;
      if (u < -1e-4f || w < -1e-4f || u + w > 1.0001f) continue; f(r.y + r.sy*(a[1] + (b[1] - a[1])*u + (c[1] - a[1])*w), D < 0.f, (int)(&r - rkNear.data())); } }
}
static float rkFloor(float x, float z, float y) { float g = -1e6f; rkOver(x, z, [&](float h, bool up, int) { if (up && h <= y && h > g) g = h; }); return g; }   // the top of a rock under (x, z) not higher than y
static float rkCeil(float x, float z, float y) { float g = 1e9f; rkOver(x, z, [&](float h, bool up, int) { if (!up && h > y && h < g) g = h; }); return g; }   // the underside of a rock over the head
static bool rkSolid(float x, float z, float a, float b) {   // is there stone between the heights a and b? (every rock for itself: they stand in one another)
  float n = 1e9f; bool in = false, res = false; int k = -1; rkOver(x, z, [&](float h, bool up, int r) { if (r != k) { res = res || in || n < b; k = r; n = 1e9f; in = false; } if (h > a && h < n) { n = h; in = up; } }); return res || in || n < b; }
static inline float landH(float x, float z) { return fmaxf(meshH(x, z), WL - 1.2f); }   // (in deep water he floats)
static float landY(float x, float z, float y) { return fmaxf(landH(x, z), rkFloor(x, z, y)); }
static int floorTier(float x, float z, float y) {   // what the floor under his feet is built of (a tier), -1: he does not stand on a building
  static vector<int> l; pcNear(x, z, 4.f, l); const float hh = CELLW*.5f + .01f; int t = -1; float best = -1e9f;
  for (int i : l) { const Pc& p = pcs[i]; float lx, lz; w2lc(p, x, z, lx, lz); bool it = isSolidK(p.type), on = false; float top = it ? p.y + IHT[p.type - 12] : isStairK(p.type) ? p.y + stUp(p, lx, lz, y + .05f - p.y, true) : topOf(p); if (fabsf(top - y) > .12f || top < best) continue; if (isStairK(p.type)) on = true;
    if (p.type == 0 || p.type == 6) on = fabsf(lx) < hh && fabsf(lz) < hh; else if (isTriK(p.type)) on = inTri(p, x, z, .01f); else if (it) on = fabsf(lx) < IHX[p.type - 12] + .3f && fabsf(lz) < IHZ[p.type - 12] + .3f; else if (isWallK(p.type)) on = fabsf(lx) < HW[p.type] + .3f && fabsf(lz) < .5f;
    if (on) { best = top; t = it ? p.type - 11 : p.tier; } }
  return t;
}
static float gns(float x, float y);
static bool stoneAt(float x, float z, float y) {   // is the land under his feet stone: a rock, a place where the ground shader shows bare rock (its "rkm"), or high up on a mountain (only its flat places with deep snow are snow)
  float s, h = meshH(x, z, &s), sl = 1.f - 1.f/sqrtf(1.f + s*s); if (rkFloor(x, z, y + .15f) > h + .03f) return true;
  float mid = gns(x*.6f, z*.6f) - .5f, big = gns(x*.07f, z*.07f) - .5f; if (fmaxf(sst(.13f, .25f, sl + mid*.06f), sst(42.f, 66.f, h + big*24.f)*sst(.04f, .11f, sl + mid*.05f)) > .4f) return true;
  return h > 20.f && mtAt(x, z) > .5f && snowAt(x, z) < .78f;
}
static const float SLW = 1.19f, SLC = 1.73f;   // tangents: 50 degrees, 60 degrees
static float trapT = 0.f, trapX = 0.f, trapZ = 0.f;   // > 0: he had got into a hole with steep walls all round and may climb out
static bool rkTouch(float x, float z, float a, float b, int& n, float dx = 0.f, float dz = 0.f) {   // the body (a circle of .33) against the stone: n = how many of its points are in it (with a direction: only the front half counts, what is behind him does not hold him)
  static const float P[8][2] = {{.33f, 0}, {-.33f, 0}, {0, .33f}, {0, -.33f}, {.233f, .233f}, {-.233f, .233f}, {.233f, -.233f}, {-.233f, -.233f}}; n = rkNear.empty() ? 0 : rkSolid(x, z, a, b) ? 9 : 0;
  if (!rkNear.empty()) for (auto& p : P) if (p[0]*dx + p[1]*dz >= 0.f - 1e-4f && rkSolid(x + p[0], z + p[1], a, b)) n++; return n > 0;
}
static bool landFree(float x0, float z0, float x1, float z1, float f, bool gnd) {   // may he go from 0 to 1 (a short step) with his feet at f?
  float dx = x1 - x0, dz = z1 - z0, l = hypotf(dx, dz); if (l < 1e-6f) return true; dx /= l; dz /= l; bool out = trapT > 0.f; float up = out ? 1.3f : gnd ? .55f : .35f;
  float ax = x0 + dx*.3f, az = z0 + dz*.3f, m1 = landH(ax, az);
  if (!out && m1 > f + .3f*SLC && (m1 - landH(x0, z0)) > .3f*SLC) return false;   // the ground ahead is a wall
  float h = gnd ? landY(x1, z1, f + up) : fmaxf(f, landY(x1, z1, f + up)), a = fmaxf(h, f - .3f) + up; int n, m; if (!out && gnd && landY(ax, az, f + .9f) > f + .3f*SLC + .03f) return false;
  if (!rkTouch(x1, z1, a, fmaxf(f, h) + (crS ? 1.25f : 1.72f), n, dx, dz)) return true; rkTouch(x0, z0, f + up, f + (crS ? 1.25f : 1.72f), m, dx, dz); return n <= m && (n < 9 || m >= 9);   // (already touching it: any way that does not lead deeper)
}
static void landStep(float ox, float oz) {   // from the old place to the wanted one over the land: what is too steep or a wall of stone stops him, he slides along it
  rkGather(); float tx = px - ox, tz = pz - oz, L = hypotf(tx, tz); if (L < 1e-5f) return; int n = min(10, (int)ceilf(L/.12f)); float x = ox, z = oz, sx = tx/n, sz = tz/n, f = py; bool gnd = !airS; static float side = 1.f;
  static const float A[4] = {.4f, .8f, 1.15f, 1.45f};
  for (int i = 0; i < n; i++) { bool ok = landFree(x, z, x + sx, z + sz, f, gnd); float vx = sx, vz = sz;
    for (int k = 0; k < 8 && !ok; k++) { float sg = (k & 1) ? -side : side, c = cosf(A[k >> 1]), s = sinf(A[k >> 1])*sg; vx = (sx*c - sz*s)*c; vz = (sx*s + sz*c)*c; ok = landFree(x, z, x + vx, z + vz, f, gnd); if (ok) side = sg; }
    if (!ok) break; x += vx; z += vz; if (gnd && natOn) f = landY(x, z, f + .55f); }
  px = x; pz = z;
}
static void landGrad(float x, float z, float y, float& gx, float& gz) {   // which way and how steeply the land rises under his feet; an edge, a ridge or the foot of a wall is no slope
  const float E = .25f; auto at = [&](float ax, float az) { if (!rkNear.empty() && rkSolid(ax, az, y + .9f, y + 1.f)) return y + .9f; return landY(ax, az, y + .9f); }; float h = landY(x, z, y + .3f);
  auto mm = [](float a, float b) { return a*b <= 0.f ? 0.f : fabsf(a) < fabsf(b) ? a : b; }; gx = mm((at(x + E, z) - h)/E, (h - at(x - E, z))/E); gz = mm((at(x, z + E) - h)/E, (h - at(x, z - E))/E);
}
static bool landTrap() {   // is there no way out of a place of 3 metres around him? (a flood over squares of .4 m)
  static const int N = 17; static const float C = .4f; static signed char v[N*N]; static float h[N*N]; memset(v, 0, sizeof v); static vector<int> q; q.clear(); int c = N/2; q.push_back(c*N + c); v[c*N + c] = 1; h[c*N + c] = py;
  for (size_t i = 0; i < q.size(); i++) { int a = q[i], x = a % N, z = a/N; if (!x || !z || x == N - 1 || z == N - 1) return false; static const int D[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    for (auto& d : D) { int b = (z + d[1])*N + x + d[0]; if (v[b]) continue; float wx = px + (x + d[0] - c)*C, wz = pz + (z + d[1] - c)*C, y = landY(wx, wz, h[a] + C*SLC); if (y > h[a] + C*SLC || (!rkNear.empty() && rkSolid(wx, wz, fmaxf(y, h[a]) + .6f, fmaxf(y, h[a]) + 1.6f))) continue; v[b] = 1; h[b] = y; q.push_back(b); } }
  return true;
}
static void landOut(float dt) {   // somehow inside a stone (put there, or pushed in by something): he is let out at once at the nearest free place
  static float t = 0.f; rkGather(); if (rkNear.empty() || !rkSolid(px, pz, py + .7f, py + 1.3f)) { t = 0.f; return; } if ((t += dt) < .05f) return; t = 0.f; int n;
  for (float r = .4f; r < 9.f; r += .4f) for (int k = 0; k < 16; k++) { float x = px + cosf(k*.3927f)*r, z = pz + sinf(k*.3927f)*r, y = surfaceY(x, z, py + .3f, landY(x, z, py + 1.5f)); if (fabsf(y - py) > 1.5f + r || rkTouch(x, z, y + .55f, y + 1.72f, n) || wallCross(px, pz, x, z, y)) continue; px = x; pz = z; py = y; vy = 0.f; airS = false; eyeS = 0.f; return; }
}
static void landWalk(float dt, float& wx, float& wz) {   // on the ground: the wanted speed (units a second, seen from above) becomes what the slope allows
  rkGather(); static float stT = 0.f, stX = 0.f, stZ = 0.f; float w = hypotf(wx, wz);
  if (trapT > 0.f) { trapT -= dt; if (hypotf(px - trapX, pz - trapZ) > 3.4f) trapT = 0.f; }
  if (!natOn || ugP >= 0) { sldOn = false; sldX = sldZ = 0.f; stT = 0.f; return; }
  if (w < .5f || hypotf(px - stX, pz - stZ) > .8f) { stT = 0.f; stX = px; stZ = pz; } else if ((stT += dt) > 1.2f) { stT = 0.f; if (trapT <= 0.f && landTrap()) { trapT = 9.f; trapX = px; trapZ = pz; } }   // he pushes and gets nowhere
  float gx, gz; landGrad(px, pz, py, gx, gz); float sl = hypotf(gx, gz);
  if (sl > SLC && trapT <= 0.f) { sldOn = true; float ux = gx/sl, uz = gz/sl, a = 15.f*sl/(1.f + sl*sl); sldX -= ux*a*dt; sldZ -= uz*a*dt; float v = hypotf(sldX, sldZ); if (v > 5.f) { sldX *= 5.f/v; sldZ *= 5.f/v; }
    wx *= .3f; wz *= .3f; float q = wx*ux + wz*uz; if (q > 0.f) { wx -= ux*q; wz -= uz*q; } w = hypotf(wx, wz); }
  else { sldOn = false; float e = expf(-8.f*dt); sldX *= e; sldZ *= e; if (hypotf(sldX, sldZ) < .15f) sldX = sldZ = 0.f; }
  if (w > .05f) { float dx = wx/w, dz = wz/w, s = (landY(px + dx*.5f, pz + dz*.5f, py + 1.f) - landY(px - dx*.3f, pz - dz*.3f, py + .6f))/.8f; s = fminf(fmaxf(s, -2.5f), 2.5f); float f = 1.f/sqrtf(1.f + s*s); if (s > 0.f) f *= (1.f - .4f*sst(.45f, SLW, s))*(1.f - .45f*sst(SLW - .12f, SLW + .12f, s)); if (trapT > 0.f) f = fminf(f, .35f); wx *= f; wz *= f; }
  wx += sldX; wz += sldZ;
}
// ===================== render caches: static batches, frustum culling, streaming =====================
struct Frus { float p[6][4]; };
static Frus fr;
static void frustumFrom(Frus& f, const float* A) {   // planes of a column-major view-projection matrix (works for the perspective and for the sun's orthographic one)
  for (int k = 0; k < 6; k++) {
    int r = k >> 1; float s = (k & 1) ? -1.f : 1.f, a[4]; for (int c = 0; c < 4; c++) a[c] = A[c*4 + 3] + s*A[c*4 + r];
    float l = sqrtf(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]) + 1e-9f; for (int c = 0; c < 4; c++) f.p[k][c] = a[c]/l;
  }
}
static inline bool inFrus(const Frus& f, float x0, float y0, float z0, float x1, float y1, float z1) {
  for (int k = 0; k < 6; k++) { const float* p = f.p[k]; if (p[0]*(p[0] > 0 ? x1 : x0) + p[1]*(p[1] > 0 ? y1 : y0) + p[2]*(p[2] > 0 ? z1 : z0) + p[3] < 0) return false; }
  return true;
}
static bool frBall(float x, float y, float z, float r) { return inFrus(fr, x - r, y - r, z - r, x + r, y + r, z + r); }   // can this ball be on the screen?
static vector<GLuint> bufPool;   // pooled vertex buffers: nothing is created or destroyed while moving through the world
static GLuint bufGet() { if (!bufPool.empty()) { GLuint b = bufPool.back(); bufPool.pop_back(); return b; } GLuint b; glGenBuffers(1, &b); return b; }
static void bufPut(GLuint b) { if (b) bufPool.push_back(b); }
static void bufUp(GLuint b, const V* d, int n) { glBindBuffer(GL_ARRAY_BUFFER, b); glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)n*sizeof(V), d, GL_STATIC_DRAW); }
static inline void attribs() { glVertexAttribPointer(0, 3, GL_FLOAT, 0, 24, (void*)0); glVertexAttribPointer(1, 3, GL_FLOAT, 0, 24, (void*)12); }
static inline void bufDraw(GLuint b, int n) { glBindBuffer(GL_ARRAY_BUFFER, b); attribs(); glDrawArrays(GL_TRIANGLES, 0, n); }

// ---- terrain blocks (static indexed meshes) ----
static GLuint tIbo = 0;
static void tcIndices() { vector<unsigned short> I; for (int j = 0; j < TCN; j++) for (int i = 0; i < TCN; i++) { unsigned short a = j*TCV + i, b = a + 1, c = a + TCV + 1, d = a + TCV; unsigned short t[6] = {a, b, c, a, c, d}; I.insert(I.end(), t, t + 6); }
  glGenBuffers(1, &tIbo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, tIbo); glBufferData(GL_ELEMENT_ARRAY_BUFFER, I.size()*2, I.data(), GL_STATIC_DRAW); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); }
// The opening in the ground over the pit of a monument (from the model's ug list): the blocks it touches are drawn without that rectangle.
struct THole { bool on; float x[4], z[4], x0, x1, z0, z1; };
static THole thole = {false, {0, 0, 0, 0}, {0, 0, 0, 0}, 0.f, 0.f, 0.f, 0.f};
static void holeStep() {
  THole h = thole; h.on = false;
  for (const Plat& p : plats) {
    if (!p.mon) continue; const vector<float>& u = MO[p.mon - 1].ug; if (u.size() < 10) continue;
    float c = cosf(p.yaw), s = sinf(p.yaw); const float L[4][2] = {{u[0], u[2]}, {u[1], u[2]}, {u[1], u[3]}, {u[0], u[3]}};
    h.on = true; h.x0 = h.z0 = 1e9f; h.x1 = h.z1 = -1e9f;
    for (int k = 0; k < 4; k++) { h.x[k] = p.x + L[k][0]*c + L[k][1]*s; h.z[k] = p.z - L[k][0]*s + L[k][1]*c; h.x0 = fminf(h.x0, h.x[k]); h.x1 = fmaxf(h.x1, h.x[k]); h.z0 = fminf(h.z0, h.z[k]); h.z1 = fmaxf(h.z1, h.z[k]); }
    break;
  }
  if (h.on != thole.on || (h.on && (h.x[0] != thole.x[0] || h.z[0] != thole.z[0] || h.x[2] != thole.x[2]))) { thole = h; for (auto& kv : tcm) kv.second->hn = -1; }
}
static void holeCut(TChunk* c) {
  static const int Q[6][2] = {{0,0},{1,0},{1,1},{0,0},{1,1},{0,1}};   // the same two triangles per cell as the index buffer
  vector<V> out, poly, in, ex;
  float mx = (thole.x[0] + thole.x[2])*.5f, mz = (thole.z[0] + thole.z[2])*.5f;
  auto fan = [&](const vector<V>& P) { for (size_t k = 1; k + 1 < P.size(); k++) { out.push_back(P[0]); out.push_back(P[k]); out.push_back(P[k + 1]); } };
  for (int j = 0; j < TCN; j++) for (int i = 0; i < TCN; i++) for (int t = 0; t < 2; t++) {
    poly.clear(); for (int k = 0; k < 3; k++) poly.push_back(c->v[(j + Q[t*3 + k][1])*TCV + i + Q[t*3 + k][0]]);
    float ax = fminf(poly[0].x, fminf(poly[1].x, poly[2].x)), bx = fmaxf(poly[0].x, fmaxf(poly[1].x, poly[2].x)), az = fminf(poly[0].z, fminf(poly[1].z, poly[2].z)), bz = fmaxf(poly[0].z, fmaxf(poly[1].z, poly[2].z));
    if (bx <= thole.x0 || ax >= thole.x1 || bz <= thole.z0 || az >= thole.z1) { fan(poly); continue; }
    for (int e = 0; e < 4 && poly.size() >= 3; e++) {   // the part outside each side of the opening is kept, what is left after all four sides is the opening
      float x0 = thole.x[e], z0 = thole.z[e], nx = -(thole.z[(e + 1) & 3] - z0), nz = thole.x[(e + 1) & 3] - x0;
      if (nx*(mx - x0) + nz*(mz - z0) < 0.f) { nx = -nx; nz = -nz; }
      in.clear(); ex.clear();
      for (size_t k = 0; k < poly.size(); k++) {
        const V &a = poly[k], &b = poly[(k + 1) % poly.size()]; float da = nx*(a.x - x0) + nz*(a.z - z0), db = nx*(b.x - x0) + nz*(b.z - z0);
        (da >= 0.f ? in : ex).push_back(a);
        if ((da >= 0.f) != (db >= 0.f)) { float f = da/(da - db); V m = {a.x + (b.x - a.x)*f, a.y + (b.y - a.y)*f, a.z + (b.z - a.z)*f, a.r + (b.r - a.r)*f, a.g + (b.g - a.g)*f, a.b + (b.b - a.b)*f}; in.push_back(m); ex.push_back(m); }
      }
      if (ex.size() >= 3) fan(ex);
      poly = in;
    }
  }
  if (!c->hvbo) c->hvbo = bufGet(); bufUp(c->hvbo, out.data(), (int)out.size()); c->hn = (int)out.size();
}
static void tcDraw(TChunk* c) {
  if (thole.on && c->cx*TCN*TCS < thole.x1 && (c->cx + 1)*TCN*TCS > thole.x0 && c->cz*TCN*TCS < thole.z1 && (c->cz + 1)*TCN*TCS > thole.z0) { if (c->hn < 0) holeCut(c); bufDraw(c->hvbo, c->hn); return; }
  if (!c->up) { if (!c->vbo) c->vbo = bufGet(); bufUp(c->vbo, c->v, TCV*TCV); c->up = true; }
  glBindBuffer(GL_ARRAY_BUFFER, c->vbo); attribs(); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, tIbo); glDrawElements(GL_TRIANGLES, TCN*TCN*6, GL_UNSIGNED_SHORT, (void*)0); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
}
static void tcWater(TChunk* c) {   // the blocks around the camera get the finely divided water (the swell moves it), the others the flat one: the swell has died out before the change
  if (!c->wn) return;
  float x0 = c->cx*TCN*TCS, z0 = c->cz*TCN*TCS, ex = fmaxf(fmaxf(x0 - px, px - x0 - TCN*TCS), 0.f), ez = fmaxf(fmaxf(z0 - pz, pz - z0 - TCN*TCS), 0.f);
  if (ex*ex + ez*ez < 48.f*48.f) {
    if (!c->nn) { for (int j = 0; j < TCN; j++) for (int i = 0; i < TCN; i++) { float a = c->h[j*TCV + i], b = c->h[j*TCV + i + 1], d = c->h[(j+1)*TCV + i], e = c->h[(j+1)*TCV + i + 1]; if (fminf(fminf(a, b), fminf(d, e)) <= .5f) tcFine(c->nv, c->cx, c->cz, i, j, a, b, d, e); } c->nn = (int)c->nv.size(); c->nup = false; }
    if (!c->nup) { if (!c->nvbo) c->nvbo = bufGet(); bufUp(c->nvbo, c->nv.data(), c->nn); c->nup = true; } bufDraw(c->nvbo, c->nn); return; }
  if (!c->wup) { if (!c->wvbo) c->wvbo = bufGet(); bufUp(c->wvbo, c->wv.data(), c->wn); c->wup = true; } bufDraw(c->wvbo, c->wn); }
static vector<TChunk*> tvis;
static void nearRect(int& i0, int& j0) { i0 = (int)floorf(px/80.f + .5f) - 2; j0 = (int)floorf(pz/80.f + .5f) - 2; }   // the 4 x 4 blocks around the player are drawn in full detail (120 units or more to every side), the far land takes over behind them
static void collectTerrain() {   // the near blocks that touch the view frustum
  tvis.clear(); int i0, j0; nearRect(i0, j0);
  for (int j = j0; j < j0 + 4; j++) for (int i = i0; i < i0 + 4; i++) { TChunk* c = tcGet(i, j); if (inFrus(fr, i*80.f, c->y0 - .5f, j*80.f, i*80.f + 80.f, c->y1 + .5f, j*80.f + 80.f)) tvis.push_back(c); }
}
// ---- far land: the mountains, hills and shores beyond the near blocks, out to where the haze closes (900 units). Blocks of 320 x 320 units with a vertex every 8, made from the
// height grid of the world generation, one draw call each; the vertex shader drops what lies under the near blocks. ----
static const int FCN = 40, FCV = FCN + 1; static const float FCS = 8.f, FCW = FCN*FCS;
struct FV { float x, y, z, nx, nz, bio, wood, road; };
struct FChunk { int cx, cz; GLuint vbo; float y0, y1; };
static unordered_map<long long, FChunk*> fcm; static GLuint fIbo = 0; static int fIbN = 0; static vector<FV> fvb; static vector<pair<float, FChunk*> > fvis;
static float farH(float x, float z) { float h = sampG(gH, x, z), w, wh; adjAt(x, z, w, wh); if (w > 1e-4f) h += (wh/w - h)*fminf(w, 1.f); return h; }
static struct { int cx, cz, st; bool on; float y0, y1, G[(FCV + 2)*(FCV + 2)]; } fcj;   // the block that is being made
static bool fcRow() {   // one more row (first the heights with a border, then the vertices); true: all there
  const int W2 = FCV + 2; float* G = fcj.G; int cx = fcj.cx, cz = fcj.cz;
  if (fcj.st < W2) { int j = fcj.st++; for (int i = 0; i < W2; i++) { float x = cx*FCW + (i - 1)*FCS, z = cz*FCW + (j - 1)*FCS, h = farH(x, z); if (h > 6.f) { float a = .25f*(sampG(gH, x + 4.5f, z) + sampG(gH, x - 4.5f, z) + sampG(gH, x, z + 4.5f) + sampG(gH, x, z - 4.5f)); h += (a - h)*.6f*sst(6.f, 20.f, h); } G[j*W2 + i] = h; } return false; }   // (sharp summits between the vertices would become pyramids)
  if (fcj.st >= W2 + FCV) return true;
  int j = fcj.st++ - W2; for (int i = 0; i < FCV; i++) {
    float x = cx*FCW + i*FCS, z = cz*FCW + j*FCS; const float* g = G + (j + 1)*W2 + i + 1; float h = g[0], dx = g[-1] - g[1], dz = g[-W2] - g[W2], l = sqrtf(dx*dx + 4.f*FCS*FCS + dz*dz), sl = hypotf(dx, dz)/(2.f*FCS);
    float bio = 0.f, wood = 0.f, road = 0.f;
    if (h > -.6f) { bio = biomeV(x, z); float st = pn(x*.018f + 31.f, z*.018f - 17.f), cl = pn(x*.055f - 8.f, z*.055f + 12.f);   // the same noises as the plants of ncGen: dark where there is forest
      wood = sst(.42f, .72f, st)*(1.f - .8f*sst(.66f, .78f, cl))*sst(1.5f, 4.f, h)*(1.f - sst(42.f, 62.f, h))*(1.f - sst(.3f, .5f, sl))*(1.f - sst(.15f, .4f, bio)); road = blockedAt(x, z) ? 1.f : 0.f; if (road > 0.f) wood = 0.f; }
    FV v = {x, fmaxf(h, -.2f), z, h < -.2f ? 0.f : dx/l, h < -.2f ? 0.f : dz/l, bio, wood, road}; fvb.push_back(v); fcj.y0 = fminf(fcj.y0, v.y); fcj.y1 = fmaxf(fcj.y1, v.y); }
  return false;
}
template <class F> static bool fcReady(int cx, int cz, bool all, F over) {
  if (!fcj.on || fcj.cx != cx || fcj.cz != cz) { fcj.on = true; fcj.cx = cx; fcj.cz = cz; fcj.st = 0; fcj.y0 = 1e9f; fcj.y1 = -1e9f; fvb.clear(); }
  while (!fcRow()) if (!all && over()) return false;
  FChunk* c = new FChunk(); c->cx = cx; c->cz = cz; c->y0 = fcj.y0; c->y1 = fcj.y1; c->vbo = bufGet(); glBindBuffer(GL_ARRAY_BUFFER, c->vbo); glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)fvb.size()*sizeof(FV), fvb.data(), GL_STATIC_DRAW); fcm[ckey(cx, cz)] = c; fcj.on = false; return true;
}
static float fcD(int i, int j) { float x0 = i*FCW, z0 = j*FCW, dx = fmaxf(fmaxf(x0 - px, 0.f), px - x0 - FCW), dz = fmaxf(fmaxf(z0 - pz, 0.f), pz - z0 - FCW); return hypotf(dx, dz); }
template <class F> static bool farStream(bool all, F over) {   // one block per call (the nearest missing one); true: something was made
  int i0 = (int)floorf((px - farR)/FCW), i1 = (int)floorf((px + farR)/FCW), j0 = (int)floorf((pz - farR)/FCW), j1 = (int)floorf((pz + farR)/FCW); bool made = false;
  for (;;) { float bd = farR; int bi = 0, bj = 0; for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) { float d = fcD(i, j); if (d < bd && !fcm.count(ckey(i, j))) { bd = d; bi = i; bj = j; } }
    if (bd >= farR) return made; if (!fcReady(bi, bj, all, over)) return true; made = true; if (!all) return true; }
}
static void farClear(bool far) { if (!far) fcj.on = false; for (auto it = fcm.begin(); it != fcm.end();) { FChunk* c = it->second; if (!far || fcD(c->cx, c->cz) > farR + 500.f) { bufPut(c->vbo); delete c; it = fcm.erase(it); } else ++it; } }
// farOn: off during a snow storm (nothing of it could be seen); farK: 1, less on the lighter quality levels (how far the rocks and trees are drawn)
static void drawFar() {   // the caller has set the program (tx 10)
  if (!farOn) return; int i0, j0; nearRect(i0, j0); uV3(U_NR, i0*80.f + 160.f, j0*80.f + 160.f, 160.f);
  if (!fIbo) { vector<unsigned short> I; for (int j = 0; j < FCN; j++) for (int i = 0; i < FCN; i++) { unsigned short a = j*FCV + i, b = a + 1, c = a + FCV + 1, d = a + FCV, t[6] = {a, b, c, a, c, d}; I.insert(I.end(), t, t + 6); }
    for (int j = 0; j < FCN; j += 2) for (int i = 0; i < FCN; i += 2) {   // the coarse version: squares of 16 units, the rim of the block keeps all its vertices, so any two blocks fit together without a gap
      auto at = [&](int x, int y) { return (unsigned short)((j + y)*FCV + i + x); }; unsigned short q[8]; int n = 0; bool rim = !i || !j || i == FCN - 2 || j == FCN - 2;
      if (!rim) { unsigned short t[6] = {at(0,0), at(2,0), at(2,2), at(0,0), at(2,2), at(0,2)}; I.insert(I.end(), t, t + 6); continue; }
      q[n++] = at(0,0); if (!j) q[n++] = at(1,0); q[n++] = at(2,0); if (i == FCN - 2) q[n++] = at(2,1); q[n++] = at(2,2); if (j == FCN - 2) q[n++] = at(1,2); q[n++] = at(0,2); if (!i) q[n++] = at(0,1);
      for (int k = 0; k < n; k++) { unsigned short t[3] = {at(1,1), q[k], q[(k + 1) % n]}; I.insert(I.end(), t, t + 3); } }
    fIbN = (int)I.size() - FCN*FCN*6; glGenBuffers(1, &fIbo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, fIbo); glBufferData(GL_ELEMENT_ARRAY_BUFFER, I.size()*2, I.data(), GL_STATIC_DRAW); }
  fvis.clear(); for (auto& kv : fcm) { FChunk* c = kv.second; float d = fcD(c->cx, c->cz); if (d < farR && inFrus(fr, c->cx*FCW, c->y0 - .5f, c->cz*FCW, (c->cx + 1)*FCW, c->y1 + .5f, (c->cz + 1)*FCW)) fvis.push_back(make_pair(d, c)); }
  if (fvis.empty()) return; sort(fvis.begin(), fvis.end());   // near to far: hidden pixels are not shaded
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, fIbo); glEnableVertexAttribArray(2); glEnable(GL_CULL_FACE); glCullFace(GL_FRONT);
  for (auto& q : fvis) { glBindBuffer(GL_ARRAY_BUFFER, q.second->vbo); glVertexAttribPointer(0, 3, GL_FLOAT, 0, sizeof(FV), (void*)0); glVertexAttribPointer(1, 3, GL_FLOAT, 0, sizeof(FV), (void*)12); glVertexAttribPointer(2, 2, GL_FLOAT, 0, sizeof(FV), (void*)24); if (gqLo || (gqSh && q.first > 320.f)) glDrawElements(GL_TRIANGLES, fIbN, GL_UNSIGNED_SHORT, (void*)(size_t)(FCN*FCN*12)); else glDrawElements(GL_TRIANGLES, FCN*FCN*6, GL_UNSIGNED_SHORT, (void*)0); }
  glCullFace(GL_BACK); glDisable(GL_CULL_FACE); glDisableVertexAttribArray(2); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs();
}
static GLuint instVbo[8] = {0, 0, 0, 0, 0, 0, 0, 0}; 
static vector<float> clInst[CLK][CLL];
static void drawCliffs(const Frus& f, int pass) {   // pass 0: the picture, 1: the shadow map, 2: the mirror picture of the sea. The caller has set the program (tx 9 or the caster program)
  if (!clOk || (dbgF & 16)) return; for (int k = 0; k < CLK; k++) for (int l = 0; l < CLL; l++) clInst[k][l].clear();
  const float FAR = pass == 1 ? 90.f : pass == 2 ? 220.f*farK : farOn ? CLR*farK : 200.f; int i0 = (int)floorf((px - FAR)/CLB), i1 = (int)floorf((px + FAR)/CLB), j0 = (int)floorf((pz - FAR)/CLB), j1 = (int)floorf((pz + FAR)/CLB); bool any = false;
  for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) {
    float bx = fmaxf(fmaxf(i*CLB - px, 0.f), px - (i + 1)*CLB), bz = fmaxf(fmaxf(j*CLB - pz, 0.f), pz - (j + 1)*CLB); if (bx*bx + bz*bz > FAR*FAR) continue;
    auto it = clm.find(ckey(i, j)); if (it == clm.end()) continue; const ClBlk& b = it->second; if (b.v.empty() || !inFrus(f, i*CLB - 14.f, b.y0, j*CLB - 14.f, (i + 1)*CLB + 14.f, b.y1, (j + 1)*CLB + 14.f)) continue;
    for (const Cliff& g : b.v) { float dx = g.x - px, dz = g.z - pz, d = sqrtf(dx*dx + dz*dz), R = g.s*1.8f; if (d > FAR || d > (gqLo ? 44.f : 62.f)*g.s) continue; if (!inFrus(f, g.x - R, g.y - g.sy*2.2f, g.z - R, g.x + R, g.y + g.sy*clBB[g.k][1], g.z + R)) continue;
      int l = d < (gqLo ? 2.5f : 7.f)*g.s ? 0 : d < (gqLo ? 10.f : 20.f)*g.s ? 1 : 2; if (pass) l = l < 1 ? 1 : l; float M[16] = {g.c*g.s, 0, -g.sn*g.s, g.bio, 0, g.sy, 0, 0, g.sn*g.s, 0, g.c*g.s, 0, g.x, g.y, g.z, 1}; vector<float>& L = clInst[g.k][l]; L.insert(L.end(), M, M + 16); any = true; } }
  { int cx = (int)floorf(px/NCS), cz = (int)floorf(pz/NCS);   // the rocks about the size of a person, from the batches of the node chunks
    for (int j = cz - 3; j <= cz + 3; j++) for (int i = cx - 3; i <= cx + 3; i++) { NChunk* c = ncFind(i, j); if (!c) continue; for (int q = 0; q < 4; q++) { const vector<float>& v = c->c[q].cm; if (v.empty()) continue; float x0 = i*64.f + (q & 1)*32.f, z0 = j*64.f + (q >> 1)*32.f;
      if (pass != 1 && !inFrus(f, x0 - 4.f, -8.f, z0 - 4.f, x0 + 36.f, 140.f, z0 + 36.f)) continue;
      for (size_t m = 0; m < v.size(); m += 17) { const float* M = &v[m]; int k = (int)M[16]; float dx = M[12] - px, dz = M[14] - pz, d = sqrtf(dx*dx + dz*dz), s = .5f*(hypotf(M[0], M[2]) + hypotf(M[8], M[10])), R = s*2.2f; if (d > 130.f || d > (gqLo ? 40.f : 70.f)*s || !inFrus(f, M[12] - R, M[13] - 2.f*M[5], M[14] - R, M[12] + R, M[13] + 2.f*M[5], M[14] + R)) continue;
        int l = d < (gqLo ? 2.5f : 7.f)*s ? 0 : d < (gqLo ? 9.f : 18.f)*s ? 1 : 2; if (pass) l = l < 1 ? 1 : l; vector<float>& L = clInst[k][l]; L.insert(L.end(), M, M + 16); any = true; } } } }
  if (!any) return; bool sh_ = pass == 1; int ui = sh_ ? U_SINST : U_INST, um = sh_ ? U_SMM : U_MM; static int off[CLK][CLL]; GLuint ib = instVbo[4 + pass];
  if (instOk) { static vector<float> all; all.clear(); for (int k = 0; k < CLK; k++) for (int l = 0; l < CLL; l++) { off[k][l] = (int)all.size()/16; all.insert(all.end(), clInst[k][l].begin(), clInst[k][l].end()); }
    glBindBuffer(GL_ARRAY_BUFFER, ib); glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)all.size()*4, all.data(), GL_STREAM_DRAW); for (int k = 0; k < 4; k++) { glEnableVertexAttribArray(2 + k); glVertexAttribDivisorANGLE(2 + k, 1); } uF(ui, 1.f); }
  glEnable(GL_CULL_FACE);
  for (int l = 0; l < CLL; l++) for (int k = 0; k < CLK; k++) { int n = (int)clInst[k][l].size()/16; if (!n) continue; const ClPart& q = CLP[k][l]; glBindBuffer(GL_ARRAY_BUFFER, q.vbo); attribs(); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, q.ibo);
    if (instOk) { glBindBuffer(GL_ARRAY_BUFFER, ib); for (int a = 0; a < 4; a++) glVertexAttribPointer(2 + a, 4, GL_FLOAT, 0, 64, (void*)(size_t)(off[k][l]*64 + a*16)); glDrawElementsInstancedANGLE(GL_TRIANGLES, q.n, GL_UNSIGNED_SHORT, 0, n); }
    else for (int m = 0; m < n; m++) { uMat(um, &clInst[k][l][m*16]); glDrawElements(GL_TRIANGLES, q.n, GL_UNSIGNED_SHORT, 0); } }
  glDisable(GL_CULL_FACE);
  if (instOk) { uF(ui, 0.f); for (int k = 0; k < 4; k++) { glVertexAttribDivisorANGLE(2 + k, 0); glDisableVertexAttribArray(2 + k); } }
  uMat(um, ID4); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs();
}
static struct { int i, j, q; bool on; ClBlk b; } clj;   // the block of rocks the streaming is working on
static void clJobOff() { clj.on = false; }
template <class F> static bool clReady(int i, int j, F over) {   // work on block (i, j) until there is no time left; true: it is there
  if (clm.count(ckey(i, j))) return true; const int n = (int)(CLB/CLS + .5f);
  if (!clj.on || clj.i != i || clj.j != j) { clj.on = true; clj.i = i; clj.j = j; clj.q = 0; clj.b.v.clear(); clj.b.y0 = 1e9f; clj.b.y1 = -1e9f; }
  while (clj.q < n*n) { if (over()) return false; Cliff c; int q = clj.q++; if (cliffCell(i*n + q % n, j*n + q/n, c)) { clj.b.v.push_back(c); clj.b.y0 = fminf(clj.b.y0, c.y - 2.2f*c.sy); clj.b.y1 = fmaxf(clj.b.y1, c.y + clBB[c.k][1]*c.sy); } }
  clm[ckey(i, j)] = clj.b; clj.on = false; return true;
}
template <class F> static bool clStream(bool all, F over) {   // find the rocks of one more block (the nearest missing one); true: something was made
  int R = (int)ceilf(CLR/CLB), ci = (int)floorf(px/CLB), cj = (int)floorf(pz/CLB); bool made = false;
  for (int r = 0; r <= R; r++) for (int j = cj - r; j <= cj + r; j++) for (int i = ci - r; i <= ci + r; i++) { if (r && j != cj - r && j != cj + r && i != ci - r && i != ci + r) continue; if (clm.count(ckey(i, j))) continue; if (all) clGet(i, j); else if (!clReady(i, j, over)) return true; if (r < 2) shDirty = true; made = true; if (!all) return true; }
  return made;
}
// ---- world nodes: generation (deterministic per chunk) ----
// Which plant (or rock) grows at a spot. Every model only grows where the terrain shader paints its own ground: grass (bio < .35), sand (.65 .. 1.2),
// snow (>= 1.6); in the colour ramps between them only dry bushes, rocks and (towards the snow) a few conifers. Nothing grows on the beach (low ground), and the cacti need a good margin of
// height above the sand strip. -1 = nothing here.
static int plantPick(float bio, float h, float stand, float q) {
  if (bio < .35f) {   // grass: oak, birch, bushes; conifers only up in the hills
    if (h < 2.8f) return -1;
    if (h > 18.f) return q < .34f ? P_SPRS : q < .58f ? P_SPRM : q < .70f ? P_BIRCHS : q < .82f ? P_OAK3 : P_BUSHH;
    if (stand > .72f) return q < .2f ? P_OAK1 : q < .31f ? P_OAK2 : q < .43f ? P_OAK3 : q < .53f ? P_BIRCHS : q < .64f ? P_BIRCHT1 : q < .74f ? P_BIRCHT2 : q < .82f ? P_BUSHT : q < .91f ? P_BUSHW : P_BUSHH;
    return q < .14f ? P_OAK1 : q < .22f ? P_OAK2 : q < .33f ? P_OAK3 : q < .43f ? P_BIRCHS : q < .52f ? P_BIRCHT1 : q < .6f ? P_BIRCHT2 : q < .72f ? P_BUSHT : q < .86f ? P_BUSHW : P_BUSHH;
  }
  if (bio < 1.6f) {   // sand: cacti, dry bushes, rocks
    if (h < 3.4f) return -1;
    if (bio < .65f) return q < .4f ? P_BUSHD : -1;   // edge between the grass and the sand
    if (bio < 1.2f) return q < .2f ? P_SAG1 : q < .4f ? P_SAG2 : q < .62f ? P_BARREL : q < .8f ? P_PEAR : q < .92f ? P_BUSHD : 1;
    return q < .22f ? P_SPRS : q < .36f ? P_SPRM : q < .5f ? P_BUSHD : q < .58f ? 1 : -1;     // ramp to the snow (the ground is half snow): sparse conifers, dry bushes, rocks
  }
  if (h < 2.8f) return -1;   // snow: only conifers (no birches), a few dry bushes, rocks
  return q < .28f ? P_SPRS : q < .58f ? P_SPRM : q < .86f ? P_SPRT : q < .94f ? P_BUSHD : 1;
}
struct NGen { NChunk* c; int cx, cz, i, oN, ci, cj, ci0, ci1, cj1; bool placed; float oX[96], oZ[96]; int oT[96]; vector<Crag> cgs; };   // a chunk that is being generated (the lattice is walked 8 points per call, so one call never takes long)
static NGen* ngp = 0;
static bool ncGen(int cx, int cz) {   // resumable: returns true when the chunk is finished and registered in nchm
  if (ngp && (ngp->cx != cx || ngp->cz != cz)) { delete ngp->c; delete ngp; ngp = 0; }   // the player went elsewhere: a half made chunk is dropped
  if (!ngp) {
    ngp = new NGen(); NGen& g = *ngp; g.cx = cx; g.cz = cz; g.i = 0; g.oN = 0; g.placed = false;
    NChunk* c = g.c = new NChunk(); c->cx = cx; c->cz = cz; c->dead = 0; c->mod = false;
    for (int k = 0; k < 4; k++) { Cell& e = c->c[k]; e.vbo[0] = e.vbo[1] = 0; e.n[0] = e.n[1] = 0; e.y0 = 0; e.y1 = 1; e.band = -1; e.dirty = true; e.built = false; }
    c->x.reserve(48); c->z.reserve(48); c->y.reserve(48); c->t.reserve(48); c->sc.reserve(48); c->rt.reserve(48); c->sn.reserve(48); c->type.reserve(48); c->hp.reserve(48); c->cell.reserve(48);
    g.ci0 = g.ci = (int)floorf((cx*64.f - 12.f)/OCS); g.ci1 = (int)floorf((cx*64.f + 76.f)/OCS); g.cj = (int)floorf((cz*64.f - 12.f)/OCS); g.cj1 = (int)floorf((cz*64.f + 76.f)/OCS);
    return false;
  }
  NGen& g = *ngp; NChunk* c = g.c;
  if (!g.placed) {
    // Ore boulders (stone / metal / sulfur) of the deposits whose lattice cells touch this chunk (3 cells per call; the plants below keep off all of them), then the boulders themselves and the crags.
    if (g.cj <= g.cj1) {
      for (int n = 0; n < 3 && g.cj <= g.cj1; n++) {
        float tx[4], tz[4]; int tt[4], m = oreCellC(g.ci, g.cj, tx, tz, tt); for (int k = 0; k < m && g.oN < 96; k++) { g.oX[g.oN] = tx[k]; g.oZ[g.oN] = tz[k]; g.oT[g.oN] = tt[k]; g.oN++; }
        if (++g.ci > g.ci1) { g.ci = g.ci0; g.cj++; } }
      return false;
    }
    int oN = g.oN; const float* oX = g.oX; const float* oZ = g.oZ; int cx = g.cx, cz = g.cz;
    for (int q = 0; q < oN; q++) {
      float x = oX[q], z = oZ[q]; if (x < cx*64.f || x >= cx*64.f + 64.f || z < cz*64.f || z >= cz*64.f + 64.f) continue;
      float yy = fminf(meshH(x, z), fminf(fminf(meshH(x + 1.1f, z), meshH(x - 1.1f, z)), fminf(meshH(x, z + 1.1f), meshH(x, z - 1.1f)))); if (cliffTopG(x, z) > yy + .3f) continue;   // (inside one of the big rocks)
      c->x.push_back(x); c->z.push_back(z); c->y.push_back(yy); c->t.push_back(0.f); c->sc.push_back(1.f); c->rt.push_back(0.f); c->sn.push_back(0.f); c->type.push_back(g.oT[q]); c->hp.push_back(nodeHp(g.oT[q]));
      c->cell.push_back((signed char)((x - cx*64.f >= 32.f ? 1 : 0) + (z - cz*64.f >= 32.f ? 2 : 0)));
    }
    { SLOW_BEGIN cragsIn(cx*64.f - 4.f, cz*64.f - 4.f, cx*64.f + 68.f, cz*64.f + 68.f, g.cgs); SLOW_END("chunk crags") }
    g.placed = true; return false;
  }
  int oN = g.oN; const float* oX = g.oX; const float* oZ = g.oZ; vector<Crag>& cgs = g.cgs;
  // Deterministic jittered lattice: low-frequency noise makes forests, groves and clearings.
  SLOW_BEGIN
  int i1 = min(64, g.i + 8);
  for (int i = g.i; i < i1; i++) {
    int gx = i % 8, gz = i / 8;
    float x = cx*64.f + (gx + .12f + .76f*vn(cx*29 + gx*7, cz*37 + gz))*8.f;
    float z = cz*64.f + (gz + .12f + .76f*vn(cx*41 + gx*11, cz*23 + gz*5))*8.f;
    float sl, h = meshH(x, z, &sl), r = vn(cx*13 + i*3, cz*7 + i), bio = biomeAt(x, z);
    float stand = pn(x*.018f + 31.f, z*.018f - 17.f), clearing = pn(x*.055f - 8.f, z*.055f + 12.f);
    if (hypotf(x - spX, z - spZ) < 6.f || h < .8f || h > 62.f || sl > .42f || blockedAt(x, z)) continue;
    { bool nearOre = false; for (int q = 0; q < oN; q++) { float dx = x - oX[q], dz = z - oZ[q]; if (dx*dx + dz*dz < 14.4f) { nearOre = true; break; } } if (nearOre) continue; }
    { bool nearCrag = false; for (size_t q = 0; q < cgs.size(); q++) { float dx = x - cgs[q].x, dz = z - cgs[q].z, rr = fmaxf(cgs[q].rx, cgs[q].rz)*1.1f + .7f; if (dx*dx + dz*dz < rr*rr) { nearCrag = true; break; } } if (nearCrag) continue; }
    float chance = .18f + .68f*stand; if (clearing > .72f) chance *= .16f;
    if (r > chance) continue;
    int ty = plantPick(bio, h, stand, vn(cx*53 + i*17, cz*31 + i*5)); if (ty < 0) continue; if (cliffTopG(x, z) > h + .1f || cliffTopG(x + .8f, z) > h + 1.f || cliffTopG(x - .8f, z) > h + 1.f || cliffTopG(x, z + .8f) > h + 1.f || cliffTopG(x, z - .8f) > h + 1.f) continue;
    bool pl = ty >= 20; float q2 = vn(cx*7 + i*19, cz*61 + i*3), sc = pl ? .78f + .4f*q2 : 1.f, rot = vn(cx*3 + i*23, cz*5 + i*11)*6.2832f, snow = pl ? sst(.6f, .9f, bioW(x, z)) : 0.f;
    float rad = pl ? fminf(1.2f, fmaxf(.5f, SPC[ty - 20].rad*sc)) : 1.7f;
    float yy = fminf(h, fminf(fminf(meshH(x + rad, z), meshH(x - rad, z)), fminf(meshH(x, z + rad), meshH(x, z - rad))));   // sink into slopes, never float
    c->x.push_back(x); c->z.push_back(z); c->y.push_back(yy); c->t.push_back(0.f); c->sc.push_back(sc); c->rt.push_back(rot); c->sn.push_back(snow); c->type.push_back(ty); c->hp.push_back(nodeHp(ty));
    c->cell.push_back((signed char)((x - cx*64.f >= 32.f ? 1 : 0) + (z - cz*64.f >= 32.f ? 2 : 0)));
  }
  SLOW_END("chunk lattice 8")
  g.i = i1; if (i1 < 64) return false;
  c->n = (int)c->x.size(); nchm[ckey(cx, cz)] = c; delete ngp; ngp = 0; return true;
}
// ---- 32x32 static batches of nodes (and beach pebbles): baked once per detail level, redrawn only when something changes ----
static int bandFor(float d2, int cur) {   // 0 full detail | 1 medium | 2 low | 3 low without bushes; hysteresis keeps cells from flip-flopping
  static const float T[3] = {1400.f, 4200.f, 7000.f}; int b = 0; while (b < 3 && d2 >= T[b]) b++;
  if (cur >= 0 && b != cur) { float lo = cur > 0 ? T[cur - 1] : -1e9f, hi = cur < 3 ? T[cur] : 1e30f; if (d2 > lo*.88f && d2 < hi*1.12f) return cur; }
  return b;
}
static float cellD2(int cx, int cz, int k) {
  float x0 = cx*64.f + (k & 1)*32.f, z0 = cz*64.f + (k >> 1)*32.f, dx = fmaxf(fmaxf(x0 - px, 0.f), px - (x0 + 32.f)), dz = fmaxf(fmaxf(z0 - pz, 0.f), pz - (z0 + 32.f)); return dx*dx + dz*dz;
}
static void cellFree(Cell& e) { bufPut(e.vbo[0]); bufPut(e.vbo[1]); e.vbo[0] = e.vbo[1] = 0; e.n[0] = e.n[1] = 0; e.built = false; e.band = -1; e.dirty = true; e.cm.clear(); }
static void cragInst(const Crag& g, vector<float>& o) {   // its instances: a matrix and the number of the shape
  float bio = biomeV(g.x, g.z); cragParts(g, [&](int k, float x, float z, float X, float Y, float Z, float c, float s) { float M[17] = {c*X, 0, -s*X, bio, 0, Y, 0, 0, s*Z, 0, c*Z, 0, x, g.y, z, 1, (float)k}; o.insert(o.end(), M, M + 17); });
}
static void cellBuild(NChunk* c, int k, int band) {
  Cell& e = c->c[k]; vb.clear(); e.cm.clear(); int lod = band > 2 ? 2 : band;
  for (int i = 0; i < c->n; i++) {
    if (c->cell[i] != k || c->hp[i] <= 0) continue;
    int ty = c->type[i]; if (ty != 1 && ty != 5 && ty != 6) continue;   // plants are not baked: they are drawn instanced from their models
    float nx = c->x[i], ny = c->y[i], nz = c->z[i];
    ndBake(nx, ny, nz, ty, c->hp[i], biomeAt(nx, nz) > 1.3f, lod);
  }
  { static vector<Crag> cg; cg.clear(); float x0 = c->cx*64.f + (k & 1)*32.f, z0 = c->cz*64.f + (k >> 1)*32.f; cragsIn(x0, z0, x0 + 32.f, z0 + 32.f, cg, band < 2);
    for (size_t q = 0; q < cg.size(); q++) { const Crag& g = cg[q]; if (band >= 2 && g.r < 2.2f) continue; if (instOk && g.r > .55f) cragInst(g, e.cm); else cragBake(g, g.solid && band < 2 ? 1 : 0); } }
  if (band == 0) {   // stones on the beach
    int tx0 = (int)floorf((c->cx*64.f + (k & 1)*32.f)/2), tz0 = (int)floorf((c->cz*64.f + (k >> 1)*32.f)/2);
    for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) {
      int gx = tx0 + i, gz = tz0 + j; if (vn(gx*5+3, gz*7+1) < .955f) continue;
      float x = (gx + vn(gx, gz+2))*2, z = (gz + vn(gz+5, gx))*2, h = meshH(x, z);
      if (h < -.3f || h > 1.4f) continue;
      float s = .1f + .2f*vn(gx+9, gz); blob(x, h - .03f, z, s, s*.55f, s*.8f, gx^gz, 3, .3f, 0);
    }
  }
  float y0 = 1e9f, y1 = -1e9f;
  for (size_t i = 0; i < vb.size(); i++) { y0 = fminf(y0, vb[i].y); y1 = fmaxf(y1, vb[i].y); }
  e.n[0] = (int)vb.size(); e.n[1] = 0; if (e.n[0]) { if (!e.vbo[0]) e.vbo[0] = bufGet(); bufUp(e.vbo[0], vb.data(), e.n[0]); }
  e.y0 = vb.empty() ? 0.f : y0; e.y1 = vb.empty() ? 1.f : y1; e.band = (signed char)band; e.dirty = false; e.built = true; vb.clear();
  if (cellD2(c->cx, c->cz, k) < 4900.f) shDirty = true;   // changed geometry near the player: refresh the shadow map
}
// ---- occlusion culling (horizon test): a distant cell that is completely hidden behind a ridge of the terrain is not drawn ----
static bool terrainHmin(float x, float z, float& h) {   // lowest corner height of the cached lattice cell under (x,z); false if that block is not loaded (nothing is ever built here)
  int gx = (int)floorf(x/TCS), gz = (int)floorf(z/TCS); auto it = tcm.find(ckey(gx >> TCB, gz >> TCB)); if (it == tcm.end()) return false;
  const float* H = it->second->h + (gz & TCM)*TCV + (gx & TCM); h = fminf(fminf(H[0], H[1]), fminf(H[TCV], H[TCV + 1])); return true;
}
static bool cellOccluded(float x0, float z0, float ytop) {   // conservative: all 9 view rays to the top of the cell must be blocked by terrain with a 1 unit margin
  float ex = px, ey = py + 1.7f, ez = pz;
  for (int k = 0; k < 9; k++) {
    float tx = x0 + (k % 3)*16.f, tz = z0 + (k/3)*16.f, ty = ytop + .5f; bool blocked = false;
    for (int s = 1; s <= 7 && !blocked; s++) { float t = s/8.f, x = ex + (tx - ex)*t, z = ez + (tz - ez)*t, h; if (terrainHmin(x, z, h) && h > ey + (ty - ey)*t + 1.f) blocked = true; }
    if (!blocked) return false;
  }
  return true;
}
static void drawCells(const Frus& f, int pass, bool shadow) {   // pass 0 opaque, 1 alpha-tested
  int cx = (int)floorf(px/NCS), cz = (int)floorf(pz/NCS);
  for (int j = cz - 3; j <= cz + 3; j++) for (int i = cx - 3; i <= cx + 3; i++) {
    NChunk* c = ncFind(i, j); if (!c) continue;
    for (int k = 0; k < 4; k++) { Cell& e = c->c[k]; if (!e.built || !e.n[pass]) continue;
      float x0 = i*64.f + (k & 1)*32.f, z0 = j*64.f + (k >> 1)*32.f; if (!shadow && cellD2(i, j, k) > 16900.f) continue;
      if (!inFrus(f, x0 - 5.f, e.y0 - .2f, z0 - 5.f, x0 + 37.f, e.y1 + .2f, z0 + 37.f)) continue;
      if (!shadow && cellD2(i, j, k) > 3600.f && cellOccluded(x0, z0, e.y1)) {
        pC[3]++;
        continue; }
      bufDraw(e.vbo[pass], e.n[pass]); }
  }
}
// ---- platform props (static) ----
struct PlatMesh { unsigned vbo; int n; }; static vector<PlatMesh> pmesh;
static void polySigns() {   // the training ground: a white line across the yard at every distance and a board with the number of metres, the bigger the further
  static const int D[4] = {10, 20, 30, 50}, SEG[10] = {0x77, 0x24, 0x5d, 0x6d, 0x2e, 0x6b, 0x7b, 0x25, 0x7f, 0x6f};   // the bars of a digit: 1 top, 2 upper left, 4 upper right, 8 middle, 16 lower left, 32 lower right, 64 bottom
  auto line = [](float x0, float x1, float z, float w, float r, float g, float b) { const float y = PLH + .016f; float P[6][2] = {{x0, z - w}, {x0, z + w}, {x1, z + w}, {x0, z - w}, {x1, z + w}, {x1, z - w}}; for (auto& q : P) vb.push_back({q[0], y, q[1], r, g, b}); };   // paint on the ground: no sides
  line(1.f - PLHX, PLHX - 1.f, PLZ0 - .4f, .09f, .9f, .74f, .12f);
  for (int d : D) { float z = PLZ0 - d, x = 1.9f - PLHX, h = .34f + .021f*d, w = h*.56f, t = h*.17f, bw = h*1.9f, y0 = PLH + 1.05f, by = y0 + h*.25f; line(1.f - PLHX, PLHX - 1.f, z, .06f, .9f, .9f, .87f);
    for (int k = -1; k <= 1; k += 2) box(x + k*bw*.36f, PLH, z - .07f, .09f, y0 - PLH + h*1.4f, .07f, .3f, .22f, .15f); box(x, y0, z, bw, h*1.5f, .07f, .82f, .8f, .74f);
    for (int k = 0; k < 2; k++) { int n = SEG[k ? d % 10 : d/10]; float cx = x + (k ? 1.f : -1.f)*h*.42f, f = z + .05f; auto bar = [&](float ox, float oy, float bwd, float bh) { box(cx + ox, by + oy, f, bwd, bh, .03f, .1f, .1f, .1f); };
      if (n & 1) bar(0.f, h - t, w, t); if (n & 8) bar(0.f, (h - t)*.5f, w, t); if (n & 64) bar(0.f, 0.f, w, t); if (n & 2) bar(-(w - t)*.5f, h*.5f, t, h*.5f); if (n & 4) bar((w - t)*.5f, h*.5f, t, h*.5f); if (n & 16) bar(-(w - t)*.5f, 0.f, t, h*.5f); if (n & 32) bar((w - t)*.5f, 0.f, t, h*.5f); } }
}
static void platBuild(size_t i) {   // placeholder monument: a pole with a flag and four corner bollards
  const Plat& p = plats[i]; float c = cosf(p.yaw), s = sinf(p.yaw); vb.clear();
  if (POLY) polySigns(); else
  { box(p.x, p.h, p.z, .5f, 7.f, .5f, .36f, .37f, .4f); box(p.x + .8f, p.h + 5.6f, p.z, 1.6f, .95f, .08f, .86f, .22f, .16f); }
  if (!POLY) for (int k = 0; k < 4; k++) { float lx = (k & 1 ? 1.f : -1.f)*(p.hx - 1.2f), lz = (k & 2 ? 1.f : -1.f)*(p.hz - 1.2f); box(p.x + lx*c + lz*s, p.h, p.z - lx*s + lz*c, .6f, 1.1f, .6f, .9f, .74f, .12f); }
  pmesh[i].vbo = bufGet(); pmesh[i].n = (int)vb.size(); bufUp(pmesh[i].vbo, vb.data(), pmesh[i].n); vb.clear();
}
static void restoreModelTex();   // defined with the plants
static void grassStale();   // defined with the grass
static void monLoadStep() {   // every frame: take over a few buffers / textures of a monument model that index.html has finished parsing (no long hitch)
  for (int k = 0; k < NMON + NPROP; k++) {
    MonM& m = MO[k]; if (m.ok || !monRdy(k)) continue;
    if (m.stage == 0) {
      int nb = monCnt(k, 0), ns = monCnt(k, 1), nt = monCnt(k, 2), nbx = monCnt(k, 3), ncy = monCnt(k, 4);
      m.b.assign(nb, MonBuf{0, 0, 0, 0, false, false, false}); m.sh.assign(ns, MonSh{0, 0, 0, {0, 0, 0, 0, 0, 0}}); m.tex.assign(nt, 0);
      m.box.resize(nbx); if (nbx) monArr(k, 3, m.box.data()); m.cyl.resize(ncy); if (ncy) monArr(k, 4, m.cyl.data());
      m.loot.resize(monCnt(k, 5)); if (!m.loot.empty()) monArr(k, 5, m.loot.data()); m.lad.resize(monCnt(k, 6)); if (!m.lad.empty()) monArr(k, 6, m.lad.data());
      m.floor.resize(monCnt(k, 7)); if (!m.floor.empty()) monArr(k, 7, m.floor.data());
      m.ug.resize(monCnt(k, 8)); if (!m.ug.empty()) monArr(k, 8, m.ug.data());
      m.own = m.box.size(); for (size_t i = 0; i + 4 < m.loot.size(); i += 5) {   // the crates and recyclers are solid too
        int t = min(NPROP - 1, max(0, (int)m.loot[i]));
        float b[7] = {m.loot[i+1], m.loot[i+2] + PROPH[t][1], m.loot[i+3], PROPH[t][0], PROPH[t][1], PROPH[t][2], m.loot[i+4]}; m.box.insert(m.box.end(), b, b + 7);
      }
      float bb[6]; for (int i = 0; i < 6; i++) bb[i] = monBB(k, i);
      m.R = hypotf(fmaxf(fabsf(bb[0]), fabsf(bb[3])), fmaxf(fabsf(bb[2]), fabsf(bb[5]))) + 1.f; m.y0 = bb[1]; m.y1 = bb[4];
      if (m.ug.size() >= 10) { m.y0 = fminf(m.y0, m.ug[8] - .5f); m.R = fmaxf(m.R, hypotf(fmaxf(fabsf(m.ug[4]), fabsf(m.ug[5])), fmaxf(fabsf(m.ug[6]), fabsf(m.ug[7]))) + 1.f); }
      glGenTextures(nt, m.tex.data()); m.stage = 1; m.next = 0; continue;
    }
    int nb = (int)m.b.size(), ns = (int)m.sh.size(), nt = (int)m.tex.size(), total = nb + ns + nt, left = 3;   // 3 items per frame
    while (left > 0 && m.next < total) {
      int i = m.next++; left--;
      if (i < nt) { glActiveTexture(GL_TEXTURE0); monTexUp(m.tex[i], k, i); glBindTexture(GL_TEXTURE_2D, 0); continue; }
      bool shd = i >= nt + nb; int j = shd ? i - nt - nb : i - nt, nv = monN(k, j, shd, 0), ni = monN(k, j, shd, 1);
      vector<float> v((size_t)nv*6); vector<unsigned short> ix(ni); monV(k, j, shd, v.data()); monI(k, j, shd, ix.data());
      GLuint vb, ib; glGenBuffers(1, &vb); glGenBuffers(1, &ib);
      glBindBuffer(GL_ARRAY_BUFFER, vb); glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)v.size()*4, v.data(), GL_STATIC_DRAW);
      glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ib); glBufferData(GL_ELEMENT_ARRAY_BUFFER, ni*2, ix.data(), GL_STATIC_DRAW);
      if (shd) { m.sh[j] = MonSh{vb, ib, ni, {0, 0, 0, 0, 0, 0}}; for (int q = 0; q < 6; q++) m.sh[j].b[q] = monShB(k, j, q); } else { int fl = monMat(k, j, 1); m.b[j] = MonBuf{vb, ib, ni, monMat(k, j, 0), (fl & 1) != 0, (fl & 2) != 0, (fl & 4) != 0}; }
    }
    glBindBuffer(GL_ARRAY_BUFFER, streamVbo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); attribs();
    if (m.next >= total) { monFree(k); m.ok = true; if (!m.floor.empty()) grassStale(); }   // grass that was made before the floor was known is made again
  }
}
static void monDraw(const Plat& p, bool shadow, const Frus& f) {   // one monument model at its platform; the shadow pass takes the merged opaque outside, the main pass one draw per material (texture)
  MonM& m = MO[p.mon - 1]; if (!m.ok) return;
  float c = cosf(p.yaw), s = sinf(p.yaw), M[16] = {c, 0, -s, 0,  0, 1, 0, 0,  s, 0, c, 0,  p.x, p.h, p.z, 1}; int um = shadow ? U_SMM : U_MM, v0 = curV;
  uMat(um, M);
  if (shadow) for (const MonSh& q : m.sh) {   // only the pieces that reach into this tile of the shadow map
    float lx = (q.b[0] + q.b[3])*.5f, lz = (q.b[2] + q.b[5])*.5f, hx = (q.b[3] - q.b[0])*.5f, hz = (q.b[5] - q.b[2])*.5f;
    float wx = p.x + lx*c + lz*s, wz = p.z - lx*s + lz*c, ex = fabsf(c)*hx + fabsf(s)*hz, ez = fabsf(s)*hx + fabsf(c)*hz;
    if (!inFrus(f, wx - ex, p.h + q.b[1], wz - ez, wx + ex, p.h + q.b[4], wz + ez)) continue;
    glBindBuffer(GL_ARRAY_BUFFER, q.vbo); attribs(); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, q.ibo); glDrawElements(GL_TRIANGLES, q.n, GL_UNSIGNED_SHORT, 0); }
  else {
    float dx = p.x - px, dz = p.z - pz; bool near = dx*dx + dz*dz < 3600.f;   // the inside (machines, shelves, crates) only within 60 m
    bool seeDeep = false;   // the tunnel only when the player is in it or close to its opening
    if (m.ug.size() >= 10) { float hx = (m.ug[0] + m.ug[1])*.5f, hz = (m.ug[2] + m.ug[3])*.5f, wx = p.x + hx*c + hz*s - px, wz = p.z - hx*s + hz*c - pz;
      seeDeep = (ugP >= 0 && plats[ugP].x == p.x && plats[ugP].z == p.z) || wx*wx + wz*wz < 900.f; }
    glActiveTexture(GL_TEXTURE2);
    for (int pass = 0; pass < 3; pass++) {   // the opaque outside first, then the inside (its pixels behind the walls are rejected by the depth test), then the alpha-tested pieces (signs, mesh)
      if (pass == 2) useV(V_LEAF);
      for (const MonBuf& q : m.b) { if (q.cut != (pass == 2) || (!q.cut && q.inn != (pass == 1)) || (q.inn && !near) || (q.deep && !seeDeep)) continue;
        glBindTexture(GL_TEXTURE_2D, m.tex[q.tex]); glBindBuffer(GL_ARRAY_BUFFER, q.vbo); attribs(); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, q.ibo); glDrawElements(GL_TRIANGLES, q.n, GL_UNSIGNED_SHORT, 0); }
    }
    useV(v0);
  }
  float lim = shadow ? 25.f : 60.f;   // the loot: separate models at their places
  for (size_t k = 0; k + 4 < m.loot.size(); k += 5) {
    int t = (int)m.loot[k]; if (t < 0 || t >= NPROP || !MO[NMON + t].ok || crHid((size_t)(&p - plats.data()), k/5)) continue; const MonM& o = MO[NMON + t];
    float lx = m.loot[k+1], lz = m.loot[k+3], wx = p.x + lx*c + lz*s, wy = p.h + m.loot[k+2], wz = p.z - lx*s + lz*c; if ((wx - px)*(wx - px) + (wz - pz)*(wz - pz) > lim*lim) continue;
    float a = p.yaw + m.loot[k+4]*DEG2RAD, ca = cosf(a), sa = sinf(a), L[16] = {ca, 0, -sa, 0,  0, 1, 0, 0,  sa, 0, ca, 0,  wx, wy, wz, 1}; uMat(um, L);
    for (const MonBuf& q : o.b) { if (!shadow) glBindTexture(GL_TEXTURE_2D, o.tex[q.tex]); glBindBuffer(GL_ARRAY_BUFFER, q.vbo); attribs(); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, q.ibo); glDrawElements(GL_TRIANGLES, q.n, GL_UNSIGNED_SHORT, 0); }
  }
  if (!shadow) restoreModelTex();
  uMat(um, ID4); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs();
}
static void drawPlats(const Frus& f, bool shadow) {
  for (size_t i = 0; i < plats.size(); i++) { const Plat& p = plats[i]; float dx = p.x - px, dz = p.z - pz;
    if (p.mon) { if (dbgF & 256) continue; float R = MO[p.mon - 1].R, far = fminf(330.f, farR) + R; if (!shadow && dx*dx + dz*dz > far*far) continue;
      if (!inFrus(f, p.x - R, p.h + MO[p.mon - 1].y0, p.z - R, p.x + R, p.h + MO[p.mon - 1].y1, p.z + R)) continue;
      monDraw(p, shadow, f); continue; }
    if (!shadow && dx*dx + dz*dz > 90000.f) continue;
    float R = POLY ? PLHZ : 16.f; if (!inFrus(f, p.x - R, p.h - 1.f, p.z - R, p.x + R, p.h + 8.f, p.z + R)) continue;
    if (!pmesh[i].n) platBuild(i); bufDraw(pmesh[i].vbo, pmesh[i].n); }
}
// ---- grass: 16x16 tile static batches, the wind is animated in the vertex shader (tips carry +2 in the red channel) ----
static const int GCN = 16;
struct GChunk { int cx, cz; unsigned vbo; int n; signed char lod; float y0, y1; };
static unordered_map<long long, GChunk*> gcm;
static struct GJob { bool on = false; int cx, cz, lod, gx; vector<V> v; } gjob;   // the grass block that is being made: a few rows of it in every frame
static void grassStale() { gjob.on = false; for (auto& kv : gcm) kv.second->lod = -1; }   // every grass block is made again (over the next frames)
// ---- asphalt cracks: the SAME function runs in the terrain shader (dark lines) and here (tufts of grass grow out of the cracks) ----
static inline float fr1(float x) { return x - floorf(x); }
static float hs2(float px, float pz) {   // = h() of the shader
  float qx = fr1(px*.1031f), qy = fr1(pz*.1031f), qz = fr1(px*.1031f), d = qx*(qy + 33.33f) + qy*(qz + 33.33f) + qz*(qx + 33.33f);
  qx += d; qy += d; qz += d; return fr1((qx + qy)*qz);
}
static float ns2(float x, float z) {   // = n() of the shader
  float ix = floorf(x), iz = floorf(z), fx = x - ix, fz = z - iz; fx = fx*fx*fx*(fx*(fx*6.f - 15.f) + 10.f); fz = fz*fz*fz*(fz*(fz*6.f - 15.f) + 10.f);
  float a = hs2(ix, iz), b = hs2(ix + 1.f, iz), c = hs2(ix, iz + 1.f), d = hs2(ix + 1.f, iz + 1.f);
  return (a + (b - a)*fx) + ((c + (d - c)*fx) - (a + (b - a)*fx))*fz;
}
static float wkE(float x, float z) {   // F2 - F1 of the shader's wk(): 0 on the borders between the Worley cells
  float ix = floorf(x), iz = floorf(z), fx = x - ix, fz = z - iz, f1 = 9.f, f2 = 9.f;
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { float cx = ix + i, cz = iz + j, rx = i + .12f + .76f*hs2(cx, cz) - fx, rz = j + .12f + .76f*hs2(cx + 17.3f, cz + 5.1f) - fz, dd = rx*rx + rz*rz;
    if (dd < f1) { f2 = f1; f1 = dd; } else if (dd < f2) f2 = dd; }
  return sqrtf(f2) - sqrtf(f1);
}
static float crackAt(float x, float z) {   // 0..1, 1 = in the middle of a crack (same as ck() of the shader)
  { float wx = ns2(x*5.3f + 3.f, z*5.3f + 8.f)*.2f - .1f, wz = ns2(x*4.7f + 9.f, z*4.7f + 2.f)*.2f - .1f; x += wx; z += wz; }
  float e1 = wkE(x*.55f, z*.55f)/.55f, e2 = wkE(x*.15f + 7.f, z*.15f + 3.f)/.15f, m1 = sst(.3f, .52f, ns2(x*.17f + 2.f, z*.17f + 9.f)), m2 = sst(.22f, .45f, ns2(x*.09f + 31.f, z*.09f + 4.f));
  float w1 = .014f + .03f*ns2(x*3.1f + 5.f, z*3.1f + 1.f), w2 = .02f + .035f*ns2(x*1.7f + 2.f, z*1.7f + 6.f);
  return fmaxf((1.f - sst(0.f, w1*2.f, e1))*m1, (1.f - sst(0.f, w2*2.f, e2))*m2);
}
static float holeAt(float x, float z, float rc) {   // > 0 where the asphalt is broken away (same as hlf() of the shader): dirt and grass show through
  float a = ns2(x*.23f + 41.f, z*.23f + 7.f)*.55f + ns2(x*.71f + 3.f, z*.71f + 19.f)*.3f + ns2(x*2.3f + 8.f, z*2.3f + 2.f)*.15f + (ns2(x*5.7f + 13.f, z*5.7f + 3.f) - .5f)*.1f;
  return a - (.64f - .1f*(1.f - sst(.5f, .93f, rc)));
}
static inline void roadT(float x, float z, int& t0, int& t1, int& t2) {   // road / trail / platform coverage (0..255) of the mask around the player
  int i = (int)floorf((x - rox)/(RWS/RWN)), j = (int)floorf((z - roz)/(RWS/RWN)); if (i < 0 || j < 0 || i >= RWN || j >= RWN) { t0 = t1 = t2 = 0; return; }
  const unsigned char* t = rbuf + (j*RWN + i)*4; t0 = t[0]; t1 = t[1]; t2 = t[2];
}
// One blade of grass: a thin tapered leaf that bends over (base quad + drooping tip). The wind sways the middle a little and the tip a lot (red channel +2 / +4 flags it in the vertex shader).
struct GCol { float br, bg, bb, mr, mg, mb, tr, tg, tb; };
static void gblade(float x, float y, float z, float a, float H, float W, float lean, const GCol& c, float k, bool fl = false) {
  float dx = cosf(a), dz = sinf(a), ax = -dz*W, az = dx*W, mx = x + dx*lean*.3f, mz = z + dz*lean*.3f, my = y + H*.5f, tx = x + dx*lean, tz = z + dz*lean, ty = y + H*(1.f - .12f*fminf(lean/H, 1.f));
  float mr = (c.mr)*k, mg = c.mg*k, mb = c.mb*k;
  tv(x - ax, y, z - az, c.br*k, c.bg*k, c.bb*k); tv(x + ax, y, z + az, c.br*k, c.bg*k, c.bb*k); tv(mx + ax*.6f, my, mz + az*.6f, mr + 2.f, mg, mb);
  tv(x - ax, y, z - az, c.br*k, c.bg*k, c.bb*k); tv(mx + ax*.6f, my, mz + az*.6f, mr + 2.f, mg, mb); tv(mx - ax*.6f, my, mz - az*.6f, mr + 2.f, mg, mb);
  tv(mx - ax*.6f, my, mz - az*.6f, mr + 2.f, mg, mb); tv(mx + ax*.6f, my, mz + az*.6f, mr + 2.f, mg, mb); tv(tx, ty, tz, c.tr*k + 4.f, c.tg*k, c.tb*k);
  if (fl) {   // a flower on the tip (the island project): two small crossed petal triangles, orange - yellow - cream; they sway with the tip (red channel +4)
    float px_ = dx*.022f, pz_ = dz*.022f, qx_ = -dz*.022f, qz_ = dx*.022f, up = .042f;   // the size of the project (.044 wide, .042 high)
    tv(tx - px_, ty, tz - pz_, 5.f, .65f, .11f); tv(tx + px_, ty, tz + pz_, 5.f, .85f, .29f); tv(tx + qx_*.4f, ty + up, tz + qz_*.4f, 5.f, 1.f, .81f);
    tv(tx - qx_, ty, tz - qz_, 5.f, .65f, .11f); tv(tx + qx_, ty, tz + qz_, 5.f, .85f, .29f); tv(tx - px_*.4f, ty + up, tz - pz_*.4f, 5.f, 1.f, .81f);
  }
}
static void gblade1(float x, float y, float z, float a, float H, float W, float lean, const GCol& c, float k) {   // far blades: one leaf triangle
  float dx = cosf(a), dz = sinf(a), ax = -dz*W, az = dx*W;
  tv(x - ax, y, z - az, c.br*k, c.bg*k, c.bb*k); tv(x + ax, y, z + az, c.br*k, c.bg*k, c.bb*k); tv(x + dx*lean, y + H*(1.f - .1f*fminf(lean/H, 1.f)), z + dz*lean, c.tr*k + 4.f, c.tg*k, c.tb*k);
}
static float ghs(float px, float py) {   // the hash and the value noise of the terrain shader (h, n), the same arithmetic: the bare earth of the ground shader can be found from the CPU
  float qx = fr1(px*.1031f), qy = fr1(py*.1031f), qz = qx, d = qx*(qy + 33.33f) + qy*(qz + 33.33f) + qz*(qx + 33.33f); qx += d; qy += d; qz += d; return fr1((qx + qy)*qz);
}
static float gns(float x, float y) { float ix = floorf(x), iy = floorf(y), fx = x - ix, fy = y - iy; fx = fx*fx*fx*(fx*(fx*6.f - 15.f) + 10.f); fy = fy*fy*fy*(fy*(fy*6.f - 15.f) + 10.f);
  float a = ghs(ix, iy), b = ghs(ix + 1, iy), c = ghs(ix, iy + 1), d = ghs(ix + 1, iy + 1); return (a + (b - a)*fx) + ((c + (d - c)*fx) - (a + (b - a)*fx))*fy; }
static float soilAt(float x, float z, float slope) {   // how much brown earth the ground shader shows here (its "so"): 0 grass .. 1 bare earth
  float sl = 1.f - 1.f/sqrtf(1.f + slope*slope), fine = gns(x*3.f, z*3.f)*.5f + .25f, v = gns(x*.1f + 9.f, z*.1f + 2.f) + (fine - .5f)*.3f + sl*1.2f;
  return sst(.52f, .7f, v);
}
static void grassAt(float x, float z) {   // a foundation was put there or taken away: the grass round it is made again (the old one stays until the new one is ready)
  const float R = 2.4f; for (int j = (int)floorf((z - R)/GCN); j <= (int)floorf((z + R)/GCN); j++) for (int i = (int)floorf((x - R)/GCN); i <= (int)floorf((x + R)/GCN); i++) { auto it = gcm.find(ckey(i, j)); if (it != gcm.end()) it->second->lod = -1; if (gjob.on && gjob.cx == i && gjob.cz == j) gjob.on = false; }
}
static void grassRow(int gx, int cz, int lod) {   // static LOD batches: close up thin bent blades in clumps, farther away clumps of single leaf triangles. Lawn in the green land, dry straw in the desert, a few frozen tufts in the snow
  bool many = gqGr > 1; static vector<int> fl; pcNear(gx + .5f, (cz + .5f)*GCN, GCN*.5f + 2.6f, fl); { size_t k = 0; for (int i : fl) if (isFloorK(pcs[i].type) && fabsf(pcs[i].x - gx - .5f) < 3.2f) fl[k++] = i; fl.resize(k); }   // the foundations over this row: nothing grows under them
  auto under = [&](float x, float z) { for (int i : fl) if (onFloorPc(pcs[i], x, z, .12f)) return true; return false; };
  for (int gz = cz*GCN; gz < cz*GCN + GCN; gz++) {
    float density = vn(gx*3+1, gz*5+2);
    float x = gx + .12f + .76f*vn(gx, gz), z = gz + .12f + .76f*vn(gz+7, gx);
    float sl, h = meshH(x, z, &sl); if (h < 1.5f || sl > .48f) continue;
    float bio = biomeAt(x, z), dry = bio > 1.3f ? 0.f : sst(.22f, .55f, bio), ice = bio > 1.3f ? 1.f : 0.f; if (dry + ice > 0.f && vn(gx*41 + 9, gz*43 + 5) < (ice > 0.f ? (many ? .84f : .92f) : dry*(many ? .58f : .74f))) continue;
    int t0, t1, t2; roadT(x, z, t0, t1, t2); float rc = t0/255.f;
    if (t1 > 40 || t2 > 6) continue;   // trails and platforms stay bare
    if (rc > .5f && holeAt(x, z, rc) < .02f) {   // intact asphalt: only a few tufts that grow out of the cracks (where it is broken away the lawn code below grows grass in the dirt)
      for (int s = 0; s < 4; s++) {
        float sx = gx + (s & 1)*.5f + .5f*(.15f + .7f*vn(gx*5 + s, gz*3 + 7)), sz = gz + (s >> 1)*.5f + .5f*(.15f + .7f*vn(gz*5 + s, gx*3 + 9)); int u0, u1, u2; roadT(sx, sz, u0, u1, u2);
        if (u0 < 150 || u1 > 40 || u2 > 6 || crackAt(sx, sz) < .6f || vn(gx*13 + s*3, gz*17 + 5) > (lod == 0 ? .7f : .45f)) continue;
        float hy = meshH(sx, sz), ht = .1f + .24f*vn(gx*3 + s, gz*7 + 2); const GCol cc = {.12f, .17f, .055f, .23f, .31f, .09f, .45f, .5f, .18f};
        int nbk = lod == 0 ? 6 : 3; for (int q = 0; q < nbk; q++) { float a = vn(gx*11 + s*5 + q, gz*7 + q*3)*6.2832f, r = .05f*vn(gx + q, gz*5 + s), w = .012f + .01f*vn(gx*2 + q, gz + s*3);
          float k = .85f + .3f*vn(gx*5 + q, gz*3 + s); float bx = sx + cosf(a)*r, bz = sz + sinf(a)*r, bh = ht*(.6f + .8f*vn(gx*9 + q, gz*13 + s));
          if (lod == 0) gblade(bx, hy, bz, a + 1.f, bh, w, bh*.45f, cc, k); else gblade1(bx, hy, bz, a + 1.f, bh, w*1.8f, bh*.4f, cc, k); }
      }
      continue;
    }
    if (rc > .02f && rc <= .5f) { float e = 1.f - rc*2.f; if (vn(gx*7 + 3, gz*11 + 1) > .9f*e*e) continue; }   // gravel shoulder: weeds, fewer towards the asphalt
    if (density < (lod == 0 ? .1f : .2f)) continue;
    float so = dry + ice < .5f ? soilAt(x, z, sl) : 0.f; if (so > .03f && vn(gx*31 + 5, gz*37 + 11) < fminf(1.f, so*1.15f)*(many ? .24f : .90f)) continue;   // on the brown earth patches the grass is rarer (with «Много» most of it stays, otherwise a few tufts)
    // colour: big patches from lush green to dry straw, a little variation per clump; tall grass in some patches
    float kind = fminf(1.f, fmaxf(0.f, .55f*pn(x*.06f + 9.f, z*.06f - 4.f) + .45f*vn(gx + 5, gz + 1) + (rc > .02f ? .15f : 0.f) + .22f*so));
    GCol c;
    if (kind < .4f) c = {.12f, .175f, .05f, .2f, .3f, .08f, .36f, .47f, .16f};
    else if (kind < .74f) c = {.14f, .185f, .055f, .26f, .33f, .09f, .47f, .52f, .2f};
    else c = {.19f, .2f, .07f, .37f, .37f, .13f, .64f, .58f, .29f};
    if (dry > 0.f) { const float D[9] = {.25f, .19f, .085f, .50f, .40f, .19f, .78f, .66f, .36f}; float* q = &c.br; for (int k = 0; k < 9; k++) q[k] += (D[k]*(.86f + .28f*kind) - q[k])*dry; }
    if (ice > 0.f) c = {.24f, .23f, .17f, .44f, .43f, .35f, .74f, .74f, .68f};
    float tall = sst(.64f, .8f, pn(x*.035f - 5.f, z*.035f + 11.f)), baseH = (.27f + .3f*vn(gx + 3, gz + 9))*(1.f + .55f*tall)*(many ? 1.12f : 1.f)*(ice > 0.f ? .62f : 1.f);
    int nc = many ? (lod == 0 ? 5 : 4) : lod == 0 ? 3 : 2, nbk = many ? (lod == 0 ? 10 : 5) : lod == 0 ? 9 : 4; if (dry + ice > .5f) nc = lod == 0 ? 2 : 1; else if (so > .5f) nc = many ? (lod == 0 ? 4 : 3) : lod == 0 ? 3 : 2; bool fpat = rc < .02f && dry + ice < .1f && pn(x*.09f + 3.f, z*.09f - 8.f) > .5f;   // flower tips on some blades, in meadow patches
    for (int cl = 0; cl < nc; cl++) {   // clumps of blades
      float cxp = gx + .1f + .8f*vn(gx*17 + cl*5, gz*3 + cl), czp = gz + .1f + .8f*vn(gx*5 + cl, gz*19 + cl*7), cy = meshH(cxp, czp); if (monFloorAt(cxp, czp) || (!fl.empty() && under(cxp, czp))) continue;
      float ch = baseH*(.7f + .6f*vn(gx*3 + cl*13, gz*7 + cl)), spread = .2f;
      for (int q = 0; q < nbk; q++) {
        float a = vn(gx*29 + cl*7 + q, gz*13 + q*3 + cl)*6.2832f, r = spread*sqrtf(vn(gx*3 + q*5 + cl, gz*23 + q)), ang = vn(gx*7 + q, gz*5 + cl*3 + q*11)*6.2832f;
        float bx = cxp + cosf(ang)*r, bz = czp + sinf(ang)*r, bh = ch*(.55f + .75f*vn(gx*11 + q + cl, gz*3 + q*7)), lean = bh*(.15f + .5f*vn(gx*13 + q, gz*9 + cl + q)), k = .82f + .3f*vn(gx*19 + q, gz*17 + cl);
        float w = .011f + .011f*vn(gx*5 + q*3, gz*11 + cl);
        if (many && lod == 0 && (q & 3)) { gblade1(bx, cy, bz, a, bh, w*1.55f, lean*.9f, c, k); continue; }   // three of four blades are single leaves: twice as many for the same work
        if (lod == 0) gblade(bx, cy, bz, a, bh, w, lean, c, k, fpat && vn(gx*37 + q*5 + cl*3, gz*41 + cl*7 + q) < .035f); else gblade1(bx, cy, bz, a, bh, w*(many ? 2.5f : 2.1f), lean, c, k);
      }
    }
    // Small wildflower patches: clumped spatial noise, with a few color varieties and a tiny green stem.
    float flower = vn(gx+11,gz+3), flowerPatch = vn((int)floorf(x*.13f+4),(int)floorf(z*.13f-9));
    if (rc < .02f && dry + ice < .1f && flowerPatch > .48f && flower > (lod==0 ? .92f : .96f) && !monFloorAt(x, z) && (fl.empty() || !under(x, z))) {
      float fx=x+(vn(gx+23,gz)-.5f)*.34f, fz=z+(vn(gx,gz+23)-.5f)*.34f, fh=h+baseH*.9f;
      float cq=vn(gx+31,gz+17), fr=cq<.34f?1.f:cq<.68f?.5f:1.f, fg=cq<.34f?.78f:cq<.68f?.4f:.42f, fb=cq<.34f?.2f:cq<.68f?.95f:.85f;   // yellow, blue-violet, pink: no near-white petals (they read as white dots on the ground)
      tv(fx-.018f, h, fz, .12f,.28f,.08f); tv(fx+.018f, h, fz, .12f,.28f,.08f); tv(fx, fh*.55f+h*.45f, fz, .18f,.38f,.1f);
      // two perpendicular petal cards and a warm centre; no separate draw calls
      float rr=lod==0?.095f:.13f;
      tv(fx-rr,fh,fz,fr,fg,fb); tv(fx+rr,fh,fz,fr,fg,fb); tv(fx,fh+rr*.22f,fz,1.f,.84f,.28f);
      tv(fx,fh,fz-rr,fr,fg,fb); tv(fx,fh,fz+rr,fr,fg,fb); tv(fx,fh+rr*.22f,fz,1.f,.84f,.28f);
    }
  }
}
template <class F> static bool grassJob(bool force, F over) {   // at least a row or two (of 16), more while there is time; true: the block is finished
  GJob& j = gjob; int n = 0; swap(vb, j.v);
  while (j.gx < GCN && (force || n < (j.lod ? 2 : 1) || !over())) { grassRow(j.cx*GCN + j.gx++, j.cz, j.lod); n++; }
  swap(vb, j.v); if (j.gx < GCN) return false; j.on = false; auto it = gcm.find(ckey(j.cx, j.cz)); if (it == gcm.end()) { j.v.clear(); return true; } GChunk* g = it->second; vector<V>& v = j.v;
  float y0 = 1e9f, y1 = -1e9f; for (size_t i = 0; i < v.size(); i++) { y0 = fminf(y0, v[i].y); y1 = fmaxf(y1, v[i].y); }
  g->n = (int)v.size(); if (g->n) { if (!g->vbo) g->vbo = bufGet(); bufUp(g->vbo, v.data(), g->n); } g->y0 = g->n ? y0 : 0.f; g->y1 = g->n ? y1 + .6f : 1.f; g->lod = (signed char)j.lod; v.clear(); return true;
}
static float gcD2(int cx, int cz) { float x0 = cx*(float)GCN, z0 = cz*(float)GCN, dx = fmaxf(fmaxf(x0 - px, 0.f), px - (x0 + GCN)), dz = fmaxf(fmaxf(z0 - pz, 0.f), pz - (z0 + GCN)); return dx*dx + dz*dz; }
static void drawGrass(const Frus& f) {
  for (auto& kv : gcm) { GChunk* g = kv.second; if (!g->n || gcD2(g->cx, g->cz) > (gqGr < 2 ? 256.f : 784.f)) continue;
    if (inFrus(f, g->cx*(float)GCN, g->y0 - .1f, g->cz*(float)GCN, g->cx*(float)GCN + GCN, g->y1 + .1f, g->cz*(float)GCN + GCN)) bufDraw(g->vbo, g->n); }
}
// ---- building pieces: instanced drawing (one draw call per piece type instead of one per piece) ----
  static vector<float> imat[NK];   // instance buffers: pieces / pieces shadow / plants / plants shadow (a buffer is never refilled in the frame that drew from it)
static void drawPc(const Pc& g, const float* M, const float* M2) {   // one piece by itself (the one in the hands, the glow of the mallet); its set is bound
  const int s = setOf(g); if (g.type == 11) { drawModel(KI(s, 11), M, false); drawModel(KI(s, 12), M2, false); return; } drawModel(KI(s, kindOf(g)), M, false); if (isStairK(g.type) && g.hinge > 0) drawModel(KI(s, kindOf(g) + 2), M, false);
}
static void drawPcsInst(const Frus& f, bool shadow) {
  if (!mReady || (pcs.empty() && drops.empty())) return;
  for (int m = 0; m < NK; m++) imat[m].clear();
  if (mCnt[KI(8, 14)]) for (const Drop& q : drops) { float dx = q.x - px, dz = q.z - pz; if (dx*dx + dz*dz > (shadow ? 900.f : 4900.f) || !inFrus(f, q.x - 1.6f, q.y - .1f, q.z - 1.6f, q.x + 1.6f, q.y + 2.f, q.z + 1.6f)) continue; float M[16]; dropMat(q, M); imat[KI(8, 14)].insert(imat[KI(8, 14)].end(), M, M + 16); }
  for (size_t i = 0; i < pcs.size(); i++) { const Pc& p = pcs[i]; int K = KI(setOf(p), kindOf(p)), K2 = -1; if (p.type == 11) K2 = KI(setOf(p), 12); else if (isStairK(p.type) && p.hinge > 0) K2 = K + 2; if (!mCnt[K]) continue;
    float dx = p.x - px, dz = p.z - pz; if (!shadow && dx*dx + dz*dz > 48400.f) continue;
    if (!inFrus(f, p.x - 3.4f, p.y - 1.f, p.z - 3.4f, p.x + 3.4f, p.y + 6.f, p.z + 3.4f)) continue;
    imat[K].insert(imat[K].end(), pcx[i].M, pcx[i].M + 16); if (K2 >= 0 && mCnt[K2]) { const float* m2 = p.type == 11 ? pcx[i].M2 : pcx[i].M; imat[K2].insert(imat[K2].end(), m2, m2 + 16); }
    if (p.lk && !shadow && mCnt[KI(5, 13)] && dx*dx + dz*dz < 900.f) for (int sd = 0; sd < 2; sd++) { float L[16]; lockMat(L, pcx[i].M, p.type, sd); vector<float>& q = imat[KI(5, 13)]; q.insert(q.end(), L, L + 16); }
    if (p.type == 13 && p.tgt > .5f && !shadow && mCnt[KI(7, 14)] && dx*dx + dz*dz < 3600.f) { float F[16], t = (float)fmod(emscripten_get_now()*.001, 628.) + p.id*1.7f, k = .92f + .11f*sinf(t*9.1f) + .07f*sinf(t*17.3f + 1.f); memcpy(F, pcx[i].M, 64); F[5] *= k; F[13] += (1.f - k)*.47f; imat[KI(7, 14)].insert(imat[KI(7, 14)].end(), F, F + 16); } }   // the fire in the furnace: the tongues jump up and down
  int ui = shadow ? U_SINST : U_INST, um = shadow ? U_SMM : U_MM; int off[NK], tot = 0;
  for (int m = 0; m < NK; m++) { off[m] = tot; tot += (int)imat[m].size()/16; }
  GLuint ib = instVbo[shadow ? 1 : 0];
  if (instOk && tot) {   // all piece matrices of this pass in one upload, the draws pick their slice with the attribute offset
    static vector<float> all; all.clear(); for (int m = 0; m < NK; m++) all.insert(all.end(), imat[m].begin(), imat[m].end());
    glBindBuffer(GL_ARRAY_BUFFER, ib); glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)all.size()*4, all.data(), GL_STREAM_DRAW);
    for (int k = 0; k < 4; k++) { glEnableVertexAttribArray(2 + k); glVertexAttribDivisorANGLE(2 + k, 1); }
    uF(ui, 1.f);
  }
  for (int q = 0; q < NS; q++) {
    bool any = false; for (int m = 0; m < NT && !any; m++) any = !imat[KI(q, m)].empty(); if (!any) continue;
    if (!shadow) bindSet(q);   // the textures of this tier
    for (int m = 0; m < NT; m++) { int K = KI(q, m), n = (int)imat[K].size()/16; if (!n) continue;
      glBindBuffer(GL_ARRAY_BUFFER, mVbo[K]); attribs(); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mIbo[K]);
      if (instOk) {
        glBindBuffer(GL_ARRAY_BUFFER, ib); for (int k = 0; k < 4; k++) glVertexAttribPointer(2 + k, 4, GL_FLOAT, 0, 64, (void*)(size_t)(off[K]*64 + k*16));
        glDrawElementsInstancedANGLE(GL_TRIANGLES, mCnt[K], GL_UNSIGNED_SHORT, 0, n);
      } else for (int u = 0; u < n; u++) { uMat(um, &imat[K][u*16]); glDrawElements(GL_TRIANGLES, mCnt[K], GL_UNSIGNED_SHORT, 0); }
    }
  }
  if (instOk && tot) { uF(ui, 0.f); for (int k = 0; k < 4; k++) { glVertexAttribDivisorANGLE(2 + k, 0); glDisableVertexAttribArray(2 + k); } }
  uMat(um, ID4); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
}
// ---- plants: the GLB models (3 detail levels each) are uploaded once, every plant node is one instance (scale / yaw / snow in its matrix) ----
struct TrPart { GLuint vbo, ibo; int n; };   // n = number of indices (0: this part does not exist)
struct TrSp { bool ok; float bb[6], R; GLuint tex[4]; TrPart p[3][2]; vector<float> hit; float tcx, tcz, tr; bool hok; float pr[44][3]; int npr; };   // pr: the axis (x, z) and the radius of the bare trunk every 10 cm from the ground up to the first fork   // hit: triangles (9 floats each, model space) of the trunk at full detail; tcx/tcz/tr: trunk axis and radius
static TrSp TS[NSP]; static GLuint trTexId[64]; static bool trTexOk[64]; static int trStage = 0, trNext = 0;
static vector<float> tinst[NSP][3];
static void restoreModelTex() {   // the plants borrow texture units 2..5 while they are drawn: give them back to the building pieces
  bindSet(curSet);
}
static int rayMesh(const float* tr, int nt, const float* o, const float* d, float tmax, float& tb, float* nrm);
struct TrComp { vector<int> up; vector<float> rm, ay, y0, y1; int root(int a) { while (up[a] != a) { up[a] = up[up[a]]; a = up[a]; } return a; } };   // the separate pieces of a mesh: for the root of every one the corner nearest to the middle (distance, height), its lowest and highest corner
static void trComps(const vector<V>& v, const vector<unsigned short>& ix, TrComp& c) {
  int n = (int)v.size(); c.up.resize(n); for (int i = 0; i < n; i++) c.up[i] = i;
  unordered_map<long long, int> at; for (int i = 0; i < n; i++) { long long k = (((long long)lrintf(v[i].x*400.f) + 100000)*400000LL + (long long)lrintf(v[i].y*400.f) + 100000)*400000LL + lrintf(v[i].z*400.f) + 100000; auto f = at.emplace(k, i); if (!f.second) c.up[c.root(i)] = c.root(f.first->second); }   // corners in the same place belong together
  for (size_t i = 0; i + 2 < ix.size(); i += 3) { c.up[c.root(ix[i + 1])] = c.root(ix[i]); c.up[c.root(ix[i + 2])] = c.root(ix[i]); }
  c.rm.assign(n, 1e9f); c.ay.assign(n, 0.f); c.y0.assign(n, 1e9f); c.y1.assign(n, -1e9f); for (int i = 0; i < n; i++) { int q = c.root(i); float d = hypotf(v[i].x, v[i].z); if (d < c.rm[q]) { c.rm[q] = d; c.ay[q] = v[i].y; } c.y0[q] = fminf(c.y0[q], v[i].y); c.y1[q] = fmaxf(c.y1[q], v[i].y); }
}
static void trHitBuild(int s, const vector<V>& v, const vector<unsigned short>& ix) {   // the trunk of a species as a small triangle list: the axle and radius first (the same measure the page uses for the collision), then the triangles close to the axle
  TrSp& t = TS[s]; double sx = 0, sz = 0; int n = 0; TrComp cm; trComps(v, ix, cm); float big = 0.f; int tk = -1;
  if (SPC[s].kind == 0) for (size_t i = 0; i < ix.size(); i++) { int q = cm.root(ix[i]); if (cm.y0[q] < .2f && cm.y1[q] - cm.y0[q] > big) { big = cm.y1[q] - cm.y0[q]; tk = q; } }   // the trunk is the piece that stands on the ground and goes up the highest: the branches of the spruces are pieces of their own and have no say in its axis
  vector<float> cut;   // the corners of the trunk between .3 and 1.1; where it has none there (the rings of the tall spruce are far apart) the cuts through it
  for (size_t i = 0; i < v.size(); i++) if (v[i].y > .3f && v[i].y < 1.1f && (tk < 0 || cm.root((int)i) == tk)) { cut.push_back(v[i].x); cut.push_back(v[i].z); }
  if (cut.size() < 12) { cut.clear(); for (size_t i = 0; i + 2 < ix.size(); i += 3) if (tk < 0 || cm.root(ix[i]) == tk) for (int e = 0; e < 3; e++) { const V &a = v[ix[i + e]], &b = v[ix[i + (e + 1) % 3]]; for (int h = 0; h < 3; h++) { float y = .4f + .3f*h; if ((a.y < y) != (b.y < y)) { float u = (y - a.y)/(b.y - a.y); cut.push_back(a.x + (b.x - a.x)*u); cut.push_back(a.z + (b.z - a.z)*u); } } } }
  n = (int)cut.size()/2; for (int i = 0; i < n; i++) { sx += cut[i*2]; sz += cut[i*2 + 1]; } float cx = 0.f, cz = 0.f, r = SPC[s].rad*.6f;
  if (n > 5) { cx = (float)(sx/n); cz = (float)(sz/n); double sr = 0; for (int i = 0; i < n; i++) sr += hypot(cut[i*2] - cx, cut[i*2 + 1] - cz); r = (float)(sr/n); }
  r = fmaxf(r, .06f); t.tcx = cx; t.tcz = cz; t.tr = r; t.hit.clear();
  float lim = fmaxf(r*2.2f, r + .3f);
  for (size_t i = 0; i + 2 < ix.size(); i += 3) {
    const V& a = v[ix[i]]; const V& b = v[ix[i + 1]]; const V& c = v[ix[i + 2]];
    float mx = (a.x + b.x + c.x)/3.f, my = (a.y + b.y + c.y)/3.f, mz = (a.z + b.z + c.z)/3.f;
    if (SPC[s].kind >= 2) { if (my > 5.f) continue; }   // a cactus is hit as a whole (the arms too)
    else if (my > 4.6f || hypotf(mx - cx, mz - cz) > lim) continue;   // crowns and far branches are not the trunk
    const float q9[9] = {a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z}; t.hit.insert(t.hit.end(), q9, q9 + 9);
  }
  t.hok = t.hit.size() >= 27; t.npr = 0;
  if (t.hok && SPC[s].kind < 2) {   // the trunk without its branches: rays from the axis outwards; what most of them hit is the bark, a longer one went into a branch
    float ax = cx, az = cz, pr = 0.f; static vector<float> L;
    for (int k = 0; k < 44; k++) { float y = k*.1f + .02f, D[24]; L.clear(); for (size_t i = 0; i + 8 < t.hit.size(); i += 9) { const float* q = &t.hit[i]; if (fminf(fminf(q[1], q[4]), q[7]) <= y && fmaxf(fmaxf(q[1], q[4]), q[7]) >= y) L.insert(L.end(), q, q + 9); }
      float R = 0.f; int nh = 0;
      for (int pass = 0; pass < 2; pass++) { nh = 0; float so[24]; for (int a = 0; a < 24; a++) { float O[3] = {ax, y, az}, d[3] = {cosf(a*.2618f), 0.f, sinf(a*.2618f)}, tb; D[a] = rayMesh(L.data(), (int)L.size()/9, O, d, r*4.f + 1.f, tb, 0) >= 0 ? tb : -1.f; if (D[a] > 0.f) so[nh++] = D[a]; }
        if (nh < 17) break; std::sort(so, so + nh); R = so[nh/2]; if (pass) break; float mx = 0.f, mz = 0.f; for (int a = 0; a < 24; a++) { float u = D[a] < 0.f ? R : fminf(fmaxf(D[a], R*.6f), R*1.4f); mx += cosf(a*.2618f)*u; mz += sinf(a*.2618f)*u; } ax += mx/24.f; az += mz/24.f; }   // (the mean of the cut is the axis)
      if (nh < 17 || (k > 7 && fabsf(R - pr) > .3f*pr)) break; pr = R; t.pr[k][0] = ax; t.pr[k][1] = az; t.pr[k][2] = R; t.npr = k + 1; }
  }
}
// The spruces of the models carry branches down to the ground: nobody could see the trunk, or the cross on it. The lowest ones are sawn off, as on the firs of Rust: a branch is a separate
// little mesh that starts at the trunk; the needles go with the branch nearest to them.
struct TrTwig { float at; vector<float> p; }; static vector<TrTwig> trTw;   // the branches of the species that is being loaded: where they start, their points
static void trTrim(int s, int l, int pt, const vector<V>& v, vector<unsigned short>& ix) {
  float cut = s == P_SPRS - 20 ? 2.2f : s == P_SPRM - 20 ? 2.8f : s == P_SPRT - 20 ? 3.2f : 0.f; if (cut <= 0.f) return; size_t o = 0;
  if (pt == 0) {
    TrComp c; trComps(v, ix, c);
    if (l == 0) { trTw.clear(); unordered_map<int, int> id; for (int i = 0; i < (int)v.size(); i++) { int q = c.root(i); if (c.y1[q] - c.y0[q] > cut) continue; auto f = id.emplace(q, (int)trTw.size()); if (f.second) trTw.push_back({c.ay[q], vector<float>()}); vector<float>& P = trTw[f.first->second].p; P.push_back(v[i].x); P.push_back(v[i].y); P.push_back(v[i].z); } }
    for (size_t i = 0; i + 2 < ix.size(); i += 3) { int q = c.root(ix[i]); if (c.y1[q] - c.y0[q] <= cut && c.ay[q] < cut) continue; for (int e = 0; e < 3; e++) ix[o++] = ix[i + e]; }
  } else for (size_t i = 0; i + 2 < ix.size(); i += 3) {
    const V &a = v[ix[i]], &b = v[ix[i + 1]], &c = v[ix[i + 2]]; float mx = (a.x + b.x + c.x)/3.f, my = (a.y + b.y + c.y)/3.f, mz = (a.z + b.z + c.z)/3.f, bd = 1e9f, at = 1e9f;
    if (my < cut + .5f) for (const TrTwig& t : trTw) { if (t.at > cut + 1.5f) continue; for (size_t k = 0; k < t.p.size(); k += 3) { float dx = t.p[k] - mx, dy = t.p[k + 1] - my, dz = t.p[k + 2] - mz, d = dx*dx + dy*dy + dz*dz; if (d < bd) { bd = d; at = t.at; } } }
    if (at < cut) continue; for (int e = 0; e < 3; e++) ix[o++] = ix[i + e]; }
  ix.resize(o);
}
static void trLoadStep() {   // runs every frame until everything is uploaded: the textures first, then one species per frame (no long hitch)
  if (trStage == 0) {
    if (!trReady()) return;
    int nt = trNTex(); if (nt > 64) nt = 64;
    if (nt > 0) glGenTextures(nt, trTexId);
    for (int g = 0; g < nt; g++) trTexOk[g] = trTexUp(trTexId[g], g) != 0;
    glActiveTexture(GL_TEXTURE0); trStage = 1; return;
  }
  if (trNext >= NSP) return;
  int s = trNext++; TrSp& t = TS[s]; t.ok = false; t.hok = false; t.hit.clear();
  if (!trN(s, 0, 0, 1) && !trN(s, 0, 1, 1)) return;   // model missing: this species is simply not drawn
  for (int k = 0; k < 6; k++) t.bb[k] = trB(s, k);
  t.R = fmaxf(fmaxf(fabsf(t.bb[0]), fabsf(t.bb[3])), fmaxf(fabsf(t.bb[2]), fabsf(t.bb[5])));
  bool good = true;
  for (int k = 0; k < 4; k++) { int g = trSlot(s, k); if (g < 0) t.tex[k] = dummyTex; else if (g < 64 && trTexOk[g]) t.tex[k] = trTexId[g]; else { t.tex[k] = dummyTex; good = false; } }
  if (!good) return;   // a texture could not be decoded: better no tree than white squares
  for (int l = 0; l < 3; l++) for (int pt = 0; pt < 2; pt++) {
    TrPart& q = t.p[l][pt]; q.vbo = q.ibo = 0; q.n = 0;
    int nv = trN(s, l, pt, 0), ni = trN(s, l, pt, 1); if (!nv || !ni) continue;
    vector<V> v(nv); vector<unsigned short> ix(ni); trV(s, l, pt, (float*)v.data()); trI(s, l, pt, ix.data()); trTrim(s, l, pt, v, ix); ni = (int)ix.size(); if (!ni) continue;
    if (l == 0 && pt == 0) trHitBuild(s, v, ix);
    glGenBuffers(1, &q.vbo); glBindBuffer(GL_ARRAY_BUFFER, q.vbo); glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)nv*sizeof(V), v.data(), GL_STATIC_DRAW);
    glGenBuffers(1, &q.ibo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, q.ibo); glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)ni*2, ix.data(), GL_STATIC_DRAW); q.n = ni;
  }
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, streamVbo);
  t.ok = true; shDirty = true;
}
static bool trDone() { return trStage == 1 && trNext >= NSP; }
// ---- far trees: behind 72 units a plant is a picture of its model (two sides of every species, taken once when the models have loaded) turned to the camera. The forest goes on to 460 units:
// beyond the loaded node chunks the same lattice, noises and species as in ncGen are used with the coarse height of the ground. ----
static const float IMN = 72.f, IMF = 460.f; static inline float imN() { return gqFar == 0 ? 34.f : gqLo ? 46.f : IMN; } static GLuint impTex = 0; static int impNext = 0; static bool impOk = false;
struct FTree { float x, y, z, sc, rt, sn; int s; }; struct FTChunk { int cx, cz; float y0, y1; vector<FTree> v; }; static unordered_map<long long, FTChunk> ftm;
static float farH(float x, float z); static void setU(const float* A, const float* sky, float lit, float tx);
static void impStep() {   // one species a frame
  if (impOk || !instOk || !trDone()) return; const int CS = 170;
  static GLuint fb = 0, rb = 0;
  if (!impTex) { glGenTextures(1, &impTex); glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, impTex); glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1024, 1024, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE); glBindTexture(GL_TEXTURE_2D, rTex);
    glGenRenderbuffers(1, &rb); glBindRenderbuffer(GL_RENDERBUFFER, rb); glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, 1024, 1024); glGenFramebuffers(1, &fb); glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, impTex, 0); glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb); glClearColor(.1f, .14f, .05f, 0.f); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT); }
  glBindFramebuffer(GL_FRAMEBUFFER, fb); int s = impNext++; const TrSp& t = TS[s];
  if (t.ok) { static const float fogc[3] = {.5f, .55f, .6f}; glEnable(GL_DEPTH_TEST); glDisable(GL_BLEND); uF(U_INST, 0.f); uMat(U_MM, ID4); uF(U_SS, 0.f); uF(U_TW, 0.f); uF(U_SN, 0.f); uF(U_GT, 0.f);
    for (int vw = 0; vw < 2; vw++) { int sl = s*2 + vw; glViewport(sl % 6*1024/6, sl/6*1024/6, CS, CS); float R = t.R, y0 = t.bb[1], H = t.bb[4] - y0, k = 10.f*.94f; uV3(U_SD, vw ? -.75f : .3f, .8f, vw ? .3f : .75f); uV3(U_EY, vw ? 60.f : 0.f, H*.5f, vw ? 0.f : 60.f);
      float A[16] = {vw ? 0.f : k/R, 0, vw ? -5.f/R : 0.f, 0,  0, 2.f*k/H, 0, 0,  vw ? -k/R : 0.f, 0, vw ? 0.f : -5.f/R, 0,  0, -k*(1.f + 2.f*y0/H), 0, 10.f};   // looking along -z / along -x, everything 10 units away
      setU(A, fogc, 1.f, 0.f); for (int q = 0; q < 4; q++) { glActiveTexture(GL_TEXTURE2 + q); glBindTexture(GL_TEXTURE_2D, t.tex[q]); } glActiveTexture(GL_TEXTURE0);
      for (int part = 0; part < 2; part++) { const TrPart& q = t.p[1][part].n ? t.p[1][part] : t.p[0][part]; if (!q.n) continue; useV(part ? V_LEAF : V_T0); glBindBuffer(GL_ARRAY_BUFFER, q.vbo); attribs(); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, q.ibo); glDrawElements(GL_TRIANGLES, q.n, GL_UNSIGNED_SHORT, 0); } }
    restoreModelTex(); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs(); }
  glBindFramebuffer(GL_FRAMEBUFFER, 0); glViewport(0, 0, W, H);
  if (impNext >= NSP) { impOk = true; glDeleteFramebuffers(1, &fb); glDeleteRenderbuffers(1, &rb); glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, impTex); glGenerateMipmap(GL_TEXTURE_2D); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_NEAREST); glBindTexture(GL_TEXTURE_2D, rTex); }
}
static struct { int cx, cz, i; bool on; FTChunk c; } ftj;
static void ftPoint(FTChunk& c, int i) { int cx = c.cx, cz = c.cz;
    int gx = i % 8, gz = i/8; float x = cx*64.f + (gx + .12f + .76f*vn(cx*29 + gx*7, cz*37 + gz))*8.f, z = cz*64.f + (gz + .12f + .76f*vn(cx*41 + gx*11, cz*23 + gz*5))*8.f, r = vn(cx*13 + i*3, cz*7 + i); if (r > .86f) return;
    float h = farH(x, z); if (h < 2.8f || h > 62.f) return; float stand = pn(x*.018f + 31.f, z*.018f - 17.f), chance = .18f + .68f*stand; if (r > chance || (pn(x*.055f - 8.f, z*.055f + 12.f) > .72f && r > chance*.16f)) return;
    if (hypotf(farH(x + 2.5f, z) - farH(x - 2.5f, z), farH(x, z + 2.5f) - farH(x, z - 2.5f)) > .42f*5.f || blockedAt(x, z)) return;
    int ty = plantPick(biomeAt(x, z), h, stand, vn(cx*53 + i*17, cz*31 + i*5)); if (ty < 20 || SPC[ty - 20].kind != 0 || cliffTopG(x, z) > h + .1f) return;
    FTree q = {x, h - .25f, z, .78f + .4f*vn(cx*7 + i*19, cz*61 + i*3), vn(cx*3 + i*23, cz*5 + i*11)*6.2832f, sst(.6f, .9f, bioW(x, z)), ty - 20}; c.v.push_back(q); c.y0 = fminf(c.y0, h - 1.f); c.y1 = fmaxf(c.y1, h + 24.f);
}
template <class F> static bool ftReady(int cx, int cz, bool all, F over) {
  if (!ftj.on || ftj.cx != cx || ftj.cz != cz) { ftj.on = true; ftj.cx = cx; ftj.cz = cz; ftj.i = 0; ftj.c.v.clear(); ftj.c.cx = cx; ftj.c.cz = cz; ftj.c.y0 = 1e9f; ftj.c.y1 = -1e9f;
    if (sampG(gH, cx*64.f + 32.f, cz*64.f + 32.f) < -8.f || fabsf(cx*64.f + 32.f) > WE + 32.f || fabsf(cz*64.f + 32.f) > WE + 32.f) ftj.i = 64; }
  if (!all && ftj.i < 64 && clOk) { int i0 = (int)floorf((cx*64.f - 24.f)/CLB), i1 = (int)floorf((cx*64.f + 88.f)/CLB), j0 = (int)floorf((cz*64.f - 24.f)/CLB), j1 = (int)floorf((cz*64.f + 88.f)/CLB); for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) if (!clReady(i, j, over)) return false; }   // the rocks around it first (the trees keep off them), in small steps too
  while (ftj.i < 64) { if (!all && over()) return false; ftPoint(ftj.c, ftj.i++); }
  ftm[ckey(cx, cz)] = ftj.c; ftj.on = false; return true;
}
template <class F> static bool ftStream(bool all, F over) {   // the nearest missing block of far trees
  int cx = (int)floorf(px/64.f), cz = (int)floorf(pz/64.f); const int R = (int)(IMF/64.f) + 1; bool made = false;
  for (int r = 2; r <= R; r++) for (int j = cz - r; j <= cz + r; j++) for (int i = cx - r; i <= cx + r; i++) { if (j != cz - r && j != cz + r && i != cx - r && i != cx + r) continue; if (ftm.count(ckey(i, j))) continue; if (!ftReady(i, j, all, over)) return true; made = true; if (!all) return true; }
  return made;
}
static void ftClear(bool far) { if (!far) { ftj.on = false; ftm.clear(); return; } for (auto it = ftm.begin(); it != ftm.end();) if (hypotf(it->second.cx*64.f + 32.f - px, it->second.cz*64.f + 32.f - pz) > IMF + 400.f) it = ftm.erase(it); else ++it; }
static void drawImps(const Frus& f, bool mirror) {   // the caller has set the program (tx 11)
  if (!impOk || trStage < 1) return; static vector<float> L; L.clear(); static GLuint qv = 0; int cx = (int)floorf(px/64.f), cz = (int)floorf(pz/64.f); const float F = farOn ? IMF*farK : 200.f; const int R = (int)(F/64.f) + 1;
  if (!qv) { const V q[6] = {{-1,0,0,0,0,0},{1,0,0,0,0,0},{1,1,0,0,0,0},{-1,0,0,0,0,0},{1,1,0,0,0,0},{-1,1,0,0,0,0}}; glGenBuffers(1, &qv); glBindBuffer(GL_ARRAY_BUFFER, qv); glBufferData(GL_ARRAY_BUFFER, sizeof q, q, GL_STATIC_DRAW); }
  auto put = [&](float x, float y, float z, float sc, float rt, float sn, int s, float lim) { const TrSp& t = TS[s]; if (!t.ok) return; float dx = x - px, dz = z - pz, d2 = dx*dx + dz*dz; if (d2 < imN()*imN() || d2 > lim*lim) return; float gr = fminf(1.f, (lim - sqrtf(d2))/(lim*.1f)); sc *= gr;   // (they grow in at the limit)
    float RR = t.R*sc; if (!inFrus(f, x - RR, y, z - RR, x + RR, y + t.bb[4]*sc, z + RR)) return; float a = atan2f(dx, dz) - rt; int vw = fabsf(cosf(a)) > .7071f ? 0 : 1;
    float q[8] = {x, y, z, sn, RR*((vw ? sinf(a) : cosf(a)) > 0.f ? 1.f : -1.f), t.bb[1]*sc, t.bb[4]*sc, (float)(s*2 + vw)}; L.insert(L.end(), q, q + 8); };
  for (int j = cz - R; j <= cz + R; j++) for (int i = cx - R; i <= cx + R; i++) {
    float bx = fmaxf(fmaxf(i*64.f - px, 0.f), px - (i + 1)*64.f), bz = fmaxf(fmaxf(j*64.f - pz, 0.f), pz - (j + 1)*64.f); if (bx*bx + bz*bz > F*F) continue;
    if (NChunk* c = max(abs(i - cx), abs(j - cz)) <= 3 ? ncFind(i, j) : 0) { if (!inFrus(f, i*64.f - 8.f, -5.f, j*64.f - 8.f, i*64.f + 72.f, 110.f, j*64.f + 72.f)) continue;
      for (int k = 0; k < c->n; k++) { int ty = c->type[k]; if (ty < 20 || c->hp[k] <= 0) continue; int kd = SPC[ty - 20].kind; put(c->x[k], c->y[k], c->z[k], c->sc[k], c->rt[k], c->sn[k], ty - 20, kd == 0 ? F : kd == 1 ? 135.f : 190.f); } }
    else { auto it = ftm.find(ckey(i, j)); if (it == ftm.end()) continue; const FTChunk& t = it->second; if (t.v.empty() || !inFrus(f, i*64.f - 8.f, t.y0, j*64.f - 8.f, i*64.f + 72.f, t.y1, j*64.f + 72.f)) continue; for (const FTree& q : t.v) put(q.x, q.y, q.z, q.sc, q.rt, q.sn, q.s, F); } }
  int n = (int)L.size()/8; if (!n) return; GLuint ib = instVbo[mirror ? 3 : 7]; glBindBuffer(GL_ARRAY_BUFFER, ib); glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)L.size()*4, L.data(), GL_STREAM_DRAW);
  for (int k = 0; k < 2; k++) { glEnableVertexAttribArray(2 + k); glVertexAttribDivisorANGLE(2 + k, 1); glVertexAttribPointer(2 + k, 4, GL_FLOAT, 0, 32, (void*)(size_t)(k*16)); }
  glBindBuffer(GL_ARRAY_BUFFER, qv); attribs(); glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, impTex); glActiveTexture(GL_TEXTURE0); glDrawArraysInstancedANGLE(GL_TRIANGLES, 0, 6, n);
  for (int k = 0; k < 2; k++) { glVertexAttribDivisorANGLE(2 + k, 0); glDisableVertexAttribArray(2 + k); } restoreModelTex(); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs();
}
// ---- felled trees: a weight from the size of the tree, a fall that depends on it, and a log (the whole tree) that lies on the ground and rolls down steep slopes ----
struct Fell {
  NChunk* c; int ci, s;                           // the node (the tree comes back when it respawns) and its species
  float x, y, z, sc, rt, sn, ax, az;              // where the tree stood (ax, az: the trunk axle)
  float bx, by, bz;                               // the foot of the trunk: the hinge while the tree falls, then the low end of the log
  float th, om, psi, rho, phi;                    // tilt from the vertical and its rate, heading of the lean, roll about the trunk, pitch of the log (0: lying level)
  float L, rb, rc, cs, mass, w;                   // trunk length, radius at the foot / under the crown, where the crown starts (0..1), mass in kg, weight 0..1
  float age, lie, vp, va, mx, mz, seed, snd;           // log: speed across / along the trunk, its middle on the ground; random seed; rolling sound timer
  int st, bounce; bool hit, hurt, boom;                  // st: 0 falls, 1 log
};
static vector<Fell> fells;
static void rotAA(float* R, float ux, float uy, float uz, float a) {   // rotation about a unit axis, row-major 3x3
  float c = cosf(a), s = sinf(a), t = 1.f - c;
  R[0] = t*ux*ux + c; R[1] = t*ux*uy - s*uz; R[2] = t*ux*uz + s*uy; R[3] = t*ux*uy + s*uz; R[4] = t*uy*uy + c; R[5] = t*uy*uz - s*ux; R[6] = t*ux*uz - s*uy; R[7] = t*uy*uz + s*ux; R[8] = t*uz*uz + c;
}
static void mul3(float* o, const float* a, const float* b) { float t[9]; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) t[i*3 + j] = a[i*3]*b[j] + a[i*3 + 1]*b[3 + j] + a[i*3 + 2]*b[6 + j]; for (int i = 0; i < 9; i++) o[i] = t[i]; }
static void fellRot(const Fell& f, float* R) {   // R = roll about the trunk * lean towards psi by th * the yaw the tree stood with
  float dx = cosf(f.psi), dz = sinf(f.psi), Rt[9], Rr[9], Ry[9], T1[9];
  rotAA(Rt, dz, 0.f, -dx, f.th); rotAA(Rr, Rt[1], Rt[4], Rt[7], f.rho); rotAA(Ry, 0.f, 1.f, 0.f, f.rt);
  mul3(T1, Rt, Ry); mul3(R, Rr, T1);
}
static float fellR(const Fell& f, float s) {   // the radius the log rests on at distance s from its foot: the trunk, wider under the crown
  float t = (s/f.L - f.cs)/.35f; t = fminf(fmaxf(t, 0.f), 1.f); t = t*t*(3.f - 2.f*t); return f.rb + (f.rc - f.rb)*t;
}
static float fg(float x, float z) { return fmaxf(meshH(x, z), -.02f); }
static const float FLIE = 4.f, FSNK = 1.8f;   // a felled tree lies for 4 seconds, then the ground takes it within 1.8 (the new one grows much later: NChunk::t)
static float fellSink(const Fell& f) { if (f.lie <= FLIE) return 0.f; float u = fminf((f.lie - FLIE)/FSNK, 1.f); return u*u*(3.f - 2.f*u)*(fmaxf(TS[f.s].R*f.sc*1.1f, 2.f) + f.rb + .5f); }   // deep enough for the branches too
static void fellMat(const Fell& f, float* M) {   // the instance matrix of the tree in its current pose: p -> foot + R*sc*(p - axle)
  float R[9]; fellRot(f, R); const TrSp& ts = TS[f.s]; float qx = ts.hok ? ts.tcx : 0.f, qz = ts.hok ? ts.tcz : 0.f, sc = f.sc;
  M[0] = R[0]*sc; M[1] = R[3]*sc; M[2] = R[6]*sc; M[3] = f.sn;
  M[4] = R[1]*sc; M[5] = R[4]*sc; M[6] = R[7]*sc; M[7] = 0.f;
  M[8] = R[2]*sc; M[9] = R[5]*sc; M[10] = R[8]*sc; M[11] = 0.f;
  M[12] = f.bx - sc*(R[0]*qx + R[2]*qz); M[13] = f.by - fellSink(f) - sc*(R[3]*qx + R[5]*qz); M[14] = f.bz - sc*(R[6]*qx + R[8]*qz); M[15] = 1.f;
}
static void trDraw(const Frus& f, bool shadow) {   // all plants near the player: culled, sorted into (species, detail level) lists, one instanced draw call per list and part
  if (trStage < 1) return;
  for (int s = 0; s < NSP; s++) for (int l = 0; l < 3; l++) tinst[s][l].clear();
  const float D0 = gqLo ? (shadow ? -1.f : 12.f) : shadow ? 25.f : 81.f, D1 = gqLo ? (shadow ? 60.f : 320.f) : shadow ? 400.f : 900.f, DF = gqLo && shadow ? 1600.f : shadow ? 6400.f : impOk ? imN()*imN() : 8100.f;   // squared distances: full detail (the oak alone is 22000 triangles, tiny ones: the graphics card shades 4 pixels for every one) | medium | draw limit
  int cx = (int)floorf(px/NCS), cz = (int)floorf(pz/NCS); bool any = false;
  for (int j = cz - 2; j <= cz + 2; j++) for (int i = cx - 2; i <= cx + 2; i++) {
    NChunk* c = ncFind(i, j); if (!c) continue;
    for (int k = 0; k < c->n; k++) {
      int ty = c->type[k]; if (ty < 20 || c->hp[k] <= 0) continue;
      int s = ty - 20; const TrSp& t = TS[s]; if (!t.ok) continue;
      float x = c->x[k], z = c->z[k], dx = x - px, dz = z - pz, d2 = dx*dx + dz*dz; if (d2 > DF) continue;
      float sc = c->sc[k], y = c->y[k], R = t.R*sc;
      if (!inFrus(f, x - R, y + t.bb[1]*sc, z - R, x + R, y + t.bb[4]*sc, z + R)) continue;
      float a = c->rt[k], ca = cosf(a)*sc, sa = sinf(a)*sc, M[16] = {ca, 0, -sa, c->sn[k],  0, sc, 0, 0,  sa, 0, ca, 0,  x, y, z, 1};
      vector<float>& L = tinst[s][d2 < D0 ? 0 : d2 < D1 ? 1 : 2]; L.insert(L.end(), M, M + 16); any = true;
    }
  }
  for (const Fell& fl : fells) {   // the trees that are falling / lying (a log can roll anywhere, so the cull is by the box around the whole trunk)
    const TrSp& t = TS[fl.s]; if (!t.ok) continue;
    float dx = fl.bx - px, dz = fl.bz - pz, d2 = dx*dx + dz*dz; if (d2 > DF) continue;
    float R = fl.L + t.R*fl.sc; if (!inFrus(f, fl.bx - R, fl.by - R, fl.bz - R, fl.bx + R, fl.by + R, fl.bz + R)) continue;
    float M[16]; fellMat(fl, M); vector<float>& L = tinst[fl.s][d2 < D0 ? 0 : d2 < D1 ? 1 : 2]; L.insert(L.end(), M, M + 16); any = true;
  }
  if (!any) return;
  int ui = shadow ? U_SINST : U_INST, um = shadow ? U_SMM : U_MM; int tris = 0, insts = 0, v0 = curV;
  static int off[NSP][3]; GLuint ib = instVbo[shadow ? 3 : 2];
  if (instOk) {   // every list of this pass in one upload (the trunks and the leaves of a list share it), the draws pick their slice with the attribute offset
    static vector<float> all; all.clear();
    for (int s = 0; s < NSP; s++) for (int l = 0; l < 3; l++) { off[s][l] = (int)all.size()/16; all.insert(all.end(), tinst[s][l].begin(), tinst[s][l].end()); }
    glBindBuffer(GL_ARRAY_BUFFER, ib); glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)all.size()*4, all.data(), GL_STREAM_DRAW);
    for (int k = 0; k < 4; k++) { glEnableVertexAttribArray(2 + k); glVertexAttribDivisorANGLE(2 + k, 1); }
    uF(ui, 1.f);
  }
  for (int part = 0; part < 2; part++) for (int s = 0; s < NSP; s++) {   // opaque trunks first, then the alpha-tested leaves
    const TrSp& t = TS[s]; if (!t.ok || (tinst[s][0].empty() && tinst[s][1].empty() && tinst[s][2].empty())) continue;
    bool bound = false;
    for (int l = 0; l < 3; l++) { int n = (int)tinst[s][l].size()/16; const TrPart& q = t.p[l][part]; if (!n || !q.n) continue;
      tris += n*q.n/3; if (part == 0) insts += n;
      if (part == 1) useV(shadow ? V_SHLEAF : V_LEAF);   // only the leaf cards need the alpha test
      if (!bound) { for (int k = 0; k < 4; k++) { glActiveTexture(GL_TEXTURE2 + k); glBindTexture(GL_TEXTURE_2D, t.tex[k]); } glActiveTexture(GL_TEXTURE0); bound = true; }
      glBindBuffer(GL_ARRAY_BUFFER, q.vbo); attribs(); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, q.ibo);
      if (instOk) {
        glBindBuffer(GL_ARRAY_BUFFER, ib); for (int k = 0; k < 4; k++) glVertexAttribPointer(2 + k, 4, GL_FLOAT, 0, 64, (void*)(size_t)(off[s][l]*64 + k*16));
        glDrawElementsInstancedANGLE(GL_TRIANGLES, q.n, GL_UNSIGNED_SHORT, 0, n);
      } else for (int m = 0; m < n; m++) { uMat(um, &tinst[s][l][m*16]); glDrawElements(GL_TRIANGLES, q.n, GL_UNSIGNED_SHORT, 0); }
    }
  }
  if (instOk) { uF(ui, 0.f); for (int k = 0; k < 4; k++) { glVertexAttribDivisorANGLE(2 + k, 0); glDisableVertexAttribArray(2 + k); } }
  useV(v0); restoreModelTex(); uMat(um, ID4); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs();
  static int fcnt = 0; if (!shadow && (++fcnt & 15) == 0) trStat(tris, insts);   // for the test page: what the plants cost this frame
}
// ---- harvesting: the swing is a ray from the eye against the real mesh of the trunk / boulder, so hitting beside a tree hits nothing. Every tree and ore boulder has a weak spot (the "spark"):
// a hit inside it gives double, and it jumps to a new place after every hit. The spark is a small patch that follows the real surface (rays from the axle of the trunk / the centre of the
// boulder through a grid, pushed 1.2 cm out of the surface), so it lies on the tree and does not stick out. ----
static bool rayTri(const float* o, const float* d, const float* a, const float* b, const float* c, float& t) {   // Moeller-Trumbore, both sides
  float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
  float p[3] = {d[1]*e2[2] - d[2]*e2[1], d[2]*e2[0] - d[0]*e2[2], d[0]*e2[1] - d[1]*e2[0]};
  float det = e1[0]*p[0] + e1[1]*p[1] + e1[2]*p[2]; if (fabsf(det) < 1e-10f) return false;
  float iv = 1.f/det, sv[3] = {o[0] - a[0], o[1] - a[1], o[2] - a[2]}, u = (sv[0]*p[0] + sv[1]*p[1] + sv[2]*p[2])*iv; if (u < 0.f || u > 1.f) return false;
  float q[3] = {sv[1]*e1[2] - sv[2]*e1[1], sv[2]*e1[0] - sv[0]*e1[2], sv[0]*e1[1] - sv[1]*e1[0]}, v = (d[0]*q[0] + d[1]*q[1] + d[2]*q[2])*iv; if (v < 0.f || u + v > 1.f) return false;
  t = (e2[0]*q[0] + e2[1]*q[1] + e2[2]*q[2])*iv; return t > 1e-4f;
}
static int rayMesh(const float* tr, int nt, const float* o, const float* d, float tmax, float& tb, float* nrm) {   // nearest triangle hit (index or -1), its unit normal
  int bi = -1; tb = tmax;
  for (int i = 0; i < nt; i++) { const float* a = tr + i*9; float t; if (rayTri(o, d, a, a + 3, a + 6, t) && t < tb) { tb = t; bi = i; } }
  if (bi >= 0 && nrm) { const float* a = tr + bi*9; float e1[3] = {a[3] - a[0], a[4] - a[1], a[5] - a[2]}, e2[3] = {a[6] - a[0], a[7] - a[1], a[8] - a[2]};
    float n0 = e1[1]*e2[2] - e1[2]*e2[1], n1 = e1[2]*e2[0] - e1[0]*e2[2], n2 = e1[0]*e2[1] - e1[1]*e2[0], l = sqrtf(n0*n0 + n1*n1 + n2*n2) + 1e-9f; nrm[0] = n0/l; nrm[1] = n1/l; nrm[2] = n2/l; }
  return bi;
}
static float segD2(float ox, float oz, float dx, float dz, float tm, float cx, float cz) {   // squared distance of (cx, cz) from the ground track of a ray (t in 0..tm)
  float l2 = dx*dx + dz*dz, t = l2 > 1e-8f ? ((cx - ox)*dx + (cz - oz)*dz)/l2 : 0.f; t = fminf(fmaxf(t, 0.f), tm);
  float qx = ox + dx*t - cx, qz = oz + dz*t - cz; return qx*qx + qz*qz;
}
static float hsh(int a, int b, int c) { unsigned h = a*374761393u + b*668265263u + c*2246822519u + 12345u; h = (h ^ (h >> 13))*1274126177u; return ((h ^ (h >> 16)) & 0xffff)/65535.f; }
static vector<float> rkTri; static float rkX = 1e30f, rkZ = 1e30f; static int rkM = 0;   // the triangles of the last ore boulder that was asked for (world space, the same mesh the cell batch draws)
static void rockMesh(NChunk* c, int k) {
  float nx = c->x[k], ny = c->y[k], nz = c->z[k]; int m = c->hp[k]; if (rkX == nx && rkZ == nz && rkM == m) return;
  rkTri.clear(); rcol = &rkTri; ndBake(nx, ny, nz, c->type[k], m, false, 0); rcol = 0; rkX = nx; rkZ = nz; rkM = m;
}
static void treeAxle(NChunk* c, int k, float& ax, float& az) {   // the trunk axle in the world
  int s = c->type[k] - 20; const TrSp& ts = TS[s]; float sc = c->sc[k], a = c->rt[k], ca = cosf(a), sa = sinf(a), tx = ts.hok ? ts.tcx : 0.f, tz = ts.hok ? ts.tcz : 0.f;
  ax = c->x[k] + sc*(ca*tx + sa*tz); az = c->z[k] + sc*(-sa*tx + ca*tz);
}
// ---- felled trees, part 2: start of the fall, the fall, the log, collisions, the cut end ----
static void fellStart(NChunk* c, int k) {
  int s = c->type[k] - 20; if (s < 0 || s >= NSP) return; const TrSp& ts = TS[s]; if (!ts.ok) return;
  if (fells.size() > 40) return;
  Fell f = Fell();
  f.c = c; f.ci = k; f.s = s; f.sc = c->sc[k]; f.rt = c->rt[k]; f.sn = c->sn[k]; f.x = c->x[k]; f.y = c->y[k]; f.z = c->z[k];
  treeAxle(c, k, f.ax, f.az); f.bx = f.ax; f.by = f.y; f.bz = f.az;
  float H = ts.bb[4]*f.sc; f.L = fmaxf(H*.92f, 1.2f); f.rb = fmaxf((ts.hok ? ts.tr : SPC[s].rad*.6f)*f.sc, .07f);
  int kd = SPC[s].kind; f.cs = kd == 3 ? 0.f : s <= 2 ? .38f : s <= 5 ? .42f : .12f;
  f.rc = fminf(fmaxf(ts.R*f.sc*.16f, f.rb), .9f);   // the branches give way under the weight, so the trunk lies low
  f.mass = 700.f*3.14159f*f.rb*f.rb*f.L*.45f;   // kg: a trunk of the real size (a tapering cylinder of wood); only really big trees are heavy
  { float u = fminf(fmaxf((f.mass - 150.f)/3350.f, 0.f), 1.f); f.w = u*u*(3.f - 2.f*u); }
  float dx = f.ax - px, dz = f.az - pz, dl = hypotf(dx, dz); if (dl < .01f) { dx = -sinf(yaw); dz = -cosf(yaw); dl = 1.f; } dx /= dl; dz /= dl;   // away from the player ...
  float e = .6f, gx = (fg(f.ax + e, f.az) - fg(f.ax - e, f.az))/(2.f*e), gz = (fg(f.ax, f.az + e) - fg(f.ax, f.az - e))/(2.f*e), gm = hypotf(gx, gz);
  if (gm > .12f) { float m = fminf(.85f, (gm - .12f)*2.2f); dx = dx*(1.f - m) - gx/gm*m; dz = dz*(1.f - m) - gz/gm*m; }   // ... and downhill on a slope
  f.psi = atan2f(dz, dx); f.th = .05f; f.om = .1f + .2f*(1.f - f.w); f.seed = rnd()*100.f + 1.f; f.phi = 0.f;
  fells.push_back(f); sfx(15);
}
static bool fellTouch(const Fell& f, float* ox, float* oz) {   // does the falling trunk touch the ground (six points along it, the crown makes it thicker towards the top)
  float dx = cosf(f.psi), dz = sinf(f.psi), sn = sinf(f.th), cs = cosf(f.th);
  for (int i = 0; i < 6; i++) { float s = f.L*(.12f + .176f*i), x = f.bx + dx*s*sn, z = f.bz + dz*s*sn, y = f.by + s*cs;
    if (y - fellR(f, s)*sn - fg(x, z) < .03f) { if (ox) { *ox = x; *oz = z; } return true; } }
  return false;
}
static void logFit(Fell& f, float dt) {   // the log lies on the ground: its axis is the line that rests on the highest of the points under it
  float cp = cosf(f.phi), ca = cosf(f.psi), sa = sinf(f.psi), hs[6], qs[6], hm = 0.f, qm = 0.f;
  for (int i = 0; i < 6; i++) { float s = f.L*i/5.f, h = (s - f.L*.5f)*cp; hs[i] = h; qs[i] = fg(f.mx + ca*h, f.mz + sa*h) + fellR(f, s)*cp; hm += h/6.f; qm += qs[i]/6.f; }
  float num = 0.f, den = 1e-4f; for (int i = 0; i < 6; i++) { num += (hs[i] - hm)*(qs[i] - qm); den += (hs[i] - hm)*(hs[i] - hm); }
  float ph = atanf(fminf(fmaxf(num/den, -1.2f), 1.2f)); f.phi += (ph - f.phi)*fminf(1.f, dt*12.f);
  float ks = tanf(f.phi), b = -1e9f; for (int i = 0; i < 6; i++) b = fmaxf(b, qs[i] - ks*hs[i]);
  f.bx = f.mx - ca*f.L*.5f*cp; f.bz = f.mz - sa*f.L*.5f*cp; f.by = b - ks*f.L*.5f*cp; f.th = 1.5708f - f.phi;
}
static void logHitPcs(Fell& f) {   // a rolling log stops at buildings
  static vector<int> nl; pcNear(f.mx, f.mz, f.L*.5f + 4.f, nl); if (nl.empty()) return; PcView nv = {&nl};
  float cp = cosf(f.phi), sp = sinf(f.phi), ax = cosf(f.psi), az = sinf(f.psi), pxx = -az, pzz = ax;
  for (const auto& p : nv) {
    if (isItemK(p.type)) continue;
    float hh = (isFloorK(p.type) || isCeilK(p.type)) ? CELLW*.5f : fmaxf(HW[p.type], .3f)*.75f;
    float y0 = p.y, y1 = (isFloorK(p.type) || isCeilK(p.type)) ? topOf(p) : p.y + (isWallK(p.type) || isStairK(p.type) ? WHT[p.type] : 2.f);
    for (int i = 0; i < 3; i++) { float s = f.L*(.2f + .3f*i), x = f.mx + ax*(s - f.L*.5f)*cp, z = f.mz + az*(s - f.L*.5f)*cp, y = f.by + s*sp, r = f.rb*(1.f - .4f*s/f.L) + .15f;
      float ex = x - p.x, ez = z - p.z, d = hypotf(ex, ez); if (d >= hh + r || y + r < y0 || y - r > y1) continue;
      if (d < 1e-4f) { ex = 1.f; ez = 0.f; d = 1.f; } ex /= d; ez /= d; float o = hh + r - d; f.mx += ex*o; f.mz += ez*o;
      float vx = pxx*f.vp + ax*f.va, vz = pzz*f.vp + az*f.va, vn = vx*ex + vz*ez; if (vn < 0.f) { vx -= 1.25f*vn*ex; vz -= 1.25f*vn*ez; f.vp = vx*pxx + vz*pzz; f.va = vx*ax + vz*az; }
    }
  }
}
static void logHitNature(Fell& f, float dt) {   // a log does not pass through standing trees, ore boulders and big rocks: it is pushed out of them and turns about the contact
  float cp = cosf(f.phi), half = fmaxf(f.L*.5f*cp, .1f);
  auto hit = [&](float ox, float oz, float orad) {
    float ax = cosf(f.psi), az = sinf(f.psi), pxx = -az, pzz = ax, l = fminf(fmaxf((ox - f.mx)*ax + (oz - f.mz)*az, -half), half);
    float ex = f.mx + ax*l - ox, ez = f.mz + az*l - oz, d = hypotf(ex, ez), rr = orad + f.rb*(1.f - .45f*(l/half*.5f + .5f));
    if (d >= rr || d < 1e-4f) return;
    ex /= d; ez /= d; float o = (rr - d)*fminf(1.f, dt*10.f), k = 12.f*l*l/(f.L*f.L);
    f.mx += ex*o/(1.f + k); f.mz += ez*o/(1.f + k); f.psi += (ex*pxx + ez*pzz)*o*12.f*l/(f.L*f.L)/(1.f + k);
    float vx = pxx*f.vp + ax*f.va, vz = pzz*f.vp + az*f.va, vn = vx*ex + vz*ez; if (vn < 0.f) { vx -= 1.15f*vn*ex; vz -= 1.15f*vn*ez; f.vp = vx*pxx + vz*pzz; f.va = vx*ax + vz*az; }
  };
  float R = half + 4.f; int cx = (int)floorf(f.mx/NCS), cz = (int)floorf(f.mz/NCS);
  for (int j = cz - 1; j <= cz + 1; j++) for (int i = cx - 1; i <= cx + 1; i++) { NChunk* c = ncFind(i, j); if (!c) continue;
    for (int k = 0; k < c->n; k++) {
      if (c->hp[k] <= 0 || fabsf(c->x[k] - f.mx) > R || fabsf(c->z[k] - f.mz) > R) continue;
      int ty = c->type[k];
      if (ty >= 20) { if (SPC[ty - 20].kind == 1) continue; const TrSp& ts = TS[ty - 20]; float ax, az; treeAxle(c, k, ax, az); hit(ax, az, (ts.hok ? ts.tr : SPC[ty - 20].rad*.6f)*c->sc[k]); }
      else if (ty == 1 || ty == 5 || ty == 6) hit(c->x[k], c->z[k], 1.2f);
    } }
  static vector<Crag> cg; cg.clear(); cragsIn(f.mx - R, f.mz - R, f.mx + R, f.mz + R, cg);
  for (const Crag& g : cg) if (g.solid) hit(g.x, g.z, .75f*sqrtf(g.rx*g.rz));
}
static void logStep(Fell& f, float dt) {
  const float G = 9.8f; int n = (int)ceilf(dt/.03f); if (n < 1) n = 1; float h = dt/n, rm = fmaxf(.5f*(f.rb + f.rc), .1f);
  for (int q = 0; q < n; q++) {
    float ca = cosf(f.psi), sa = sinf(f.psi), pxx = -sa, pzz = ca, e = .5f;   // A = along the trunk (foot to crown), P = across it (the way it rolls)
    float gx = (fg(f.mx + e, f.mz) - fg(f.mx - e, f.mz))/(2.f*e), gz = (fg(f.mx, f.mz + e) - fg(f.mx, f.mz - e))/(2.f*e), gm = hypotf(gx, gz);
    float sP = gx*pxx + gz*pzz, sA = gx*ca + gz*sa; bool wet = meshH(f.mx, f.mz) < -.05f;
    f.vp += -G*(2.f/3.f)*sP/sqrtf(1.f + sP*sP)*h;   // a cylinder rolling down: 2/3 of the slope pull
    bool leafy = SPC[f.s].kind == 0;                  // branches hold a tree on flat and gentle ground; it rolls only down a real hillside. A bare cactus rolls easier
    float mur = leafy ? .2f + .05f*f.w : .045f + .075f*f.w, fr = mur*G*h;
    if (fabsf(f.vp) <= fr) f.vp = 0.f; else f.vp -= (f.vp > 0.f ? fr : -fr);
    f.vp *= 1.f - ((leafy ? .5f : .1f) + (wet ? 2.5f : 0.f))*h; f.vp = fminf(fmaxf(f.vp, -11.f), 11.f);
    float over = fabsf(sA) - .5f;   // along the trunk it only slides on a steep slope
    if (over > 0.f) f.va += (sA > 0.f ? -1.f : 1.f)*G*over*.8f*h; else f.va -= f.va*fminf(1.f, 7.f*h);
    if (wet) f.va -= f.va*fminf(1.f, 2.5f*h); f.va = fminf(fmaxf(f.va, -8.f), 8.f);
    float dl = gm > 1e-3f ? 1.f/gm : 0.f, dA = -gx*dl*ca - gz*dl*sa, dP = -gx*dl*pxx - gz*dl*pzz, gn = fminf(1.f, gm*2.5f);
    f.psi += (-3.2f*gn*dA*dP + f.vp*(f.rc - f.rb)/(f.L*rm))*h;   // it turns across the slope, and a crown at one end makes it roll in a curve like a cone
    f.mx += (pxx*f.vp + ca*f.va)*h; f.mz += (pzz*f.vp + sa*f.va)*h; f.rho += f.vp/rm*h;
  }
  if (fabsf(f.vp) + fabsf(f.va) > .25f) logHitPcs(f);
  if (fabsf(f.vp) + fabsf(f.va) > .05f || f.age < 12.f) logHitNature(f, dt);
  logFit(f, dt);
  if (fabsf(f.vp) > 2.5f) { f.snd -= dt; if (f.snd <= 0.f) { f.snd = .5f; float d2 = (f.mx - px)*(f.mx - px) + (f.mz - pz)*(f.mz - pz); if (d2 < 3600.f) sfx(17); } }
}
static void fallStep(Fell& f, float dt) {
  if (!f.boom && SPC[f.s].kind == 0) {   // the sound of a falling tree begins with the rush of its branches, the blow comes a second later: it is started when the trunk has one second left to the ground
    Fell g = f; float h = .05f, kf = 1.f + .45f*(1.f - f.w); for (int q = 0; q < 20; q++) { g.om += kf*14.7f/f.L*sinf(g.th)*h; g.om -= g.om*.06f*h; g.th += g.om*h; }
    float ox, oz; if (g.th > 1.9f || (g.th > .2f && fellTouch(g, &ox, &oz))) { f.boom = true; sfx(f.w > .12f ? 16 : 51); } }
  int n = (int)ceilf(dt/.016f); if (n < 1) n = 1; float h = dt/n, kf = 1.f + .45f*(1.f - f.w);   // a light tree falls quicker, a big one tips slowly and then comes down hard
  for (int q = 0; q < n && f.st == 0; q++) {
    f.om += kf*14.7f/f.L*sinf(f.th)*h; f.om -= f.om*.06f*h; float t0 = f.th; f.th += f.om*h; float ox = 0.f, oz = 0.f;
    if (f.om > 0.f && ((f.th > .2f && fellTouch(f, &ox, &oz)) || f.th > 1.9f)) {
      f.th = t0; float vt = f.om*f.L;
      if (f.th > 1.85f) { ox = f.bx + cosf(f.psi)*f.L*sinf(f.th)*.8f; oz = f.bz + sinf(f.psi)*f.L*sinf(f.th)*.8f; }
      if (vt > 1.5f) { if (!f.boom || f.bounce) sfx(17); int nd = (int)((4.f + 30.f*f.w)*fminf(1.f, vt/6.f)); float dx = cosf(f.psi), dz = sinf(f.psi);
        for (int i = 0; i < nd; i++) dustOne(ox + (rnd() - .5f)*f.rc*2.f, fg(ox, oz) + .1f, oz + (rnd() - .5f)*f.rc*2.f, dx, dz, 1.2f + 1.4f*f.w, .8f, 1); }
      if (vt > 2.2f && f.bounce < 1) { f.om = -f.om*.14f; f.bounce++; }   // the branches take the blow: one small bounce
      else { f.st = 1; float sn = sinf(f.th); f.mx = f.bx + cosf(f.psi)*f.L*.5f*sn; f.mz = f.bz + sinf(f.psi)*f.L*.5f*sn; f.phi = 1.5708f - f.th;
        f.vp = (rnd()*2.f - 1.f)*(.2f + .25f*vt)*(1.f - .7f*f.w)*(SPC[f.s].kind == 0 ? .3f : 1.f); f.va = 0.f; }
    }
  }
}
static void fellStep(float dt) {
  float rd = fminf(dt, .5f); if (dt > .05f) dt = .05f;
  for (size_t i = 0; i < fells.size();) {
    Fell& f = fells[i];
    if (f.c->hp[f.ci] > 0 || f.lie >= FLIE + FSNK) { fells[i] = fells.back(); fells.pop_back(); shDirty = true; continue; }   // it is gone (or the tree has grown back)
    f.age += dt; if (f.st == 1 || f.age > 12.f) f.lie += rd;
    if (hypotf(f.bx - px, f.bz - pz) < 260.f) { if (f.st == 0) fallStep(f, dt); else logStep(f, dt); }
    i++;
  }
  if (pcDbg()) {   // test hook: what is falling / lying, and the trees around
    static float fl[12*24], tn[6*10]; int nf = 0, nt = 0;
    for (const Fell& f : fells) if (nf < 24) { float* o = fl + nf*12; o[0] = (float)f.st; o[1] = f.bx; o[2] = f.by; o[3] = f.bz; o[4] = f.th; o[5] = f.mx; o[6] = f.mz; o[7] = f.vp; o[8] = f.va; o[9] = f.phi; o[10] = f.mass; o[11] = f.w; nf++; }
    int cx = (int)floorf(px/NCS), cz = (int)floorf(pz/NCS);
    for (int j = cz - 1; j <= cz + 1; j++) for (int i = cx - 1; i <= cx + 1; i++) { NChunk* c = ncFind(i, j); if (!c) continue;
      for (int k = 0; k < c->n; k++) { int ty = c->type[k]; if (ty < 20 || c->hp[k] <= 0 || SPC[ty - 20].kind != 0) continue; float d = hypotf(c->x[k] - px, c->z[k] - pz); if (d > 45.f) continue;
        int at = nt < 10 ? nt++ : -1; if (at < 0) { int w = 0; for (int q = 1; q < 10; q++) if (tn[q*6 + 5] > tn[w*6 + 5]) w = q; if (tn[w*6 + 5] > d) at = w; }
        if (at >= 0) { float* o = tn + at*6; o[0] = c->x[k]; o[1] = c->y[k]; o[2] = c->z[k]; o[3] = (float)ty; o[4] = c->sc[k]; o[5] = d; } } }
    flInfo(fl, nf*12, tn, nt*6);
  }
}
static void fellCollide() {   // the player against falling trunks and logs
  for (auto& f : fells) {
    if (hypotf(f.ax - px, f.az - pz) > f.L + 8.f && hypotf(f.bx - px, f.bz - pz) > f.L + 8.f) continue;
    float sink = fellSink(f); if (sink > f.rc + f.rb) continue;
    float dx = cosf(f.psi), dz = sinf(f.psi);
    if (f.st == 0) {
      if (!f.hurt && f.om > .35f && hp > 0.f) {
        float sn = sinf(f.th), cs = cosf(f.th);
        for (int i = 0; i < 8; i++) { float s = f.L*(.15f + .12f*i), x = f.bx + dx*s*sn, z = f.bz + dz*s*sn, y = f.by + s*cs, r = fellR(f, s) + .5f;
          if (hypotf(px - x, pz - z) < r && py < y + r && py + 1.8f > y - r) { f.hurt = true; if (!immOn()) hp -= 8.f + 30.f*f.w; px += dx*1.3f; pz += dz*1.3f; vy = fmaxf(vy, 3.f); hintTo("Дерево задело!"); break; } }
      }
    } else {
      float cp = cosf(f.phi), sp = sinf(f.phi); int ns = (int)fmaxf(2.f, f.L/.8f);
      for (int i = 0; i <= ns; i++) { float s = f.L*i/ns, x = f.bx + dx*s*cp, z = f.bz + dz*s*cp, y = f.by - sink + s*sp, r = f.rb*(1.f - .45f*s/f.L) + .02f;
        if (py > y + r*cp - .35f || py + 1.8f < y - r) continue;
        float ex = px - x, ez = pz - z, d = hypotf(ex, ez), rr = r + .42f; if (d < rr && d > 1e-4f) { px = x + ex/d*rr; pz = z + ez/d*rr; } }
    }
  }
}
// the cut end of the log with a few broken roots (plain coloured triangles)
static float fh(float s, int i) { float x = sinf(s*127.1f + i*311.7f)*43758.5453f; return x - floorf(x); }
static void barkCol(int s, float* c) {
  if (s <= 2) { c[0] = .30f; c[1] = .24f; c[2] = .18f; } else if (s <= 5) { c[0] = .80f; c[1] = .78f; c[2] = .72f; } else if (s <= 8) { c[0] = .36f; c[1] = .25f; c[2] = .17f; }
  else if (s >= 13 && s <= 14) { c[0] = .30f; c[1] = .46f; c[2] = .24f; } else { c[0] = .40f; c[1] = .33f; c[2] = .24f; }
}
static void tube(const float (*P)[3], const float* Rd, int n, const float* col, float sd, float shade) {   // a tapered tube along a polyline (6 sides), open at both ends
  const int NS = 6; float ring[8][NS][3];
  for (int j = 0; j < n; j++) {
    int a = j > 0 ? j - 1 : 0, b = j < n - 1 ? j + 1 : n - 1; float t[3] = {P[b][0] - P[a][0], P[b][1] - P[a][1], P[b][2] - P[a][2]}, l = sqrtf(t[0]*t[0] + t[1]*t[1] + t[2]*t[2]) + 1e-6f; for (int i = 0; i < 3; i++) t[i] /= l;
    float v0[3] = {0.f, 1.f, 0.f}; if (fabsf(t[1]) > .9f) { v0[0] = 1.f; v0[1] = 0.f; }
    float n1[3] = {t[1]*v0[2] - t[2]*v0[1], t[2]*v0[0] - t[0]*v0[2], t[0]*v0[1] - t[1]*v0[0]}; float l1 = sqrtf(n1[0]*n1[0] + n1[1]*n1[1] + n1[2]*n1[2]) + 1e-6f; for (int i = 0; i < 3; i++) n1[i] /= l1;
    float n2[3] = {t[1]*n1[2] - t[2]*n1[1], t[2]*n1[0] - t[0]*n1[2], t[0]*n1[1] - t[1]*n1[0]};
    for (int i = 0; i < NS; i++) { float an = i*6.2832f/NS, cs = cosf(an)*Rd[j], sn = sinf(an)*Rd[j]; for (int k = 0; k < 3; k++) ring[j][i][k] = P[j][k] + n1[k]*cs + n2[k]*sn; }
  }
  for (int j = 0; j < n - 1; j++) for (int i = 0; i < NS; i++) { int i2 = (i + 1) % NS; float k = shade*(.86f + .28f*fh(sd, j*7 + i));
    const float* a = ring[j][i]; const float* b = ring[j][i2]; const float* c = ring[j + 1][i2]; const float* d = ring[j + 1][i];
    tv(a[0], a[1], a[2], col[0]*k, col[1]*k, col[2]*k); tv(b[0], b[1], b[2], col[0]*k, col[1]*k, col[2]*k); tv(c[0], c[1], c[2], col[0]*k, col[1]*k, col[2]*k);
    tv(a[0], a[1], a[2], col[0]*k, col[1]*k, col[2]*k); tv(c[0], c[1], c[2], col[0]*k, col[1]*k, col[2]*k); tv(d[0], d[1], d[2], col[0]*k, col[1]*k, col[2]*k); }
}
static void fellButt(const Fell& f, float dy) {   // the cut foot of the log with a few broken roots, in the log's own frame
  float R[9], bc[3]; fellRot(f, R); float B[3] = {f.bx, f.by - dy, f.bz}; barkCol(f.s, bc);
  auto W = [&](float lx, float ly, float lz, float r, float g, float b) { tv(B[0] + R[0]*lx + R[1]*ly + R[2]*lz, B[1] + R[3]*lx + R[4]*ly + R[5]*lz, B[2] + R[6]*lx + R[7]*ly + R[8]*lz, r, g, b); };
  float rd = f.rb*1.12f; const int N = 12;
  for (int i = 0; i < N; i++) { float a0 = i*6.2832f/N, a1 = (i + 1)*6.2832f/N, k = .9f + .16f*fh(f.seed, i + 200);
    W(0.f, -.03f, 0.f, .84f*k, .69f*k, .46f*k); W(cosf(a0)*rd, 0.f, sinf(a0)*rd, .70f*k, .54f*k, .35f*k); W(cosf(a1)*rd, 0.f, sinf(a1)*rd, .70f*k, .54f*k, .35f*k); }
  int nr = 5 + (int)(fh(f.seed, 98)*3.f);
  for (int j = 0; j < nr; j++) {
    float ang = j*6.2832f/nr + (fh(f.seed, 160 + j) - .5f)*.6f, ca = cosf(ang), sa = sinf(ang), len = f.rb*(1.2f + 1.4f*fh(f.seed, 180 + j)), P[4][3], Rd[4], w[3];
    for (int t = 0; t < 4; t++) { float u = t/3.f, d = f.rb*(.8f + 1.5f*u*len/f.rb*.5f), ly = .1f - u*len*.55f*(1.f + .5f*fh(f.seed, 190 + j));
      w[0] = ca*d; w[1] = ly; w[2] = sa*d; for (int k = 0; k < 3; k++) { P[t][k] = w[k]; } Rd[t] = fmaxf(f.rb*.3f*(1.f - .75f*u), .012f); }
    float WP[4][3]; for (int t = 0; t < 4; t++) { float lx = P[t][0], ly = P[t][1], lz = P[t][2]; WP[t][0] = B[0] + R[0]*lx + R[1]*ly + R[2]*lz; WP[t][1] = B[1] + R[3]*lx + R[4]*ly + R[5]*lz; WP[t][2] = B[2] + R[6]*lx + R[7]*ly + R[8]*lz; }
    static const float ROOT[3] = {.24f, .18f, .13f}; tube(WP, Rd, 4, ROOT, f.seed + 50 + j, .9f); }
}
static void fellDraw() {
  for (Fell& f : fells) {
    float dx = f.ax - px, dz = f.az - pz; if (dx*dx + dz*dz > 14400.f) continue;
    float R = f.L + 4.f, sink = fellSink(f), dyS = sink; if (!inFrus(fr, f.ax - R, f.y - R, f.az - R, f.ax + R, f.y + R, f.az + R)) continue;
    if (sink < f.rc + f.rb) fellButt(f, dyS);
  }
}
static bool nodeRay(NChunk* c, int k, const float* o, const float* d, float tmax, float& t) {   // the ray against one tree / boulder
  int ty = c->type[k];
  if (ty >= 20) {
    int s = ty - 20; const TrSp& ts = TS[s]; float sc = c->sc[k], R = (ts.hok ? ts.tr : SPC[s].rad*.6f)*sc, ax, az; treeAxle(c, k, ax, az);
    float Rc = fmaxf(R*2.4f, R + .3f) + .1f; if (SPC[s].kind >= 2) { Rc = ts.R*sc + .15f; ax = c->x[k]; az = c->z[k]; }
    if (segD2(o[0], o[2], d[0], d[2], tmax, ax, az) > Rc*Rc) return false;
    if (!ts.hok) {   // no trunk mesh: a plain cylinder
      float a2 = d[0]*d[0] + d[2]*d[2], ex = o[0] - ax, ez = o[2] - az, b2 = 2.f*(ex*d[0] + ez*d[2]), c2 = ex*ex + ez*ez - R*R, ds = b2*b2 - 4.f*a2*c2; if (a2 < 1e-8f || ds < 0.f) return false;
      float tt = (-b2 - sqrtf(ds))/(2.f*a2); float yy = o[1] + d[1]*tt; if (tt < 0.f || tt > tmax || yy < c->y[k] || yy > c->y[k] + 3.f*sc) return false; t = tt; return true; }
    float a = c->rt[k], ca = cosf(a), sa = sinf(a), ox = (o[0] - c->x[k])/sc, oy = (o[1] - c->y[k])/sc, oz = (o[2] - c->z[k])/sc;   // into the model's space (yaw and scale of the instance undone)
    float Om[3] = {ca*ox - sa*oz, oy, sa*ox + ca*oz}, Dm[3] = {ca*d[0] - sa*d[2], d[1], sa*d[0] + ca*d[2]}, tm;
    if (rayMesh(ts.hit.data(), (int)ts.hit.size()/9, Om, Dm, tmax/sc, tm, 0) < 0) return false; t = tm*sc; return true;
  }
  if (segD2(o[0], o[2], d[0], d[2], tmax, c->x[k], c->z[k]) > 1.7f*1.7f) return false;
  rockMesh(c, k); if (rayMesh(rkTri.data(), (int)rkTri.size()/9, o, d, tmax, t, 0) >= 0) return true;
  if (c->type[k] >= 20) return false;
  int L = t3Tier(c->hp[k]); float r = L == 2 ? .95f : .7f, yt = c->y[k] + NH*(L == 2 ? .9f : L == 1 ? .6f : .36f);   // an ore boulder: a blow through a crack still counts
  float ex = o[0] - c->x[k], ez = o[2] - c->z[k], a2 = d[0]*d[0] + d[2]*d[2], b2 = 2.f*(ex*d[0] + ez*d[2]), ds = b2*b2 - 4.f*a2*(ex*ex + ez*ez - r*r); if (a2 < 1e-8f || ds < 0.f) return false;
  float t0 = (-b2 - sqrtf(ds))/(2.f*a2), t1 = (-b2 + sqrtf(ds))/(2.f*a2), y0 = o[1] + d[1]*t0;
  if (y0 > yt && d[1] < 0.f) { t0 = (yt - o[1])/d[1]; if (t0 > t1) return false; y0 = yt; }   // through the top
  if (t0 < 0.f || t0 > tmax || y0 > yt + .01f || y0 < c->y[k]) return false; t = t0; return true;
}
static bool pickNode(const float* o, const float* d, float reach, NChunk*& bc, int& bi, float& bt) {   // the nearest tree / boulder the ray touches within the reach
  bc = 0; bi = -1; bt = reach; int cxn = (int)floorf(px/NCS), czn = (int)floorf(pz/NCS);
  for (int j = czn - 1; j <= czn + 1; j++) for (int i = cxn - 1; i <= cxn + 1; i++) {
    NChunk* c = ncFind(i, j); if (!c) continue;
    for (int k = 0; k < c->n; k++) {
      int ty = c->type[k]; if (c->hp[k] <= 0 || (ty >= 20 && SPC[ty - 20].kind == 1)) continue;
      float dx = c->x[k] - px, dz = c->z[k] - pz, rr = reach + 3.5f; if (dx*dx + dz*dz > rr*rr) continue;
      float t; if (nodeRay(c, k, o, d, bt, t) && t < bt) { bt = t; bc = c; bi = k; }
    }
  }
  return bc != 0;
}
struct Spark { bool on; int cx, cz, k, hp, ty; float p[3], hr; vector<V> v; float born; };   // v: the patch of a tree's cross   // the weak spot of the tree / boulder the player faces: its place, radius and the patch that shows it
static Spark spk = {false, 0, 0, -1, -1, 0, {0.f, 0.f, 0.f}, .2f, vector<V>()};
static void sparkBuild(NChunk* c, int k) {
  spk.on = false; spk.v.clear(); spk.cx = c->cx; spk.cz = c->cz; spk.k = k; spk.hp = c->hp[k];
  int ty = c->type[k]; float nx = c->x[k], ny = c->y[k], nz = c->z[k], hpv = (float)c->hp[k];
  float h1 = fmodf(hsh((int)(nx*3.f), (int)(nz*5.f), 1) + hpv*.381966f, 1.f), h2 = fmodf(hsh((int)(nz*3.f) + 5, (int)(nx*5.f) - 9, 2) + hpv*.618034f, 1.f);   // golden-ratio steps: after every hit the spot jumps clearly away from the last one
  const int G = 6; float gp[(G + 1)*(G + 1)][3];
  bool cac = ty >= 20 && SPC[ty - 20].kind >= 2 && TS[ty - 20].hok;
  if (cac) {   // a cactus (arms, ribs, pads): the mark lies on a real triangle that faces the player and is not hidden (a ray from an axle would come out in the air beside the arm)
    int s = ty - 20; const TrSp& ts = TS[s]; float sc = c->sc[k], a = c->rt[k], ca = cosf(a), sa = sinf(a); const float* T = ts.hit.data(); int nt = (int)ts.hit.size()/9;
    float ex = (px - nx)/sc, ez = (pz - nz)/sc, E[3] = {ca*ex - sa*ez, (py + eyeH() - ny)/sc, sa*ex + ca*ez}, Hm = ts.bb[4];   // the eye in the model's space
    auto triN = [](const float* q, float* n) { float e1[3] = {q[3] - q[0], q[4] - q[1], q[5] - q[2]}, e2[3] = {q[6] - q[0], q[7] - q[1], q[8] - q[2]};
      n[0] = e1[1]*e2[2] - e1[2]*e2[1]; n[1] = e1[2]*e2[0] - e1[0]*e2[2]; n[2] = e1[0]*e2[1] - e1[1]*e2[0]; float l = sqrtf(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]); if (l < 1e-9f) return false; n[0] /= l; n[1] /= l; n[2] /= l; return true; };
    vector<int> el; int ne = 0; bool vis = false; float m[3] = {0.f, 1.f, 0.f}, n[3] = {0.f, 0.f, 1.f}, el2 = hypotf(E[0], E[2]) + 1e-6f;
    for (int pass = 0; pass < 4 && !vis; pass++) {   // outer triangles that look straight at the player, close to the line eye - axis, between the hip and the shoulder; the wider and flatter the later passes; the first one nothing stands in front of wins
      float lo = pass < 2 ? fminf(.5f, .3f*Hm*sc)/sc : -9.f, hi = pass < 2 ? fminf(1.9f, .8f*Hm*sc)/sc : 99.f, fc = pass == 0 ? .75f : pass == 1 ? .5f : .35f, lat = pass == 0 ? .4f/sc : pass == 1 ? .8f/sc : 99.f; el.clear();
      for (int i = 0; i < nt; i++) { const float* q = T + i*9; float my = (q[1] + q[4] + q[7])/3.f; if (my < lo || my > hi) continue; float nn[3]; if (!triN(q, nn)) continue;
        float mx = (q[0] + q[3] + q[6])/3.f, mz = (q[2] + q[5] + q[8])/3.f, dx = E[0] - mx, dy = E[1] - my, dz = E[2] - mz, dl = sqrtf(dx*dx + dy*dy + dz*dz) + 1e-6f, dd = (nn[0]*dx + nn[1]*dy + nn[2]*dz)/dl;
        if (dl*sc > 7.f || fabsf(E[0]*mz - E[2]*mx)/el2 > lat || (pass < 3 ? dd < fc : fabsf(dd) < .1f)) continue; el.push_back(i); }   // the winding of the model faces outwards
      ne = (int)el.size(); if (!ne) continue;
      unsigned st = (unsigned)(h1*65521.f + h2*40503.f) % (unsigned)ne, sp = ne > 1 ? 7919u % (unsigned)ne : 1u; if (!sp) sp = 1;
      for (int tr2 = 0; tr2 < ne && tr2 < 64; tr2++) {
        const float* q = T + el[(st + (unsigned)tr2*sp) % (unsigned)ne]*9; for (int e = 0; e < 3; e++) m[e] = (q[e] + q[3 + e] + q[6 + e])/3.f; triN(q, n);
        float d[3] = {m[0] - E[0], m[1] - E[1], m[2] - E[2]}, dl = sqrtf(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]) + 1e-6f; d[0] /= dl; d[1] /= dl; d[2] /= dl;   // from the eye to the place
        if (n[0]*d[0] + n[1]*d[1] + n[2]*d[2] > 0.f) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; }
        float tb; rayMesh(T, nt, E, d, dl + .05f, tb, 0); if (tb > dl - .04f) { vis = true; break; }   // nothing in front of it: the player sees this place
      }
    }
    float hs = .21f, up[3] = {0.f, 1.f, 0.f}; if (fabsf(n[1]) > .9f) { up[0] = 1.f; up[1] = 0.f; }
    float t1[3] = {n[1]*up[2] - n[2]*up[1], n[2]*up[0] - n[0]*up[2], n[0]*up[1] - n[1]*up[0]}, l1 = sqrtf(t1[0]*t1[0] + t1[1]*t1[1] + t1[2]*t1[2]) + 1e-9f; for (int e = 0; e < 3; e++) t1[e] /= l1;
    float t2[3] = {t1[1]*n[2] - t1[2]*n[1], t1[2]*n[0] - t1[0]*n[2], t1[0]*n[1] - t1[1]*n[0]};   // up along the surface
    vector<float> loc; float r2 = 1.f/(sc*sc); for (int i = 0; i < nt; i++) { const float* q = T + i*9; bool near = false;   // only the triangles within a metre of the mark take part in the 49 rays
      for (int v = 0; v < 3 && !near; v++) { float dx = q[v*3] - m[0], dy = q[v*3 + 1] - m[1], dz = q[v*3 + 2] - m[2]; near = dx*dx + dy*dy + dz*dz < r2; } if (near) loc.insert(loc.end(), q, q + 9); }
    int nl = (int)loc.size()/9;
    const int FN = 2*G; float hh[FN + 1][FN + 1];   // the ribs of a cactus are a few cm deep: the height of the surface is measured on a grid twice as fine, and every corner of the patch takes the highest point around it, so the patch rests on the ribs and does not sink into them
    for (int j = 0; j <= FN; j++) for (int i = 0; i <= FN; i++) {
      float u = (i - FN*.5f)/(FN*.5f)*hs/sc, w = (j - FN*.5f)/(FN*.5f)*hs/sc, P0[3], D[3] = {-n[0], -n[1], -n[2]}, tb, N2[3];
      for (int e = 0; e < 3; e++) P0[e] = m[e] + t1[e]*u + t2[e]*w + n[e]*.15f/sc;
      int bi = nl ? rayMesh(loc.data(), nl, P0, D, .45f/sc, tb, N2) : -1; hh[j][i] = bi >= 0 ? .15f/sc - tb : 0.f;
    }
    for (int j = 0; j <= G; j++) for (int i = 0; i <= G; i++) {
      float hm = -1e9f; for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) { int fi = min(max(2*i + a, 0), FN), fj = min(max(2*j + b, 0), FN); hm = fmaxf(hm, hh[fj][fi]); }
      float u = (i - G*.5f)/(G*.5f)*hs/sc, w = (j - G*.5f)/(G*.5f)*hs/sc, S[3];
      for (int e = 0; e < 3; e++) S[e] = m[e] + t1[e]*u + t2[e]*w + n[e]*(hm + .02f/sc);
      float* g = gp[j*(G + 1) + i]; g[0] = nx + sc*(ca*S[0] + sa*S[2]); g[1] = ny + sc*S[1]; g[2] = nz + sc*(-sa*S[0] + ca*S[2]);
    }
    spk.hr = hs;
    { float dbg[49*3 + 20]; for (int q = 0; q < 49; q++) for (int e = 0; e < 3; e++) dbg[q*3 + e] = gp[q][e]; float* o = dbg + 147; o[0] = nx; o[1] = ny; o[2] = nz; o[3] = a; o[4] = sc; o[5] = E[0]; o[6] = E[1]; o[7] = E[2]; o[8] = m[0]; o[9] = m[1]; o[10] = m[2]; o[11] = n[0]; o[12] = n[1]; o[13] = n[2]; o[14] = (float)ne; o[15] = (float)nl; o[16] = (float)nt; o[17] = hs; o[18] = vis ? 1.f : 0.f; o[19] = 0.f; sparkDbg(dbg, 167); }
  } else if (ty >= 20) {
    int s = ty - 20; const TrSp& ts = TS[s]; float sc = c->sc[k], a = c->rt[k], ca = cosf(a), sa = sinf(a), trm = ts.hok ? ts.tr : SPC[s].rad*.6f, R = trm*sc, ax, az; treeAxle(c, k, ax, az);
    float hs = fminf(.23f, fmaxf(.11f, R*1.1f)), to = atan2f(pz - az, px - ax), best = 1e9f, hm = 1.3f/sc, th = 0.f, lx = ts.hok ? ts.tcx : 0.f, lz = ts.hok ? ts.tcz : 0.f, tr = trm, psi = 0.f; int nb = 0;
    float top = ts.npr > 6 ? (ts.npr - 1)*.1f - hs/sc - .04f : 99.f; static vector<float> Lt; Lt.clear();   // only the triangles of these heights
    for (size_t i = 0; i + 8 < ts.hit.size(); i += 9) { const float* q = &ts.hit[i]; if (fmaxf(fmaxf(q[1], q[4]), q[7]) > .6f/sc && fminf(fminf(q[1], q[4]), q[7]) < 2.1f/sc) Lt.insert(Lt.end(), q, q + 9); }
    int nl = (int)Lt.size()/9; auto axis = [&](float y, float& x, float& z, float& r) { if (ts.npr < 2) { x = ts.hok ? ts.tcx : 0.f; z = ts.hok ? ts.tcz : 0.f; r = trm; return; } float f = fminf(fmaxf((y - .02f)*10.f, 0.f), ts.npr - 1.001f); int i = (int)f; f -= i; const float *a = ts.pr[i], *b = ts.pr[i + 1]; x = a[0] + (b[0] - a[0])*f; z = a[1] + (b[1] - a[1])*f; r = a[2] + (b[2] - a[2])*f; };
    auto toM = [&](float ang) { float wx = cosf(ang), wz = sinf(ang); return atan2f(sa*wx + ca*wz, ca*wx - sa*wz); };
    for (int cn = 0; cn < 28 && best > 0.f; cn++) {   // facing the player, a little to the side, between the hip and the shoulder; where a branch or a stub grows the next place is tried
      float q1 = fmodf(h1 + cn*.381966f, 1.f), q2 = fmodf(h2 + cn*.618034f, 1.f), y = fminf((1.05f + .75f*q2)/sc, fmaxf(top, .5f)), t0 = toM(to + (q1 - .5f)*(.9f + .03f*cn)), ps = 0.f, bad = 0.f; if (!nl) { hm = y; th = t0; psi = fminf(hs/fmaxf(R, .05f), 1.1f); axis(y, lx, lz, tr); break; }
      for (int j = -2; j <= 2; j++) { float x, z, rr; axis(y + j*.55f*hs/sc, x, z, rr); if (!j) ps = fminf(hs/fmaxf(rr*sc, .05f), 1.1f); }
      for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) { float x, z, rr, tb, ym = y + j*.55f*hs/sc, t2 = t0 + i*.55f*ps, d[3] = {cosf(t2), 0.f, sinf(t2)}; axis(ym, x, z, rr); float O[3] = {x, ym, z}, far = rr + .5f/sc, P[3] = {x + d[0]*far, ym, z + d[2]*far}, e[3] = {-d[0], 0.f, -d[2]}, tc;
        if (rayMesh(Lt.data(), nl, O, d, far*2.f, tb, 0) < 0 || tb > rr*1.25f || tb < rr*.72f) bad += 1.f; if (rayMesh(Lt.data(), nl, P, e, far, tc, 0) >= 0 && tc < .5f/sc - rr*.25f) bad += 1.f; }   // from the inside: the bark is where the trunk ends; from the outside: nothing in front of it
      if (bad < best) { best = bad; nb = cn; hm = y; th = t0; psi = ps; } }
    for (int j = 0; j <= G; j++) for (int i = 0; i <= G; i++) {
      float u = (i - G*.5f)/(G*.5f), w = (j - G*.5f)/(G*.5f), t2 = th + u*psi, ym = hm + w*hs/sc, dx = cosf(t2), dz = sinf(t2); axis(ym, lx, lz, tr); float tb = tr, O[3] = {lx, ym, lz}, D[3] = {dx, 0.f, dz}, t3;
      if (nl && rayMesh(Lt.data(), nl, O, D, tr*3.f + .5f, t3, 0) >= 0) tb = fminf(fmaxf(t3, tr*.75f), tr*1.25f);
      tb += .018f/sc; float mx = lx + dx*tb, mz = lz + dz*tb;
      gp[j*(G + 1) + i][0] = c->x[k] + sc*(ca*mx + sa*mz); gp[j*(G + 1) + i][1] = c->y[k] + sc*ym; gp[j*(G + 1) + i][2] = c->z[k] + sc*(-sa*mx + ca*mz);
    }
    { float dbg[8] = {best, (float)nb, tr*sc, hm*sc, top*sc, (float)ts.npr, (float)nl, hs}; sparkDbg(dbg, 8); }
    spk.hr = hs;
  } else {   // a boulder: the glint sits on the side of the level being broken that faces the player (looked for from outside, so a groove does not matter)
    rockMesh(c, k); const float* M = rkTri.data(); int nt = (int)rkTri.size()/9, L = t3Tier(c->hp[k]);
    float C[3] = {nx, ny + NH*(L == 2 ? .6f : L == 1 ? .4f : .18f), nz}, want = atan2f(pz - nz, px - nx), S[3] = {nx, C[1], nz};
    for (int tr = 0; tr < 8; tr++) {
      float a1 = fmodf(h1 + tr*.381966f, 1.f), a2 = fmodf(h2 + tr*.618034f, 1.f), ang = want + (a1 - .5f)*1.3f, el = (L == 2 ? .15f : .08f) + .45f*a2;
      float u0[3] = {cosf(ang)*cosf(el), sinf(el), sinf(ang)*cosf(el)}, O[3], D[3], tb; for (int q = 0; q < 3; q++) { O[q] = C[q] + u0[q]*3.f; D[q] = -u0[q]; }
      if (rayMesh(M, nt, O, D, 3.f, tb, 0) < 0) continue;
      for (int q = 0; q < 3; q++) S[q] = O[q] + D[q]*tb + u0[q]*.03f;
      if (S[1] > meshH(S[0], S[2]) + .14f) break;   // above the ground
    }
    for (int q = 0; q < 3; q++) spk.p[q] = S[q];
    spk.hr = .27f; spk.born = -1.f; spk.on = true; spk.ty = ty; sparkInfo(spk.p[0], spk.p[1], spk.p[2], spk.hr, 1, spk.ty); return;
  }
  const float* ce = gp[(G/2)*(G + 1) + G/2]; spk.p[0] = ce[0]; spk.p[1] = ce[1]; spk.p[2] = ce[2];
  spk.born = -1.f;
  int cell = (int)(h1*997.f) & 3; bool mir = ((int)(h2*991.f) & 1) != 0;
  for (int j = 0; j < G; j++) for (int i = 0; i < G; i++) {
    int q[4] = {j*(G + 1) + i, j*(G + 1) + i + 1, (j + 1)*(G + 1) + i + 1, (j + 1)*(G + 1) + i}; int uu[4] = {i, i + 1, i + 1, i}, vv[4] = {j, j, j + 1, j + 1}; int tri[6] = {0, 1, 2, 0, 2, 3};
    for (int m = 0; m < 6; m++) { int e = tri[m]; float tu = uu[e]/(float)G; if (mir) tu = 1.f - tu; spk.v.push_back({gp[q[e]][0], gp[q[e]][1], gp[q[e]][2], (tu + (cell & 1))*.5f, (vv[e]/(float)G + (cell >> 1))*.5f, 0.f}); }   // the colour slot carries the place in the atlas of crosses
  }
  spk.on = true; spk.ty = ty; sparkInfo(spk.p[0], spk.p[1], spk.p[2], spk.hr, 1, spk.ty);
}
static void sparkFocus() {   // every frame: the nearest tree / boulder in front of the player gets its weak spot (rebuilt only when the node or its hit points change)
  NChunk* bc = 0; int bi = -1; float bd = 7.5f, fx = -sinf(yaw), fz = -cosf(yaw), cxn = floorf(px/NCS), czn = floorf(pz/NCS);
  if (mode == 0 && !invOpen && ugP < 0) for (int j = (int)czn - 1; j <= (int)czn + 1; j++) for (int i = (int)cxn - 1; i <= (int)cxn + 1; i++) {
    NChunk* c = ncFind(i, j); if (!c) continue;
    for (int k = 0; k < c->n; k++) {
      int ty = c->type[k]; if (c->hp[k] <= 0) continue; if (ty >= 20) { int kd = SPC[ty - 20].kind; if (kd == 1 || kd == 2) continue; }
      float dx = c->x[k] - px, dz = c->z[k] - pz, d = sqrtf(dx*dx + dz*dz);
      if (d < bd && dx*fx + dz*fz > .8f*d) { bd = d; bc = c; bi = k; }
    }
  }
  if (bc && bc->hp[bi] >= nodeHp(bc->type[bi])) bc = 0;   // nothing shows until it has been struck once
  if (!bc) { if (spk.on) sparkInfo(0.f, 0.f, 0.f, 0.f, 0, 0); spk.on = false; spk.cx = spk.cz = 0; spk.k = -1; return; }
  if (!(spk.on && spk.cx == bc->cx && spk.cz == bc->cz && spk.k == bi && spk.hp == bc->hp[bi])) sparkBuild(bc, bi);
}
static bool sparkHit(NChunk* c, int k, const float* o, const float* d, float bt) {
  if (c->hp[k] >= nodeHp(c->type[k])) return false;   // the first blow only brings the mark out   // does the swing pass through the weak spot? The ray (eye o, direction d) must go within the radius of its centre, and what it hit (at bt) must not be a surface well in front of it
  if (!(spk.on && spk.cx == c->cx && spk.cz == c->cz && spk.k == k && spk.hp == c->hp[k])) sparkBuild(c, k);
  float w[3] = {spk.p[0] - o[0], spk.p[1] - o[1], spk.p[2] - o[2]}, tc = w[0]*d[0] + w[1]*d[1] + w[2]*d[2]; if (tc < 0.f) return false;
  return w[0]*w[0] + w[1]*w[1] + w[2]*w[2] - tc*tc < spk.hr*spk.hr && tc <= bt + .2f;   // (the ribbed skin of a cactus has cracks: the ray can slip through to the far wall right at the spot)
}
static int strikePick(float& d) {   // the piece of a building the axe reaches, nearer than d
  static vector<int> l; pcNear(px, pz, 7.f, l); float cp = cosf(pitch), ho; Ray r = {{px, py + eyeH(), pz}, {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}}; int b = -1; for (int i : l) { float t = hamRay(r, pcs[i], ho); if (t < d) { d = t; b = i; } } return b;
}
static void strikePc(int k, float t) {   // what one blow takes depends on what he holds (hitPt); only then the page shows how much is left
  Pc& p = pcs[k]; float cp = cosf(pitch), x = px - sinf(yaw)*cp*t, y = py + eyeH() + sinf(pitch)*t, z = pz - cosf(yaw)*cp*t; int tier = isBlockK(p.type) ? p.tier : matK(p.type, p.tier);
  p.hp = fmaxf(0.f, p.hp - hitPt(p, wpHeld())); if (p.hp < .05f) p.hp = 0.f; for (int i = 0; i < 5; i++) dustOne(x, y, z, (px - x)/fmaxf(t, .1f), (pz - z)/fmaxf(t, .1f), .8f, .3f, tier);
  hpInfo(pgT(p), p.tier, hpN(p), (int)hpMax(p)); int mk = matK(p.type, p.tier); sfx(27 + mk);
  if (p.hp <= 0.f) { if (isDoorK(p.type) || isItemK(p.type)) brkSet(p.id); hIdx = -1; demolish(k); sfx(31 + mk); }
}
static const char* wrongTool(int ty, int it) {   // every tool has its work, as in Rust: axes cut wood, pickaxes break stone and ore, the rock does both (but badly), the torch gathers nothing. 0: it is the right one; a bush gives nothing, anything breaks it
  const int kd = ty >= 20 ? SPC[ty - 20].kind : -1; if (kd == 1 || it == 16) return 0; const bool pick = it == 3 || it == 4; if (it == 17) return kd < 0 ? "Факелом не добыть: возьми кирку" : "Факелом не добыть: возьми топор";
  return kd < 0 ? (pick ? 0 : "Камень и руду добывают киркой") : !pick ? 0 : kd == 2 ? "Кактус рубят топором" : "Дерево рубят топором";
}
static void wrongHint(const char* w) { static double t = -9e9; double n = emscripten_get_now(); if (n - t > 2500.) { t = n; hintTo(w); } }
static void act() {
  cd = .4f; float fx = -sinf(yaw), fz = -cosf(yaw);
  if (ugDeep(py)) { sfx(5); return; }   // in the tunnel nothing of the surface can be struck or built
  if (mode == 4) { hammerAct(); return; }   // the mallet: upgrade / rotate / demolish the piece under the crosshair
  if (mode == 1 || mode == 2 || mode >= 5) { place(); return; }   // mode: 0 axe, 1 building plan, 2 door, 3 empty hands / any other item, 4 mallet
  if (mode == 3) { int k = usePick(); if (k >= 0 && isDoorK(pcs[k].type)) { doorToggle(pcs[k]); return; }   // only the door he looks at (with an axe he strikes it: doors are opened with their own button)
     if (hgt(px + fx*3, pz + fz*3) < -.2f) { thirst = fminf(100.f, thirst + 18); note(3, 0, 18); sfx(7); } return; }   // bare hands: drink, open doors, nothing to chop
  float cp = cosf(pitch), d[3] = {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}, o[3] = {px, py + eyeH(), pz}; NChunk* bc; int bi; float bt;
  const float rc = reachP(TOOLR); bool nd = pickNode(o, d, rc, bc, bi, bt); { float hb = nd ? bt : rc; int k = strikePick(hb); if (k >= 0) { strikePc(k, hb); return; } }
  if (!nd) {   // the crosshair is not on a trunk or a boulder: nothing is chopped
    if (hgt(px + fx*3, pz + fz*3) < -.2f) { thirst = fminf(100.f, thirst + 18); note(3, 0, 18); sfx(7); } else sfx(5);
    return;
  }
  int ty = bc->type[bi], kd = ty >= 20 ? SPC[ty - 20].kind : -1; if (const char* w = wrongTool(ty, wpHeld())) { wrongHint(w); sfx(ty >= 20 ? 28 : 29); return; } bc->mod = true;
  bool bonus = kd != 1 && kd != 2 && sparkHit(bc, bi, o, d, bt), last = false;
  bool node = ty == 1 || ty == 5 || ty == 6, tierDown = node && (bc->hp[bi] - 1) % 3 == 0;
  if (node) { t3Knock(bc, bi, o, d, bt); bc->c[bc->cell[bi]].dirty = true; shDirty = true; }
  if (--bc->hp[bi] <= 0) { last = true; bc->t[bi] = 60; bc->dead++; deadList.push_back(DeadRef{bc, bi}); bc->c[bc->cell[bi]].dirty = true; shDirty = true; dmFell(bc->x[bi], bc->z[bi], kd == 0 || kd == 3); if (kd == 0 || kd == 3) fellStart(bc, bi); }
  int m = bonus ? 2 : 1, hw = wpHeld(); const float tk = hw == 16 ? .6f : 1.f; auto part = [&](int n) { return (int)ceilf(n*tk - .01f); };   // 16 the rock: less than with a real tool
  if (kd == 0 || kd == 3) { int n = part(10*m); wood += n; note(bonus ? 2 : 1, 0, n); }
  else if (kd == 2) { thirst = fminf(100.f, thirst + 22); note(3, 0, 22); }
  else if (node) {   // every level broken off gives a bonus
    int got = part((ty == 1 ? 10 : 8)*m + (tierDown ? (ty == 1 ? 14 : 12) : 0)); (ty == 1 ? stone : ty == 5 ? mOre : sOre) += got;
    note(bonus ? 2 : 1, ty == 1 ? 1 : ty == 5 ? 5 : 6, got); if (tierDown && !last) sfx(10);
  }
  if (last && ty < 20) sfx(10); sfx(bonus ? (ty >= 20 ? 8 : 9) : ty < 20 ? 3 : kd == 2 ? 6 : kd == 1 ? 50 : 2);   // 10 the rock breaks; the blow itself: 2 axe in wood, 3 pick on a rock, 6 cactus, 50 a bush; 8 right on the red X, 9 on the star (instead of the usual one)
}
static void useAct() {   // «Использовать»: opens / closes the door the player looks at, drinks from the water in front of him, whatever he holds
  cd = .4f; float fx = -sinf(yaw), fz = -cosf(yaw);
  { int k = usePick(); if (k >= 0 && isDoorK(pcs[k].type)) { doorToggle(pcs[k]); return; } }   // only the door he looks at
  if (hgt(px + fx*3, pz + fz*3) < -.2f) { thirst = fminf(100.f, thirst + 18); note(3, 0, 18); sfx(7); return; }
}
// ---- streaming: everything near the player is generated / baked with a small time budget per frame, everything far away is released ----
static void resetWorldCaches() {
  for (auto& kv : tcm) { TChunk* c = kv.second; bufPut(c->vbo); bufPut(c->wvbo); bufPut(c->nvbo); c->vbo = c->wvbo = c->nvbo = 0; tcPool.push_back(c); } tcm.clear(); tcLast = 0; farClear(false); clClear(); ftClear(false);
  for (auto& kv : nchm) { NChunk* c = kv.second; for (int k = 0; k < 4; k++) cellFree(c->c[k]); delete c; } nchm.clear(); deadList.clear(); fells.clear();
  if (ngp) { delete ngp->c; delete ngp; ngp = 0; } rps = -1; oreCache.clear(); rwT.clear();
  for (auto& kv : gcm) { bufPut(kv.second->vbo); delete kv.second; } gcm.clear();
  for (auto& m : pmesh) bufPut(m.vbo); pmesh.assign(plats.size(), PlatMesh{0, 0});
  pcClear(); shDirty = true; spk.on = false; spk.k = -1; rkX = rkZ = 1e30f; shards.clear();
}
static void unloadFar() {
  for (auto it = tcm.begin(); it != tcm.end();) { TChunk* c = it->second; float dx = (c->cx + .5f)*80.f - px, dz = (c->cz + .5f)*80.f - pz;
    if (dx*dx + dz*dz > 360000.f) { bufPut(c->vbo); bufPut(c->wvbo); bufPut(c->nvbo); c->vbo = c->wvbo = c->nvbo = 0; tcPool.push_back(c); if (tcLast == c) tcLast = 0; it = tcm.erase(it); } else ++it; }
  for (auto it = nchm.begin(); it != nchm.end();) { NChunk* c = it->second; float dx = (c->cx + .5f)*64.f - px, dz = (c->cz + .5f)*64.f - pz;
    if (!c->mod && !c->dead && dx*dx + dz*dz > 360000.f) { for (int k = 0; k < 4; k++) cellFree(c->c[k]); delete c; it = nchm.erase(it); }   // generation is deterministic: it comes back identical
    else { if (dx*dx + dz*dz > 40000.f) for (int k = 0; k < 4; k++) if (c->c[k].built) cellFree(c->c[k]); ++it; } }
  for (auto it = gcm.begin(); it != gcm.end();) { GChunk* g = it->second; if (gcD2(g->cx, g->cz) > 6400.f) { bufPut(g->vbo); delete g; it = gcm.erase(it); } else ++it; }
}
static bool rdirty = true, rup = true;   // rup: the mask changed on the CPU and has to be uploaded to the GPU
static void roadSync() {   // keep the 256x256 unit road mask centred on the player (re-rasterised every 32 units); the grass bake and the terrain shader both read it
  float cx = floorf(px/32.f + .5f)*32.f - RWS*.5f, cz = floorf(pz/32.f + .5f)*32.f - RWS*.5f;
  bool far = fabsf(px - (rox + RWS*.5f)) > RWS*.5f - 40.f || fabsf(pz - (roz + RWS*.5f)) > RWS*.5f - 40.f;   // (a teleport: the old window is of no use at all)
  if (rdirty || far) { SLOW_BEGIN rasterWindow(px, pz); SLOW_END("road mask") rup = true; rdirty = false; rps = -1; }
  else {   // walking: the next window is rasterised into the second buffer, about a millisecond per frame, and swapped in when it is complete
    if (rps < 0 && (cx != rox || cz != roz)) { nox = cx; noz = cz; memset(rbuf2, 0, sizeof rbuf2); rsBuild(); rps = 0; }
    if (rps >= 0) { int n = rsTotal(); double t0 = emscripten_get_now(); while (rps < n && emscripten_get_now() - t0 < .8) { SLOW_BEGIN rasterStage(rbuf2, nox, noz, rps); SLOW_END("road mask part") rps++; }
      if (rps >= n) { memcpy(rbuf, rbuf2, sizeof rbuf); rox = nox; roz = noz; rup = true; rps = -1; } }
  }
}
static void streamWorld(bool force) {
  PROF_SCOPE(12);
  roadSync();   // after a teleport the mask is still the old one: grass baked with it would grow all over the new road
  double t0 = emscripten_get_now(); const double BUD = force ? 1e9 : 3.0; auto over = [&]() { return emscripten_get_now() - t0 > BUD; }; bool busy = false;
  int cx = (int)floorf(px/NCS), cz = (int)floorf(pz/NCS);
  static vector<pair<float, int> > ord;
  if (ord.empty()) for (int j = -3; j <= 3; j++) for (int i = -3; i <= 3; i++) ord.push_back(make_pair((float)(i*i + j*j), (j + 3)*7 + i + 3));
  if (!force || ord.size() == 49) sort(ord.begin(), ord.end());
  for (size_t q = 0; q < ord.size(); q++) {   // 1. node chunks, nearest first
    int i = cx + ord[q].second % 7 - 3, j = cz + ord[q].second / 7 - 3; if (ncFind(i, j)) continue; bool done; { SLOW_BEGIN done = ncGen(i, j); if (force) while (!done) done = ncGen(i, j); SLOW_END("node chunk") } busy = true; if (!done || over()) break; }   // a chunk is made in several small steps: the nearest unfinished one is continued next frame
  if (!over()) {   // 2. terrain blocks ahead of the player (physics and node placement need them anyway)
    int bx = (int)floorf(px/80.f), bz = (int)floorf(pz/80.f);
    for (int r = 0; r <= 3 && !over(); r++) for (int j = bz - r; j <= bz + r && !over(); j++) for (int i = bx - r; i <= bx + r; i++) { if (r && j != bz - r && j != bz + r && i != bx - r && i != bx + r) continue; if (!tcm.count(ckey(i, j))) { busy = true; if (!force) { if (!tcj.on || tcj.cx != i || tcj.cz != j) { tcj.on = true; tcj.cx = i; tcj.cz = j; tcj.st = 0; tcj.hi = -1e9f; } while (!over() && !tcRow(tcj)) {} if (over()) break; } { SLOW_BEGIN tcGet(i, j); SLOW_END("terrain block") } if (over()) break; } }
  }
  if (!over()) {   // 3. 32x32 batches: missing, dirty (harvested / respawned) or at a new detail level
    static vector<pair<float, int> > todo; todo.clear();
    for (int j = cz - 3; j <= cz + 3; j++) for (int i = cx - 3; i <= cx + 3; i++) { NChunk* c = ncFind(i, j); if (!c) continue;
      for (int k = 0; k < 4; k++) { float d2 = cellD2(i, j, k); if (d2 > 19600.f) continue; Cell& e = c->c[k]; int b = bandFor(d2, e.band);
        if (!e.built || e.dirty || b != e.band) todo.push_back(make_pair(d2, (((j - cz + 3)*7 + (i - cx + 3)) << 2) | k)); } }
    sort(todo.begin(), todo.end()); if (!todo.empty()) busy = true;
    for (size_t q = 0; q < todo.size(); q++) { int id = todo[q].second, k = id & 3, o = id >> 2, i = cx + o % 7 - 3, j = cz + o/7 - 3; NChunk* c = ncFind(i, j);
      { SLOW_BEGIN cellBuild(c, k, bandFor(todo[q].first, c->c[k].band)); SLOW_END("plant cell") } if (over() && !force) break; }
  }
  if (gqGr) {   // 4. grass blocks around the player, the nearest first. They get a little time in every frame, also when the other steps have used it all up (on a weak phone the grass never came otherwise)
    int gx = (int)floorf(px/GCN), gz = (int)floorf(pz/GCN);
    do {
      if (!gjob.on) { float bd = 1e9f; for (int j = gz - 2; j <= gz + 2; j++) for (int i = gx - 2; i <= gx + 2; i++) { float d2 = gcD2(i, j); if (d2 > (gqGr < 2 ? 400.f : 900.f)) continue; int want = d2 < (gqGr < 2 ? 1.f : 100.f) ? 0 : 1;
          auto it = gcm.find(ckey(i, j)); GChunk* g; if (it == gcm.end()) { g = new GChunk(); g->cx = i; g->cz = j; g->vbo = 0; g->n = 0; g->lod = -1; gcm[ckey(i, j)] = g; } else g = it->second;
          if (g->lod != want && (g->lod < 0 || (want == 0 ? d2 < (gqGr < 2 ? .01f : 81.f) : d2 > (gqGr < 2 ? 9.f : 144.f))) && d2 + (g->lod < 0 ? 0.f : 500.f) < bd) { bd = d2 + (g->lod < 0 ? 0.f : 500.f); gjob.on = true; gjob.cx = i; gjob.cz = j; gjob.lod = want; gjob.gx = 0; gjob.v.clear(); } } }
      if (!gjob.on) break; busy = true; SLOW_BEGIN grassJob(force, over); SLOW_END("grass rows")
    } while (force || !over());
  }
  if (!over()) { SLOW_BEGIN if (clStream(force, over)) busy = true; SLOW_END("cliff block") }   // 5. the big rocks and the far land
  if (!over()) { SLOW_BEGIN if (farStream(force, over)) busy = true; SLOW_END("far land block") }
  if (!over()) { SLOW_BEGIN if (ftStream(force, over)) busy = true; SLOW_END("far trees") }
  static int fc = 0; if (++fc % 120 == 0) { unloadFar(); farClear(true); ftClear(true); }
  strBusy = busy || over(); strQuiet = strBusy ? 0 : strQuiet + 1;
}
static int profNodes() { int n = 0; for (auto& kv : nchm) n += kv.second->n; return n; }
static int profChunks() { return (int)nchm.size(); }
static int shN = 2048;   // size of the shadow map (1024 on the light quality levels: a tile based graphics card loads and stores the whole picture for every piece that is drawn into it)
static void lightMat(float* LM, float lx, float ly, float lz) {   // orthographic sun view around the player, snapped to the shadow-map texel grid (no shimmering when the map is refreshed)
  ly = fmaxf(ly, .25f); float ll = sqrtf(lx*lx + ly*ly + lz*lz); lx /= ll; ly /= ll; lz /= ll;
  float ex = px + lx*100, ey = py + ly*100, ez = pz + lz*100, fx = -lx, fy = -ly, fz = -lz, ux = 0, uy = 1, uz = 0;
  if (ly > .95f) { uy = 0; uz = 1; }
  float rx = fy*uz - fz*uy, ry = fz*ux - fx*uz, rz = fx*uy - fy*ux, rl = sqrtf(rx*rx + ry*ry + rz*rz); rx /= rl; ry /= rl; rz /= rl;
  float vx = ry*fz - rz*fy, vy = rz*fx - rx*fz, vz = rx*fy - ry*fx;
  const float S = 34.f, nn = 20.f, ff = 180.f;
  { float ts = 2*S/(float)shN, a = ex*rx + ey*ry + ez*rz, b = ex*vx + ey*vy + ez*vz, da = floorf(a/ts + .5f)*ts - a, db = floorf(b/ts + .5f)*ts - b; ex += rx*da + vx*db; ey += ry*da + vy*db; ez += rz*da + vz*db; }
  float V4[16] = {rx, vx, -fx, 0,  ry, vy, -fy, 0,  rz, vz, -fz, 0,  -(rx*ex + ry*ey + rz*ez), -(vx*ex + vy*ey + vz*ez), fx*ex + fy*ey + fz*ez, 1};
  float Pl[16] = {1/S,0,0,0, 0,1/S,0,0, 0,0,-2/(ff-nn),0, 0,0,-(ff+nn)/(ff-nn),1};
  mul(LM, Pl, V4);
}
static float shL[3] = {0, 1, 0}, shCx = 1e9f, shCy = 0, shCz = 1e9f;
static float plyCastAng = 0.f;   // the angle the player model faces
// The shadow map is built in the background, piece by piece: a whole redraw is a hitch of tens of milliseconds on a tablet (it happens every second or two: the sun moves, the player walks,
// the ground streams in), so the map is cut into SH_G x SH_G tiles and a couple of tiles are drawn per frame into a second texture; when the last one is done the two textures swap.
// Every tile has its own culling frustum, so a tile only draws what touches it (vertex work is about the same as one full redraw, the fill work is spread over the frames).
static const int SH_G = 4;
static float shBLM[16]; static int shTi = -1; static bool shFirst = true;   // the matrix of the map being built; its next tile (-1 = nothing is being built); the very first map is drawn at once
static void shadowTiles(int a, int b) {   // tiles a..b-1 of the map being built (into shTexB through shFbo)
  PROF_SCOPE(3);
  glBindFramebuffer(GL_FRAMEBUFFER, shFbo); glViewport(0, 0, shN, shN); glEnable(GL_DEPTH_TEST); glEnable(GL_SCISSOR_TEST); glClearColor(1, 1, 1, 1);
  const int ts = shN / SH_G;
  for (int t = a; t < b; t++) {
    int gx = t % SH_G, gy = t / SH_G; glScissor(gx*ts, gy*ts, ts, ts); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    float x0 = -1.f + 2.f*gx/SH_G, x1 = -1.f + 2.f*(gx + 1)/SH_G, y0 = -1.f + 2.f*gy/SH_G, y1 = -1.f + 2.f*(gy + 1)/SH_G;
    float sx = 2.f/(x1 - x0), ox = -(x0 + x1)/(x1 - x0), sy = 2.f/(y1 - y0), oy = -(y0 + y1)/(y1 - y0), T[16];
    memcpy(T, shBLM, sizeof T);
    for (int c = 0; c < 4; c++) { T[c*4] = sx*shBLM[c*4] + ox*shBLM[c*4 + 3]; T[c*4 + 1] = sy*shBLM[c*4 + 1] + oy*shBLM[c*4 + 3]; }   // the matrix that maps the tile to the whole screen: its planes are the tile's frustum
    Frus lf; frustumFrom(lf, T);
    useV(V_SH); uMat(U_SLM, shBLM); uMat(U_SMM, ID4); uF(U_SINST, 0.f);
    drawCells(lf, 0, true); trDraw(lf, true); drawPlats(lf, true); drawPcsInst(lf, true); drawCliffs(lf, 1);
  }
  glDisable(GL_SCISSOR_TEST);
  glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs();
  glBindFramebuffer(GL_FRAMEBUFFER, 0); glViewport(0, 0, W, H); useTx();
}
static void shadowUpdate(const float* L0) {   // the shadow map is cached: a new one is started when the sun moved, the player left the middle of the box or a caster changed
  if (dbgF & 128) return;   // test hook: the shadow map is not redrawn (it keeps what it had), only the sampling in the shaders is measured
  const int NT = SH_G*SH_G;
  if (shTi < 0) {
    float dl = fabsf(L0[0] - shL[0]) + fabsf(L0[1] - shL[1]) + fabsf(L0[2] - shL[2]), dx = px - shCx, dy = py - shCy, dz = pz - shCz, d2 = dx*dx + dy*dy + dz*dz;
    if (!shDirty && dl < .004f && d2 < 16.f) return;   // the box reaches 34 units and the shadow fades from 27: a 4 unit step (plus the few frames a new map takes) does not show
    if (d2 > 2500.f) shFirst = true;   // teleported: the old map is of no use, draw the new one at once
    shDirty = false; shCx = px; shCy = py; shCz = pz; shL[0] = L0[0]; shL[1] = L0[1]; shL[2] = L0[2];
    lightMat(shBLM, L0[0], L0[1], L0[2]); shTi = 0;
  }
  int n = shFirst ? NT : gqLo ? 4 : 2; shadowTiles(shTi, shTi + n < NT ? shTi + n : NT); shTi += n;
  if (shTi >= NT) { swap(shTex, shTexB); swap(shFbo, shFboD); memcpy(shLM, shBLM, sizeof shLM); shTi = -1; shFirst = false; }   // done: the new map (and its matrix) goes to the screen shaders
}
static void setU(const float* A, const float* sky, float lit, float tx) { uMat(U_M, A); uV3(U_FOG, sky); uF(U_LIT, lit); if (gqLo || !gqWa) liteLight(lit); txOn = tx; txU = tx; useTx(); }
// ---- volumetric clouds ----
// A slab of cloud between y = 170 and 330, ray-marched (density from a tiling noise texture, one light sample towards the sun per step) into a small
// off-screen texture (a quarter of the screen width and height, half on "Ультра") at the START of the frame, before the screen is touched (no mid-frame
// render target switch on tile GPUs). After the opaque world the texture is laid over the screen with depth test LEQUAL on the far plane, so only
// the pixels where the sky is still visible read it (one texture fetch per pixel).
static const char* CVS = "attribute vec3 p;attribute vec3 c;varying vec3 vr;void main(){vr=c;gl_Position=vec4(p.xy,1.,1.);}";
static const char* CFS = "precision highp float;varying vec3 vr;uniform vec3 ey;uniform vec3 sd;uniform vec3 fog;uniform vec3 zen;uniform float lit;uniform float tm;uniform float ns;uniform float wsn;uniform sampler2D cn;"
  "const float B0=170.,B1=330.;"
  "float D(vec3 p){float h=(p.y-B0)/(B1-B0);vec2 q=p.xz*.00042+vec2(tm*.0007,tm*.00025);float cv=texture2D(cn,q).r;cv+=(texture2D(cn,q*1.9+vec2(h*.11,h*.07)).g-.5)*.18;"
  "float ht=clamp((cv-.43+.32*wsn)*2.6,0.,1.),dd=clamp((ht-h)*3.,0.,1.)*smoothstep(0.,.07,h)*step(h,1.);if(dd<=0.)return 0.;dd-=(texture2D(cn,q*3.7+vec2(h*.37,-h*.23)).a)*.3*(1.-dd*.5);return clamp(dd*1.6,0.,1.);}"
  "void main(){vec3 rd=normalize(vr);if(rd.y<.012){gl_FragColor=vec4(0.);return;}"
  "float t0=max((B0-ey.y)/rd.y,0.),t1=min((B1-ey.y)/rd.y,t0+520.),dt=(t1-t0)/ns,t=t0+dt*.5;"
  "vec3 L=normalize(sd);float si=clamp(L.y*2.5+.2,0.,1.),nt=1.-clamp(L.y*4.+.6,0.,1.),mu=dot(rd,L),ph=.85+.75*pow(max(mu,0.),8.);"
  "vec3 sc=mix(vec3(1.,.62,.38),vec3(1.05,.93,.77),smoothstep(.05,.4,L.y))*si*(1.-.6*wsn),ab=fog*.78+vec3(.05),at=mix(fog,zen,.35)*.95+vec3(.1);"
  "float T=1.;vec3 C=vec3(0.);for(int i=0;i<16;i++){if(float(i)>=ns||T<.04)break;vec3 p=ey+rd*t;float d=D(p);"
  "if(d>.001){float h=(p.y-B0)/(B1-B0),dl=D(p+L*28.)+D(p+L*70.)*.6,li=exp(-dl*1.8);vec3 col=sc*li*ph+mix(ab,at,h)*(.75+.25*li);float a=1.-exp(-d*dt*.018*(1.+.8*wsn));C+=T*a*col;T*=1.-a;}t+=dt;}"
  "if(T<1.){vec3 cu=C/(1.-T);cu=1.-exp(-2.1*cu);C=cu*(1.-T);}"   // soft highlight roll-off: the sunlit tops keep their shading instead of clipping to flat white
  "float fd=smoothstep(.012,.11,rd.y),al=(1.-T)*fd;C=mix(C*fd,fog*al,smoothstep(900.,4200.,t0)*.85);"
  "C*=mix(.45+.55*lit,.4,nt)*mix(vec3(1.),vec3(.55,.65,1.1),nt)*(1.-.3*wsn);gl_FragColor=vec4(C,al);}";
static const char* CCS = "precision mediump float;uniform sampler2D ct;uniform vec2 sc;uniform vec2 tx1;void main(){vec2 u=gl_FragCoord.xy*sc;gl_FragColor=.25*(texture2D(ct,u+vec2(tx1.x,tx1.y))+texture2D(ct,u+vec2(-tx1.x,tx1.y))+texture2D(ct,u+vec2(tx1.x,-tx1.y))+texture2D(ct,u-tx1));}";   // 4 bilinear taps = a soft tent filter over the small texture (no blocky up-scaling)
static GLuint cpProg = 0, ccProg = 0, cFbo = 0, cTex = 0, cnTex = 0; static int cW = 0, cH = 0, cloudDv = 4; static float cloudNs = 10; static GLint cpU[8], ccU[2];
static GLuint cProg(const char* vs, const char* fs) { GLuint p = glCreateProgram(); glAttachShader(p, sh(GL_VERTEX_SHADER, vs)); glAttachShader(p, sh(GL_FRAGMENT_SHADER, fs));
  glBindAttribLocation(p, 0, "p"); glBindAttribLocation(p, 1, "c"); glLinkProgram(p); return p; }
static const char* SFS = "precision highp float;varying vec3 vr;uniform vec3 sky;uniform vec3 zen;uniform vec3 sd;uniform float tw;uniform float wsn;"
  "void main(){vec3 r=normalize(vr);float y=r.y,t=smoothstep(0.,.7,y);vec3 L=normalize(sd);float mu=max(dot(r,L),0.),si=clamp(L.y*3.,0.,1.);vec3 c=mix(sky,zen,t);"
  "float q=mu*mu;q*=q;c=mix(c,vec3(1.,.5,.22),clamp(q*tw*.85*exp(-abs(y)*2.2),0.,.9));"   // the same orange haze as the fog of the ground (fgc), so the far hills join the sky
  "float g=tw*pow(mu,2.5)*exp(-max(y,0.)*1.5);c=mix(c,mix(vec3(1.,.42,.14),vec3(1.,.78,.42),pow(mu,12.)),clamp(g*.8,0.,.85));"   // the glow of the sunrise / sunset: a wide arch around the sun, orange outside, yellow near the sun
  "c=mix(c,vec3(.55,.5,.7),tw*.18*max(-dot(r,L),0.)*exp(-abs(y)*2.5)*(1.-t));"   // the cool pink-violet band on the opposite side of the sky
  "c+=vec3(1.,.8,.5)*pow(mu,60.)*.36*si+vec3(1.,.78,.5)*pow(mu,5.)*.06*si;"   // a warm halo and a golden haze around the sun at day
  "if(mu>.55){vec3 ax=abs(L.y)<.9?vec3(0.,1.,0.):vec3(1.,0.,0.),u=normalize(cross(L,ax));float a=atan(dot(r,cross(L,u)),dot(r,u))*3.8197,i0=floor(a),f=a-i0;f=f*f*(3.-2.*f);"
  "float h0=fract(sin(mod(i0,24.)*127.1)*43758.5453),h1=fract(sin(mod(i0+1.,24.)*127.1)*43758.5453),k0=fract(sin(mod(i0*2.,48.)*91.7)*23758.5453),k1=fract(sin(mod(i0*2.+2.,48.)*91.7)*23758.5453);"
  "float rs=mix(h0,h1,f)*.6+mix(k0,k1,f)*.4;c+=vec3(1.,.86,.62)*pow(mu,9.)*.045*si*(1.-.85*wsn)*smoothstep(.3,.92,rs);}"   // sun rays in the air round the sun (they do not need the shadow map): radial streaks, seen from anywhere, also from outside the forest
  "c+=(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453)-.5)/200.;gl_FragColor=vec4(c,1.);}";   // dither against banding
static GLuint skProg = 0; static GLint skU[5];
static void skyProg() {   // (again when the glare is switched on or off)
  string f = SFS; if (!gqGl) { size_t a = f.find("c+=vec3(1.,.8,.5)*pow(mu,60.)"), b = f.find("c+=(fract("); if (a != string::npos && b != string::npos) f.erase(a, b - a); }   // no halo and no rays round the sun
  if (skProg) glDeleteProgram(skProg); skProg = cProg(CVS, f.c_str()); const char* un[5] = {"sky", "zen", "sd", "tw", "wsn"}; for (int i = 0; i < 5; i++) skU[i] = glGetUniformLocation(skProg, un[i]);
}
static void cloudInit() {
  skyProg();
  cpProg = cProg(CVS, CFS); ccProg = cProg(CVS, CCS);
  const char* un[8] = {"ey", "sd", "fog", "zen", "lit", "tm", "ns", "wsn"}; for (int i = 0; i < 8; i++) cpU[i] = glGetUniformLocation(cpProg, un[i]);
  glUseProgram(cpProg); glUniform1i(glGetUniformLocation(cpProg, "cn"), 0); glUseProgram(ccProg); glUniform1i(glGetUniformLocation(ccProg, "ct"), 0); ccU[0] = glGetUniformLocation(ccProg, "sc"); ccU[1] = glGetUniformLocation(ccProg, "tx1"); curV = -1;
  // tiling value-noise texture, 256 x 256: r = big shapes (4 cells across, 5 octaves), g = medium (16), b = fine (32), a = 8
  const int N = 256; vector<unsigned char> b(N*N*4); vector<float> v(N*N); const int F0[4] = {4, 16, 32, 8};
  auto hv = [](int x, int y, unsigned sd) { unsigned h = (unsigned)x*374761393u + (unsigned)y*668265263u + sd*2246822519u; h = (h ^ (h >> 13))*1274126177u; return ((h ^ (h >> 16)) & 0xffff)/65535.f; };
  for (int ch = 0; ch < 4; ch++) { float mn = 1e9f, mx = -1e9f;
    for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { float sum = 0, a = .5f, tot = 0; int f = F0[ch];
      for (int o = 0; o < 5 && f <= N/2; o++, f *= 2, a *= .5f) { float fx = x*(float)f/N, fy = y*(float)f/N; int ix = (int)fx, iy = (int)fy; float ux = fx - ix, uy = fy - iy; ux = ux*ux*(3 - 2*ux); uy = uy*uy*(3 - 2*uy);
        unsigned sd = ch*7 + o + 1; int x0 = ix % f, x1 = (ix + 1) % f, y0 = iy % f, y1 = (iy + 1) % f;
        sum += a*((hv(x0, y0, sd)*(1 - ux) + hv(x1, y0, sd)*ux)*(1 - uy) + (hv(x0, y1, sd)*(1 - ux) + hv(x1, y1, sd)*ux)*uy); tot += a; }
      float q = sum/tot; v[y*N + x] = q; mn = fminf(mn, q); mx = fmaxf(mx, q); }
    for (int i = 0; i < N*N; i++) b[i*4 + ch] = (unsigned char)fminf(255.f, (v[i] - mn)/(mx - mn + 1e-6f)*255.f + .5f); }
  glGenTextures(1, &cnTex); glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, cnTex); glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, N, N, 0, GL_RGBA, GL_UNSIGNED_BYTE, b.data());
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
  glGenTextures(1, &cTex); glGenFramebuffers(1, &cFbo);
}
static void cloudQuad(bool rays) {   // full-screen quad; with rays: the view ray of every corner in the colour slot (same camera as the world)
  float a = (float)W/H, th_ = tanf(camF), fx = -sinf(yaw)*cosf(pitch), fy = sinf(pitch), fz = -cosf(yaw)*cosf(pitch), rx = cosf(yaw), rz = -sinf(yaw), ux = sinf(yaw)*sinf(pitch), uy = cosf(pitch), uz = cosf(yaw)*sinf(pitch);
  const float cxs[4] = {-1, 1, 1, -1}, cys[4] = {-1, -1, 1, 1};
  auto V4 = [&](int i) { float sx = cxs[i]*th_*a, sy = cys[i]*th_; if (rays) tv(cxs[i], cys[i], 1, fx + rx*sx + ux*sy, fy + uy*sy, fz + rz*sx + uz*sy); else tv(cxs[i], cys[i], 1, 0, 0, 0); };
  V4(0); V4(1); V4(2); V4(0); V4(2); V4(3);
  glBindBuffer(GL_ARRAY_BUFFER, streamVbo); glBufferData(GL_ARRAY_BUFFER, vb.size()*sizeof(V), vb.data(), GL_STREAM_DRAW); attribs(); glDrawArrays(GL_TRIANGLES, 0, 6); vb.clear();
}
static bool cloudOn = true;   // false while the camera looks so far down that no pixel can show sky: no cloud pass, no cloud layer
static void cloudPass(const float* sky, const float* top, float lt, float dt) {   // ray-march the clouds into the small texture (frame start)
  static float ctm = 0; ctm += dt;
  int w = (W + cloudDv - 1)/cloudDv, h = (H + cloudDv - 1)/cloudDv; if (w < 1) w = 1; if (h < 1) h = 1;
  if (w != cW || h != cH) { cW = w; cH = h; glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, cTex); glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindFramebuffer(GL_FRAMEBUFFER, cFbo); glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, cTex, 0); }
  float ex = px, ey = py + 1.7f, ez = pz;
  if (plyTpv() != 0) { float dd = 3.2f; ex += sinf(yaw)*cosf(pitch)*dd; ey += -sinf(pitch)*dd + .35f; ez += cosf(yaw)*cosf(pitch)*dd; }
  float th = tod*6.2832f;
  glBindFramebuffer(GL_FRAMEBUFFER, cFbo); glViewport(0, 0, w, h); glDisable(GL_DEPTH_TEST); glDisable(GL_BLEND);
  glClearColor(0, 0, 0, 0); glClear(GL_COLOR_BUFFER_BIT);
  glUseProgram(cpProg); curV = -1;
  glUniform3f(cpU[0], ex, ey, ez); glUniform3f(cpU[1], .62f*cosf(th), sinf(th), -.78f*cosf(th)); glUniform3fv(cpU[2], 1, sky); glUniform3fv(cpU[3], 1, top);
  glUniform1f(cpU[4], lt); glUniform1f(cpU[5], ctm); glUniform1f(cpU[6], cloudNs); glUniform1f(cpU[7], snowI);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, cnTex);
  cloudQuad(true);
  glBindFramebuffer(GL_FRAMEBUFFER, 0); glViewport(0, 0, W, H);
}
static void cloudComp() {   // lay the cloud texture over the pixels where the sky is still visible (far plane, LEQUAL), premultiplied alpha
  glDepthFunc(GL_LEQUAL); glDepthMask(GL_FALSE); glUseProgram(ccProg); curV = -1;
  glUniform2f(ccU[0], 1.f/(cloudDv*cW), 1.f/(cloudDv*cH)); glUniform2f(ccU[1], 1.f/cW, 1.f/cH);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, cTex);
  glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA); cloudQuad(false); glDisable(GL_BLEND);
  glBindTexture(GL_TEXTURE_2D, rTex);
  glDepthMask(GL_TRUE); glDepthFunc(GL_LESS);
}
static bool camDeep = false;   // the eye is under the ground (in the shaft or the tunnel of a monument)
static void drawWorld(const float* A, const float* sky, float lt, float lo) {
  PROF_SCOPE(15);
  uF(U_INST, 0.f); uMat(U_MM, ID4);
  collectTerrain();
  if (camDeep) { setU(A, sky, lo, 0.f); drawPlats(fr, false); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs(); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); txOn = 0; return; }   // no ground, sea, grass or trees to draw
  setU(A, sky, lo, 0.f); if (!(dbgF & 16)) { drawCells(fr, 0, false); drawPlats(fr, false); }            // 1. opaque rocks: terrain pixels behind them never reach the heavy terrain shader (early z)
  if (mReady && !(dbgF & 16)) { setU(A, sky, lt, 0.f); drawPcsInst(fr, false); }                    // 2. building pieces, instanced
  setU(A, sky, lt, 9.f); drawCliffs(fr, 0);                                                          // 2b. the big rocks
  setU(A, sky, lt, 8.f); if (!(dbgF & 2)) drawGrass(fr);                                             // 3. grass (wind in the vertex shader): drawn before the ground, so the heavy ground shader skips the pixels the blades already cover (early z)
  setU(A, sky, lt, 1.f); if (!(dbgF & 4)) for (size_t i = 0; i < tvis.size(); i++) tcDraw(tvis[i]);  // 4. terrain
  setU(A, sky, lt, 10.f); if (!(dbgF & 4)) drawFar();                                                // 4b. the land beyond it
  setU(A, sky, lo, 0.f); if (!(dbgF & 8)) trDraw(fr, false);                                          // 5. plants (GLB models, instanced, alpha-tested leaves)
  if (!(dbgF & 8)) { setU(A, sky, lt, 11.f); drawImps(fr, false); }                                    // 5a. far trees
  if (!fells.empty() && !(dbgF & 8)) { setU(A, sky, lo, 0.f); fellDraw(); if (!vb.empty()) flush(A, sky, lo); }   // 5b. the cut ends of the felled trees
  if (!shards.empty()) { setU(A, sky, lo, 0.f); t3Draw(); if (!vb.empty()) flush(A, sky, lo); }   // 5c. the loose pieces of a broken stone
  if (cloudOn) cloudComp();                                                          // 6. clouds (ray-marched at frame start), only where the sky is still visible
  setU(A, sky, lt, 2.f); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); if (!(dbgF & 32)) for (size_t i = 0; i < tvis.size(); i++) tcWater(tvis[i]); glDisable(GL_BLEND);   // 7. water
  setU(A, sky, lt, 0.f);
  if (mReady && gh.on && gh.type == 18 && !gh.hm) {   // the lock in the hands: it shows on the door it will be put on
    if (ghDoor >= 0 && ghDoor < (int)pcs.size()) { uF(U_GT, 1.f); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); bindSet(5); for (int sd = 0; sd < 2; sd++) { float L[16]; lockMat(L, pcx[ghDoor].M, pcs[ghDoor].type, sd); drawModel(KI(5, 13), L, false); } glDisable(GL_BLEND); uF(U_GT, 0.f); uMat(U_MM, ID4); }
  } else if (mReady && gh.on) { Pc g = {gh.type, gh.x, gh.y, gh.z, gh.yaw, gh.hinge, gh.open, 0.f, gh.tier}; float M[16], M2[16]; pcMat(M, g, M2); uF(U_GT, gh.ok ? 1.f : 2.f); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); bindSet(setOf(g)); if (gh.hm) glDepthFunc(GL_LEQUAL);
    drawPc(g, M, M2);
    if (gh.hm) glDepthFunc(GL_LESS); glDisable(GL_BLEND); uF(U_GT, 0.f); uMat(U_MM, ID4); }
  if (mReady) for (auto& h : hls) if (h.k > .01f) {   // the mallet glow (grey / green / red)
    Pc g = h.p; float M[16], M2[16]; pcMat(M, g, M2); uF(U_GT, 3.f + h.k); uV3(U_HC, h.col); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); bindSet(setOf(g)); glDepthFunc(GL_LEQUAL); glEnable(GL_POLYGON_OFFSET_FILL); glPolygonOffset(-1.f, -2.f);   // on top of the piece itself (drawn instanced: the depth differs by rounding)
    drawPc(g, M, M2);
    glDisable(GL_POLYGON_OFFSET_FILL); glDepthFunc(GL_LESS); glDisable(GL_BLEND); uF(U_GT, 0.f); uMat(U_MM, ID4); }
  glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs(); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); txOn = 0;
}
static void quadUV(float x, float y, float z, float ux, float uy, float uz, float vx, float vy, float vz, float e) {
  tv(x-ux-vx, y-uy-vy, z-uz-vz, 0, 0, e); tv(x+ux-vx, y+uy-vy, z+uz-vz, 1, 0, e); tv(x+ux+vx, y+uy+vy, z+uz+vz, 1, 1, e);
  tv(x-ux-vx, y-uy-vy, z-uz-vz, 0, 0, e); tv(x+ux+vx, y+uy+vy, z+uz+vz, 1, 1, e); tv(x-ux+vx, y+uy+vy, z-uz+vz, 0, 1, e);
}
static void roadTex() {   // bind the road mask for the terrain shader (and upload it when it changed)
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, rTex);
  roadSync(); if (rup) { const unsigned* w = (const unsigned*)rbuf; rAny = false; for (int i = 0; i < RWN*RWN; i++) if (w[i] & 0x00FFFFFFu) { rAny = true; break; }
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, RWN, RWN, GL_RGBA, GL_UNSIGNED_BYTE, rbuf); rup = false; }   // the texture was allocated once at start: refill it, no reallocation
  uF(U_RM, 0.f); uV3(U_RMO, rox, roz, rAny ? RWS : -RWS);   // (an empty window: the shader skips the fetch)
}

// The grass is trampled where the player walks: the vertex shader lays the blades down and away from 8 points (uniform gp: x, y, z, strength).
// Point 0 is the player (always 1, radius 2.2 m), points 1..6 are the places he has walked over every half metre (radius 1.3 m; their strength fades in about 3.5 s, so the lawn
// slowly stands up again behind him), point 7 is a "bow wave" in front of him while he moves: the lawn parts before the legs, which is what first person sees (the camera is high, the feet are out of view).
static float gpv[64], gtx[6], gty[6], gtz[6], gta[6], gvx = 0.f, gvz = 0.f, gpx = 0.f, gpz = 0.f; static bool gtInit = false;
static void grassBend(float dt) {
  if (!gtInit) { for (int i = 0; i < 6; i++) { gtx[i] = px; gty[i] = py; gtz[i] = pz; gta[i] = 99.f; } gpx = px; gpz = pz; gtInit = true; }
  float dx = px - gtx[0], dz = pz - gtz[0], d2 = dx*dx + dz*dz;
  for (int i = 0; i < 6; i++) gta[i] += dt;
  if (d2 > 400.f) { for (int i = 0; i < 6; i++) gta[i] = 99.f; gvx = gvz = 0.f; }   // teleport: forget the old trail
  if (d2 > .3f) { for (int i = 5; i > 0; i--) { gtx[i] = gtx[i - 1]; gty[i] = gty[i - 1]; gtz[i] = gtz[i - 1]; gta[i] = gta[i - 1]; } gtx[0] = px; gty[0] = py; gtz[0] = pz; gta[0] = 0.f; }   // moved half a metre: a new footprint
  if (dt > 1e-4f) { float k = fminf(dt*8.f, 1.f), ex = px - gpx, ez = pz - gpz; if (ex*ex + ez*ez > 25.f) { ex = ez = 0.f; } gvx += (ex/dt - gvx)*k; gvz += (ez/dt - gvz)*k; }   // smoothed ground speed
  gpx = px; gpz = pz;
  float sp = sqrtf(gvx*gvx + gvz*gvz), bw = fminf(sp/2.5f, 1.f), off = fminf(sp*.3f, 1.1f), il = sp > .05f ? 1.f/sp : 0.f;
  gpv[0] = px; gpv[1] = py; gpv[2] = pz; gpv[3] = 1.f;
  for (int i = 0; i < 6; i++) { float f = fminf(fmaxf(1.f - gta[i]/3.5f, 0.f), 1.f); gpv[4 + i*4] = gtx[i]; gpv[5 + i*4] = gty[i]; gpv[6 + i*4] = gtz[i]; gpv[7 + i*4] = f*f*(3.f - 2.f*f); }
  gpv[28] = px + gvx*il*off; gpv[29] = py; gpv[30] = pz + gvz*il*off; gpv[31] = bw*bw*(3.f - 2.f*bw);
  for (int i = 32; i < 64; i++) gpv[i] = 0.f;
  uSet(U_GP, gpv, 64);
}
// ---- the hit marks (shown only on a tree / boulder that has been struck): a red cross daubed on the bark with a brush, and a solid faceted star standing on the rock ----
static GLuint spProg = 0, mkTex = 0; static GLint spM = -1, spK = -1, spL = -1, spR = -1;
static const char* SPVS = "attribute vec3 p;attribute vec3 c;uniform mat4 m;varying vec3 q;void main(){q=c;gl_Position=m*vec4(p,1.);}";
static const char* SPFS = "precision mediump float;varying vec3 q;uniform sampler2D mt;uniform float md;uniform float li;uniform vec4 rt;"
  "float ray(float al,float ac,float len,float w){float f=max(1.-abs(al)/len,0.);return f*(1.-smoothstep(0.,w*f+.01,abs(ac)));}"   // a thin tapering ray both ways along an axis
  "void main(){if(md<.5){vec4 c=texture2D(mt,q.xy);if(c.a<.02)discard;gl_FragColor=vec4(c.rgb*li,c.a);return;}"
  "vec2 p=q.xy,s=vec2(p.x*rt.x+p.y*rt.y,p.y*rt.x-p.x*rt.y),t=vec2(p.x*rt.z+p.y*rt.w,p.y*rt.z-p.x*rt.w);float r2=dot(p,p);"
  "float ry=ray(s.x,s.y,.99,.075)+ray(s.y,s.x,.99,.075)+.8*(ray(t.x,t.y,.64,.055)+ray(t.y,t.x,.64,.055)),core=exp(-r2*75.),halo=exp(-r2*13.);"
  "vec3 c=vec3(1.,.88,.42)*min(ry*1.6,1.)+vec3(1.,1.,.9)*core+vec3(1.,.52,.02)*halo*.55;float a=clamp(ry*.9+core+halo*.5,0.,1.)*.88;"
  "gl_FragColor=vec4(min(c,vec3(1.))*q.z,a*q.z);}";
static float mkN(float x, int seed) { int i = (int)floorf(x); float f = x - i; f = f*f*(3.f - 2.f*f); float a = hsh(i, seed, 7), b = hsh(i + 1, seed, 7); return a + (b - a)*f; }
static const int MKS = 256;   // one cross of the atlas (2 x 2 different ones)
static void mkDot(float* A, float* S, float x, float y, float r, float a, float sh) {
  for (int j = max((int)(y - r - 1.f), 0); j <= min((int)(y + r + 1.f), MKS - 1); j++) for (int i = max((int)(x - r - 1.f), 0); i <= min((int)(x + r + 1.f), MKS - 1); i++) {
    float v = a*fminf(fmaxf(r - hypotf(i - x, j - y) + .5f, 0.f), 1.f); if (v > A[j*MKS + i]) { A[j*MKS + i] = v; S[j*MKS + i] = sh; } }
}
static void mkStroke(float* A, float* S, const float* P, float w0, int seed) {   // one pull of a loaded brush along a curve: many bristles, heavy where it starts, dry and ragged where it ends
  const int NB = 34; float len = hypotf(P[2] - P[0], P[3] - P[1]) + hypotf(P[4] - P[2], P[5] - P[3]); int steps = (int)(len*.9f);
  for (int b = 0; b < NB; b++) {
    float s = (b + .5f)/NB*2.f - 1.f + (hsh(b, seed, 1) - .5f)*.08f, load = .72f + .28f*hsh(b, seed, 2), sh = .74f + .42f*hsh(b, seed, 3), br = w0/NB*(1.f + .9f*hsh(b, seed, 4));
    float t0 = fabsf(s)*.09f*hsh(b, seed, 5), te = 1.f - hsh(b, seed, 6)*.2f*(.3f + fabsf(s));   // every bristle starts and ends in its own place
    for (int k = 0; k <= steps; k++) {
      float t = (float)k/steps, mt = 1.f - t; if (t < t0 || t > te) continue;
      float x = mt*mt*P[0] + 2.f*mt*t*P[2] + t*t*P[4], y = mt*mt*P[1] + 2.f*mt*t*P[3] + t*t*P[5], tx = mt*(P[2] - P[0]) + t*(P[4] - P[2]), ty = mt*(P[3] - P[1]) + t*(P[5] - P[3]), tl = hypotf(tx, ty) + 1e-6f;
      float w = w0*(1.08f - .46f*t + .34f*(mkN(t*4.5f, seed + 11) - .5f)) + w0*.5f*(mkN(t*17.f, seed + (s > 0.f ? 23 : 37)) - .5f)*s*s;   // the pressure changes on the way, the edges are uneven
      if (mkN(t*14.f + b*3.1f, seed + 101 + b) < sst(.5f, 1.f, t)*.62f + s*s*s*s*.2f) continue;   // dry brush: the bark shows through in streaks
      mkDot(A, S, x - ty/tl*s*w*.5f, y + tx/tl*s*w*.5f, br, load, sh);
    }
  }
  for (int k = 0; k < 16; k++) {   // spatter round both ends
    int e = k & 1; float ex = e ? P[4] : P[0], ey = e ? P[5] : P[1], an = hsh(k, seed, 8)*6.2832f, d = w0*(.55f + .8f*hsh(k, seed, 9));
    mkDot(A, S, fminf(fmaxf(ex + cosf(an)*d, 6.f), MKS - 7.f), fminf(fmaxf(ey + sinf(an)*d, 6.f), MKS - 7.f), .7f + 2.6f*hsh(k, seed, 10)*hsh(k, seed, 12), .9f, .9f);
  }
  float td = .35f + .4f*hsh(seed, 3, 13), mt = 1.f - td, x = mt*mt*P[0] + 2.f*mt*td*P[2] + td*td*P[4], y = mt*mt*P[1] + 2.f*mt*td*P[3] + td*td*P[5], dl = 26.f + 34.f*hsh(seed, 5, 14);   // a run of paint
  for (float k = 0.f; k < dl && y - w0*.3f - k > 8.f; k += 1.f) mkDot(A, S, x + 1.2f*(mkN(k*.12f, seed + 51) - .5f), y - w0*.3f - k, 2.6f - 1.5f*k/dl + (k > dl - 4.f ? 1.f : 0.f), .93f, .85f);
}
static void mkBuild() {
  static unsigned char px4[4*MKS*MKS*4]; vector<float> A(MKS*MKS), S(MKS*MKS);
  for (int c = 0; c < 4; c++) {
    std::fill(A.begin(), A.end(), 0.f); std::fill(S.begin(), S.end(), 1.f);
    auto r = [&](int k) { return (hsh(c, k, 15) - .5f)*MKS; };
    float P1[6] = {MKS*.2f + r(1)*.1f, MKS*.83f + r(2)*.09f, MKS*.5f + r(3)*.14f, MKS*.52f + r(4)*.14f, MKS*.82f + r(5)*.1f, MKS*.17f + r(6)*.1f};
    float P2[6] = {MKS*.79f + r(7)*.12f, MKS*.81f + r(8)*.14f, MKS*.5f + r(9)*.14f, MKS*.47f + r(10)*.14f, MKS*.22f + r(11)*.14f, MKS*.22f + r(12)*.14f};
    mkStroke(A.data(), S.data(), P1, 34.f + 12.f*hsh(c, 13, 15), c*977 + 5); mkStroke(A.data(), S.data(), P2, 23.f + 11.f*hsh(c, 14, 15), c*977 + 431);
    for (int j = 0; j < MKS; j++) for (int i = 0; i < MKS; i++) {
      float n1 = vn(i/3 + c*311, j/3), n2 = mkN(i*.045f + mkN(j*.06f, c + 3)*3.f, c + 9)*.5f + mkN(j*.05f, c + 17)*.5f;
      float a = fminf(A[j*MKS + i]*(.84f + .3f*n1), 1.f)*.97f, sh = S[j*MKS + i]*(.76f + .46f*n2)*(.9f + .2f*n1);
      unsigned char* o = px4 + (((c >> 1)*MKS + j)*MKS*2 + (c & 1)*MKS + i)*4;   // premultiplied
      o[0] = (unsigned char)(fminf(.6f*sh, 1.f)*a*255.f); o[1] = (unsigned char)(fminf(.052f*sh, 1.f)*a*255.f); o[2] = (unsigned char)(fminf(.035f*sh, 1.f)*a*255.f); o[3] = (unsigned char)(a*255.f);
    }
  }
  glActiveTexture(GL_TEXTURE0 + 13); glGenTextures(1, &mkTex); glBindTexture(GL_TEXTURE_2D, mkTex); glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, MKS*2, MKS*2, 0, GL_RGBA, GL_UNSIGNED_BYTE, px4); glGenerateMipmap(GL_TEXTURE_2D);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glActiveTexture(GL_TEXTURE0);   // it stays on unit 13
}
static void sparkInit() { spProg = cProg(SPVS, SPFS); spM = glGetUniformLocation(spProg, "m"); spK = glGetUniformLocation(spProg, "md"); spL = glGetUniformLocation(spProg, "li"); spR = glGetUniformLocation(spProg, "rt"); glUseProgram(spProg); glUniform1i(glGetUniformLocation(spProg, "mt"), 13); curV = -1; mkBuild(); }
static void glintMesh(vector<V>& g, float tm) {   // the glint on a boulder: a quad that faces the player and a few little ones winking round it; the shader draws the spinning rays in them
  float cy = cosf(yaw), sy = sinf(yaw), cp = cosf(pitch), sn = sinf(pitch), rt[3] = {cy, 0.f, -sy}, up[3] = {sy*sn, cp, cy*sn};
  float e[3] = {px - spk.p[0], py + eyeH() - spk.p[1], pz - spk.p[2]}, l = sqrtf(e[0]*e[0] + e[1]*e[1] + e[2]*e[2]) + 1e-6f, pull = fminf(.3f, l*.3f)/l, c[3]; for (int k = 0; k < 3; k++) c[k] = spk.p[k] + e[k]*pull;   // pulled towards the eye, so the rock does not cut the rays
  float a = fminf((tm - spk.born)/.25f, 1.f), pop = a < 1.f ? a*(2.6f - 1.6f*a) : 1.f, pl = .5f + .5f*sinf(tm*5.4f);
  auto quad = [&](float ox, float oy, float h, float I) { static const float Q[6][2] = {{-1,-1},{1,-1},{1,1},{-1,-1},{1,1},{-1,1}};
    for (int i = 0; i < 6; i++) { float u = ox + Q[i][0]*h, w = oy + Q[i][1]*h; g.push_back({c[0] + rt[0]*u + up[0]*w, c[1] + rt[1]*u + up[1]*w, c[2] + rt[2]*u + up[2]*w, Q[i][0], Q[i][1], I}); } };
  quad(0.f, 0.f, .44f*pop*(.9f + .13f*pl), .85f + .15f*pl);
  for (int k = 0; k < 3; k++) {
    float ph = tm*.8f + k*.37f, f = ph - floorf(ph); int cyc = (int)floorf(ph); float s = sinf(f*3.14159265f); s = s*s*s*pop; if (s < .06f) continue;
    quad((hsh(cyc, k, 31) - .5f)*.6f, (hsh(cyc, k, 32) - .5f)*.46f, .12f*s, s);
  }
}
static void drawSpark(const float* A, float tm, float lt) {
  if (!spk.on || !spProg || (spk.ty >= 20 && spk.v.empty())) return;
  if (spk.born < 0.f) spk.born = tm;
  glUseProgram(spProg); curV = -1; glUniformMatrix4fv(spM, 1, 0, A); glUniform1f(spL, fminf(fmaxf(lt*1.12f, .4f), 1.05f));
  glEnable(GL_DEPTH_TEST); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs(); glDepthMask(GL_FALSE); glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
  if (spk.ty >= 20) {   // the painted cross: a patch that follows the bark
    glUniform1f(spK, 0.f); glEnable(GL_POLYGON_OFFSET_FILL); glPolygonOffset(-1.f, -2.f);
    glBufferData(GL_ARRAY_BUFFER, spk.v.size()*sizeof(V), spk.v.data(), GL_STREAM_DRAW); glDrawArrays(GL_TRIANGLES, 0, (GLsizei)spk.v.size());
    glDisable(GL_POLYGON_OFFSET_FILL);
  } else {
    static vector<V> g; g.clear(); glintMesh(g, tm); float r1 = fmodf(tm*1.9f, 6.2831853f), r2 = fmodf(-tm*1.15f, 6.2831853f) + .7853982f;
    glUniform1f(spK, 1.f); glUniform4f(spR, cosf(r1), sinf(r1), cosf(r2), sinf(r2));   // the two sets of rays turn against each other
    glBufferData(GL_ARRAY_BUFFER, g.size()*sizeof(V), g.data(), GL_STREAM_DRAW); glDrawArrays(GL_TRIANGLES, 0, (GLsizei)g.size());
  }
  glDisable(GL_BLEND); glDepthMask(GL_TRUE);
}
// ---- snowfall: the winter biome has weather. snowI (0..1) follows the winter weight at the player (+ a slow cycle between light and heavy snow); it greys the sky,
// thickens the clouds, shortens the fog and drives the flakes (point sprites around the camera, wrapped in a box, all work in the vertex shader). ----
static const char* SFVS = "attribute vec4 p;uniform mat4 m;uniform vec3 ey;uniform float tm;uniform vec2 wo;uniform float ps;uniform float dn;varying float al;"
  "void main(){vec3 S=vec3(34.,20.,34.);float k=fract(p.x*91.7+p.z*37.3+p.y*11.9),sp=.8+1.1*k;vec3 w=p.xyz*S;w.y-=tm*sp;w.xz+=wo+vec2(sin(tm*.9+p.z*40.),cos(tm*.8+p.x*40.))*.35;"
  "vec3 r=mod(w-ey+S*.5,S)-S*.5;vec4 c=m*vec4(ey+r,1.);gl_Position=c;float s=(.45+.9*fract(k*7.31))*ps/max(c.w,.5);gl_PointSize=clamp(s,2.5,14.);"
  "float e=max(abs(r.x),abs(r.z))/(S.x*.5);al=(1.-smoothstep(.7,1.,e))*(1.-smoothstep(.8,1.,abs(r.y)/(S.y*.5)))*smoothstep(.4,1.4,c.w)*smoothstep(p.w,p.w+.08,dn)*clamp(s/2.5,0.,1.);}";
static const char* SFFS = "precision mediump float;varying float al;uniform vec3 col;void main(){vec2 q=gl_PointCoord*2.-1.;float r=dot(q,q);float a=(1.-smoothstep(.3,1.,r))*al*.9;gl_FragColor=vec4(col*a,a);}";
static GLuint sfProg = 0, sfVbo = 0; static GLint sfU[7]; static const int SFN = 3600;
static int snowMax();
static void snowInit() {
  sfProg = cProg(SFVS, SFFS); const char* un[7] = {"m", "ey", "tm", "wo", "ps", "dn", "col"}; for (int i = 0; i < 7; i++) sfU[i] = glGetUniformLocation(sfProg, un[i]);
  vector<float> f(SFN*4); unsigned sd = 2463534242u; auto rnd = [&]() { sd ^= sd << 13; sd ^= sd >> 17; sd ^= sd << 5; return (sd >> 8)/16777216.f; };
  for (int i = 0; i < SFN; i++) { f[i*4] = rnd(); f[i*4 + 1] = rnd(); f[i*4 + 2] = rnd(); f[i*4 + 3] = (float)i/SFN; }
  glGenBuffers(1, &sfVbo); glBindBuffer(GL_ARRAY_BUFFER, sfVbo); glBufferData(GL_ARRAY_BUFFER, f.size()*4, f.data(), GL_STATIC_DRAW);
  if (dmOn) { dmReset(); glGenTextures(1, &dmTex); glActiveTexture(GL_TEXTURE9); glBindTexture(GL_TEXTURE_2D, dmTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE, DMN, DMN, 0, GL_LUMINANCE, GL_UNSIGNED_BYTE, dmB);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT); glActiveTexture(GL_TEXTURE0); dmUp = 0; }
  curV = -1;
}
static void snowTick(float dt) {   // every frame, before anything is drawn
  wxT += dt; dmClk += dt;
  float ww = sst(.62f, .92f, bioW(px, pz)), cyc = sst(.2f, .8f, .5f + .5f*sinf(wxT*.021f + 1.3f)), tgt = ww*(.3f + .7f*cyc);
  float ov = snwHook(-1.f); if (ov >= 0.f) tgt = ov;
  static float lwx = 1e9f, lwz = 1e9f; if (hypotf(px - lwx, pz - lwz) > 24.f) snowI = tgt;   // first frame / spawn / respawn / teleport: the weather of the new place at once, not a slow slide from the old one
  lwx = px; lwz = pz;
  snowI += (tgt - snowI)*fminf(1.f, dt*.4f); if (snowI < .003f && tgt <= 0.f) snowI = 0.f;
  float wa = wxT*.031f + 1.f, ws = .5f + 1.1f*snowI; wox += cosf(wa)*ws*dt; woz += sinf(wa)*ws*dt;
  if (dmOn && dmTex) {
    float rate = (1.f/110.f)*(1.f + 2.5f*snowI)*dmsK();
    for (int t = 0; t < 8 && dmLive; t++) {   // one live band per frame: drifting snow fills the dents in (a pressed cell goes linearly to 0, a pushed up rim goes faster)
      int b = dmBand; dmBand = (dmBand + 1) & 7; if (!(dmLive & (1u << b))) continue;
      float db = dmClk - dmBT[b], rr = rate*db; dmBT[b] = dmClk; float* p = dmH + b*DMB*DMN; bool live = false;
      for (int k = 0; k < DMB*DMN; k++) { float v = p[k]; if (v > 0.f) { v -= rr*(1.f + .6f*v); if (v < 0.f) v = 0.f; p[k] = v; if (v > 0.f) live = true; } else if (v < 0.f) { v += rr*1.6f; if (v > 0.f) v = 0.f; p[k] = v; if (v < 0.f) live = true; } }
      dmUp |= 1u << b; if (!live) dmLive &= ~(1u << b); break; }
    for (int b = 0; b < 8 && dmUp; b++) if (dmUp & (1u << b)) {   // upload the bands that changed
      unsigned char* o = dmB + b*DMB*DMN; const float* q = dmH + b*DMB*DMN; for (int k = 0; k < DMB*DMN; k++) o[k] = (unsigned char)(128.5f + fminf(1.f, fmaxf(-1.f, q[k]))*127.f);
      glActiveTexture(GL_TEXTURE9); glBindTexture(GL_TEXTURE_2D, dmTex); glTexSubImage2D(GL_TEXTURE_2D, 0, 0, b*DMB, DMN, DMB, GL_LUMINANCE, GL_UNSIGNED_BYTE, o); glActiveTexture(GL_TEXTURE0); dmUp &= ~(1u << b); }
  }
  snwOut(snowI, (int)dmLive);
}
static void drawSnow(const float* A, float ex, float ey, float ez, float lt) {   // the flakes: after the opaque world and the player, depth tested, soft round sprites
  if (!sfProg) return;
  float dn = fminf(1.f, snowI*1.1f); int n = (int)fminf((float)snowMax(), SFN*dn + 8.f); if (n < 1) return;
  float c = .2f + .8f*lt;
  glUseProgram(sfProg); curV = -1; glUniformMatrix4fv(sfU[0], 1, 0, A); glUniform3f(sfU[1], ex, ey, ez); glUniform1f(sfU[2], wxT); glUniform2f(sfU[3], wox, woz); glUniform1f(sfU[4], H*.0256f); glUniform1f(sfU[5], dn); glUniform3f(sfU[6], .96f*c, .98f*c, c);
  glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA); glDepthMask(GL_FALSE);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, sfVbo); glVertexAttribPointer(0, 4, GL_FLOAT, 0, 16, (void*)0);
  glDrawArrays(GL_POINTS, 0, n);
  glDisable(GL_BLEND); glDepthMask(GL_TRUE); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs();
}
static const char* DSVS = "attribute vec4 p;attribute vec4 c;uniform mat4 m;uniform float ps;varying vec4 col;"
  "void main(){vec4 q=m*vec4(p.xyz,1.);gl_Position=q;gl_PointSize=clamp(p.w*ps/max(q.w,.3),2.,256.);col=vec4(c.rgb,c.a*smoothstep(.3,1.6,q.w));}";
static const char* DSFS = "precision mediump float;varying vec4 col;void main(){vec2 q=gl_PointCoord*2.-1.;float r=dot(q,q),nz=sin(q.x*6.5+col.r*47.)*sin(q.y*5.5+col.g*41.)+.5*sin((q.x+q.y)*11.+col.b*29.);float a=(1.-smoothstep(.1,1.,r+.13*nz))*col.a;gl_FragColor=vec4(col.rgb*a,a);}";
static GLuint dsProg = 0, dsVbo = 0; static GLint dsM = -1, dsP = -1;
static void dustInit() { dsProg = cProg(DSVS, DSFS); dsM = glGetUniformLocation(dsProg, "m"); dsP = glGetUniformLocation(dsProg, "ps"); glGenBuffers(1, &dsVbo); }
static void drawDust(const float* A, float lt) {   // after the opaque world: depth tested, no depth write, premultiplied alpha
  if (!dsProg || dust.empty()) return;
  static vector<float> b; b.clear(); float c = .3f + .7f*lt;
  for (const Dust& d : dust) { float t = d.age/d.life, o = 1.f - t, sz = d.d0 + (d.d1 - d.d0)*(1.f - o*o), a = d.g > 0.f ? d.a0*fminf(1.f, o*3.f)*fminf(1.f, t*20.f) : d.a0*o*o*fminf(1.f, t*9.f);
    b.push_back(d.x); b.push_back(d.y); b.push_back(d.z); b.push_back(sz); b.push_back(d.cr*c); b.push_back(d.cg*c); b.push_back(d.cb*c); b.push_back(a); }
  glUseProgram(dsProg); curV = -1; glUniformMatrix4fv(dsM, 1, 0, A); glUniform1f(dsP, H*.72f);
  glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA); glDepthMask(GL_FALSE);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, dsVbo); glBufferData(GL_ARRAY_BUFFER, b.size()*4, b.data(), GL_STREAM_DRAW);
  glVertexAttribPointer(0, 4, GL_FLOAT, 0, 32, (void*)0); glVertexAttribPointer(1, 4, GL_FLOAT, 0, 32, (void*)16);
  glDrawArrays(GL_POINTS, 0, (GLsizei)(b.size()/8));
  glDisable(GL_BLEND); glDepthMask(GL_TRUE); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs();
}
// ---- the mirror picture of the sea: the world seen from a camera under the water (the eye mirrored in the sea level, the pitch turned round), drawn small into a texture; the sea shader looks it up
// at the screen position of the water point (as the "Дикий берег" project does). The ground under the water is cut away by an oblique near plane, the sky is not drawn (the shader has it)
static void seaMirror(const float* P, float cxp, float cyp, float czp, const float* sky, float lo, const float* sd, float tw, float tt, float* outMV) {
  int mw = (int)(W*.34f), mh = (int)(H*.34f); if (mw < 64) mw = 64; if (mh < 48) mh = 48;
  if (!mrFbo) { glGenFramebuffers(1, &mrFbo); glGenRenderbuffers(1, &mrRb); }
  if (mw != mrW || mh != mrH) { mrW = mw; mrH = mh;
    glActiveTexture(GL_TEXTURE11); glBindTexture(GL_TEXTURE_2D, mrTex); glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, mw, mh, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    glBindRenderbuffer(GL_RENDERBUFFER, mrRb); glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, mw, mh);
    glBindFramebuffer(GL_FRAMEBUFFER, mrFbo); glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, mrTex, 0); glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, mrRb);
    glActiveTexture(GL_TEXTURE0); }
  float cy2 = 2.f*WL - cyp, c = cosf(-yaw), s = sinf(-yaw), c2 = cosf(pitch), s2 = sinf(pitch);   // the pitch is turned round: Rx(-(-pitch))
  float Ry[16] = {c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1}, Rx[16] = {1,0,0,0, 0,c2,s2,0, 0,-s2,c2,0, 0,0,0,1}, T[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, -cxp,-cy2,-czp,1}, X[16], B[16], A0[16], Po[16];
  mul(X, Rx, Ry); mul(B, X, T); mul(A0, P, B);
  memcpy(Po, P, sizeof Po);
  { float cl = WL - .1f;   // the sea level (a little lower, so the foot of the shore does not show a gap): everything under it is cut away (oblique near plane, Lengyel)
    float nx = B[4], ny = B[5], nz = B[6], d = -cl - (nx*B[12] + ny*B[13] + nz*B[14]);
    float qx = ((nx > 0.f ? 1.f : -1.f) + Po[8])/Po[0], qy = ((ny > 0.f ? 1.f : -1.f) + Po[9])/Po[5], qz = -1.f, qw = (1.f + Po[10])/Po[14];
    float k = 2.f/(nx*qx + ny*qy + nz*qz + d*qw);
    Po[2] = nx*k; Po[6] = ny*k; Po[10] = nz*k + 1.f; Po[14] = d*k; }
  float Ao[16]; mul(Ao, Po, B); memcpy(outMV, Ao, 64);
  frustumFrom(fr, A0); collectTerrain();
  glBindFramebuffer(GL_FRAMEBUFFER, mrFbo); glViewport(0, 0, mw, mh); glClearColor(sky[0]*.9f, sky[1]*.95f, sky[2], 0.f); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT); glEnable(GL_DEPTH_TEST); glDisable(GL_BLEND);
  uV3(U_SD, sd[0], sd[1], sd[2]); uV3(U_EY, cxp, cy2, czp); uF(U_TM, tt); uF(U_TW, tw); uF(U_SN, snowI); uF(U_SS, 0.f); uF(U_INST, 0.f); uMat(U_MM, ID4);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, rTex);
  setU(Ao, sky, lo, 0.f); if (!(dbgF & 16)) drawCells(fr, 0, false);
  setU(Ao, sky, lo, 9.f); drawCliffs(fr, 2);
  setU(Ao, sky, lo, 1.f); if (!(dbgF & 4)) for (size_t i = 0; i < tvis.size(); i++) tcDraw(tvis[i]);
  setU(Ao, sky, lo, 10.f); if (!(dbgF & 4)) drawFar();
  setU(Ao, sky, lo, 0.f); if (!(dbgF & 8)) { trDraw(fr, false); setU(Ao, sky, lo, 11.f); drawImps(fr, true); }
  glBindFramebuffer(GL_FRAMEBUFFER, 0); glViewport(0, 0, W, H); useTx();
}
// ---- weapons and tools in the hands. The models and the first person clips come packed (tools/pack_weapons.mjs -> models/Weapons/game), one file for every thing, fetched by the page when the thing gets into the inventory.
// A clip holds the hands (49 bones, in the axes of the body), the thing (in the axes of the eye), a little movement of the camera and the moving parts (bolt, magazine, drum ...). Everything is brought into the axes of the eye and drawn in front of the world
// (a small slice of the depth range), one call for the arms and one for the thing. What a clip does to the game hangs on its events: the blow lands at "hit", the bullet leaves at "shot", the rounds are in at "magin" ----
EM_JS(int, wpSel, (), { return window.NOWP ? 0 : window.WPS | 0; });   // what he holds: the number in the list WPL of the page (0: nothing with a model); test hook: window.NOWP = 1 takes the old blow without a model
static int wpHeld() { return wpSel(); }
EM_JS(void, torchNote, (float v), { if (window.torchSnd) window.torchSnd(v); });   // how loud the torch burns
EM_JS(int, wpBytes, (int i), { var a = window.WPB && window.WPB[i]; return a && a.byteLength ? a.byteLength : 0; });
EM_JS(void, wpCopy, (int i, unsigned char* d), { HEAPU8.set(new Uint8Array(window.WPB[i]), d); window.WPB[i] = 1; });
EM_JS(int, wpTexUp, (int id, int i, int k), { var t = window.WPT && window.WPT[i]; if (!t || !t[k]) return 0; var g = GLctx; g.activeTexture(g.TEXTURE0); g.bindTexture(g.TEXTURE_2D, GL.textures[id]); g.pixelStorei(g.UNPACK_ALIGNMENT, 1); g.texImage2D(g.TEXTURE_2D, 0, g.RGB, g.RGB, g.UNSIGNED_BYTE, t[k]); if (t[k].close) t[k].close(); t[k] = 0;
  g.generateMipmap(g.TEXTURE_2D); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR_MIPMAP_LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE); return 1; });
EM_JS(int, amHave, (int it), { return window.ammoHave ? window.ammoHave(it) : 0; });   // how many rounds for this gun are in the inventory
EM_JS(int, amTake, (int it, int n), { return window.ammoTake ? window.ammoTake(it, n) : 0; });
EM_JS(void, gunHud, (int it, int mag, int mx, int aim, int busy), { if (window.gunInfo) window.gunInfo(it, mag, mx, aim, busy); });
EM_JS(void, wpNote, (int it, int ev), { if (window.wpEvent) window.wpEvent(it, ev); });   // an event of a clip (the sounds)
EM_JS(void, impNote, (int mat, float d), { if (window.wpImpact) window.wpImpact(mat, d); });   // a bullet hits something: what, how far
EM_JS(void, dmgNote, (int dmg, int part, int left, float d, int melee), { if (window.dmgShow) window.dmgShow(dmg, part, left, d, melee); });   // a figure was hit: how hard, where (0 body, 1 head, 2 arm, 3 leg), what is left
EM_JS(void, wpDbg, (int it, int clip, float t, int mag, float aim, int shots, float pu, float ms, float off, float rch), { window.WPD = [it, clip, t, mag, aim, shots, pu, ms, off, rch]; });   // test hook (only while window.PCD is set)
static const int WPN = 20, WPB = 49;
enum { W_NONE, W_SAXE, W_IAXE, W_SPICK, W_IPICK, W_WSPEAR, W_SSPEAR, W_PESH, W_REV, W_DVU, W_BER, W_KAL, W_RL, W_BANG, W_SATCH, W_C4, W_ROCK, W_TORCH, W_PLAN, W_MALLET };   // the order of WPL in the page
enum { K_IDLE, K_RUN, K_DRAW, K_FIRE, K_FIRE2, K_AIM, K_AFIRE, K_AFIRE2, K_RELOAD, K_HIT1, K_HIT2, K_MISS1, K_MISS2, K_AIMIN, K_THROW, K_PLANT, K_LOW, K_RUNE, K_EMPTY, K_IDLEL, K_RUNL, K_HITL, K_MISSL, K_LIGHT, K_EXT, K_BUILD, K_N };   // the order of CLIPS and EVS in the packer
enum { E_SHOT, E_NEXT, E_READY, E_GRAB, E_MAGOUT, E_MAGIN, E_BOLT, E_BOLT2, E_OPEN, E_EJECT, E_SHELL, E_SHUT, E_LOADED, E_DROP, E_SWING, E_HIT, E_REL, E_SLIDE, E_DOWN, E_STRIKE, E_LIT, E_FLICK, E_PULL, E_B1, E_B2, E_B3, E_SLAM, E_PLANT, E_SCRATCH, E_WHOOSH, E_PAT, E_OUT, E_SMOKE, E_SNAP, E_BUILD, E_TOSS, E_SWING2, E_CATCH, E_AWAY, E_DRY = 40 };
struct WpClip { bool has = false, loop = false; float dur = 1.f; int nF = 0, nC = 0; vector<unsigned char> parts; struct Ev { float t; int id; }; vector<Ev> ev; struct Hid { int p; float a, b; }; vector<Hid> hid; vector<short> d;
  float at(int id, float def) const { for (const Ev& e : ev) if (e.id == id) return e.t; return def; } };
struct WpIt { bool ok = false, up = false; GLuint vbo = 0, ibo = 0, tex[2] = {0, 0}; int nV = 0, nI = 0, nP = 0, nM = 0; float sh[3], tip[3], muz[2][3]; vector<float> rest; WpClip c[K_N]; };
static WpIt wpI[WPN]; static struct { bool ok = false; GLuint vbo = 0, ibo = 0; int cnt[4], first[4]; float ib[WPB][7]; } wpA; static vector<unsigned char> wpRaw;
struct WpPose { float b[WPB][7], it[7], cam[6], p[8][7]; bool hid[8]; };   // rotation x y z w, place x y z
static struct { int it = 0, clip = -1, evI = 0, combo = 0, shots = 0, run = 0; float t = 0.f, sp = 1.f, bl = 1.f, blD = .1f; WpPose cur, from; bool aim = false, was = false, blow = false, any = false, gone = false; float off = 0.f, inv = 0.f, wait = 0.f, rch[3] = {0.f, 0.f, 0.f}, lh = 0.f, aimK = 0.f, q = 0.f, hitT = 0.f, swX = 0.f, swY = 0.f, bob = 0.f, bobA = 0.f, ly = 0.f, lp = 0.f, rp = 0.f, ry = 0.f, rb = 0.f, rbT = 0.f, heat = 0.f, fl = 0.f, flS = 0.f, ms = 0.f; } wp;
static int wpMag[WPN] = {};   // wpCam: what the clip does to the camera (up, left), radians
struct GunD { int mag; bool aut; float dmg, vel, grav; int pel; float hip, aim, up, side, build; };   // rounds, automatic, damage of one bullet, m/s, how fast it drops, pellets, spread from the hip and aimed (degrees), how the shot lifts and turns the view (degrees), what it does to a building of wood (points)
static const GunD GUN[6] = {{10, false, 40.f, 300.f, 9.8f, 1, 2.2f, .35f, 1.5f, .5f, .5f}, {6, false, 50.f, 290.f, 9.8f, 1, 2.4f, .4f, 2.3f, .6f, .6f}, {2, false, 11.f, 225.f, 12.f, 16, 4.1f, 2.9f, 4.6f, 1.3f, .25f}, {16, false, 55.f, 420.f, 9.8f, 1, 2.6f, .12f, 1.5f, .55f, .8f}, {30, true, 50.f, 375.f, 9.8f, 1, 2.8f, .25f, 1.15f, .62f, .7f}, {1, false, 0.f, 34.f, 1.6f, 1, .9f, .25f, 3.2f, .6f, 0.f}};   // the pistol, the revolver, the double barrel, the long rifle, the Kalashnikov, the launcher
static inline bool isGun(int i) { return i >= W_PESH && i <= W_RL; }
static inline bool isSpear(int i) { return i == W_WSPEAR || i == W_SSPEAR; }
static inline bool isTool(int i) { return (i >= W_SAXE && i <= W_IPICK) || i == W_ROCK || i == W_TORCH; }   // what one harvests with
static inline bool isMelee(int i) { return isTool(i) || isSpear(i); }
static inline bool isHit(int clip) { return (clip >= K_HIT1 && clip <= K_MISS2) || clip == K_HITL || clip == K_MISSL; }
static bool torchOn = false; static float torchT = 0.f, torchK = 0.f; static const float TFL[3] = {0.f, .447f, .002f};   // the torch burns; since when; how strong the fire is now; where on the torch it is
static inline bool isBomb(int i) { return i >= W_BANG && i <= W_C4; }
static void wpUpload(GLuint& vbo, GLuint& ibo, const unsigned char* v, int nv, const unsigned char* i, int ni) { glGenBuffers(1, &vbo); glBindBuffer(GL_ARRAY_BUFFER, vbo); glBufferData(GL_ARRAY_BUFFER, nv, v, GL_STATIC_DRAW); glGenBuffers(1, &ibo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo); glBufferData(GL_ELEMENT_ARRAY_BUFFER, ni, i, GL_STATIC_DRAW); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); }
static bool wpArms() {
  if (wpA.ok) return true; int n = wpBytes(0); if (!n) return false; wpRaw.resize(n); wpCopy(0, wpRaw.data()); const unsigned char* p = wpRaw.data(); if (memcmp(p, "ARM1", 4)) return false;
  unsigned short h[2]; memcpy(h, p + 4, 4); unsigned c[4]; memcpy(c, p + 8, 16); if (h[1] != WPB) return false; p += 24; int o = 0; for (int k = 0; k < 4; k++) { wpA.cnt[k] = (int)c[k]; wpA.first[k] = o; o += (int)c[k]; }
  memcpy(wpA.ib, p, sizeof wpA.ib); p += sizeof wpA.ib; wpUpload(wpA.vbo, wpA.ibo, p, h[0]*20, p + h[0]*20, o*2); wpA.ok = true; return true;
}
static bool wpLoad(int i) {   // true: the thing can be drawn
  WpIt& I = wpI[i]; if (!wpArms()) return false;
  if (!I.ok) { int n = wpBytes(i); if (!n) return false; wpRaw.resize(n); wpCopy(i, wpRaw.data()); const unsigned char *p = wpRaw.data(), *e = p + n; if (memcmp(p, "WPN1", 4)) return false;
    unsigned short h[4]; memcpy(h, p + 4, 8); p += 12; I.nV = h[0]; I.nI = h[1]; I.nP = h[2]; memcpy(I.sh, p, 12); memcpy(I.tip, p + 12, 12); memcpy(&I.nM, p + 24, 4); memcpy(I.muz, p + 28, 24); p += 52; I.rest.resize(I.nP*7); memcpy(I.rest.data(), p, I.nP*28); p += I.nP*28; if (I.nP > 8) return false;
    wpUpload(I.vbo, I.ibo, p, I.nV*16, p + I.nV*16, I.nI*2); p += I.nV*16 + ((I.nI*2 + 3) & ~3);
    for (int k = 0; k < h[3] && p < e; k++) { int id = p[0]; if (id >= K_N) return false; WpClip& c = I.c[id]; unsigned short q[2]; c.loop = p[1] != 0; int np = p[2], ne = p[3]; memcpy(q, p + 4, 4); c.nF = q[0]; memcpy(&c.dur, p + 8, 4); p += 12;
      c.parts.assign(p, p + np); p += (np + 3) & ~3; c.ev.resize(ne); memcpy(c.ev.data(), p, ne*8); p += ne*8; c.hid.resize(q[1]); memcpy(c.hid.data(), p, q[1]*12); p += q[1]*12;
      c.nC = WPB*7 + 13 + np*7; int N = c.nC*c.nF; c.d.resize(N); const unsigned char *lo = p, *hi = p + N; for (int j = 0, o = 0; j < c.nC; j++) { int v = 0; for (int f = 0; f < c.nF; f++, o++) { v = (short)(v + (lo[o] | hi[o] << 8)); c.d[f*c.nC + j] = (short)v; } } p += (2*N + 3) & ~3; c.has = c.nF > 0; }
    I.ok = true; }
  if (!I.up) { for (int k = 0; k < 2; k++) { if (!I.tex[k]) { GLuint t; glGenTextures(1, &t); if (!wpTexUp((int)t, i, k)) { glDeleteTextures(1, &t); return false; } I.tex[k] = t; } } I.up = true; }
  return true;
}
static void wpRec(const short* a, const short* b, float w, float* o) {   // one record between two frames
  float dt = 0.f, l = 0.f; for (int k = 0; k < 4; k++) dt += (float)a[k]*b[k]; float s = dt < 0.f ? -w : w; for (int k = 0; k < 4; k++) { o[k] = a[k]*(1.f - w) + b[k]*s; l += o[k]*o[k]; } l = 1.f/sqrtf(l + 1e-9f); for (int k = 0; k < 4; k++) o[k] *= l; for (int k = 4; k < 7; k++) o[k] = (a[k]*(1.f - w) + b[k]*w)*(1.f/12000.f);
}
static void wpSample(const WpIt& I, const WpClip& c, float t, WpPose& o) {
  float u = t/c.dur; u = c.loop ? u - floorf(u) : fminf(fmaxf(u, 0.f), 1.f); u *= c.nF - 1; int f = (int)u; if (f > c.nF - 2) f = c.nF - 2; if (f < 0) f = 0; float w = c.nF > 1 ? u - f : 0.f; const short *a = &c.d[f*c.nC], *b = c.nF > 1 ? a + c.nC : a;
  for (int i = 0; i < WPB; i++) wpRec(a + i*7, b + i*7, w, o.b[i]); a += WPB*7; b += WPB*7; wpRec(a, b, w, o.it); a += 7; b += 7; for (int k = 0; k < 6; k++) o.cam[k] = (a[k]*(1.f - w) + b[k]*w)*(k < 3 ? .001f : .00001f); a += 6; b += 6;
  memcpy(o.p, I.rest.data(), I.nP*28); for (size_t k = 0; k < c.parts.size(); k++) wpRec(a + k*7, b + k*7, w, o.p[c.parts[k]]);
  for (int k = 0; k < 8; k++) o.hid[k] = false; float q = c.loop ? 0.f : t; for (const auto& h : c.hid) if (q >= h.a && q < h.b) o.hid[h.p] = true;
}
static void wpMix1(const float* a, float* b, float w) { float dt = 0.f, l = 0.f; for (int k = 0; k < 4; k++) dt += a[k]*b[k]; float s = dt < 0.f ? -1.f : 1.f; for (int k = 0; k < 4; k++) { b[k] = a[k]*s*(1.f - w) + b[k]*w; l += b[k]*b[k]; } l = 1.f/sqrtf(l + 1e-9f); for (int k = 0; k < 4; k++) b[k] *= l; for (int k = 4; k < 7; k++) b[k] = a[k]*(1.f - w) + b[k]*w; }
static void wpMix(const WpPose& a, WpPose& b, float w, int nP) { for (int i = 0; i < WPB; i++) wpMix1(a.b[i], b.b[i], w); wpMix1(a.it, b.it, w); for (int k = 0; k < 6; k++) b.cam[k] = a.cam[k]*(1.f - w) + b.cam[k]*w; for (int k = 0; k < nP; k++) wpMix1(a.p[k], b.p[k], w); }
static void wpPlay(int clip, float blend, float sp = 1.f) {   // from the pose he is in now
  const WpIt& I = wpI[wp.it]; if (!I.c[clip].has) return; if (wp.it == W_REV && (wp.clip == K_FIRE || wp.clip == K_AFIRE)) memcpy(wp.cur.p, I.rest.data(), I.nP*28);   // (the drum has turned by one chamber: it looks the same, so it must not turn back)
  wp.from = wp.cur; wp.clip = clip; wp.t = 0.f; wp.evI = 0; wp.sp = sp; wp.bl = blend > 0.f && wp.any ? 0.f : 1.f; wp.blD = fmaxf(blend, .001f);
}
// ---- what a bullet meets on a short way ----
struct ShotHit { float t; int kind, i, part, mat; float n[3]; };   // kind: 0 nothing, 1 a figure, 2 a piece of a building, 3 the ground, 4 a tree, 5 a boulder / a rock, 6 a monument, 7 the water; mat: 0 thatch, 1 wood, 2 stone, 3 metal, 5 earth, 6 sand, 7 snow, 8 water, 9 flesh
static float capHit(const float* o, const float* d, const float* a, const float* b, float R) {   // the ray and a thick line (the nearest points of the two; good enough for an arm): how far along the ray, 1e9 = past it
  float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {o[0] - a[0], o[1] - a[1], o[2] - a[2]}, uu = u[0]*u[0] + u[1]*u[1] + u[2]*u[2], ud = u[0]*d[0] + u[1]*d[1] + u[2]*d[2], uw = u[0]*w[0] + u[1]*w[1] + u[2]*w[2], dw = d[0]*w[0] + d[1]*w[1] + d[2]*w[2], D = uu - ud*ud, s = D > 1e-6f ? (uw - ud*dw)/D : 0.f; s = fminf(fmaxf(s, 0.f), 1.f);
  float t = s*ud - dw, q[3]; for (int k = 0; k < 3; k++) q[k] = w[k] + d[k]*t - u[k]*s; float r2 = q[0]*q[0] + q[1]*q[1] + q[2]*q[2]; if (r2 > R*R) return 1e9f; t -= sqrtf(R*R - r2); return t < 0.f ? 1e9f : t;
}
static int botRay(const float* o, const float* d, float L, float& t, int& part) {   // the figure the ray meets first and where: the bones as they stand at this moment
  if (!POLY || !ply.ready) return -1; int best = -1; t = L; static float bn[132*4];
  static const struct { int a, b; float r; int part; } C[] = {{39, 40, .115f, 1}, {38, 39, .085f, 1}, {0, 11, .165f, 0}, {11, 13, .185f, 0}, {13, 38, .15f, 0}, {15, 16, .07f, 2}, {16, 17, .06f, 2}, {17, 23, .06f, 2}, {42, 43, .07f, 2}, {43, 44, .06f, 2}, {44, 50, .06f, 2}, {1, 2, .105f, 3}, {2, 3, .08f, 3}, {3, 4, .07f, 3}, {6, 7, .105f, 3}, {7, 8, .08f, 3}, {8, 9, .07f, 3}};
  for (size_t i = 0; i < bots.size(); i++) { const Bot& b = bots[i]; if (b.hp <= 0.f || b.a.cur < 0) continue; float ex = b.x - o[0], ez = b.z - o[2], s = ex*d[0] + ez*d[2], h2 = d[0]*d[0] + d[2]*d[2]; if (h2 > 1e-6f) s = fminf(fmaxf(s/h2, 0.f), L); else s = 0.f; if (hypotf(ex - d[0]*s, ez - d[2]*s) > 1.1f) continue;
    plyBones(bn, &b.a); auto J = [&](int j, float* p) { p[0] = b.x + plyGt[j*3]; p[1] = PLH + plyGt[j*3 + 1]; p[2] = b.z + plyGt[j*3 + 2]; };
    for (const auto& c : C) { float p[3], q[3]; J(c.a, p); J(c.b, q); float u = capHit(o, d, p, q, c.r); if (u < t) { t = u; best = (int)i; part = c.part; } } }
  return best;
}
static void botHit(int i, int part, float dmg, float dist, bool melee, const float* d) {
  Bot& b = bots[i]; if (b.hp <= 0.f) return; dmg = floorf(dmg*(part == 1 ? 2.f : part == 2 ? .7f : part == 3 ? .6f : 1.f) + .5f); b.hp = fmaxf(0.f, b.hp - dmg); b.back = 0.f; b.kick = fminf(b.kick + .35f + dmg*.012f, 1.2f); if (b.hp <= 0.f) { b.dead = 1e-4f; b.v = 0.f; } dmgNote((int)dmg, part, (int)ceilf(b.hp), dist, melee ? 1 : 0);
}
static bool obbHit(const float* o, const float* d, float L, float cx, float cy, float cz, float hx, float hy, float hz, float yaw, float& t, float* n) {
  float c = cosf(yaw), s = sinf(yaw), dx = o[0] - cx, dz = o[2] - cz, O[3] = {dx*c - dz*s, o[1] - cy, dx*s + dz*c}, D[3] = {d[0]*c - d[2]*s, d[1], d[0]*s + d[2]*c}, H[3] = {hx, hy, hz}, a = 0.f, b = L; int ax = -1; float sg = 1.f;
  for (int k = 0; k < 3; k++) { if (fabsf(D[k]) < 1e-7f) { if (fabsf(O[k]) > H[k]) return false; continue; } float u = (-H[k] - O[k])/D[k], v = (H[k] - O[k])/D[k], q = -1.f; if (u > v) { float w = u; u = v; v = w; q = 1.f; } if (u > a) { a = u; ax = k; sg = q; } b = fminf(b, v); if (a > b) return false; }
  if (ax < 0) return false; t = a; float N[3] = {0.f, 0.f, 0.f}; N[ax] = sg; n[0] = N[0]*c + N[2]*s; n[1] = N[1]; n[2] = -N[0]*s + N[2]*c; return true;
}
static bool shotRay(const float* o, const float* d, float L, ShotHit& h) {
  h = {L, 0, -1, 0, 5, {-d[0], -d[1], -d[2]}}; { int pt; float t; int b = botRay(o, d, L, t, pt); if (b >= 0) { h.t = t; h.kind = 1; h.i = b; h.part = pt; h.mat = 9; } }
  float mx = o[0] + d[0]*L*.5f, mz = o[2] + d[2]*L*.5f; static vector<int> l; pcNear(mx, mz, L*.5f + 4.5f, l); Ray r = {{o[0], o[1], o[2]}, {d[0], d[1], d[2]}};
  for (int i : l) { const Pc& p = pcs[i]; float ho, t = hamRay(r, p, ho); if (t >= h.t) continue; h.t = t; h.kind = 2; h.i = i; h.mat = matK(p.type, p.tier);
    float x = o[0] + d[0]*t, y = o[1] + d[1]*t - p.y, z = o[2] + d[2]*t, lx, lz; w2l(p, x, z, lx, lz); float c = cosf(p.yaw), s = sinf(p.yaw), N[3] = {0.f, 0.f, 0.f}; if (isStairK(p.type)) { float b[6]; stairRay(r, p, b); float a[4] = {fabsf(fabsf(lx - b[0]) - b[4]), fabsf(fabsf(lz - b[1]) - b[5]), fabsf(y - b[3]), fabsf(y - b[2])}; int q = 0; for (int k = 1; k < 4; k++) if (a[k] < a[q]) q = k; if (q == 0) N[0] = lx > b[0] ? 1.f : -1.f; else if (q == 1) N[2] = lz > b[1] ? 1.f : -1.f; else N[1] = q == 2 ? 1.f : -1.f; } else if (isWallK(p.type) || isDoorK(p.type)) { if (fabsf(lz) > .1f || isDoorK(p.type)) N[2] = d[0]*s + d[2]*c > 0.f ? -1.f : 1.f; else if (d[1] < -.7f) N[1] = 1.f; else N[0] = d[0]*c - d[2]*s > 0.f ? -1.f : 1.f; } else if (y > topOf(p) - p.y - .03f) N[1] = 1.f; else if (isCeilK(p.type) && y < .05f) N[1] = -1.f; else if (fabsf(lx) > fabsf(lz)) N[0] = lx > 0.f ? 1.f : -1.f; else N[2] = lz > 0.f ? 1.f : -1.f;
    h.n[0] = N[0]*c + N[2]*s; h.n[1] = N[1]; h.n[2] = -N[0]*s + N[2]*c; }
  if (ugDeep(o[1])) { float fl = ugFloorY(); if (d[1] < 0.f && o[1] + d[1]*h.t < fl) { h.t = fmaxf(0.f, (fl - o[1])/d[1]); h.kind = 3; h.mat = 2; h.n[0] = h.n[2] = 0.f; h.n[1] = 1.f; } }
  else {
    int c0 = (int)floorf((mx - L*.5f - 5.f)/NCS), c1 = (int)floorf((mx + L*.5f + 5.f)/NCS), e0 = (int)floorf((mz - L*.5f - 5.f)/NCS), e1 = (int)floorf((mz + L*.5f + 5.f)/NCS);
    for (int j = e0; j <= e1; j++) for (int i = c0; i <= c1; i++) { NChunk* c = ncFind(i, j); if (!c) continue; for (int k = 0; k < c->n; k++) { int ty = c->type[k]; if (c->hp[k] <= 0 || (ty >= 20 && SPC[ty - 20].kind == 1)) continue; float dx = c->x[k] - mx, dz = c->z[k] - mz, rr = L*.5f + 4.f; if (dx*dx + dz*dz > rr*rr) continue; float t; if (nodeRay(c, k, o, d, h.t, t) && t < h.t) { h.t = t; h.kind = ty >= 20 ? 4 : 5; h.i = k; h.mat = ty >= 20 ? 1 : 2; for (int q = 0; q < 3; q++) h.n[q] = -d[q]; } } }
    int n = (int)(h.t/1.2f) + 1; float a = 0.f; for (int k = 1; k <= n; k++) { float b = h.t*k/n, x = o[0] + d[0]*b, y = o[1] + d[1]*b, z = o[2] + d[2]*b, g = meshH(x, z), ro = hypotf(x - px, z - pz) < 44.f ? cliffTop(x, z) : -1e6f, top = fmaxf(fmaxf(g, ro), WL); if (y >= top) { a = b; continue; }
      for (int q = 0; q < 7; q++) { float m = (a + b)*.5f, X = o[0] + d[0]*m, Z = o[2] + d[2]*m; if (o[1] + d[1]*m < fmaxf(fmaxf(meshH(X, Z), ro > g ? cliffTop(X, Z) : -1e6f), WL)) b = m; else a = m; }
      h.t = b; h.i = -1; h.n[0] = h.n[2] = 0.f; h.n[1] = 1.f; if (ro > g && ro > WL) { h.kind = 5; h.mat = 2; for (int q = 0; q < 3; q++) h.n[q] = -d[q]; } else if (g < WL) { h.kind = 7; h.mat = 8; } else { int r0, r1, r2; roadT(x, z, r0, r1, r2); float bi = biomeAt(x, z); h.kind = 3; h.mat = r0 > 150 || r2 > 150 ? 2 : bi > 1.3f ? 7 : bi > .5f ? 6 : 5; } break; }
  }
  for (size_t q = 0; q < plats.size(); q++) { const Plat& p = plats[q]; if (!p.mon) continue; const MonM& m = MO[p.mon - 1]; if (hypotf(mx - p.x, mz - p.z) > m.R + 8.f + L) continue; float c = cosf(p.yaw), s = sinf(p.yaw), t, N[3];
    for (size_t k = 0; k + 6 < m.box.size(); k += 7) { const float* b = &m.box[k]; if (k >= m.own && crHid(q, (k - m.own)/7)) continue; float X = p.x + b[0]*c + b[2]*s, Z = p.z - b[0]*s + b[2]*c; if (hypotf(X - mx, Z - mz) > L*.5f + b[3] + b[5] + .5f) continue; if (obbHit(o, d, h.t, X, p.h + b[1], Z, b[3], b[4], b[5], p.yaw + b[6]*DEG2RAD, t, N) && t < h.t) { h.t = t; h.kind = 6; h.i = (int)q; h.mat = k >= m.own ? 1 : 3; memcpy(h.n, N, 12); } } }
  return h.kind != 0;
}
// ---- bullets, holes, flashes ----
struct Bul { float o[3], v[3], m[3], t, way; int it; bool first; };   // m: how far beside the line of sight the streak is drawn (it starts at the muzzle and runs into the line)
static vector<Bul> buls; struct Hole { float p[3], u[3], w[3], age; int mat, pid; }; static vector<Hole> holes2; static int hole2At = 0;
static void puffOne(float x, float y, float z, float vx, float vy, float vz, float d0, float d1, float a, float life, const float* c, float g = 0.f) { if (dust.size() > 600) return; Dust d; d.x = x; d.y = y; d.z = z; d.vx = vx; d.vy = vy; d.vz = vz; d.age = 0.f; d.life = life; d.d0 = d0; d.d1 = d1; d.a0 = a; d.cr = c[0]; d.cg = c[1]; d.cb = c[2]; d.g = g; dust.push_back(d); }
static void shotMark(const ShotHit& h, const float* p, const float* d, bool big, bool snd) {
  static const float C[10][3] = {{.8f, .72f, .5f}, {.62f, .47f, .32f}, {.66f, .65f, .62f}, {.5f, .5f, .52f}, {.5f, .5f, .52f}, {.42f, .32f, .22f}, {.8f, .7f, .5f}, {.95f, .97f, 1.f}, {.85f, .92f, .96f}, {.42f, .04f, .03f}}; const float *c = C[h.mat], *n = h.n; float dist = hypotf(p[0] - px, p[2] - pz), far = fminf(1.f + dist*.03f, 2.5f); int N = big ? 4 : 2; if (h.mat == 8) N += 3;
  for (int i = 0; i < N; i++) { float s = .6f + 1.4f*rnd(), j = .7f; puffOne(p[0] + n[0]*.04f, p[1] + n[1]*.04f, p[2] + n[2]*.04f, n[0]*s + (rnd() - .5f)*j, n[1]*s + (rnd() - .5f)*j + (h.mat == 8 ? 2.2f*rnd() : .25f), n[2]*s + (rnd() - .5f)*j, .09f*far, (h.mat == 9 ? .22f : .42f)*far, h.mat == 9 ? .7f : .55f, h.mat == 9 ? .35f : .5f + .4f*rnd(), c); }
  static const float SP[3] = {2.6f, 1.9f, .9f}; int K = h.mat == 3 ? 5 : h.mat == 2 ? 3 : h.mat == 1 || h.mat == 9 ? 3 : 0; for (int i = 0; i < K; i++) { float s = 1.f + 2.5f*rnd(); puffOne(p[0] + n[0]*.03f, p[1] + n[1]*.03f, p[2] + n[2]*.03f, n[0]*s + (rnd() - .5f)*3.f, n[1]*s + rnd()*2.f, n[2]*s + (rnd() - .5f)*3.f, h.mat == 3 ? .035f : .05f, .03f, .95f, h.mat == 3 ? .22f + .2f*rnd() : .45f, h.mat == 3 ? SP : c, 9.8f); }
  if (snd) impNote(h.mat, hypotf(dist, p[1] - py));
  if ((h.kind == 2 && !isDoorK(pcs[h.i].type) && h.mat != 0) || h.kind == 6) { Hole q; float r = (big ? .045f : .028f)*(.85f + .3f*rnd())*(h.mat == 2 ? 1.25f : 1.f), a[3] = {0.f, 1.f, 0.f}; if (fabsf(n[1]) > .8f) { a[0] = 1.f; a[1] = 0.f; } float u[3] = {a[1]*n[2] - a[2]*n[1], a[2]*n[0] - a[0]*n[2], a[0]*n[1] - a[1]*n[0]}, l = 1.f/sqrtf(u[0]*u[0] + u[1]*u[1] + u[2]*u[2] + 1e-9f); for (int k = 0; k < 3; k++) u[k] *= l; float w[3] = {n[1]*u[2] - n[2]*u[1], n[2]*u[0] - n[0]*u[2], n[0]*u[1] - n[1]*u[0]};
    for (int k = 0; k < 3; k++) { q.p[k] = p[k] + n[k]*.008f; q.u[k] = u[k]*r; q.w[k] = w[k]*r; } q.age = 0.f; q.mat = h.mat; q.pid = h.kind == 2 ? pcs[h.i].id : 0; if (holes2.size() < 64) holes2.push_back(q); else holes2[hole2At++ % 64] = q; }
}
static bool pcIs(int id) { for (const Pc& p : pcs) if (p.id == id) return true; return false; }
static void bulStep(float dt) {
  { static size_t n = 0; if (pcs.size() != n) { n = pcs.size(); for (size_t i = 0; i < holes2.size();) if (holes2[i].pid && !pcIs(holes2[i].pid)) { holes2[i] = holes2.back(); holes2.pop_back(); } else i++; } }   // the holes go with the wall they are in
  for (size_t i = 0; i < holes2.size();) { if ((holes2[i].age += dt) > 25.f) { holes2[i] = holes2.back(); holes2.pop_back(); } else i++; }
  int snd = 0; size_t w = 0; static float dmgB[32]; static int partB[32]; int nb = (int)(bots.size() < 32 ? bots.size() : 32); for (int i = 0; i < nb; i++) { dmgB[i] = 0.f; partB[i] = 0; } float dir[3] = {0.f, 0.f, 0.f}, way = 0.f;
  for (size_t i = 0; i < buls.size(); i++) { Bul b = buls[i]; const GunD& G = GUN[b.it - W_PESH]; float st = fminf(dt, .05f); b.v[1] -= G.grav*st; float V = sqrtf(b.v[0]*b.v[0] + b.v[1]*b.v[1] + b.v[2]*b.v[2]), d[3] = {b.v[0]/V, b.v[1]/V, b.v[2]/V}, L = V*st; bool gone = false;
    while (L > 1e-3f) { float s = fminf(L, 8.f); ShotHit h; if (shotRay(b.o, d, s, h)) { float p[3] = {b.o[0] + d[0]*h.t, b.o[1] + d[1]*h.t, b.o[2] + d[2]*h.t}; b.way += h.t; shotMark(h, p, d, G.pel == 1, snd++ < 2); float k = G.pel > 1 ? fminf(1.f, fmaxf(.2f, 1.25f - b.way*.022f)) : fmaxf(.6f, 1.f - fmaxf(0.f, b.way - 60.f)*.003f);
          if (h.kind == 1) { if (h.i < nb) { dmgB[h.i] += G.dmg*k*(h.part == 1 ? 2.f : h.part == 2 ? .7f : h.part == 3 ? .6f : 1.f); if (h.part == 1 || !partB[h.i]) partB[h.i] = h.part == 1 ? 1 : partB[h.i]; if (G.pel == 1) partB[h.i] = h.part; memcpy(dir, d, 12); way = b.way; } }
          else if (h.kind == 2) { Pc& q = pcs[h.i]; static const float TK[5] = {2.f, 1.f, .12f, .05f, .02f}; int ti = h.mat > 3 ? 3 : h.mat; q.hp = fmaxf(0.f, q.hp - G.build*k*TK[q.tier == 4 && ti == 3 ? 4 : ti]*(G.pel > 1 ? 1.f : 4.f)); hpInfo(pgT(q), q.tier, hpN(q), (int)hpMax(q)); if (q.hp < .5f) { if (isDoorK(q.type) || isItemK(q.type)) brkSet(q.id); hIdx = -1; sfx(31 + matK(q.type, q.tier)); demolish(h.i); } }
          gone = true; break; }
      for (int k = 0; k < 3; k++) b.o[k] += d[k]*s; b.way += s; L -= s; }
    b.t += st; b.first = false; if (gone || b.way > 260.f || b.t > 2.f || b.o[1] < WL - 60.f) continue; buls[w++] = b; }
  buls.resize(w); for (int i = 0; i < nb; i++) if (dmgB[i] > 0.f) { int pt = partB[i]; botHit(i, pt, dmgB[i]/(pt == 1 ? 2.f : pt == 2 ? .7f : pt == 3 ? .6f : 1.f), way, false, dir); }
}
static void wpEyeOut(const float* e, float* w) {   // a point in the axes of the eye -> the world
  float c = cosf(yaw), s = sinf(yaw), c2 = cosf(pitch), s2 = sinf(pitch), y = e[1]*c2 - e[2]*s2, z = e[1]*s2 + e[2]*c2; w[0] = px + e[0]*c + z*s; w[1] = py + eyeH() + y; w[2] = pz - e[0]*s + z*c;
}
static void wpMuz(int k, float* m) { const WpIt& I = wpI[wp.it]; float r[3]; qrot(wp.cur.it, I.muz[k], r); for (int q = 0; q < 3; q++) m[q] = r[q] + wp.cur.it[4 + q] + I.sh[q]; }   // the end of the barrel, in the axes of the eye
static void thrGo(int how);
static void wpShot() {
  const int gi = wp.it - W_PESH; const GunD& G = GUN[gi]; if (G.pel < 1 || wpMag[wp.it] < 1) return; if (wp.it == W_RL) { thrGo(3); return; } int br = wp.it == W_DVU ? 2 - wpMag[wp.it] : 0; wpMag[wp.it]--; wp.shots++; wp.fl = 1.f; wp.flS = rnd()*6.2832f; wp.run++;
  float cp = cosf(pitch), d[3] = {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}, r[3] = {cosf(yaw), 0.f, -sinf(yaw)}, u[3] = {sinf(yaw)*sinf(pitch), cp, cosf(yaw)*sinf(pitch)}, e[3], mw[3]; wpMuz(br, e); wpEyeOut(e, mw); float eye[3] = {px, py + eyeH(), pz};
  float sp = (G.hip + (G.aim - G.hip)*wp.aimK)*(1.f + wp.heat*(1.f - .6f*wp.aimK))*((runOn ? 1.6f : 1.f)*(airS ? 1.8f : 1.f)*(crK > .5f ? .7f : 1.f))*DEG2RAD;
  for (int k = 0; k < G.pel; k++) { float a = rnd()*6.2832f, q = sp*(G.pel > 1 ? sqrtf(rnd()) : rnd()), cx = cosf(a)*q, cy = sinf(a)*q; Bul b; b.it = wp.it; b.t = 0.f; b.way = 0.f; b.first = true; float l = 0.f; for (int j = 0; j < 3; j++) { b.v[j] = d[j] + r[j]*cx + u[j]*cy; l += b.v[j]*b.v[j]; } l = G.vel/sqrtf(l); for (int j = 0; j < 3; j++) { b.v[j] *= l; b.o[j] = eye[j]; b.m[j] = mw[j] - eye[j]; } buls.push_back(b); }
  wp.heat = fminf(wp.heat + (G.aut ? .16f : .3f), 1.2f); float aimed = 1.f - .25f*wp.aimK - .15f*crK; wp.rp += G.up*DEG2RAD*aimed*(.85f + .3f*rnd()); wp.ry += G.side*DEG2RAD*aimed*(G.aut ? sinf(wp.run*.95f + .6f)*.8f + (rnd() - .5f)*.7f : (rnd() - .5f)*2.f); wp.rbT = 0.f;
  static const float SM[3] = {.72f, .72f, .74f}; for (int k = 0; k < (G.pel > 1 ? 4 : 2); k++) puffOne(mw[0], mw[1], mw[2], d[0]*(1.2f + 1.5f*rnd()) + (rnd() - .5f)*.4f, d[1]*1.5f + .25f + .2f*rnd(), d[2]*(1.2f + 1.5f*rnd()) + (rnd() - .5f)*.4f, .05f, G.pel > 1 ? .5f : .3f, G.pel > 1 ? .3f : .2f, .35f + .35f*rnd(), SM);
  if (wp.it == W_PESH || wp.it == W_BER || wp.it == W_KAL) { static const float BR[3] = {.95f, .72f, .3f}; float c[3]; const WpIt& I = wpI[wp.it]; float bo[3] = {I.rest[7 + 4], I.rest[7 + 5], I.rest[7 + 6]}, ro[3], cw[3]; qrot(wp.cur.it, bo, ro); for (int q = 0; q < 3; q++) c[q] = ro[q] + wp.cur.it[4 + q] + I.sh[q]; c[0] += .03f; wpEyeOut(c, cw); puffOne(cw[0], cw[1], cw[2], r[0]*(1.6f + rnd()) + (rnd() - .5f)*.4f, 1.5f + .7f*rnd(), r[2]*(1.6f + rnd()) + (rnd() - .5f)*.4f, .028f, .028f, 1.f, .8f, BR, 9.8f); }   // the case flies out
}
// ---- what is thrown, flies and explodes: a spear, the charges, a rocket ----
// A thing flies from the eye along the line of sight (drawn from the hand, it runs into that line), a spear sticks in wood and earth, the satchel and the C4 stick to walls, the small bomb bounces. What an explosion does to a building is counted so that a raid costs what it costs in Rust
EM_JS(void, boomNote, (int it, int what, float d), { if (window.wpBoom) window.wpBoom(it, what, d); });   // what: 0 it explodes, 1 the C4 beeps, 2 it lands, 3 it sticks, 4 the spear sticks
EM_JS(int, wpTake, (int it), { return window.wpUse ? window.wpUse(it) : 1; });   // one of them leaves the inventory
EM_JS(int, wpGive, (int it), { return window.wpBack ? window.wpBack(it) : 0; });   // a spear is picked up: 1 = there was room
EM_JS(void, thrDbg, (int i, int n, int it, int st, float x, float y, float z, float fuse), { if (!i) window.THR = []; if (i < n) window.THR[i] = [it, st, x, y, z, fuse]; });   // test hook (only while window.PCD is set)
struct Thr { int it, st, pid; bool spent; float p[3], v[3], m[3], q[4], ax[3], sp, way, t, fuse, tick, spk, n[3], t0[3], y0, p0[3], q0[4], qp[4], prt[8][7]; bool hid[8], leaf2; };   // st: 0 in the air, 1 it lies or sticks, 2 the same on a piece of a building (pid); m: how far beside the line of sight the hand was; spent: it has hit something; t0, y0, p0, q0: the place on the piece (a door moves); qp: how the hands press it on a wall
static vector<Thr> thr; struct Boom { float p[3], n[3], t, sz, seed; }; static vector<Boom> booms; static float shkA = 0.f, shkT = 0.f, bmL = 0.f;   // shkA: the picture shakes, bmL: the light of an explosion
static const float BEXT[3][6] = {{-.052f, -.075f, -.053f, .052f, .09f, .053f}, {-.068f, -.164f, -.162f, .063f, .13f, .162f}, {-.069f, -.095f, -.139f, .046f, .1f, .139f}}, BTIP[2][3] = {{0.f, .119f, .07f}, {0.f, .245f, 0.f}};   // the boxes of the bomb, the satchel, the C4; where their fuses burn
static void qAx(float x, float y, float z, float a, float* q) { float s = sinf(a*.5f); q[0] = x*s; q[1] = y*s; q[2] = z*s; q[3] = cosf(a*.5f); }
static void qEye(float ya, float pi, float* q) { float a[4], b[4]; qAx(0.f, 1.f, 0.f, ya, a); qAx(1.f, 0.f, 0.f, pi, b); qmul(a, b, q); }   // the axes of an eye that looks there -> the world
static void qTo(const float* a, const float* b, float* q) { float d = a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; if (d < -.9999f) { qAx(0.f, 1.f, 0.f, 3.14159265f, q); return; } q[0] = a[1]*b[2] - a[2]*b[1]; q[1] = a[2]*b[0] - a[0]*b[2]; q[2] = a[0]*b[1] - a[1]*b[0]; q[3] = 1.f + d; float l = 1.f/sqrtf(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]); for (int k = 0; k < 4; k++) q[k] *= l; }   // the shortest turn from a to b
static void thrLeaf(const Pc& p, const Thr& h, float* t, float& y) { float M[16], M2[16]; pcMat(M, p, M2); const float* m = h.leaf2 ? M2 : M; for (int k = 0; k < 3; k++) t[k] = m[12 + k]; y = atan2f(-m[2], m[0]); }
static void thrHold(Thr& h, int i) {   // it belongs to this piece from now on
  const Pc& p = pcs[i]; h.pid = p.id; h.st = 2; h.leaf2 = false; if (p.type == 11) { float M[16], M2[16]; pcMat(M, p, M2); h.leaf2 = hypotf(M2[12] - h.p[0], M2[14] - h.p[2]) < hypotf(M[12] - h.p[0], M[14] - h.p[2]); } thrLeaf(p, h, h.t0, h.y0); memcpy(h.p0, h.p, 12); memcpy(h.q0, h.q, 16);
}
static void thrSit(Thr& h, const ShotHit& c, const float* at, const float* d) {   // it comes to rest at this point of this surface
  float n[3] = {c.n[0], c.n[1], c.n[2]}; if (c.kind == 3) { float e = .35f, gx = meshH(at[0] + e, at[2]) - meshH(at[0] - e, at[2]), gz = meshH(at[0], at[2] + e) - meshH(at[0], at[2] - e), l = 1.f/sqrtf(gx*gx + gz*gz + 4.f*e*e); if (!ugDeep(at[1])) { n[0] = -gx*l; n[1] = 2.f*e*l; n[2] = -gz*l; } }
  float U[3] = {0.f, 1.f, 0.f}, a[4], b[4], ya = atan2f(-d[0], -d[2]); bool flat = n[1] > .6f; float P[3] = {at[0], at[1], at[2]}; if (c.kind == 7) P[1] = meshH(at[0], at[2]);
  if (isSpear(h.it)) { qTo(U, n, a); qAx(0.f, 1.f, 0.f, ya, b); qmul(a, b, h.q); for (int k = 0; k < 3; k++) h.p[k] = P[k] + n[k]*.045f; }   // it lies on the ground
  else {
    if (h.it == W_C4 || !flat) { float yw = flat || hypotf(n[0], n[2]) < .3f ? ya : atan2f(n[0], n[2]); qEye(yw, asinf(fmaxf(-1.f, fminf(1.f, -n[1]))), a); qmul(a, h.qp, h.q); }   // with its back on the wall, as the hands press it on
    else { float q[4]; qTo(U, n, a); qAx(0.f, 1.f, 0.f, ya + 1.5708f, b); qmul(a, b, q); if (h.it == W_BANG) { qAx(0.f, 0.f, 1.f, 1.45f, b); qmul(q, b, h.q); } else memcpy(h.q, q, 16); }
    float iq[4] = {-h.q[0], -h.q[1], -h.q[2], h.q[3]}, in[3] = {-n[0], -n[1], -n[2]}, l[3], r = 0.f; qrot(iq, in, l); const float* B = BEXT[h.it - W_BANG]; for (int k = 0; k < 3; k++) r += fmaxf(l[k]*B[k], l[k]*B[k + 3]); for (int k = 0; k < 3; k++) h.p[k] = P[k] + n[k]*(r + .003f); }
  memcpy(h.n, n, 12); h.sp = 0.f; h.v[0] = h.v[1] = h.v[2] = 0.f; h.st = 1; h.pid = 0; memset(h.m, 0, 12); if (c.kind == 2) thrHold(h, c.i);
}
static void thrGo(int how) {   // it leaves the hand: 0 thrown, 1 thrown low, 2 pressed on the wall, 3 a rocket is fired
  const int it = wp.it; const WpIt& I = wpI[it]; Thr h = {}; h.it = it; float cp = cosf(pitch), d[3] = {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}, eye[3] = {px, py + eyeH(), pz}, qe[4], e[3], mw[3]; qEye(yaw, pitch, qe); memcpy(h.p, eye, 12);
  if (how == 3) { wpMag[it]--; wp.shots++; wp.fl = 1.f; wp.flS = rnd()*6.2832f; const GunD& G = GUN[it - W_PESH]; wpMuz(0, e); wpEyeOut(e, mw); float a = rnd()*6.2832f, s = (G.hip + (G.aim - G.hip)*wp.aimK)*rnd()*DEG2RAD*(runOn || airS ? 2.f : 1.f), r[3] = {cosf(yaw), 0.f, -sinf(yaw)}, u[3] = {sinf(yaw)*sinf(pitch), cp, cosf(yaw)*sinf(pitch)};
    for (int k = 0; k < 3; k++) { d[k] += r[k]*cosf(a)*s + u[k]*sinf(a)*s; h.v[k] = d[k]*G.vel; } wp.rp += G.up*DEG2RAD; wp.ry += G.side*DEG2RAD*(rnd() - .5f)*2.f; wp.rbT = 0.f; float F[3] = {0.f, 0.f, -1.f}; qTo(F, d, h.q); h.hid[0] = false; int rk = I.c[K_FIRE].hid.empty() ? 0 : I.c[K_FIRE].hid[0].p; for (int k = 0; k < 8; k++) { h.hid[k] = k != rk; memset(h.prt[k], 0, 28); h.prt[k][3] = 1.f; }
    static const float SM[3] = {.74f, .73f, .71f}; for (int k = 0; k < 9; k++) { float b = .9f + .9f*rnd(), j = .9f; puffOne(mw[0] - d[0]*b, mw[1] - d[1]*b + .05f, mw[2] - d[2]*b, -d[0]*(2.f + 4.f*rnd()) + (rnd() - .5f)*j, -d[1]*3.f + .3f*rnd(), -d[2]*(2.f + 4.f*rnd()) + (rnd() - .5f)*j, .25f, 1.1f + .6f*rnd(), .4f, .8f + .7f*rnd(), SM); } for (int k = 0; k < 4; k++) puffOne(mw[0], mw[1], mw[2], d[0]*(2.f + 3.f*rnd()) + (rnd() - .5f), d[1]*3.f + .3f*rnd(), d[2]*(2.f + 3.f*rnd()) + (rnd() - .5f), .15f, .8f, .35f, .5f + .4f*rnd(), SM); shkA = fmaxf(shkA, .45f); }
  else {
    for (int k = 0; k < 3; k++) e[k] = wp.cur.it[4 + k] + I.sh[k]; wpEyeOut(e, mw); qmul(qe, wp.cur.it, h.q); memcpy(h.prt, wp.cur.p, sizeof h.prt); memcpy(h.hid, wp.cur.hid, sizeof h.hid); if (it == W_BANG) h.hid[1] = true;
    if (isBomb(it)) { h.fuse = it == W_BANG ? 3.f : it == W_SATCH ? 6.f : 10.f; h.tick = .6f; memset(h.hid, 0, sizeof h.hid); if (it == W_BANG) h.hid[1] = true; h.qp[3] = 1.f; const WpClip& c = I.c[K_PLANT]; if (c.has) { static WpPose o; wpSample(I, c, c.at(E_PLANT, 1.16f) - .01f, o); memcpy(h.qp, o.it, 16); } }
    float sp = isSpear(it) ? 27.f : it == W_BANG ? (how == 1 ? 6.5f : 15.f) : it == W_SATCH ? 9.5f : 9.f, up = isSpear(it) ? .4f : how == 1 ? 1.2f : 2.2f; for (int k = 0; k < 3; k++) h.v[k] = d[k]*sp; h.v[1] += up;
    if (isSpear(it)) { float F[3] = {0.f, 0.f, -1.f}; qTo(F, d, h.q); } else { h.ax[0] = cosf(yaw); h.ax[2] = -sinf(yaw); h.sp = it == W_BANG ? -9.f : -5.5f; }
    if (how == 2) { ShotHit c; if (shotRay(eye, d, 2.6f, c) && c.kind != 1 && c.kind != 7) { float at[3] = {eye[0] + d[0]*c.t, eye[1] + d[1]*c.t, eye[2] + d[2]*c.t}; thrSit(h, c, at, d); boomNote(it, 3, 0.f); } else for (int k = 0; k < 3; k++) h.v[k] *= .25f; }
    wpTake(it); wp.gone = true; if (isSpear(it)) wp.aim = false; }
  if (!h.st) for (int k = 0; k < 3; k++) h.m[k] = mw[k] - eye[k]; if (thr.size() >= 40) thr.erase(thr.begin()); thr.push_back(h);
}
static float pcDist(const Pc& p, const float* q) {   // how far a point is from a piece
  if (isStairK(p.type)) { float lx, lz, y = q[1] - p.y, b = 1e9f; w2l(p, q[0], q[2], lx, lz); for (int k = 0; k < 3; k++) { StP a = stPart(p, k); float cx = fminf(fmaxf(lx, a.x0), a.x1), cz = fminf(fmaxf(lz, a.z0), a.z1), s = stS(a, cx, cz), dy = fmaxf(fmaxf(stLow(p, k, a, s) - y, y - stH(p, a, s)), 0.f); b = fminf(b, sqrtf((lx - cx)*(lx - cx) + (lz - cz)*(lz - cz) + dy*dy)); } return b; }
  float lx, lz, y = q[1] - p.y, hx, hz, y0 = 0.f, y1 = topOf(p) - p.y; w2l(p, q[0], q[2], lx, lz); if (isWallK(p.type)) { hx = HW[p.type]; hz = .12f; } else if (isDoorK(p.type)) { hx = p.type == 7 ? DOORHW : HW[10]*.8f; hz = .06f; y1 = p.type == 7 ? DOORH : DBLH; } else if (isItemK(p.type)) { hx = IHX[p.type - 12]; hz = IHZ[p.type - 12]; y1 = IHT[p.type - 12]; } else { hx = hz = isTriK(p.type) ? CELLW*.36f : CELLW*.5f; if (isCeilK(p.type)) y0 = fminf(0.f, y1 - .12f); }
  float a = fmaxf(fabsf(lx) - hx, 0.f), b = fmaxf(fabsf(lz) - hz, 0.f), c = fmaxf(fmaxf(y0 - y, y - y1), 0.f); return sqrtf(a*a + b*b + c*c);
}
static void boomAt(const float* p, const float* n, int it, int pid, int mat) {   // it explodes here; pid: the piece it is on or has hit
  const int k = it == W_RL ? 3 : it - W_BANG; static const float R[4] = {3.6f, 4.2f, 4.8f, 4.f}, DM[4] = {95.f, 200.f, 300.f, 190.f}, SZ[4] = {1.5f, 2.3f, 3.1f, 2.4f};   // the small bomb, the satchel, C4, the rocket: how far, what it does to a figure, how big the fire is
  static const float DP[4][7] = {{20.f, 20.f, 11.f, 9.f, 9.f, 36.f, 14.f}, {92.f, 92.f, 52.f, 44.f, 44.f, 100.f, 63.f}, {275.f, 275.f, 275.f, 275.f, 275.f, 300.f, 300.f}, {138.f, 138.f, 138.f, 138.f, 138.f, 200.f, 130.f}};   // what it takes from thatch, wood, stone, metal, high-quality metal, a wooden door or a thing, an iron door (4 satchels, 1 C4, 2 rockets): C4 2 for stone, rockets 4, satchels 10, as in Rust
  float o[3] = {p[0] + n[0]*.15f, p[1] + n[1]*.15f, p[2] + n[2]*.15f}; float ex = px - p[0], ey = py + 1.1f - p[1], ez = pz - p[2], di = sqrtf(ex*ex + ey*ey + ez*ez);
  auto see = [&](float x, float y, float z, float& q) { float v[3] = {x - o[0], y - o[1], z - o[2]}; q = sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]); if (q < .5f) return true; for (float& a : v) a /= q; ShotHit h; return !(shotRay(o, v, q - .35f, h) && (h.kind == 2 || h.kind == 3 || h.kind == 5 || h.kind == 6)); };
  auto fall = [&](float d) { return d < 1.2f ? 1.f : fmaxf(0.f, 1.f - .85f*(d - 1.2f)/(R[k] - 1.2f)); };
  for (size_t i = 0; i < bots.size(); i++) { Bot& b = bots[i]; if (b.hp <= 0.f || hypotf(b.x - p[0], b.z - p[2]) > R[k] + .3f) continue; float d; bool s = see(b.x, PLH + 1.1f, b.z, d); d -= .25f; if (d > R[k]) continue; float v[3] = {0.f, 0.f, 0.f}; botHit((int)i, 0, DM[k]*fall(d)*(s ? 1.f : .08f), di, false, v); }
  if (di < R[k] + .3f && !immOn() && slp == 0) { float d; bool s = see(px, py + 1.1f, pz, d); hp -= DM[k]*fall(d)*(s ? 1.f : .08f); bmHurt = 0.f; }
  static vector<int> l, br; br.clear(); pcNear(p[0], p[2], R[k] + 2.5f, l); int sh = -1; for (int i : l) { Pc& q = pcs[i]; float d = pcDist(q, p), f = q.id == pid ? 1.f : d < R[k]*.75f ? .4f*(1.f - d/(R[k]*.75f)) : 0.f; if (f <= 0.f) continue; if (q.id != pid && isFloorK(q.type)) f *= .3f; int c = ironD(q) ? 6 : isDoorK(q.type) || isItemK(q.type) ? 5 : q.tier; q.hp = fmaxf(0.f, q.hp - DP[k][c]*f); if (q.hp < .5f) br.push_back(q.id); if (q.id == pid) sh = i; }
  if (sh >= 0) { const Pc& q = pcs[sh]; hpInfo(pgT(q), q.tier, hpN(q), (int)hpMax(q)); } int mk = -1, left = 0;
  for (int id : br) for (size_t i = 0; i < pcs.size(); i++) if (pcs[i].id == id) { const Pc& q = pcs[i]; if (mk < 0 || id == pid) mk = matK(q.type, q.tier); if (isDoorK(q.type) || isItemK(q.type)) brkSet(q.id); hIdx = -1; demolish((int)i); left++; break; } if (left) { sfx(31 + mk); } if (POLY) polT = -18.f;   // (on the training ground the walls mend and come back a little later)
  boomNote(it, 0, di); shkA = fmaxf(shkA, fminf(1.6f, SZ[k]*.9f*fmaxf(0.f, 1.f - di/(SZ[k]*14.f)))); bmL = fmaxf(bmL, fmaxf(0.f, 1.f - di/60.f));
  Boom b = {}; memcpy(b.p, p, 12); memcpy(b.n, n, 12); b.sz = SZ[k]; b.seed = rnd()*6.2832f; if (booms.size() > 5) booms.erase(booms.begin()); booms.push_back(b);
  static const float C[10][3] = {{.8f, .72f, .5f}, {.55f, .4f, .26f}, {.5f, .49f, .47f}, {.35f, .35f, .37f}, {.35f, .35f, .37f}, {.34f, .25f, .17f}, {.8f, .7f, .5f}, {.95f, .97f, 1.f}, {.85f, .92f, .96f}, {.4f, .3f, .2f}}, SMK[3] = {.3f, .285f, .27f}, FIR[3] = {3.f, 1.5f, .45f}; float z = SZ[k]; const float* c = C[mat < 0 || mat > 9 ? 5 : mat];
  for (int i = 0; i < (int)(6 + z*3.f); i++) { float a = rnd()*6.2832f, r = z*.35f*rnd(), s = z*(.35f + .5f*rnd()); puffOne(o[0] + cosf(a)*r, o[1] + z*.2f*rnd(), o[2] + sinf(a)*r, cosf(a)*s + n[0]*z*.5f, .5f + z*.45f*rnd(), sinf(a)*s + n[2]*z*.5f, z*.4f, z*(.95f + .5f*rnd()), .8f, 2.2f + 2.2f*rnd(), SMK); }
  for (int i = 0; i < (int)(9 + z*6.f); i++) { float a = rnd()*6.2832f, s = z*(1.2f + 2.4f*rnd()); puffOne(o[0], o[1], o[2], cosf(a)*s + n[0]*z, z*(.8f + 2.2f*rnd()), sinf(a)*s + n[2]*z, .05f + .09f*rnd(), .05f, 1.f, .9f + .8f*rnd(), c, 9.8f); }
  for (int i = 0; i < (int)(8 + z*5.f); i++) { float a = rnd()*6.2832f, s = z*(2.f + 3.5f*rnd()); puffOne(o[0], o[1], o[2], cosf(a)*s + n[0]*z*1.5f, z*(.6f + 2.6f*rnd()), sinf(a)*s + n[2]*z*1.5f, .05f, .02f, 1.f, .35f + .5f*rnd(), FIR, 7.f); }
  bool on = pid && pcIs(pid); if (on || (!pid && n[1] > .9f && mat != 8)) { Hole q; float r = z*.42f, a[3] = {0.f, 1.f, 0.f}; if (fabsf(n[1]) > .8f) { a[0] = 1.f; a[1] = 0.f; } float u[3] = {a[1]*n[2] - a[2]*n[1], a[2]*n[0] - a[0]*n[2], a[0]*n[1] - a[1]*n[0]}, l2 = 1.f/sqrtf(u[0]*u[0] + u[1]*u[1] + u[2]*u[2] + 1e-9f); for (float& x : u) x *= l2; float w[3] = {n[1]*u[2] - n[2]*u[1], n[2]*u[0] - n[0]*u[2], n[0]*u[1] - n[1]*u[0]};
    for (int j = 0; j < 3; j++) { q.p[j] = p[j] + n[j]*.012f; q.u[j] = u[j]*r; q.w[j] = w[j]*r; } q.age = 0.f; q.mat = 10; q.pid = on ? pid : 0; if (holes2.size() < 64) holes2.push_back(q); else holes2[hole2At++ % 64] = q; }
}
static void thrStep(float dt) {   // once a step
  shkT += dt; shkA = shkA < .01f ? 0.f : shkA*expf(-5.5f*dt); bmL = fmaxf(0.f, bmL - dt*2.f); bmHurt += dt; for (size_t i = 0; i < booms.size();) { if ((booms[i].t += dt/(.5f + .13f*booms[i].sz)) >= 1.f) booms.erase(booms.begin() + i); else i++; }
  float st = fminf(dt, .05f); static size_t np = 0; bool chg = pcs.size() != np; np = pcs.size(); static const float SPK[3] = {3.f, 1.9f, .7f}, SMK[3] = {.78f, .77f, .75f};
  for (size_t i = 0; i < thr.size();) { Thr& h = thr[i]; h.t += st; bool end = false; const bool bomb = isBomb(h.it), rk = h.it == W_RL; float far = hypotf(h.p[0] - px, h.p[2] - pz);
    if (h.st == 2) { int k = -1; for (size_t j = 0; j < pcs.size(); j++) if (pcs[j].id == h.pid) { k = (int)j; break; }
      if (k < 0) { h.st = 0; h.pid = 0; h.spent = true; h.way = 99.f; } else if (isDoorK(pcs[k].type)) { float t[3], y, q[4], r[3], v[3]; thrLeaf(pcs[k], h, t, y); qAx(0.f, 1.f, 0.f, y - h.y0, q); for (int j = 0; j < 3; j++) v[j] = h.p0[j] - h.t0[j]; qrot(q, v, r); for (int j = 0; j < 3; j++) h.p[j] = t[j] + r[j]; qmul(q, h.q0, h.q); } }
    else if (h.st == 1 && chg && h.pid == 0 && !ugDeep(h.p[1]) && isSpear(h.it) == false && h.n[1] > .6f && h.p[1] > surfaceY(h.p[0], h.p[2], h.p[1] + .1f, meshH(h.p[0], h.p[2])) + .4f) h.st = 0;
    if (h.st == 0) {
      h.v[1] -= (rk ? 1.6f : 9.8f)*st; if (h.sp != 0.f) { float a[4], q[4]; qAx(h.ax[0], h.ax[1], h.ax[2], h.sp*st, a); qmul(a, h.q, q); memcpy(h.q, q, 16); } float V = sqrtf(h.v[0]*h.v[0] + h.v[1]*h.v[1] + h.v[2]*h.v[2]), L = V*st; if (V > 1e-3f) { float d[3] = {h.v[0]/V, h.v[1]/V, h.v[2]/V}; if (rk || (isSpear(h.it) && !h.spent)) { float F[3] = {0.f, 0.f, -1.f}; qTo(F, d, h.q); if (rk) { float a[4], q[4]; qAx(0.f, 0.f, 1.f, h.t*7.f, a); qmul(h.q, a, q); memcpy(h.q, q, 16); } }
        ShotHit c; if (shotRay(h.p, d, L + .02f, c)) { float at[3] = {h.p[0] + d[0]*c.t, h.p[1] + d[1]*c.t, h.p[2] + d[2]*c.t}, n[3] = {c.n[0], c.n[1], c.n[2]}; bool flat = n[1] > .6f; h.way += c.t;
          if (rk) { boomAt(at, n, W_RL, c.kind == 2 ? pcs[c.i].id : 0, c.mat); end = true; }
          else if (isSpear(h.it) && !h.spent) { h.spent = true; static const float DS[2] = {45.f, 65.f};
            if (c.kind == 1) { shotMark(c, at, d, true, false); botHit(c.i, c.part, DS[h.it - W_WSPEAR], h.way, true, d); for (int k = 0; k < 3; k++) { h.p[k] = at[k] - d[k]*.35f; h.v[k] = -d[k]*1.3f; } h.v[1] = 1.2f; h.ax[0] = -d[2]; h.ax[2] = d[0]; h.sp = 3.f; }
            else if (c.mat != 2 && c.mat != 3 && c.mat != 8) { shotMark(c, at, d, false, false); if (c.kind == 2) { Pc& q = pcs[c.i]; q.hp = fmaxf(.06f, q.hp - 2.5f*hitPt(q, h.it)); hpInfo(pgT(q), q.tier, hpN(q), (int)hpMax(q)); } for (int k = 0; k < 3; k++) h.p[k] = at[k] - d[k]*.66f; h.st = 1; memset(h.m, 0, 12); memcpy(h.n, n, 12); if (c.kind == 2) thrHold(h, c.i); boomNote(h.it, 4, far); }
            else { if (c.kind != 7) shotMark(c, at, d, true, true); float dn = h.v[0]*n[0] + h.v[1]*n[1] + h.v[2]*n[2]; for (int k = 0; k < 3; k++) { h.p[k] = at[k] + n[k]*.03f; h.v[k] = (h.v[k] - 2.f*dn*n[k])*.12f; } h.ax[0] = -d[2]; h.ax[2] = d[0]; h.sp = 4.f; if (c.kind == 7) thrSit(h, c, at, d); } }
          else if (bomb && h.it != W_BANG && !flat && (c.kind == 2 || c.kind == 4 || c.kind == 5 || c.kind == 6)) { thrSit(h, c, at, d); boomNote(h.it, 3, far); }
          else { float dn = h.v[0]*n[0] + h.v[1]*n[1] + h.v[2]*n[2], e = c.kind == 1 ? .1f : h.it == W_BANG ? .36f : isSpear(h.it) ? .15f : .2f, fr = h.it == W_BANG ? .68f : .4f; if (-dn > 1.2f) boomNote(h.it, 2, far); for (int k = 0; k < 3; k++) { float vn = dn*n[k], vt = h.v[k] - vn; h.v[k] = vt*fr - vn*e; h.p[k] = at[k] + n[k]*.02f; } h.sp *= .6f; memset(h.m, 0, 12); float v2 = sqrtf(h.v[0]*h.v[0] + h.v[1]*h.v[1] + h.v[2]*h.v[2]); if (c.kind == 7 || (flat && v2 < 1.3f)) thrSit(h, c, at, d); } }
        else { for (int k = 0; k < 3; k++) h.p[k] += d[k]*L; h.way += L; } }
      if (h.p[1] < WL - 40.f || h.way > 400.f || (rk && h.t > 9.f)) end = true; }
    if (!end && rk && far < 120.f) { float V = sqrtf(h.v[0]*h.v[0] + h.v[1]*h.v[1] + h.v[2]*h.v[2]) + 1e-6f, k = fmaxf(0.f, 1.f - h.way/9.f); for (h.spk += st*60.f; h.spk >= 1.f; h.spk -= 1.f) { float u = rnd()*V*st + .25f; puffOne(h.p[0] + h.m[0]*k - h.v[0]/V*u, h.p[1] + h.m[1]*k - h.v[1]/V*u, h.p[2] + h.m[2]*k - h.v[2]/V*u, (rnd() - .5f)*.5f, .15f + .3f*rnd(), (rnd() - .5f)*.5f, .12f, .55f + .35f*rnd(), .42f, .8f + .6f*rnd(), SMK); } }
    if (!end && bomb) { h.fuse -= st; if (h.it != W_C4 && far < 45.f) { float e[3]; qrot(h.q, BTIP[h.it - W_BANG], e); float k = fmaxf(0.f, 1.f - h.way/6.f)*(h.st ? 0.f : 1.f); for (h.spk += st*45.f; h.spk >= 1.f; h.spk -= 1.f) puffOne(h.p[0] + e[0] + h.m[0]*k, h.p[1] + e[1] + h.m[1]*k, h.p[2] + e[2] + h.m[2]*k, (rnd() - .5f)*1.6f, .5f + 1.3f*rnd(), (rnd() - .5f)*1.6f, .03f, .012f, 1.f, .16f + .2f*rnd(), SPK, 6.f); }
      if (h.it == W_C4 && (h.tick -= st) <= 0.f) { h.tick = h.fuse > 5.f ? 1.f : h.fuse > 2.f ? .5f : h.fuse > .8f ? .22f : .11f; boomNote(W_C4, 1, far); h.spk = .12f; } if (h.it == W_C4) h.spk = fmaxf(0.f, h.spk - st);
      if (h.fuse <= 0.f) { float n[3] = {0.f, 1.f, 0.f}, p[3] = {h.p[0], h.p[1], h.p[2]}; int pid = h.pid, mat = 5; if (h.st) { memcpy(n, h.n, 12); } if (pid) for (const Pc& q : pcs) if (q.id == pid) mat = isDoorK(q.type) ? 1 : min(q.tier, 3); int it = h.it; if (h.st && !pid && !POLY) { float bi = biomeAt(p[0], p[2]); mat = bi > 1.3f ? 7 : bi > .5f ? 6 : 5; } else if (h.st && !pid) mat = 2; thr.erase(thr.begin() + i); boomAt(p, n, it, pid, mat); continue; } }
    if (!end && isSpear(h.it)) { if (h.st && h.t > .8f && !POLY && slp == 0 && !invOpen && far < 1.25f && h.p[1] > py - .6f && h.p[1] < py + 2.2f && wpGive(h.it)) { sfx(26); end = true; } if (h.t > (POLY ? 15.f : 600.f)) end = true; }   // he walks up to it and has it again
    if (end) thr.erase(thr.begin() + i); else i++; }
  if (pcDbg()) { if (thr.empty()) thrDbg(0, 0, 0, 0, 0, 0, 0, 0); for (size_t i = 0; i < thr.size(); i++) thrDbg((int)i, (int)thr.size(), thr[i].it, thr[i].st, thr[i].p[0], thr[i].p[1], thr[i].p[2], thr[i].fuse); }
}
static float wpReach() { return reachP(isSpear(wp.it) ? SPEARR : TOOLR); }
static int wpAim3(float& t, int& part, NChunk*& bc, int& bi) {   // what a blow would reach: 1 a figure, 2 a piece (part: which), 3 a tree / a boulder, 0 nothing
  float cp = cosf(pitch), d[3] = {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}, o[3] = {px, py + eyeH(), pz}, R = wpReach(), bt; int kind = 0; t = R; if (ugDeep(py)) return 0; if (pickNode(o, d, R, bc, bi, bt)) { t = bt; kind = 3; }
  { float q = t; int k = strikePick(q); if (k >= 0) { t = q; part = k; kind = 2; } } { int pt; float q; int b = botRay(o, d, t, q, pt); if (b >= 0) { t = q; part = b*4 + pt; kind = 1; } } return kind;
}
static const float wpUses[WPN] = {1.f, 200.f, 500.f, 200.f, 500.f, 80.f, 120.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 150.f, 100.f, 1.f, 1.f};   // how many blows a tool lasts
static void wpBlow() {   // the blow lands
  if (wp.it == W_MALLET) { hammerAct(); return; }   // (what the ring of the mallet is set to)
  static const float DM[WPN] = {0.f, 22.f, 28.f, 20.f, 26.f, 30.f, 40.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 16.f, 12.f}; float t; int part = 0, bi = -1; NChunk* bc = 0; int k = wpAim3(t, part, bc, bi); if (!k) return; if (isMelee(wp.it)) wpWorn(wp.it, 1.f/wpUses[wp.it]); float cp = cosf(pitch), d[3] = {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}, p[3] = {px + d[0]*t, py + eyeH() + d[1]*t, pz + d[2]*t};
  if (k == 1) { ShotHit h = {t, 1, part/4, part & 3, 9, {-d[0], -d[1], -d[2]}}; shotMark(h, p, d, true, true); botHit(part/4, part & 3, DM[wp.it] + (wp.it == W_TORCH && torchOn ? 8.f : 0.f), t, true, d); return; }
  const char* w = k == 3 && isTool(wp.it) ? wrongTool(bc->type[bi], wp.it) : 0; if (isTool(wp.it) && !w) { act(); return; }
  if (k == 2) { strikePc(part, t); return; } if (w) wrongHint(w); int ty = bc->type[bi]; ShotHit h = {t, ty >= 20 ? 4 : 5, bi, 0, ty >= 20 ? 1 : 2, {-d[0], -d[1], -d[2]}}; shotMark(h, p, d, true, false); sfx(ty >= 20 ? 28 : 29);
}
static void torchAt(float* w) { float e[3]; qrot(wp.cur.it, TFL, e); for (int k = 0; k < 3; k++) e[k] += wp.cur.it[4 + k]; wpEyeOut(e, w); }   // where the fire is in the world
static void torchPuff(int n) { float w[3]; torchAt(w); static const float C[3] = {.34f, .33f, .32f}; for (int i = 0; i < n; i++) puffOne(w[0] + (rnd() - .5f)*.03f, w[1] + .02f + .03f*i, w[2] + (rnd() - .5f)*.03f, (rnd() - .5f)*.12f, .28f + .2f*rnd(), (rnd() - .5f)*.12f, .03f, .17f, .32f, .9f + .6f*rnd(), C, -.15f); }
static void torchSpark(int n) { float w[3]; torchAt(w); static const float C[3] = {2.8f, 1.7f, .6f}; for (int i = 0; i < n; i++) puffOne(w[0], w[1], w[2], (rnd() - .5f)*1.6f, .3f + 1.3f*rnd(), (rnd() - .5f)*1.6f, .012f, .005f, 1.f, .18f + .22f*rnd(), C, 3.5f); }
static void wpEvent(int e) {
  wpNote(wp.it, e); int m = isGun(wp.it) ? GUN[wp.it - W_PESH].mag : 0;
  if (wp.it == W_TORCH) { if (e == E_LIT) { torchOn = true; torchT = 0.f; } else if (e == E_OUT) torchOn = false; else if (e == E_SMOKE) torchPuff(5); else if (e == E_SCRATCH) torchSpark(14); else if (e == E_HIT && torchOn) torchSpark(8); return; }
  if (wp.it == W_PLAN) { if (e == E_BUILD) place(); return; }
  if (e == E_REL) thrGo(wp.clip == K_LOW ? 1 : 0); else if (e == E_PLANT) thrGo(2); else if (e == E_SHOT) wpShot(); else if (wp.clip == K_RELOAD && (e == E_MAGIN || e == E_LOADED || e == E_SHELL)) wpMag[wp.it] += amTake(wp.it, m - wpMag[wp.it]);
}
static void wpClear() { buls.clear(); holes2.clear(); hole2At = 0; thr.clear(); booms.clear(); shkA = bmL = 0.f; }
static float wpPace() {   // how fast the clip of a tool or a spear runs: the wind-up and the way back are seen, the blow itself stays quick; the next blow waits for the end of this one (the guns keep their own pace)
  static const float P[5][3] = {{.78f, 1.f, .8f}, {.8f, 1.f, .84f}, {.55f, .6f, .68f}, {.9f, 1.f, .9f}, {.9f, 1.f, .9f}};   // an axe (and the torch), a pickaxe, a spear, the rock, the mallet: the wind-up, the blow, the way back
  if (!isMelee(wp.it) && wp.it != W_MALLET) return 1.f; const WpClip& c = wpI[wp.it].c[wp.clip]; int k = isSpear(wp.it) ? 2 : wp.it == W_ROCK ? 3 : wp.it == W_MALLET ? 4 : wp.it == W_SPICK || wp.it == W_IPICK ? 1 : 0;
  if (k == 2 && isHit(wp.clip) && wp.t >= wp.hitT && wp.t < wp.hitT + .07f) return .35f;   // (the spear stays in for a moment)
  if (isHit(wp.clip)) return P[k][wp.t < c.at(E_SWING, .25f) ? 0 : wp.t < wp.hitT + .02f ? 1 : 2];
  if (wp.clip == K_THROW) return wp.t < c.at(E_REL, .25f) ? .6f : .8f; return (wp.clip == K_DRAW && k < 3) || wp.clip == K_AIMIN ? .78f : 1.f;
}
static float planK = 0.f;   // how far down the plan is held: he must see where he builds
static void torchStep(float dt) {   // the fire: it grows, flickers, goes out under water
  if (torchOn && py + eyeH()*.6f < WL && !ugDeep(py) && hgt(px, pz) < WL) { torchOn = false; torchPuff(4); wpNote(W_TORCH, E_OUT); }
  torchT += dt; torchK += ((torchOn ? 1.f : 0.f) - torchK)*(1.f - expf(-(torchOn ? 7.f : 14.f)*dt)); if (torchK < .004f) torchK = 0.f; static float last = -1.f; float v = torchOn && !invOpen ? 1.f : torchOn ? .5f : 0.f; if (v != last) torchNote(last = v);
  if (torchOn && wp.it == W_TORCH) { static float w = 0.f; if ((w += dt) >= 2.f) { wpWorn(W_TORCH, w/1200.f); w = 0.f; } }   // it burns down in twenty minutes
  if (torchOn && wp.it == W_TORCH) { static float s = 0.f; if ((s += dt*5.f) > 1.f) { s -= 1.f; float w[3]; torchAt(w); static const float C[3] = {2.4f, 1.1f, .35f}; puffOne(w[0], w[1] + .05f, w[2], (rnd() - .5f)*.3f, .5f + .5f*rnd(), (rnd() - .5f)*.3f, .012f, .006f, .9f, .35f + .35f*rnd(), C, -.4f); } }   // sparks
}
static void wpAimAt(int clip, float t) {   // the blow goes for its mark: how far the thing has to be moved for its head to come just there (rch), t: how far the mark is
  for (float& v : wp.rch) v = 0.f; const WpIt& I = wpI[wp.it]; if (clip < 0 || !I.c[clip].has) return; static WpPose P; wpSample(I, I.c[clip], wp.hitT, P); float e[3]; qrot(P.it, I.tip, e); for (int k = 0; k < 3; k++) e[k] += P.it[4 + k] + I.sh[k];
  wp.rch[0] = -e[0]*.8f; wp.rch[1] = fminf(fmaxf(-e[1]*.8f, -.1f), .25f); wp.rch[2] = -fminf(fmaxf(t + e[2], -.12f), .5f);
  { float a[3], l = 0.f, s = 0.f, q2 = 0.f; const float* L = P.b[4]; float h[3] = {-L[4] - P.it[4], L[5] - 1.69f - P.it[5], -(L[6] + .1f) - P.it[6]}; qrot(P.it, I.tip, a); for (float v : a) l += v*v; for (int k = 0; k < 3; k++) s += h[k]*a[k]; s /= l + 1e-6f; for (int k = 0; k < 3; k++) { float v = h[k] - a[k]*s; q2 += v*v; } wp.lh = q2 < .17f*.17f ? 1.f : 0.f; }   // does the left hand hold it too
}
static float wpRch() {   // how much of it, now: with the blow, and back after it
  if (!isHit(wp.clip) || wp.rch[2] == 0.f) return 0.f; const WpClip& c = wpI[wp.it].c[wp.clip]; float a = c.at(E_SWING, .2f)*.7f, u = wp.t < wp.hitT ? (wp.t - a)/(wp.hitT - a) : 1.f - (wp.t - wp.hitT - .03f)/.26f; u = fminf(fmaxf(u, 0.f), 1.f); return u*u*(3.f - 2.f*u);
}
static bool wpStep(float dt, bool att, float mv) {   // once a step; true: the blow belongs to what he holds
  bool up = slp == 0 && !invOpen && emote == 0, edge = att && !wp.was; wp.was = att; int want = slp != 0 || emote ? 0 : invOpen ? wp.it : wpSel(); if (!buls.empty() || !holes2.empty()) bulStep(dt); thrStep(dt);
  if (!want && wp.gone && wp.it && up && (wp.clip == K_THROW || wp.clip == K_PLANT || wp.clip == K_LOW) && wp.t < wpI[wp.it].c[wp.clip].dur) want = wp.it;   // the last one was thrown: the hand finishes its movement
  wp.inv = fminf(fmaxf(wp.inv + (invOpen ? dt : -dt)/.28f, 0.f), 1.f);   // the bag is open: the hands are down
  bool lv = wp.it && want != wp.it; if (lv) { if (wp.off <= 0.f && !wp.gone) wpNote(wp.it, E_AWAY); wp.off += dt/(isGun(wp.it) ? .32f : .28f); wp.blow = wp.aim = false; wp.q = 0.f; if (slp != 0 || emote || plyTpv()) wp.off = 1.f; } else if (wp.off > 0.f) wp.off = fmaxf(0.f, wp.off - dt/.24f);   // put away: it goes down out of the picture, only then the next one comes up
  if (want != wp.it && (!lv || wp.off >= 1.f)) { wp.it = 0; torchOn = false; if (want && wpLoad(want)) { wp.it = want; wp.off = 0.f; wp.any = false; wp.aim = false; wp.aimK = 0.f; wp.q = 0.f; wp.blow = false; wp.clip = -1; wp.gone = false; wp.rch[0] = wp.rch[1] = wp.rch[2] = 0.f; wpPlay(K_DRAW, 0.f); wp.heat = 0.f; lv = false; } }
  wp.wait = want && !wp.it ? wp.wait + dt : 0.f;
  static int hi = -1, hm = -1, ha = -1, hb = -1; const WpIt& I = wpI[wp.it]; const int it = wp.it; bool gun = isGun(it);
  { float k = expf(-30.f*dt), a = wp.rp*(1.f - k), b = wp.ry*(1.f - k); wp.rp -= a; wp.ry -= b; pitch = fminf(pitch + a, 1.45f); yaw += b; wp.rb += a*.55f; if ((wp.rbT += dt) > .13f) { float c = wp.rb*(1.f - expf(-7.f*dt)); wp.rb -= c; pitch -= c; } wp.heat = fmaxf(0.f, wp.heat - dt*1.6f); wp.fl = fmaxf(0.f, wp.fl - dt*16.f); if (!att) wp.run = 0; }   // the recoil: the view jumps up, half of it comes back by itself
  if (!it) { if (hi != 0) { hi = 0; gunHud(0, 0, 0, 0, 0); } wp.ms = 0.f; wpCam[0] = wpCam[1] = 0.f; wp.aim = false; wp.aimK = fmaxf(0.f, wp.aimK - dt*7.f); torchStep(dt); return want != 0 && (wp.wait < 8.f || (!isMelee(want) && want != W_PLAN && want != W_MALLET)); }   // (its model is still on its way: no blow before it is in the hands; should it never come, he strikes without it)
  torchStep(dt); planK += ((it == W_PLAN && gh.on ? 1.f : 0.f) - planK)*(1.f - expf(-9.f*dt)); const WpClip* c = &I.c[wp.clip]; float t0 = wp.t; wp.t += dt*wp.sp*wpPace(); wp.bl = fminf(1.f, wp.bl + dt/wp.blD); bool loop = c->loop;
  if (!loop) { while (wp.evI < (int)c->ev.size() && c->ev[wp.evI].t <= wp.t) { int e = c->ev[wp.evI++].id, cl = wp.clip; wpEvent(e); if (wp.clip != cl) break; } if (wp.blow && t0 < wp.hitT && wp.t >= wp.hitT) { wp.blow = false; wpBlow(); } }
  const bool shot = gun && (wp.clip == K_FIRE || wp.clip == K_FIRE2 || wp.clip == K_AFIRE || wp.clip == K_AFIRE2); float fr_ = loop ? 0.f : shot ? c->at(E_NEXT, c->dur*.9f) : c->dur; static bool tq = false; const bool lit = it == W_TORCH && torchOn;
  bool freeN = (loop || wp.t >= fr_) && !lv && wp.off <= 0.f && wp.inv <= 0.f, run = runOn && mv > .12f && !airS; int mag = gun ? wpMag[it] : lit, mx = gun ? GUN[it - W_PESH].mag : 0; if (it != W_TORCH) tq = false;
  if (gk(22) && up) { if (gun) wp.aim = !wp.aim; else if (it == W_TORCH) tq = true; else if (isSpear(it) && (loop || wp.aim || wp.clip == K_AIMIN)) { wp.aim = !wp.aim; if (wp.aim) wpPlay(K_AIMIN, .1f); } } bool rel = gk(23); if (run && wp.aim && loop) wp.aim = false; if (!up) wp.aim = false;
  bool aiming = wp.aim && wp.clip != K_RELOAD && wp.clip != K_DRAW && wp.clip != K_THROW; wp.aimK += fminf(fmaxf((aiming ? 1.f : 0.f) - wp.aimK, -dt*6.5f), dt*6.5f);
  if (edge && !lv) { wp.q = isMelee(it) ? .4f : .22f; if ((isMelee(it) || it == W_PLAN || it == W_MALLET) && (wp.clip == K_DRAW || wp.clip == K_LIGHT || wp.clip == K_EXT)) wp.q = fmaxf(wp.q, (c->dur - wp.t)/fmaxf(.2f, wp.sp*wpPace()) + .1f); }   // tapped while he still takes it out: it comes up to the end, then he strikes
  else wp.q = fmaxf(0.f, wp.q - dt);
  if (up && freeN) {
    if (wp.gone && !loop) { wp.gone = false; wpPlay(K_DRAW, .12f); }   // the next one
    else if (it == W_TORCH && tq) { tq = false; if (torchOn) wpPlay(K_EXT, .12f); else if (py + eyeH()*.6f < WL && !ugDeep(py) && hgt(px, pz) < WL) hintTo("В воде факел не зажечь"); else wpPlay(K_LIGHT, .12f); }
    else if (it == W_PLAN) { if ((att || wp.q > 0.f) && cd <= 0.f) { wp.q = 0.f; cd = .4f; if (ugDeep(py)) sfx(5); else if (gh.on && gh.ok) wpPlay(K_BUILD, .07f); else place(); } }   // (place() says why it does not fit)
    else if (it == W_MALLET) { if ((att || wp.q > 0.f) && cd <= 0.f) { wp.q = 0.f; bool good = hIdx >= 0 && hIdx < (int)pcs.size() && hOk && gk(20) > 0; wp.hitT = I.c[K_HIT1].at(E_HIT, .28f); wp.blow = true; wpAimAt(good ? K_HIT1 : -1, hD); wpPlay(good ? K_HIT1 : K_MISS1, .08f); } }
    else if (isBomb(it)) { if (wp.q > 0.f) { wp.q = 0.f; float cp = cosf(pitch), d[3] = {-sinf(yaw)*cp, sinf(pitch), -cosf(yaw)*cp}, o[3] = {px, py + eyeH(), pz}; ShotHit h; bool wall = shotRay(o, d, 2.1f, h) && (h.kind == 2 || h.kind == 5 || h.kind == 6) && h.n[1] < .6f; wpPlay(wall && I.c[K_PLANT].has ? K_PLANT : I.c[K_LOW].has && pitch < -.45f ? K_LOW : K_THROW, .08f); } }
    else if (isSpear(it) && wp.aim) { if (edge || wp.q > 0.f) { wp.q = 0.f; wpPlay(K_THROW, .05f); } }
    else if (gun) { const GunD& G = GUN[it - W_PESH]; bool go = G.aut ? att : wp.q > 0.f;
      if (G.pel > 0 && ((rel && mag < mx) || (edge && !mag)) && amHave(it) > 0) { if (edge) wpNote(it, E_DRY); wpPlay(K_RELOAD, .14f); wp.q = 0.f; }
      else if (edge && !mag && G.pel > 0) { wpNote(it, E_DRY); wp.q = 0.f; hintTo("Нет патронов"); }
      else if (go && mag > 0 && G.pel > 0) { bool two = it == W_DVU && mag == 1; wpPlay(wp.aim ? (two ? K_AFIRE2 : K_AFIRE) : (two ? K_FIRE2 : K_FIRE), .03f); wp.q = 0.f; } }
    else if (isMelee(it) && (att || wp.q > 0.f) && cd <= 0.f) { float t; int part = 0, bi = -1; NChunk* bc = 0; int k = wpAim3(t, part, bc, bi); wp.q = 0.f;
      if (!k && isTool(it) && hgt(px - sinf(yaw)*3.f, pz - cosf(yaw)*3.f) < -.2f && !ugDeep(py)) { act(); return true; }   // at the water he drinks
      bool two = (wp.combo++ & 1) != 0; int hc = lit ? K_HITL : two && I.c[K_HIT2].has ? K_HIT2 : K_HIT1, mc = lit ? K_MISSL : two && I.c[K_MISS2].has ? K_MISS2 : K_MISS1; wp.hitT = I.c[hc].at(E_HIT, .35f); wp.blow = true; wpAimAt(k ? hc : -1, t); wpPlay(k ? hc : mc, .1f); } }
  c = &I.c[wp.clip]; int base = aiming && I.c[K_AIM].has ? K_AIM : lit ? (run ? K_RUNL : K_IDLEL) : run ? K_RUN : K_IDLE; if (c->loop ? wp.clip != base : wp.gone ? wp.t >= c->dur : (wp.t >= c->dur || (freeN && run && wp.clip != K_RELOAD && wp.t > fr_ + .1f))) wpPlay(base, c->loop ? .17f : .15f); else if (!c->loop && (wp.clip == K_FIRE || wp.clip == K_FIRE2 || wp.clip == K_AFIRE || wp.clip == K_AFIRE2) && (wp.clip >= K_AFIRE) != aiming && freeN) wpPlay(base, .17f);
  int busy = wp.clip == K_RELOAD ? 1 : 0; mag = gun ? wpMag[it] : lit; if (lv) { if (hi != 0) { hi = 0; gunHud(0, 0, 0, 0, 0); } } else if (hi != it || hm != mag || ha != (int)wp.aim || hb != busy) { hi = it; hm = mag; ha = wp.aim; hb = busy; gunHud(it, mag, mx, wp.aim, busy); }
  {   // the hands lag a little behind the view and sway with the steps
    float dy = yaw - wp.ly, dp = pitch - wp.lp; if (fabsf(dy) > 1.f) dy = 0.f; wp.ly = yaw; wp.lp = pitch; float k = 1.f - expf(-10.f*dt), lim = .05f*(1.f - .75f*wp.aimK), e = 1.f/fmaxf(dt, .004f)*.016f; wp.swX += (fminf(fmaxf(dy*e*.9f, -lim), lim) - wp.swX)*k; wp.swY += (fminf(fmaxf(-dp*e*.9f, -lim), lim) - wp.swY)*k;
    float want2 = mv > .12f && !airS && !run ? (crK > .5f ? .6f : 1.f) : 0.f; wp.bobA += (want2 - wp.bobA)*(1.f - expf(-8.f*dt)); wp.bob += dt*(crK > .5f ? 5.5f : 8.f)*(want2 > 0.f ? 1.f : .5f); }
  if (pcDbg()) wpDbg(it, wp.clip, wp.t, mag, wp.aimK, wp.shots, pitch, wp.ms, fmaxf(wp.off, wp.inv), wp.rch[2]*wpRch()); return want != 0 || !lv;   // (the bare hands are free at once)
}
// the arms and the thing: both in the axes of the eye; every corner hangs on up to four bones (the arms) or on one part (the thing)
static GLuint wvProg = 0, wfProg = 0, wfVbo = 0, wtProg = 0, wtTex = 0; static GLint wtM = -1, wtF = -1, wtA = -1; static float torchM[3] = {0.f, 0.f, -1.f}, torchM2[3] = {0.f, 0.f, -1.f}, torchLe[3] = {0.f, 0.f, 0.f}; static GLint wvU[14], wfM = -1, wfL = -1;   // torchM: where the fire is, in the axes of the eye; torchLe: how it is blown aside
static void wpInit() {
  const char* vs = "attribute vec3 p;attribute vec3 c;attribute vec4 bi;attribute vec4 bw;attribute vec2 tc;uniform mat4 mvp;uniform vec4 bn[102];uniform mat4 lm;uniform mat4 vw;varying vec3 vn;varying vec3 ve;varying vec2 uv;varying vec3 vl;"
    "vec3 rt(vec4 q,vec3 v){vec3 u=q.xyz;return v+2.*cross(u,cross(u,v)+q.w*v);}"
    "void main(){vec3 pp=vec3(0.),nn=vec3(0.);for(int i=0;i<4;i++){float w=bw[i];int b=int(bi[i]+.5)*2;vec4 q=bn[b],t=bn[b+1];pp+=w*(rt(q,p*t.w)+t.xyz);nn+=w*rt(q,c);}"
    "vn=nn;ve=pp;uv=tc;gl_Position=mvp*vec4(pp,1.);vl=(lm*(vw*vec4(pp,1.))).xyz*.5+.5;}";
  const char* fs = "precision highp float;varying vec3 vn;varying vec3 ve;varying vec2 uv;varying vec3 vl;uniform sampler2D t0;uniform sampler2D tg;uniform sampler2D sm;uniform vec4 col;uniform vec3 ld;uniform vec3 up;uniform vec4 e4;uniform vec3 sc;uniform vec4 fl;"   // col.a 1: the thing with its textures | e4: light, night, sun, shadows on | fl: the flash of the shot (where, how bright)
    "float up4(vec4 c){return dot(c,vec4(1.,1./255.,1./65025.,1./16581375.));}"
    "float sc1(vec2 u,float z){return z>up4(texture2D(sm,u))?0.:1.;}"
    "float shb(vec2 q,float z){vec2 t=q*2048.-.5,f=fract(t),b=(floor(t)+.5)*.00048828125;float a=sc1(b,z),c=sc1(b+vec2(.00048828125,0.),z),d=sc1(b+vec2(0.,.00048828125),z),e=sc1(b+vec2(.00048828125),z);return mix(mix(a,c,f.x),mix(d,e,f.x),f.y);}"
    "void main(){vec3 n=normalize(vn),b=col.rgb;float m=0.;vec3 gw=vec3(0.);if(col.a>.5){b=texture2D(t0,uv).rgb;vec4 mm=texture2D(tg,uv);m=mm.g;if(col.r>1.)gw=vec3(1.5,.5,.1)*mm.r*mm.r*(col.r-1.);}"
    "float dl=dot(n,ld),dif=max(dl,0.),hm=.5+.5*dot(n,up),nt=e4.y,sh=1.;if(e4.w>.5&&vl.x>0.&&vl.x<1.&&vl.y>0.&&vl.y<1.&&vl.z<1.)sh=shb(vl.xy,vl.z-.0075);"
    "vec3 amb=(.2+.34*hm)*mix(vec3(.9,.95,1.1),vec3(.5,.65,1.25),nt)*mix(e4.x,.62,nt),L=e4.z*sh*sc;if(col.a<.5){dif=max((dl+.25)/1.25,0.);amb+=vec3(.05,.02,.01)*e4.x;}"
    "vec3 c=b*(amb*1.06+L*dif+vec3(.45,.55,.95)*.5*max(-dl,0.)*nt),v=normalize(-ve),r=reflect(-v,n);float ru=dot(r,up),s=max(dot(r,ld),0.),fr=1.-max(dot(n,v),0.);fr*=fr;fr*=fr;"
    "vec3 env=mix(vec3(.16,.14,.11),vec3(.62,.72,.85),smoothstep(-.25,.35,ru))*mix(e4.x,.4,nt);c=mix(c,c*.55+(b*1.5+.03)*env*1.15,m*.85)+env*fr*(.05+.25*m)+L*(pow(s,mix(10.,40.,m))*(col.a<.5?.05:.05+1.1*m))*mix(vec3(1.),b*1.6+.1,m);"
    "if(fl.w>.01){vec3 q=fl.xyz-ve;float k=length(q);c+=b*vec3(1.,.72,.38)*fl.w*(.35+.65*max(dot(n,q/k),0.))*1.6/(1.+k*k*9.);}gl_FragColor=vec4(c+gw,1.);}";
  wvProg = glCreateProgram(); glAttachShader(wvProg, sh(GL_VERTEX_SHADER, vs)); glAttachShader(wvProg, sh(GL_FRAGMENT_SHADER, fs)); glBindAttribLocation(wvProg, 0, "p"); glBindAttribLocation(wvProg, 1, "c"); glBindAttribLocation(wvProg, 2, "bi"); glBindAttribLocation(wvProg, 3, "bw"); glBindAttribLocation(wvProg, 4, "tc"); glLinkProgram(wvProg);
  static const char* N[14] = {"mvp", "bn[0]", "lm", "vw", "col", "ld", "up", "e4", "sc", "fl", "t0", "tg", "sm", "p"}; for (int k = 0; k < 13; k++) wvU[k] = glGetUniformLocation(wvProg, N[k]); glUseProgram(wvProg); glUniform1i(wvU[10], 0); glUniform1i(wvU[11], 15); glUniform1i(wvU[12], 1);
  // flashes, streaks and holes: one small program, the kind is in p.w
  wfProg = cProg("attribute vec4 p;attribute vec4 c;uniform mat4 m;varying vec4 q;varying float k;void main(){q=c;k=p.w;gl_Position=m*vec4(p.xyz,1.);}",
    "precision mediump float;varying vec4 q;varying float k;uniform float li;void main(){vec2 u=q.xy;float r=length(u);"
    "if(k<.5){float a=atan(u.y,u.x),s=.5+.5*cos(a*5.+q.w),t=.5+.5*cos(a*3.-q.w*2.3),e=r*(1.7-.75*s*s-.45*t),g=max(0.,1.-e);g*=g;float h=max(0.,1.-r*2.6);gl_FragColor=vec4((vec3(1.,.62,.24)*g*1.5+vec3(1.,.92,.72)*h*h*2.)*q.z,0.);return;}"
    "if(k<1.5){float a=(1.-abs(u.y));a*=a*smoothstep(0.,.5,u.x)*q.z;gl_FragColor=vec4(vec3(1.,.82,.5)*a,0.);return;}"
    "if(k>4.5){float g=max(0.,1.-r);gl_FragColor=vec4((vec3(1.,.08,.04)*g*g*1.4+vec3(1.,.7,.6)*max(0.,1.-r*4.))*q.z,0.);return;}"   // a red lamp
    "if(k>3.5){if(r>1.)discard;float n=sin(u.x*5.+q.w)*sin(u.y*4.3-q.w*1.7)+.5*sin(u.x*11.-u.y*9.+q.w*3.),a=(1.-smoothstep(.15,.95,r+.13*n))*.78*q.z;gl_FragColor=vec4(vec3(.035,.03,.027)*li*a,a);return;}"   // what an explosion leaves
    "if(k>2.5){if(r>1.)discard;float t=q.z;vec2 w=u*(1.7+.5*t)+q.w*vec2(1.7,2.9);float n=sin(w.x*2.1+q.w)*sin(w.y*2.6-q.w*2.)+.6*sin(w.x*4.7-w.y*3.9+q.w*5.)+.35*sin((w.x+w.y)*8.3+q.w*2.),e=1.-r*(.95+.25*t)+.17*n*(.5+t)-t*t*.95,a=smoothstep(0.,.3,e),h=e*1.5+.75-1.55*t+.1*n;"   // a ball of fire: q.z its age
    "vec3 c=mix(vec3(.15,.12,.1)*(.35+.65*li),vec3(.95,.27,.04),smoothstep(.05,.5,h));c=mix(c,vec3(1.,.72,.24),smoothstep(.4,.95,h));c=mix(c,vec3(1.,.97,.82),smoothstep(.95,1.5,h));gl_FragColor=vec4(c*a,a*(1.-.35*smoothstep(.5,1.2,h)));return;}"
    "if(r>1.)discard;float a=1.-smoothstep(.3,.5+.25*q.w,r),b=(1.-smoothstep(.45,1.,r))*.45;a=max(a*.92,b)*q.z;gl_FragColor=vec4(vec3(.05,.045,.04)*li*a,a);}");
  // the fire of the torch: a picture out of 32 on a sheet that stands upright and faces the eye
  wtProg = cProg("attribute vec4 p;attribute vec4 c;uniform mat4 m;varying vec4 q;void main(){q=c;gl_Position=m*vec4(p.xyz,1.);}",
    "precision mediump float;varying vec4 q;uniform sampler2D t0;uniform float k;uniform float ka;void main(){vec3 a=texture2D(t0,q.xy).rgb,b=texture2D(t0,q.zw).rgb,c=mix(a,b,k)*min(1.,ka*1.3);float l=max(c.r,max(c.g,c.b));gl_FragColor=vec4(c*1.12,min(1.,l*.85));}");
  wtM = glGetUniformLocation(wtProg, "m"); wtF = glGetUniformLocation(wtProg, "k"); wtA = glGetUniformLocation(wtProg, "ka"); glUseProgram(wtProg); glUniform1i(glGetUniformLocation(wtProg, "t0"), 0);
  wfM = glGetUniformLocation(wfProg, "m"); wfL = glGetUniformLocation(wfProg, "li"); glGenBuffers(1, &wfVbo);
}
static float wpEye[16];   // the projection of the hands
static float torchNt = 0.f; static float torchLit() { return torchK*(.86f + .09f*sinf(torchT*9.1f) + .07f*sinf(torchT*23.3f + 1.f) + .04f*sinf(torchT*41.f))*(.06f + .94f*torchNt); }   // how much light it gives (by day only under a roof or under the ground, and there the shader leaves out what the sun lights)
static void wpPose() {   // the pose for this frame (the camera of the clip is needed before the world is drawn)
  wpOn = false; wpCam[0] = wpCam[1] = 0.f; if (!wp.it || wp.clip < 0 || slp != 0 || emote || emK > .02f || plyTpv()) return; const WpIt& I = wpI[wp.it]; wpSample(I, I.c[wp.clip], wp.t, wp.cur); if (wp.bl < 1.f) { float w = wp.bl*wp.bl*(3.f - 2.f*wp.bl); wpMix(wp.from, wp.cur, w, I.nP); } wp.any = true; if (wp.gone) for (bool& h : wp.cur.hid) h = true; if (wp.it == W_RL && !wpMag[W_RL] && wp.clip != K_RELOAD && !I.c[K_FIRE].hid.empty()) wp.cur.hid[I.c[K_FIRE].hid[0].p] = true; if (wp.off >= 1.f || wp.inv >= 1.f) return;
  wpOn = true; wpCam[0] = wp.cur.cam[0]*DEG2RAD; wpCam[1] = wp.cur.cam[1]*DEG2RAD;
}
static void wpStretch(float (*B)[7], int a, const float* d) {   // an arm reaches further by d (the axes of the bones): the elbow opens, and only what is still missing comes from the shoulder; a: the bone of the shoulder, then the upper arm, the forearm, the hand and its fingers
  float S0[3], E0[3], H0[3], H1[3], u[3], n[3], L1 = 0.f, L2 = 0.f, D = 0.f, D0 = 0.f, sh[3]; for (int k = 0; k < 3; k++) { S0[k] = B[a + 1][4 + k]; E0[k] = B[a + 2][4 + k]; H0[k] = B[a + 3][4 + k]; H1[k] = H0[k] + d[k]; float p = E0[k] - S0[k], q = H0[k] - E0[k], w = H1[k] - S0[k], z = H0[k] - S0[k]; L1 += p*p; L2 += q*q; D += w*w; D0 += z*z; }
  L1 = sqrtf(L1); L2 = sqrtf(L2); D = sqrtf(D); D0 = sqrtf(D0); const float mx = .985f*(L1 + L2), ov = fmaxf(0.f, D - mx); if (D < .05f || D0 < .05f || L1 < .05f || L2 < .05f) return; float dt = 0.f; for (int k = 0; k < 3; k++) { u[k] = (H1[k] - S0[k])/D; sh[k] = u[k]*ov; dt += (E0[k] - S0[k])*(H0[k] - S0[k])/D0; } D -= ov;
  float l = 0.f, c = 0.f; for (int k = 0; k < 3; k++) { n[k] = E0[k] - S0[k] - (H0[k] - S0[k])/D0*dt; c += n[k]*u[k]; } for (int k = 0; k < 3; k++) { n[k] -= u[k]*c; l += n[k]*n[k]; } l = 1.f/sqrtf(l + 1e-9f); const float q = fminf(fmaxf((L1*L1 - L2*L2 + D*D)/(2.f*D), -L1), L1), h = sqrtf(fmaxf(0.f, L1*L1 - q*q)); float S1[3], E1[3]; for (int k = 0; k < 3; k++) { S1[k] = S0[k] + sh[k]; E1[k] = S1[k] + u[k]*q + n[k]*l*h; }
  auto turn = [&](int b, const float* p0, const float* p1, const float* q0, const float* q1, float l0) {   // the bone b turns so that p0 -> q0 becomes p1 -> q1
    float x[3], y[3], e = 0.f, r[4], o[4]; for (int k = 0; k < 3; k++) { x[k] = (q0[k] - p0[k])/l0; y[k] = (q1[k] - p1[k])/l0; e += x[k]*y[k]; } r[0] = x[1]*y[2] - x[2]*y[1]; r[1] = x[2]*y[0] - x[0]*y[2]; r[2] = x[0]*y[1] - x[1]*y[0]; r[3] = 1.f + e; float m = 1.f/sqrtf(r[0]*r[0] + r[1]*r[1] + r[2]*r[2] + r[3]*r[3] + 1e-9f); for (float& v : r) v *= m; qmul(r, B[b], o); memcpy(B[b], o, 16); for (int k = 0; k < 3; k++) B[b][4 + k] = p1[k]; };
  turn(a + 1, S0, S1, E0, E1, L1); turn(a + 2, E0, E1, H0, H1, L2); for (int k = 0; k < 3; k++) { B[a][4 + k] += sh[k]; for (int b = a + 3; b < a + 24; b++) B[b][4 + k] += d[k]; }
}
static void wpDraw(const float* ld, const PlyEnv& E, const float* V, float cx, float cy, float cz) {   // V: the rotation world -> eye (column-major), c: the eye
  if (!wpOn) return; const WpIt& I = wpI[wp.it]; const WpPose& P = wp.cur; double t0 = emscripten_get_now(); static float bn[102*4];
  float bo = wp.bobA*(1.f - .8f*wp.aimK), sx = -wp.swX + sinf(wp.bob)*.0065f*bo, sy = wp.swY - fabsf(sinf(wp.bob))*.009f*bo + dipY*.25f - planK*.09f, sz = 0.f, rz = sinf(wp.bob)*.012f*bo - wp.swX*.6f, ry = wp.swX*.55f, rx = -wp.swY*.45f; { float u = fminf(fmaxf(wp.off, wp.inv), 1.f), w = u*u*(3.f - 2.f*u); sy -= .8f*w; sz += .12f*w; rx += .5f*w; rz -= .2f*w; } float qs[4] = {rx*.5f, ry*.5f, rz*.5f, 1.f}; { float l = 1.f/sqrtf(qs[0]*qs[0] + qs[1]*qs[1] + qs[2]*qs[2] + 1.f); for (float& v : qs) v *= l; }
  static const float PV[3] = {.05f, -.2f, -.25f}; auto fin = [&](const float* q, const float* t, float sc, float* o) { float v[3] = {t[0] - PV[0] + I.sh[0], t[1] - PV[1] + I.sh[1], t[2] - PV[2] + I.sh[2]}, r[3]; qmul(qs, q, o); qrot(qs, v, r); o[4] = r[0] + PV[0] + sx; o[5] = r[1] + PV[1] + sy; o[6] = r[2] + PV[2] + sz; o[7] = sc; };   // the sway: everything turns a little about a point in front of the chest
  static const float HY[4] = {0.f, 1.f, 0.f, 0.f}; static float B[WPB][7]; memcpy(B, P.b, sizeof B); const float S0 = 1.f/10000.f; float far[2][7]; for (int j = 0; j < 2; j++) memcpy(&far[j][4], &B[j ? 26 : 2][4], 12); const float rq = wpRch(), rd[3] = {wp.rch[0]*rq, wp.rch[1]*rq, wp.rch[2]*rq}; if (rq > .001f) { float d[3] = {-rd[0], rd[1], -rd[2]}; wpStretch(B, 25, d); if (wp.lh > .5f) wpStretch(B, 1, d); }   // the blow reaches for its mark
  for (int i = 0; i < WPB; i++) { float q[4], r[3], t[3], e[4]; qmul(B[i], wpA.ib[i], q); qrot(B[i], &wpA.ib[i][4], r); for (int k = 0; k < 3; k++) t[k] = r[k] + B[i][4 + k]; qmul(HY, q, e); float v[3] = {-t[0], t[1] - 1.69f, -(t[2] + .1f)}; fin(e, v, 1.f, &bn[i*8]); }
  for (int j = 0; j < 2; j++) { const float* I0 = wpA.ib[j ? 26 : 2]; memcpy(far[j], B[j ? 26 : 2], 16); float q[4], r[3], e[4], *o = &bn[(WPB + j)*8]; qmul(far[j], I0, q); qrot(far[j], &I0[4], r); qmul(HY, q, e); float v[3] = {-r[0] - far[j][4], r[1] + far[j][5] - 1.69f, -(r[2] + far[j][6] + .1f)}; fin(e, v, 1.f, o); o[5] -= .1f; o[6] += .28f; }   // where the sleeves of the arms end: at the shoulders as they were before the arm reached out, and from there down and behind the eye
  const float nr = .02f, fr2 = 12.f, f = 1/tanf(.55f); float a = (float)W/H, Pm[16] = {f/a,0,0,0, 0,f,0,0, 0,0,(fr2 + nr)/(nr - fr2),-1, 0,0,2*fr2*nr/(nr - fr2),0}; memcpy(wpEye, Pm, 64);
  float vw[16] = {V[0], V[4], V[8], 0.f, V[1], V[5], V[9], 0.f, V[2], V[6], V[10], 0.f, cx, cy, cz, 1.f};   // eye -> world
  auto toE = [&](const float* w, float* e) { for (int k = 0; k < 3; k++) e[k] = V[k]*w[0] + V[4 + k]*w[1] + V[8 + k]*w[2]; }; float le[3], ue[3], U[3] = {0.f, 1.f, 0.f}; toE(ld, le); toE(U, ue);
  glUseProgram(wvProg); curV = -1; glUniformMatrix4fv(wvU[0], 1, 0, Pm); glUniformMatrix4fv(wvU[2], 1, 0, shLM); glUniformMatrix4fv(wvU[3], 1, 0, vw); glUniform3fv(wvU[5], 1, le); glUniform3fv(wvU[6], 1, ue); glUniform4f(wvU[7], E.lit, E.nt, E.si, E.shadows ? 1.f : 0.f); glUniform3fv(wvU[8], 1, E.sc);
  { float m[3] = {0.f, 0.f, -1.f}; if (isGun(wp.it)) wpMuz(0, m); float w = wp.fl; if (wp.it == W_TORCH) { float e[3]; qrot(P.it, TFL, e); for (int k = 0; k < 3; k++) e[k] += P.it[4 + k] + rd[k]; float q[4] = {0.f, 0.f, 0.f, 1.f}, o[8]; fin(q, e, 1.f, o); static float pr[3] = {0.f, 0.f, 0.f}; for (int k = 0; k < 3; k++) { torchLe[k] += (fminf(fmaxf((pr[k] - o[4 + k])*9.f, -.55f), .55f) - torchLe[k])*.25f; pr[k] = o[4 + k]; torchM[k] = o[4 + k]; } { float e2[3], o2[8]; static const float L2[3] = {0.f, .375f, 0.f}; qrot(P.it, L2, e2); for (int k = 0; k < 3; k++) e2[k] += P.it[4 + k] + rd[k]; fin(q, e2, 1.f, o2); for (int k = 0; k < 3; k++) torchM2[k] = o2[4 + k]; } m[0] = o[4] - sx; m[1] = o[5] + .05f - sy; m[2] = o[6]; w = torchLit()*2.2f; } glUniform4f(wvU[9], m[0] + sx, m[1] + sy, m[2], w); }
  glEnable(GL_DEPTH_TEST); glDepthMask(GL_TRUE); glDisable(GL_BLEND); glDepthRangef(0.f, .04f); for (int k = 2; k < 5; k++) if (k != 4) glEnableVertexAttribArray(k);
  glUniform4f(wvU[4], .84f, .625f, .51f, 0.f); glBindBuffer(GL_ARRAY_BUFFER, wpA.vbo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, wpA.ibo); glVertexAttrib2f(4, 0.f, 0.f);
  glVertexAttribPointer(0, 3, GL_SHORT, GL_FALSE, 20, (void*)0); glVertexAttribPointer(1, 3, GL_BYTE, GL_TRUE, 20, (void*)8); glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_FALSE, 20, (void*)12); glVertexAttribPointer(3, 4, GL_UNSIGNED_BYTE, GL_TRUE, 20, (void*)16);
  { for (int i = 0; i < WPB + 2; i++) bn[i*8 + 7] = S0; glUniform4fv(wvU[1], (WPB + 2)*2, bn); int l = (wp.it >= W_SAXE && wp.it <= W_SSPEAR ? 2 : 0) + (gqLo ? 1 : 0); glDrawElements(GL_TRIANGLES, wpA.cnt[l], GL_UNSIGNED_SHORT, (void*)(size_t)(wpA.first[l]*2)); }
  for (int k = 0; k < I.nP; k++) { float q[4], r[3], t[3]; qmul(P.it, P.p[k], q); qrot(P.it, &P.p[k][4], r); for (int j = 0; j < 3; j++) t[j] = r[j] + P.it[4 + j] + rd[j]; fin(q, t, P.hid[k] ? 0.f : 1.f/30000.f, &bn[k*8]); }
  glUniform4fv(wvU[1], I.nP*2, bn); glUniform4f(wvU[4], 1.f + (wp.it == W_TORCH ? torchK*(.8f + .2f*sinf(torchT*6.f)) : 0.f), 1.f, 1.f, 1.f); glActiveTexture(GL_TEXTURE15); glBindTexture(GL_TEXTURE_2D, I.tex[1]); glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, I.tex[0]);
  glBindBuffer(GL_ARRAY_BUFFER, I.vbo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, I.ibo); glDisableVertexAttribArray(3); glVertexAttrib4f(3, 1.f, 0.f, 0.f, 0.f); glEnableVertexAttribArray(4);
  glVertexAttribPointer(0, 3, GL_SHORT, GL_FALSE, 16, (void*)0); glVertexAttribPointer(1, 3, GL_BYTE, GL_TRUE, 16, (void*)8); glVertexAttribPointer(2, 1, GL_UNSIGNED_BYTE, GL_FALSE, 16, (void*)6); glVertexAttribPointer(4, 2, GL_UNSIGNED_SHORT, GL_TRUE, 16, (void*)12);
  glDrawElements(GL_TRIANGLES, I.nI, GL_UNSIGNED_SHORT, 0);
  glDisableVertexAttribArray(2); glDisableVertexAttribArray(4); glDepthRangef(0.f, 1.f); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindTexture(GL_TEXTURE_2D, rTex); useTx(); useStream(); wp.ms = (float)(emscripten_get_now() - t0);
}
static void torchFire(const float* V) {   // the picture of the fire: it stands upright in the world whatever the torch does, and leans back when he runs
  if (!wpOn || wp.it != W_TORCH || torchK < .02f) return; if (!wtTex) { glActiveTexture(GL_TEXTURE0); GLuint t; glGenTextures(1, &t); if (!wpTexUp((int)t, W_TORCH, 2)) { glDeleteTextures(1, &t); return; } wtTex = t; glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); }
  const float* m = torchM; float U[3] = {V[4], V[5], V[6]}, e[3] = {m[0], m[1], m[2]}, l = sqrtf(e[0]*e[0] + e[1]*e[1] + e[2]*e[2]), r[3]; U[0] += torchLe[0]; U[1] += torchLe[1]; U[2] += torchLe[2]; { float q = 1.f/sqrtf(U[0]*U[0] + U[1]*U[1] + U[2]*U[2] + 1e-9f); for (float& x : U) x *= q; }
  for (float& x : e) x /= -l; r[0] = U[1]*e[2] - U[2]*e[1]; r[1] = U[2]*e[0] - U[0]*e[2]; r[2] = U[0]*e[1] - U[1]*e[0]; { float q = 1.f/sqrtf(r[0]*r[0] + r[1]*r[1] + r[2]*r[2] + 1e-9f); for (float& x : r) x *= q; }
  static const float Q[6][2] = {{-1, 0}, {1, 0}, {1, 1}, {-1, 0}, {1, 1}, {-1, 1}}; float v[12*8]; const float fr = torchT*24.f; auto uv = [](int k, float x, float y, float* o) { o[0] = ((k & 7) + .03f + .94f*x)*.125f; o[1] = ((k >> 3) + .01f + .98f*(1.f - y))*.25f; };
  for (int i = 0; i < 12; i++) { const int j = i/6; float g = (.55f + .45f*torchK)*(j ? 1.f : .74f), h = .31f*g, w = .103f*g, y0 = -.055f*g; int a = ((int)fr + (j ? 0 : 13)) & 31, b = (a + 1) & 31; float x = Q[i % 6][0], y = Q[i % 6][1], *o = v + i*8; for (int k = 0; k < 3; k++) o[k] = (j ? m[k] : torchM2[k]) + r[k]*x*w + U[k]*(y0 + y*h); o[3] = 0.f; uv(a, x*.5f + .5f, y, o + 4); uv(b, x*.5f + .5f, y, o + 6); }
  glUseProgram(wtProg); curV = -1; glUniformMatrix4fv(wtM, 1, 0, wpEye); glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, wtTex); glUniform1f(wtF, fr - floorf(fr)); glUniform1f(wtA, torchK); glEnable(GL_DEPTH_TEST); glDepthMask(GL_FALSE); glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA); glDepthRangef(0.f, .04f);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, wfVbo); glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STREAM_DRAW); glVertexAttribPointer(0, 4, GL_FLOAT, 0, 32, (void*)0); glVertexAttribPointer(1, 4, GL_FLOAT, 0, 32, (void*)16); glDrawArrays(GL_TRIANGLES, 0, 12);
  glDepthRangef(0.f, 1.f); glDisable(GL_BLEND); glDepthMask(GL_TRUE); glBindTexture(GL_TEXTURE_2D, rTex); useTx(); useStream();
}
static void thrDraw(const float* A, const float* Pj, const float* ld, const PlyEnv& E, const float* V, float cx, float cy, float cz) {   // what flies, lies and sticks: the models of the hands drawn in the world
  if (thr.empty()) return; bool set = false; float qe[4]; qEye(yaw, pitch, qe); qe[0] = -qe[0]; qe[1] = -qe[1]; qe[2] = -qe[2]; static float bn[8*8];
  for (const Thr& h : thr) { const WpIt& I = wpI[h.it]; if (!I.up) continue; float k = h.st ? 0.f : fmaxf(0.f, 1.f - h.way/(h.it == W_RL ? 9.f : 6.f)), w[3] = {h.p[0] + h.m[0]*k, h.p[1] + h.m[1]*k, h.p[2] + h.m[2]*k}; if (hypotf(w[0] - cx, w[2] - cz) > 130.f || !frBall(w[0], w[1], w[2], .8f)) continue;
    if (!set) { set = true; float vw[16] = {V[0], V[4], V[8], 0.f, V[1], V[5], V[9], 0.f, V[2], V[6], V[10], 0.f, cx, cy, cz, 1.f}, le[3], ue[3]; for (int j = 0; j < 3; j++) { le[j] = V[j]*ld[0] + V[4 + j]*ld[1] + V[8 + j]*ld[2]; ue[j] = V[4 + j]; }
      glUseProgram(wvProg); curV = -1; glUniformMatrix4fv(wvU[0], 1, 0, Pj); glUniformMatrix4fv(wvU[2], 1, 0, shLM); glUniformMatrix4fv(wvU[3], 1, 0, vw); glUniform3fv(wvU[5], 1, le); glUniform3fv(wvU[6], 1, ue); glUniform4f(wvU[7], E.lit, E.nt, E.si, E.shadows ? 1.f : 0.f); glUniform3fv(wvU[8], 1, E.sc); glUniform4f(wvU[9], 0.f, 0.f, 0.f, 0.f); glUniform4f(wvU[4], 1.f, 1.f, 1.f, 1.f);
      glEnable(GL_DEPTH_TEST); glDepthMask(GL_TRUE); glDisable(GL_BLEND); glEnableVertexAttribArray(2); glDisableVertexAttribArray(3); glVertexAttrib4f(3, 1.f, 0.f, 0.f, 0.f); glEnableVertexAttribArray(4); }
    float d[3] = {w[0] - cx, w[1] - cy, w[2] - cz}, e[3], q[4]; for (int j = 0; j < 3; j++) e[j] = V[j]*d[0] + V[4 + j]*d[1] + V[8 + j]*d[2]; qmul(qe, h.q, q);
    for (int j = 0; j < I.nP; j++) { float r[3]; qmul(q, h.prt[j], &bn[j*8]); qrot(q, &h.prt[j][4], r); for (int c = 0; c < 3; c++) bn[j*8 + 4 + c] = r[c] + e[c]; bn[j*8 + 7] = h.hid[j] ? 0.f : 1.f/30000.f; }
    glUniform4fv(wvU[1], I.nP*2, bn); glActiveTexture(GL_TEXTURE15); glBindTexture(GL_TEXTURE_2D, I.tex[1]); glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, I.tex[0]); glBindBuffer(GL_ARRAY_BUFFER, I.vbo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, I.ibo);
    glVertexAttribPointer(0, 3, GL_SHORT, GL_FALSE, 16, (void*)0); glVertexAttribPointer(1, 3, GL_BYTE, GL_TRUE, 16, (void*)8); glVertexAttribPointer(2, 1, GL_UNSIGNED_BYTE, GL_FALSE, 16, (void*)6); glVertexAttribPointer(4, 2, GL_UNSIGNED_SHORT, GL_TRUE, 16, (void*)12); glDrawElements(GL_TRIANGLES, I.nI, GL_UNSIGNED_SHORT, 0); }
  if (set) { glDisableVertexAttribArray(2); glDisableVertexAttribArray(4); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindTexture(GL_TEXTURE_2D, rTex); useTx(); useStream(); }
}
static void wpFx(const float* A, const float* V, float cx, float cy, float cz, float lt) {   // after the world: holes, streaks of the bullets, the flash at the muzzle
  bool flash = wpOn && wp.fl > .05f && isGun(wp.it), lit = wpOn && wp.it == W_BANG && (wp.clip == K_THROW || wp.clip == K_LOW) && !wp.cur.hid[0] && wp.t > wpI[W_BANG].c[wp.clip].at(E_LIT, .76f); if (holes2.empty() && buls.empty() && !flash && !lit && booms.empty() && thr.empty()) return; static vector<float> b; b.clear(); auto vt = [&](float x, float y, float z, float k, float u, float v, float a, float s) { float q[8] = {x, y, z, k, u, v, a, s}; b.insert(b.end(), q, q + 8); };
  auto quad = [&](const float* c, const float* u, const float* w, float k, float a, float s) { static const float Q[6][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, -1}, {1, 1}, {-1, 1}}; for (auto& q : Q) vt(c[0] + u[0]*q[0] + w[0]*q[1], c[1] + u[1]*q[0] + w[1]*q[1], c[2] + u[2]*q[0] + w[2]*q[1], k, q[0], q[1], a, s); };
  for (const Hole& h : holes2) { if (hypotf(h.p[0] - cx, h.p[2] - cz) > 60.f) continue; if (h.mat == 10) quad(h.p, h.u, h.w, 4.f, fminf(1.f, (25.f - h.age)*.5f)*fminf(1.f, h.age*6.f), h.p[0]*3.f); else quad(h.p, h.u, h.w, 2.f, fminf(1.f, (25.f - h.age)*.5f), h.mat == 3 ? .1f : .8f); } int nh = (int)b.size()/8;
  for (const Bul& q : buls) { if (q.t <= 0.f || q.way < 1.f) continue; float V2 = sqrtf(q.v[0]*q.v[0] + q.v[1]*q.v[1] + q.v[2]*q.v[2]), d[3] = {q.v[0]/V2, q.v[1]/V2, q.v[2]/V2}, k = fmaxf(0.f, 1.f - q.way/22.f), L = fminf(q.way, GUN[q.it - W_PESH].pel > 1 ? 2.2f : 5.f), h[3], t[3], e[3], w[3]; for (int j = 0; j < 3; j++) { h[j] = q.o[j] + q.m[j]*k; t[j] = h[j] - d[j]*L; } e[0] = h[0] - cx; e[1] = h[1] - cy; e[2] = h[2] - cz; float di = sqrtf(e[0]*e[0] + e[1]*e[1] + e[2]*e[2]); w[0] = d[1]*e[2] - d[2]*e[1]; w[1] = d[2]*e[0] - d[0]*e[2]; w[2] = d[0]*e[1] - d[1]*e[0]; float l = sqrtf(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]); if (l < 1e-4f) continue; l = (.006f + di*.0011f)/l; for (float& x : w) x *= l; float a = GUN[q.it - W_PESH].pel > 1 ? .35f : .8f;
    vt(t[0] - w[0], t[1] - w[1], t[2] - w[2], 1.f, 0.f, -1.f, a, 0.f); vt(h[0] - w[0], h[1] - w[1], h[2] - w[2], 1.f, 1.f, -1.f, a, 0.f); vt(h[0] + w[0], h[1] + w[1], h[2] + w[2], 1.f, 1.f, 1.f, a, 0.f); vt(t[0] - w[0], t[1] - w[1], t[2] - w[2], 1.f, 0.f, -1.f, a, 0.f); vt(h[0] + w[0], h[1] + w[1], h[2] + w[2], 1.f, 1.f, 1.f, a, 0.f); vt(t[0] + w[0], t[1] + w[1], t[2] + w[2], 1.f, 0.f, 1.f, a, 0.f); } 
  {   // fire, lamps, the flame of a rocket: pictures that always face the eye
    float cp = cosf(pitch), sp = sinf(pitch), R[3] = {cosf(yaw), 0.f, -sinf(yaw)}, U[3] = {sinf(yaw)*sp, cp, cosf(yaw)*sp}; auto bill = [&](const float* c, float s, float k, float a, float e) { float u[3] = {R[0]*s, R[1]*s, R[2]*s}, w[3] = {U[0]*s, U[1]*s, U[2]*s}; quad(c, u, w, k, a, e); };
    for (const Boom& q : booms) { float t = q.t, o = 1.f - (1.f - t)*(1.f - t)*(1.f - t), z = q.sz; if (t < .22f) { float g = 1.f - t/.22f, c[3] = {q.p[0] + q.n[0]*.3f, q.p[1] + q.n[1]*.3f, q.p[2] + q.n[2]*.3f}; bill(c, z*2.6f*(.6f + .4f*g), 0.f, g, q.seed); }
      for (int i = 0; i < 9; i++) { float a = q.seed + i*2.4f, h = i*.11f, r = z*(.12f + .45f*o)*(i ? .55f + .45f*sinf(i*1.9f + q.seed) : 0.f), c[3] = {q.p[0] + q.n[0]*z*.3f + cosf(a)*r, q.p[1] + q.n[1]*z*.3f + z*(.1f + h*.75f*o), q.p[2] + q.n[2]*z*.3f + sinf(a)*r}, age = fminf(1.f, t*(.85f + .3f*fabsf(sinf(i*3.1f + q.seed)))); bill(c, z*(.3f + .42f*o)*(i ? .8f : 1.15f), 3.f, age, q.seed + i*1.3f); } }
    for (const Thr& h : thr) { float k = h.st ? 0.f : fmaxf(0.f, 1.f - h.way/(h.it == W_RL ? 9.f : 6.f)), c[3] = {h.p[0] + h.m[0]*k, h.p[1] + h.m[1]*k, h.p[2] + h.m[2]*k};
      if (h.it == W_RL) { float V3 = sqrtf(h.v[0]*h.v[0] + h.v[1]*h.v[1] + h.v[2]*h.v[2]) + 1e-6f; for (int j = 0; j < 3; j++) c[j] -= h.v[j]/V3*.3f; bill(c, .34f + .1f*sinf(h.t*71.f), 0.f, 1.f, h.t*40.f); }
      else if (h.it == W_C4 && h.spk > 0.f) { float e[3], L[3] = {.05f, .06f, 0.f}; qrot(h.q, L, e); for (int j = 0; j < 3; j++) c[j] += e[j]; bill(c, .3f, 5.f, h.spk/.12f, 0.f); }
      else if (isBomb(h.it) && h.it != W_C4) { float e[3]; qrot(h.q, BTIP[h.it - W_BANG], e); for (int j = 0; j < 3; j++) c[j] += e[j]; bill(c, .09f + .03f*sinf(h.t*63.f), 0.f, .9f, h.t*50.f); } } }
  int nt = (int)b.size()/8 - nh;
  if (flash) { int k = wp.it == W_DVU ? (wpMag[wp.it] & 1 ? 0 : 1) : 0; float m[3]; wpMuz(k, m); m[0] -= wp.swX; m[1] += wp.swY; m[2] -= .03f; float s = (wp.it == W_RL ? .3f : wp.it == W_DVU ? .2f : wp.it == W_KAL || wp.it == W_BER ? .15f : .12f)*(.75f + .25f*wp.fl)*(1.f - .25f*wp.aimK), u[3] = {s, 0.f, 0.f}, w[3] = {0.f, s, 0.f}; quad(m, u, w, 0.f, wp.fl, wp.flS); } if (lit) { float m[3], e[3]; qrot(wp.cur.it, BTIP[0], e); for (int k = 0; k < 3; k++) m[k] = e[k] + wp.cur.it[4 + k]; m[0] -= wp.swX; m[1] += wp.swY; float s = .035f + .012f*sinf(wp.t*61.f), u[3] = {s, 0.f, 0.f}, w[3] = {0.f, s, 0.f}; quad(m, u, w, 0.f, 1.f, wp.t*47.f); } int nf = (int)b.size()/8 - nh - nt; if (b.empty()) return;
  glUseProgram(wfProg); curV = -1; glUniform1f(wfL, .3f + .7f*lt); glEnable(GL_DEPTH_TEST); glDepthMask(GL_FALSE); glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0); glBindBuffer(GL_ARRAY_BUFFER, wfVbo); glBufferData(GL_ARRAY_BUFFER, b.size()*4, b.data(), GL_STREAM_DRAW); glVertexAttribPointer(0, 4, GL_FLOAT, 0, 32, (void*)0); glVertexAttribPointer(1, 4, GL_FLOAT, 0, 32, (void*)16);
  glUniformMatrix4fv(wfM, 1, 0, A); if (nh) { glEnable(GL_POLYGON_OFFSET_FILL); glPolygonOffset(-2.f, -4.f); glDrawArrays(GL_TRIANGLES, 0, nh); glDisable(GL_POLYGON_OFFSET_FILL); } if (nt) glDrawArrays(GL_TRIANGLES, nh, nt);
  if (nf) { glDepthRangef(0.f, .04f); glUniformMatrix4fv(wfM, 1, 0, wpEye); glDrawArrays(GL_TRIANGLES, nh + nt, nf); glDepthRangef(0.f, 1.f); }
  glDisable(GL_BLEND); glDepthMask(GL_TRUE); glBindBuffer(GL_ARRAY_BUFFER, streamVbo); attribs();
}
static void render(float dt) {
  wpPose();
  // the third person view of an emote looks slightly DOWN at him from about eye level, whatever the pitch was before: a camera down at his waist (or, after looking up, at
  // the ground) makes the whole world tower over him. pitch is changed only while the frame is drawn.
  struct CamPitch { float keep; CamPitch() : keep(pitch) { float k = plyTpv() == 0 && ugP < 0 ? emK*emK*(3.f - 2.f*emK)*(1.f - slK*slK*(3.f - 2.f*slK)) : 0.f; pitch += (fminf(fmaxf(pitch, -1.1f), -.14f) - pitch)*k; } ~CamPitch() { pitch = keep; } } camPitch;
  struct CamClip { float y, p; CamClip() : y(yaw), p(pitch) { yaw += wpCam[1] + shkA*.016f*sinf(shkT*43.f); pitch += wpCam[0] + shkA*.021f*sinf(shkT*57.f + 1.f); } ~CamClip() { yaw = y; pitch = p; } } camClip;   // the movement of the camera that belongs to the clip in the hands
  camF = .55f - (wpOn && isGun(wp.it) ? (wp.it == W_BER ? .17f : wp.it == W_KAL ? .11f : .08f)*wp.aimK*wp.aimK*(3.f - 2.f*wp.aimK) : 0.f);
  PROF_SCOPE(0);
  snowTick(dt); dustTick(dt); rpTick(dt);
  grassBend(dt);
  float th2 = tod*6.2832f, L0[3] = {.62f*cosf(th2), sinf(th2), -.78f*cosf(th2)};
  farOn = snowI < .95f; dbgF = dbgFlags() | (gqNC ? 1 : 0) | (gqGr ? 0 : 2) | (gqNS ? 64 : 0);   // what the settings switch off, and the test hooks (parts of the world off to find out what a frame costs)
  holeStep();
  camDeep = ugP >= 0 && ugP < (int)plats.size() && plats[ugP].mon && py + 1.7f - .45f*crK < plats[ugP].h - .5f;
  bool tpf = plyTpv() != 0 && ugP < 0;   // third person camera (page address ?tp=1) all the time; during an emote the camera glides back behind the player and the model turns to face it
  float emE = ugP < 0 ? emK*emK*(3.f - 2.f*emK) : 0.f, slE = slK*slK*(3.f - 2.f*slK); bool tpv = tpf || emE > .3f || slE > .3f; float tE = fmaxf(emE, slE);   // slE: the lying view (asleep / waking / dead): the camera beside the sleeper, he is in the middle of the screen
  bool shOn = shOk && L0[1] > .02f && !(dbgF & 64) && !camDeep;
  plyCastAng = yaw + 3.14159265f*(tpf ? 1.f : 1.f - tE);
  float fbk = tpf ? 0.f : (plyNk + fbkHook(.25f))*(1.f - tE), bx0 = px - sinf(plyCastAng)*fbk, bz0 = pz - cosf(plyCastAng)*fbk;   // first person: the eye is always .25 m ahead of the neck, whatever the body does: looking down he sees his chest, his arms and legs, and never where the neck ends
  static float liftS = 0.f;   // a lying body (asleep / dead) is lifted above the highest bump under it, so his arms and legs do not sink into the ground
  { float want = 0.f;
    if (slE > .02f) { float hm = meshH(bx0, bz0);
      for (int ri = 0; ri < 2; ri++) { float rr = ri ? 1.05f : .55f; for (int a = 0; a < 8; a++) { float an = a*.7853982f + ri*.39f; hm = fmaxf(hm, meshH(bx0 + cosf(an)*rr, bz0 + sinf(an)*rr)); } }
      want = fminf(fmaxf(fmaxf(hm - .03f, bagTop) - py, 0.f), .5f)*slE; }
    float ls = want > liftS ? 14.f : 8.f; liftS += (want - liftS)*fminf(ls*dt, 1.f); if (liftS < .002f && want == 0.f) liftS = 0.f; }
  float pyB = py + liftS;   // the body (and the camera that looks at it) stand on this height
  float pyD = pyB + eyeS;   // the body moves with the eye over a step (the crouch has its own animation: crouch / crwalk clips)
  plyJoints(bx0, pyD, bz0, plyCastAng, shOn);
  if (shOn) shadowUpdate(L0); else shDirty = true;   // the shadow map first: the screen is then drawn in one go (a render target switch in the middle of the frame costs a store + reload of the whole screen on tile GPUs)
  float k = fminf(fmaxf(sinf(tod*6.2832f)*2 + .5f, .06f), 1.f), dyf = fminf(fmaxf((k - .06f)/.94f, 0.f), 1.f), tws = fminf(fabsf(L0[1])/.36f, 1.f), tw = 1.f - tws*tws*(3.f - 2.f*tws), sky[3] = {.07f + .62f*dyf, .1f + .69f*dyf, .2f + .69f*dyf}, top[3] = {.01f + .2f*dyf, .02f + .39f*dyf, .07f + .68f*dyf};
  if (snowI > .001f) { float g1 = sky[0]*.3f + sky[1]*.59f + sky[2]*.11f, g2 = top[0]*.3f + top[1]*.59f + top[2]*.11f, a1 = .78f*snowI; static const float tn[3] = {.97f, .99f, 1.05f};   // snowfall: a grey sky, no orange glow
    for (int i = 0; i < 3; i++) { sky[i] += (g1*tn[i]*.93f - sky[i])*a1; top[i] += (g2*tn[i]*.8f - top[i])*a1; } tw *= 1.f - .8f*snowI; }
  cloudOn = pitch > -.62f && !(dbgF & 1) && !camDeep;   // the top edge of the picture looks .55 rad above the view axis: below this nothing but ground is on the screen
  if (cloudOn) cloudPass(sky, top, .25f + .75f*k, dt);   // the cloud texture, also before the screen is touched
  float a = (float)W/H, f = 1/tanf(camF), n = .1f, fa = 1100.f;
  float P[16] = {f/a,0,0,0, 0,f,0,0, 0,0,(fa+n)/(n-fa),-1, 0,0,2*fa*n/(n-fa),0};
  float c = cosf(-yaw), s = sinf(-yaw), c2 = cosf(-pitch), s2 = sinf(-pitch);
  float Ry[16] = {c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1}, Rx[16] = {1,0,0,0, 0,c2,s2,0, 0,-s2,c2,0, 0,0,0,1};
  static float tt = 0; tt += dt;
  float fpE = 1.7f - .45f*crK + eyeS + dipY;
  float cxp = px, cyp = pyB + (tpf ? 1.7f : (fpE + (1.35f - fpE)*emE)*(1.f - slE) + .4f*slE) + (tpf ? 0.f : (wetMv ? .014f*sinf(tt*(10.f + (runOn ? 4.f : 0.f))) : 0.f)), czp = pz;   // an emote orbits the camera around the player's chest (1.35 up), so he stays in the middle of the screen
  if (tpf || tE > 0.f) { float dd = tpf ? 3.2f : (2.8f*emE)*(1.f - slE) + (2.25f + 1.4f*slDk)*slE; cxp += sinf(yaw)*cosf(pitch)*dd; cyp += -sinf(pitch)*dd + (tpf ? .35f : 0.f); czp += cosf(yaw)*cosf(pitch)*dd;
    float gc = meshH(cxp, czp) + .35f; if (cyp < gc) cyp = gc; }   // the camera never sinks into a hill
  float T[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, -cxp,-cyp,-czp,1}, A[16], B[16];
  mul(A, Rx, Ry); mul(B, A, T); mul(A, P, B);
  float lt = (.25f + .75f*k)*(1.f - .15f*snowI); lt += (1.f - lt)*.75f*bmL*bmL;   // (an explosion lights up the night)
  {   // the sea shows a mirror picture of the world: drawn first, before the screen is touched (a render target switch in the middle of the frame costs a store + reload on tile GPUs)
    roadTex(); frustumFrom(fr, A); collectTerrain();
    bool seaVis = false; if (rpOn && !(dbgF & 32)) for (size_t i = 0; i < tvis.size(); i++) if (tvis[i]->wn) { seaVis = true; break; }
    static float mv[16], mk[5]; static int age = 1000; if (age < 1000) age++;
    if (seaVis && gqWa && cyp > WL + .05f && !camDeep) {   // the picture is kept: drawn anew every other frame while the camera moves, twice a second or so when it stands still (as the project keeps it)
      bool mvd = fabsf(cxp - mk[0]) + fabsf(cyp - mk[1]) + fabsf(czp - mk[2]) > .002f || fabsf(yaw - mk[3]) + fabsf(pitch - mk[4]) > .0005f;
      if (age >= 24 || mvd) { float sd0[3] = {.62f*cosf(tod*6.2832f), sinf(tod*6.2832f), -.78f*cosf(tod*6.2832f)}; seaMirror(P, cxp, cyp, czp, sky, (.25f + .75f*k)*(1.f - .15f*snowI), sd0, tw, tt, mv); age = 0; mk[0] = cxp; mk[1] = cyp; mk[2] = czp; mk[3] = yaw; mk[4] = pitch; }
      uMat(U_MV, mv); }
  }
  glViewport(0, 0, W, H); if (camDeep) glClearColor(.02f, .016f, .012f, 1); else glClearColor(sky[0]*.7f, sky[1]*.82f, sky[2]*.98f, 1); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | (POLY ? GL_STENCIL_BUFFER_BIT : 0)); glEnable(GL_DEPTH_TEST); roadTex();
  {
    float I0[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    float th = tod*6.2832f, sn = sinf(th), cs = cosf(th), sd[3] = {.62f*cs, sn, -.78f*cs};
    glDisable(GL_DEPTH_TEST);
    if (!camDeep) {
    glUseProgram(skProg); curV = -1;   // the sky: one full-screen quad, the colour is worked out per pixel from the view ray (gradient, glow around the sun at sunrise / sunset)
    glUniform3fv(skU[0], 1, sky); glUniform3fv(skU[1], 1, top); glUniform3fv(skU[2], 1, sd); glUniform1f(skU[3], tw); glUniform1f(skU[4], snowI);
    cloudQuad(true); }
    uV3(U_SD, sd[0], sd[1], sd[2]); uV3(U_EY, cxp, cyp, czp); if (spk.on && spk.ty >= 20) uV3(U_MK, spk.p); else uV3(U_MK, 0.f, -1e4f, 0.f); uF(U_TM, tt); uF(U_TW, tw); uF(U_SN, snowI);
    glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE);
    float night = fminf(fmaxf(.3f - sn*3.5f, 0.f), 1.f)*(1.f - snowI);   // stars only when the sun is under the horizon
    if (night > .02f && !camDeep) {
      for (int i = 0; i < 170; i++) {
        float a = vn(i, 11)*6.2832f, e = .06f + 1.45f*vn(11, i), qx = cosf(a)*cosf(e), qy = sinf(e), qz = sinf(a)*cosf(e), s0 = .5f + .9f*vn(i, 12), br = night*(.35f + .65f*vn(i, 13));
        float t1x = -qz, t1z = qx, tl = sqrtf(t1x*t1x + t1z*t1z) + 1e-4f; t1x /= tl; t1z /= tl;
        float t2x = qy*t1z, t2y = qz*t1x - qx*t1z, t2z = -qy*t1x, X = px + qx*300, Y = py + 1.7f + qy*300, Z = pz + qz*300;
        tv(X + t1x*s0*1.6f, Y, Z + t1z*s0*1.6f, br, br, br*1.1f);
        tv(X - t1x*s0*.8f + t2x*s0*1.4f, Y + t2y*s0*1.4f, Z - t1z*s0*.8f + t2z*s0*1.4f, br, br, br*1.1f);
        tv(X - t1x*s0*.8f - t2x*s0*1.4f, Y - t2y*s0*1.4f, Z - t1z*s0*.8f - t2z*s0*1.4f, br, br, br*1.1f);
      }
      txOn = 6; flush(A, sky, 1);
    }
    auto body = [&](const float* md, float R0, float tint) {
      quadUV(px + md[0]*100, py + 1.7f + md[1]*100, pz + md[2]*100, .78f*R0, 0, .62f*R0, -.62f*md[1]*R0, -(.78f*md[2] - .62f*md[0])*R0, .78f*md[1]*R0, tint);
    };
    float md[3] = {-sd[0], -sd[1], -sd[2]};
    if (!camDeep) { float wsn = tw*(sn > -.06f ? 1.f : 0.f); body(sd, 75.f*(gqGl ? 1.f : .35f)*(1.f + .45f*wsn), -wsn); }   // the sun turns orange and swells near the horizon
    if (md[1] > -.06f && !camDeep) body(md, 40.f, 1.f);
    glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA); txOn = 4; flush(A, sky, 1); glDisable(GL_BLEND);
    // the cloud layer is drawn by drawWorld(), right after the opaque world: only the pixels where the sky is still visible pay for it
    glEnable(GL_DEPTH_TEST); txOn = 1;
  }
  frustumFrom(fr, A);
  if (shOn) { uMat(U_LM, shLM); { const float* M = shLM; uV3(U_LSE, M[0]*cxp + M[4]*cyp + M[8]*czp + M[12], M[1]*cxp + M[5]*cyp + M[9]*czp + M[13], M[2]*cxp + M[6]*cyp + M[10]*czp + M[14]); } uF(U_SM, 1.f); glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, shTex); glActiveTexture(GL_TEXTURE0); }
  uF(U_SS, shOn ? 1.f : 0.f);
  PlyEnv E; float ld[3];   // the light on the body, the figures and the hands
  { float l = sqrtf(L0[0]*L0[0] + L0[1]*L0[1] + L0[2]*L0[2]); for (int i = 0; i < 3; i++) ld[i] = L0[i]/l; float y = ld[1];
    float u1 = fminf(fmaxf((y + .02f)/.32f, 0.f), 1.f), u2 = fminf(fmaxf((y - .04f)/.36f, 0.f), 1.f); u1 = u1*u1*(3.f - 2.f*u1); u2 = u2*u2*(3.f - 2.f*u2);
    E = {lt, 1.f - fminf(fmaxf(y*4.f + .6f, 0.f), 1.f), u1, tw, {1.f, .52f + .35f*u2, .26f + .37f*u2}, shOn, !tpv};
    if (camDeep) E = {.5f, 0.f, 0.f, 0.f, {1.f, .8f, .55f}, false, !tpv}; }   // lamp light only
  if (torchK > 0.f) { static int fn = 0; static bool roof = false; static float rk = 0.f; if (++fn % 12 == 1) { static vector<int> l; roof = false; pcNear(px, pz, 4.f, l); for (int i : l) { const Pc& p = pcs[i]; if ((p.type == 6 || p.type == 9) && p.y > py + 1.2f && fabsf(p.x - px) < 1.7f && fabsf(p.z - pz) < 1.7f) { roof = true; break; } } }   // is there a roof over him?
    rk += ((roof ? .85f : 0.f) - rk)*.08f; torchNt = fmaxf(camDeep ? .8f : E.nt, rk); }
  torchW = wpOn && wp.it == W_TORCH ? torchLit() : 0.f; uF(U_TL, torchW);
  { float V[16]; mul(V, Rx, Ry); wpDraw(ld, E, V, cxp, cyp, czp); }   // before the world: what the hands cover need not be drawn
  drawWorld(A, sky, lt, (.25f + .75f*k)*(1.f - .15f*snowI));
  sparkFocus(); drawSpark(A, tt, lt);
  if (ply.ready && (tpv || !invOpen || POLY)) {   // the body: in third person and (head hidden) in first person; lit like the ground: the colour and strength of the sun, shadows, cold dark ambient at night
    glEnable(GL_DEPTH_TEST); if (POLY) botsDraw(A, ld, E); if (tpv || !invOpen) plyDraw(A, bx0, pyD, bz0, plyCastAng, ld, E); }
  if (snowI > .02f && !camDeep) { glEnable(GL_DEPTH_TEST); drawSnow(A, cxp, cyp, czp, lt); }
  { float V[16]; mul(V, Rx, Ry); thrDraw(A, P, ld, E, V, cxp, cyp, czp); }
  if (!dust.empty()) { glEnable(GL_DEPTH_TEST); drawDust(A, lt); }
  wpFx(A, 0, cxp, cyp, czp, lt); if (torchK > 0.f) { float V[16]; mul(V, Rx, Ry); torchFire(V); }
  glDisable(GL_DEPTH_TEST);
  float I[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}, u = fminf(W, H)/400.f;
  if (st.id >= 0) {
    float sx = st.x-st.bx, sy = st.y-st.by, l = hypotf(sx, sy), m = 60*u; if (l > m) { sx *= m/l; sy *= m/l; }
    disc(st.bx, st.by, m, .2f, .2f, .2f); disc(st.bx+sx, st.by+sy, 28*u, .8f, .8f, .8f);
  }
  txOn = 3; flush(I, sky, 1);
  if (invOpen) plyInventory();
  cmpNote(px, pz, yaw);
  hudT -= dt;
  if (hudT <= 0) {
    hudT = .1f; char b[220];
    snprintf(b, sizeof b, "%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d", (int)hp, (int)food, (int)thirst, wood, stone, metal, sulfur, hqm, mOre, sOre, hOre, (int)px, (int)pz, (int)(yaw*100));
    hud(b);
  }
}
static bool wInit = false;
static Cfg worldCfg() { Cfg c; c.seed = wcf(0, 12345); c.size = (float)wcf(1, 1.4); c.plat = (int)wcf(2, 8); c.loops = (int)wcf(3, 1); c.trails = (int)wcf(4, 8); c.poly = wcf(5, 0) > .5; return c; }
static Cfg worldPre; static bool worldRdy = false;   // the first world is made in main(), while the graphics driver compiles the shaders
static void newWorld() {   // (re)generate everything from the menu settings
#ifdef PROF
  double tn0 = emscripten_get_now();
#endif
  Cfg c = worldRdy ? worldPre : worldCfg();
  if (!pcs.empty() || !drops.empty()) { pcClear(); drops.clear(); shDirty = true; } crGone.clear(); pcGone(0, 0); if (!worldRdy) genWorld(c); worldRdy = false; botsNew(); wpClear(); resetWorldCaches(); dmReset(); snowI = 0.f;
  px = spX; pz = spZ; py = meshH(px, pz); moveReset(); yaw = spYaw; pitch = 0; blks.clear();
  mapStart();
  rdirty = true; rasterWindow(px, pz);   // the grass bake needs the road mask around the player
  streamWorld(true);
#ifdef PROF
  { char b[80]; snprintf(b, sizeof b, "PROF-NEW %.0f ms (world generation + first streaming)", emscripten_get_now() - tn0); EM_ASM({ console.log(UTF8ToString($0)); }, b); }
#endif
  monClear(); for (size_t q = 0; q < plats.size(); q++) if (plats[q].mon) monPush(plats[q].x, plats[q].z, plats[q].yaw, plats[q].mon - 1, plats[q].h);
  wready(c.seed, WS.nPlat, WS.roadLen, WS.trailLen);
}
static float kCap = 1.5f, autoS = 1, aPrevS = 0, aPrevFps = 0, aWait = 4, aBack = 30; static int gqV = -1, gqCl = 0, gqAuto = 0, aN = 0, aGood = 0, meter = 0; static double aT0 = 0, aHold = 0, aRaise = -1e9;
static int snowMax() { return SFN - (gqSh ? 800 : 0) - (gqCl ? 800 : 0); }   // fewer flakes on the lighter quality levels
static void autoReset() { autoS = 1; aPrevS = 0; aWait = 4; aBack = 30; aN = 0; aGood = 0; aT0 = 0; aRaise = -1e9; aHold = emscripten_get_now() + 3000; }
static void autoRes(double now, float kMax) {   // "Авто": once a second, if fewer than 40 frames were drawn, render fewer pixels; raise again after a run of full-rate seconds
  aN++; if (aT0 == 0) { aT0 = now; aN = 0; return; }
  if (now - aT0 < 1000) return;
  float fps = aN*1000.f/(float)(now - aT0); aT0 = now; aN = 0;
  if (now < aHold) return;
  float sMin = fminf(1.f, .75f/kMax);
  if (aPrevS > 0) {   // judge the last step down
    if (fps < aPrevFps + 2.f) { autoS = aPrevS; aHold = now + aBack*1000.0; aBack = fminf(aBack*2, 600.f); }   // fewer pixels did not help (Low Power Mode cap, processor bound): undo; each retry waits twice as long (30 s .. 10 min)
    else aBack = 30;
    aPrevS = 0; return; }
  if (fps < 40.f) { if (now - aRaise < 3500) aWait = fminf(aWait*2, 600.f);   // a step up that cost frames: wait twice as long before the next one (up to 10 min)
    float ns = fmaxf(floorf(autoS*sqrtf(fps/43.f)*20.f)/20.f, sMin); if (ns >= autoS) ns = fmaxf(autoS - .05f, sMin);
    if (ns < autoS) { aPrevS = autoS; aPrevFps = fps; autoS = ns; } aGood = 0; }
  else if (fps > 46.f && autoS < 1.f) { if (++aGood >= (int)aWait) { autoS = fminf(1.f, autoS + .05f); aGood = 0; aRaise = now; } }
  else aGood = 0;
}
static void cloudCfg() { cloudDv = kCap > 1.9f ? 3 : 4; cloudNs = gqCl ? (gqLo ? 4.f : 6.f) : (kCap > 1.9f ? 14.f : 10.f); }   // cloud texture size (screen / dv) and ray-march steps per level
static void shAlloc() {   // the two shadow maps: one is read by the screen shaders, the other is being built (shFbo draws into shTexB)
  static GLuint rb = 0; int want = gqLo ? 1024 : 2048; if (rb && want == shN) return; shN = want; if (!rb) glGenRenderbuffers(1, &rb); glBindRenderbuffer(GL_RENDERBUFFER, rb); glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, shN, shN);
  GLuint* tx2[2] = {&shTex, &shTexB}; GLuint* fb2[2] = {&shFboD, &shFbo}; shOk = true; glActiveTexture(GL_TEXTURE1);
  for (int m = 0; m < 2; m++) {
    if (!*tx2[m]) glGenTextures(1, tx2[m]); glBindTexture(GL_TEXTURE_2D, *tx2[m]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, shN, shN, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    if (!*fb2[m]) glGenFramebuffers(1, fb2[m]); glBindFramebuffer(GL_FRAMEBUFFER, *fb2[m]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, *tx2[m], 0); glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) shOk = false;
    glDisable(GL_SCISSOR_TEST); glClearColor(1, 1, 1, 1); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);   // until the first map is drawn everything is lit
  }
  glBindFramebuffer(GL_FRAMEBUFFER, 0); glActiveTexture(GL_TEXTURE0); shTi = -1; shFirst = true; shDirty = true;
}
static void buildWorldProgs(bool wait = true);
static bool gqRead() {   // the values of the settings page; true: the shaders have to be built again
  int o[8] = {gqSh, gqLo, gqNS, gqFar, gqGl, gqWa, gqCl, gqGr}, v = (int)(gqGet(1) + .5f); gqSh = v < 2; gqNS = v < 1; v = (int)(gqGet(2) + .5f); gqCl = v < 2; gqNC = v < 1; gqLo = gqGet(4) > .5f;
  gqFar = min(max((int)(gqGet(5) + .5f), 0), 3); gqGr = min(max((int)(gqGet(6) + .5f), 0), 2); gqGl = min(max((int)(gqGet(7) + .5f), 0), 2); gqWa = gqGet(8) > .5f; kCap = gqGet(0); if (!(kCap > .2f)) kCap = 1.5f;
  farR = gqFar == 0 ? 340.f : gqFar == 1 ? 620.f : 900.f; farK = gqFar == 0 ? .42f : gqFar == 3 ? 1.f : gqLo || gqFar == 1 ? .6f : .7f; if (o[7] != gqGr) grassStale();
  return o[0] != gqSh || o[1] != gqLo || o[2] != gqNS || o[3] != gqFar || o[4] != gqGl || o[5] != gqWa || o[6] != gqCl;
}
static void gqPoll() {   // the settings menu changed the quality level: take the new values, rebuild the world shaders if their variant changed
  int v = gqVer(); if (v == gqV) return; gqV = v;
  int lo = gqLo, gl = gqGl; if (gqRead()) { buildWorldProgs(); if (lo != gqLo) shAlloc(); if (!gl != !gqGl) skyProg(); shDirty = true; }
  int au = gqGet(3) > .5f; if (au && !gqAuto) autoReset(); gqAuto = au;
  cloudCfg();
}
// The connecting screen covers the window: nothing of the world is drawn, and the models, the map and the ground are taken over as fast as it goes instead of a piece per frame.
EM_JS(int, loadW, (), { return window.LOADW | 0; });
static bool loadPend() {   // is there something left to take over that has already been downloaded
  if (mapActive || strQuiet < 12 || (trReady() && !trDone()) || (trDone() && instOk && !impOk)) return true;
  for (int k = 0; k < NMON + NPROP; k++) if (!MO[k].ok && monRdy(k)) return true; return false;
}
static void loop() {
  double now = emscripten_get_now(); float dt = fminf((float)((now-last)/1000), .05f); last = now;
  double cw, ch; emscripten_get_element_css_size("#canvas", &cw, &ch);
  gqPoll();
  meter = meterOn(); float pc[3] = {0, 1, 0}; if (meter) perfCtl(pc);
  K = fminf((float)emscripten_get_device_pixel_ratio(), kCap);
  if (gqAuto && pc[0] < .5f) { autoRes(now, K); K *= autoS; }
  K *= pc[1];
  int nw = (int)(cw*K), nh = (int)(ch*K);
  if (nw != W || nh != H) { W = nw; H = nh; emscripten_set_canvas_element_size("#canvas", W, H); }
  if (W < 2 || H < 2) return;
  if (!wInit || gk(12)) { newWorld(); wInit = true; aHold = fmax(aHold, emscripten_get_now() + 4000); }
  streamWorld(false); update(dt); double t1 = emscripten_get_now(); bool draw = !uiCover(); static int drawn = 0;
  if (loadW()) { aHold = fmax(aHold, now + 3000);
    if (drawn > 1) { bool more; while ((more = loadPend()) && emscripten_get_now() - now < 50.) { streamWorld(false); trLoadStep(); impStep(); monLoadStep(); mapStep(dt); } if (more) { draw = false; ldFr = 0; } } }   // (two frames are drawn first: they set the light the pictures of the far trees are taken in)
  if (draw) { render(dt); drawn++; ldFr++; } double t2 = emscripten_get_now();
  if (meter) {
    cpuOut(t2 - now);
    double sy = 0; if (pc[2] > .5f) { unsigned char px4[4]; glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px4); sy = emscripten_get_now() - t2; }   // the read waits until the graphics card has finished the frame
    static double a[24]; a[0] = 1; a[1] = t1 - now; a[2] = t2 - t1; a[3] = sy; a[4] = (double)pC[0]; a[5] = pC[1]/1024.0; a[6] = (double)pC[2]; a[7] = (double)pC[3];
    a[8] = px; a[9] = pz; a[10] = py; a[11] = biomeAt(px, pz); a[12] = yaw; a[13] = pitch; a[14] = tod; a[15] = snowI; a[16] = K; a[17] = autoS; a[18] = W; a[19] = H; a[20] = profNodes(); a[21] = profChunks(); a[22] = hp; a[23] = autoS*K;
    perfOut(a); }
  memset(pC, 0, sizeof pC);
#ifdef PROF
  profFrame();
#endif
}
#ifdef PROF
EM_JS(int, dbgxGet, (), { var m = location.search.match(/[?&]dbgx=(\d+)/); return m ? +m[1] : 0; });
#endif
EM_JS(float, rayK, (int i, float d), { var m = location.search.match(/[?&]rk=([\d.]+),([\d.]+)/); return m ? +m[1 + i] : d; });   // test hook: ?rk=<density>,<gain> of the sun shafts
EM_JS(int, nzOff, (), {   // ?nz=0 / ?nz=1 chooses the ALU hash noise / the noise texture and remembers the choice (also for the home-screen icon, which has no address bar); ?nz=2 forgets it. Default: the texture
  var m = location.search.match(/[?&]nz=(\d)/), k = 'minirust.nz';
  try { if (m) { if (m[1] === '2') localStorage.removeItem(k); else localStorage.setItem(k, m[1]); } var v = localStorage.getItem(k); if (v === '0') return 1; } catch (e) { if (m && m[1] === '0') return 1; }
  return 0; });
// ---- the light shaders (quality levels "Минимум" and "Низкое"): the same world with a few texture reads per pixel instead of 20 .. 40, for weak phone graphics chips. liteFS() swaps the
// expensive functions and the ground / sea / far land blocks of FS for cheap ones; the haze is worked out per vertex (fv), the light on the processor (liteLight). ----
static void swapPart(string& f, const char* from, const char* to, const string& by) { size_t a = f.find(from), b = a == string::npos ? a : f.find(to, a + 1); if (b == string::npos) { fprintf(stderr, "lite: %.40s not found\n", from); return; } f.replace(a, b - a, by); }
static const char* const LWATER = "vec3 V=normalize(ey-wp);float fr=1.-max(V.y,0.);fr*=fr*fr;vec3 zen=fog*mix(vec3(.3,.52,.89),vec3(.14,.2,.35),lmo.x),skr=mix(fog*1.04,zen,smoothstep(0.,.6,V.y+.06));";
static void liteSea(string& f) {   // the simple sea: two reads of the swell texture instead of the waves, the foam and the mirror
  swapPart(f, "else if(tx<2.5){", "else if(tx>10.5){", string("else if(tx<2.5){vec2 aa=wp.xz,t=vec2(.021,-.014)*tm;float dp=vc.r+wo;vec3 P=texture2D(sw,aa*vec2(.115,.204)+t).rgb,Q=texture2D(sw,aa*vec2(.28,.51)-t*1.31).rgb;"
    "vec2 gd=-2.56*(vec2(.115,.204)*(P.gb-.502)+vec2(.1372,.2499)*(Q.gb-.502));gd*=1.-.55*smoothstep(25.,120.,d);" SURFN "float am=smoothstep(3.,14.,D)*(1.-smoothstep(32.,85.,d));if(am>.01){float p1=dot(aa,vec2(.58,.4))-tm*2.2,p2=dot(aa,vec2(-.31,.96))-tm*2.6;gd-=am*(.109*cos(p1)*vec2(.58,.4)+.069*cos(p2)*vec2(-.31,.96));}"
    "vec3 N=normalize(vec3(gd.x,.53,gd.y)),dl=mix(lit,.62,lmo.x)*mix(vec3(1.),vec3(.55,.7,1.25),lmo.x);") + LWATER + "vec3 R=reflect(-V,N);fr=1.-max(0.,dot(V,N));fr*=fr*fr;skr=mix(fog*1.04,zen,smoothstep(0.,.6,abs(R.y)));float m2=max(dot(R,sdn),0.);if(tw>.001)skr=mix(skr,vec3(1.,.55,.24),clamp(tw*m2*m2*.8,0.,.85));"
    "float deep=smoothstep(.03,2.9,dp);vec3 base=(mix(vec3(.12,.79,.69),vec3(.012,.322,.37),deep)+vec3(.03,.13,.11)*sq*sq*sf*smoothstep(.1,.6,dp))*dl;c=mix(base,skr*(1.-.3*fr),.12+.7*fr);float s8=m2*m2;s8*=s8;s8*=s8;c+=lsu*(s8*.12+pow(m2,130.)*1.6);"
    "float foam=0.;if(D<9.){vec2 fu=aa+dir*.35*sq,fw=mat2(.8,.6,-.6,.8)*fu;float fo=texture2D(sw,fu*.137+tm*.006).r,bub=texture2D(sw,fw*.723-tm*.02).r;" SURFF "}"
    "float alp=clamp(.135+.72*deep+fr*.75,.16,.986);c=mix(c,vec3(.66,.91,.89)*dl,.3*(1.-smoothstep(0.,.5,dp)));c=mix(c,vec3(.957,1.,1.)*dl,foam);a=mix(alp,1.,foam)*smoothstep(0.,.045,dp);}\n");
}
static const char* const LITEU = "varying float vsn;uniform vec3 lam;uniform vec3 lsu;uniform vec3 lmo;uniform vec3 sdn;";
static void liteFS(string& f) {
  f = strRep(f, "varying float vsn;", string("varying vec4 fv;") + LITEU);
  swapPart(f, "vec3 rkA(", "vec3 lgt(", "vec3 rkA(vec3 w,vec3 N,float bio,out vec3 NN,out float ao){vec3 a=max(abs(N)-.25,0.);a*=a;a/=a.x+a.y+a.z;vec4 X=rkx(w.zy*.115),Y=rkx(w.xz*.115+.37),Z=rkx(w.xy*.115+.71),t=X*a.x+Y*a.y+Z*a.z;"
    "vec3 g=vec3(0.,X.y-.5,X.x-.5)*a.x+vec3(Y.x-.5,0.,Y.y-.5)*a.y+vec3(Z.x-.5,Z.y-.5,0.)*a.z;float tn=t.a;NN=normalize(N-g*2.6);ao=clamp(.22+1.5*t.b,0.,1.1);vec4 q=texture2D(sw,vec2(w.x+w.z*.7,w.y*.8+w.x*.3)*.0072);float m=q.a;"
    "vec3 c=mix(vec3(.215,.205,.19),vec3(.53,.505,.46),clamp((tn-.5)*1.35+.52,0.,1.))*mix(vec3(.84,.9,.97),vec3(1.16,1.05,.9),smoothstep(.3,.7,m))*(.82+.36*q.r);"
    "float ds=smoothstep(.2,.8,bio),sn=smoothstep(1.,1.7,-bio);c=mix(c,c*vec3(1.4,1.1,.82)+vec3(.04,.02,.005),ds);float up=N.y+(tn-.5)*.35+(m-.5)*.3;"
    "c=mix(c,mix(vec3(.13,.17,.05),vec3(.24,.27,.1),tn),smoothstep(.55,.8,up)*(1.-ds)*(1.-sn)*.8*(1.-smoothstep(50.,75.,w.y)));float al=smoothstep(54.,72.,w.y+(m-.5)*26.)*(1.-ds);return mix(c,vec3(.58,.615,.67),max(sn,al)*smoothstep(.42,.66,up));}");
  swapPart(f, "vec3 lgt(", "float fgf(", "vec3 lgt(vec3 N,float ao,float sh){float dl=dot(N,sdn),hm=.5+.5*N.y;return lam*((.35+.4*hm)*ao)+lsu*(max(dl,0.)*sh*(.8+.2*ao)*.98)+vec3(.17,.14,.1)*(lmo.y*(1.-hm)*ao)+vec3(.4,.5,.8)*(.34*lmo.x*max(-dl,0.));}");
  swapPart(f, "vec3 grd(", "float hlf(", "vec3 grd(vec3 c){c=max(c,0.);vec3 e=max(c-.72,0.);c=min(c,.72)+.728*e/(1.+2.6*e);return mix(c,c*c*(3.-2.*c),.22);}");
  swapPart(f, "float shw(", "float vray(", "float shw(float bs){vec3 q=ls.xyz*.5+.5;float e=max(abs(q.x-.5),abs(q.y-.5))*2.;if(e>=1.||q.z>1.)return 1.;float z=q.z-bs*1.6,s=d<14.?shb(q.xy,z):sc1(q.xy,z);return mix(1.,s,1.-smoothstep(.8,1.,e));}");
  swapPart(f, "float psh(){", "void main(){", "float psh(){if(ss<.5||pj[0].w<.5||d>9.)return 1.;return cap((pj[6].xyz+pj[9].xyz)*.5,pj[3].xyz,.24,sdn);}");
  swapPart(f, "else if(tx<1.5){", "else if(tx<2.5){", string("else if(tx<1.5){if(wp.y>-2.7){vec2 p=wp.xz;float hh=wp.y;vec3 N=vec3(vc.r,0.,vc.g);N.y=sqrt(max(.01,1.-dot(N.xz,N.xz)));float sl=1.-N.y,bio=vc.b,ao=1.;vec4 A=texture2D(sw,p*.0041+.13),B=texture2D(sw,p*.131),C=texture2D(sw,p*.0301+.4);"
    "float big=clamp((A.a-.5)*1.7+.5,0.,1.),mid=clamp((C.a-.5)*1.5+.5,0.,1.),fine=clamp((B.a-.5)*1.4+.5,0.,1.),lar=clamp((A.r-.5)*1.6+.5,0.,1.),dz=smoothstep(.2,.8,bio),sz=smoothstep(1.2,1.8,-bio);"
    "float rkm=max(smoothstep(.13,.25,sl+(fine-.5)*.09+(mid-.5)*.06),smoothstep(42.,66.,hh+(big-.5)*24.)*smoothstep(.04,.11,sl+(mid-.5)*.05)),sf=1.-smoothstep(.8,2.3,hh+(big-.5)*1.6+(fine-.5)*.6),k=clamp(mid*.6+fine*.5-.05,0.,1.);"
    "vec3 sc=mix(vec3(.23,.165,.1),vec3(.5,.39,.255),k),gr=mix(vec3(.135,.2,.055),vec3(.235,.29,.09),k)*(.45+.72*B.a+.38*B.r);gr=mix(gr,vec3(.08,.145,.04),smoothstep(.5,.85,lar)*.6);gr=mix(gr,gr*vec3(1.35,1.1,.7),smoothstep(.45,.8,big)*.7);"
    "float so=smoothstep(.52,.7,n(p*.1+vec2(9.,2.))+(fine-.5)*.3+sl*1.2);gr=mix(gr,sc,so*.95);vec3 al=mix(gr,mix(vec3(.47,.385,.285),vec3(.78,.69,.54),k),sf);al=mix(al,mix(vec3(.47,.355,.23),vec3(.76,.62,.42),k),dz*(1.-sf*.5));"
    "al=mix(al,mix(vec3(.53,.57,.635),vec3(.6,.635,.69),mid)*(.95+.1*fine),sz*(1.-.5*sf));al*=mix(.62,1.,smoothstep(-.1,.56,hh+.08*fine));al=mix(al,sc,smoothstep(.004,.2,rkm)*(1.-smoothstep(.3,.75,rkm))*(1.-sf)*(1.-dz)*(1.-sz)*.85);"
    "if(rkm>.01){vec3 nr;float oc;vec3 rb=rkA(wp,N,bio,nr,oc);al=mix(al,rb,rkm);N=normalize(mix(N,nr,rkm));ao=mix(1.,oc,rkm);}al=mix(al,vec3(.57,.605,.665),smoothstep(54.,72.,hh+(big-.5)*22.+(mid-.5)*9.)*smoothstep(.72,.86,N.y)*(1.-dz));"
    "vec4 rv=vec4(0.);if(rmo.z>0.)rv=texture2D(rm,(p-rmo.xy)/rmo.z);if(rv.r+rv.g+rv.b>.01){float ra=smoothstep(.44,.56,rv.r+(fine-.5)*.26+(mid-.5)*.3),rg=smoothstep(.03,.3,rv.r+(fine-.5)*.2),tq=smoothstep(.3,.62,rv.g+(fine-.5)*.3),pa=smoothstep(.46,.54,rv.b),mq=smoothstep(.46,.54,rv.a);"
    "float ha=ra>.01&&d<55.?hlf(p,rv.r):-.1,hole=smoothstep(0.,.05,ha),cr=1.-smoothstep(.1,.3,rkx(p*.06).b);vec3 gv=mix(vec3(.33,.26,.18),vec3(.45,.37,.26),fine),ac=vec3(.33,.33,.34)*(.62+.45*fine)*(.75+.5*mid);ac=mix(ac,vec3(.17,.17,.18),smoothstep(.6,.8,big)*.35);ac=mix(ac,vec3(.06),cr*.7);"
    "vec3 snv=vec3(.8,.84,.9),snd=vec3(.74,.62,.42);ac=mix(ac,snv,sz*smoothstep(.35,.65,mid)*.95);ac=mix(ac,snd,dz*smoothstep(.45,.7,mid)*.65);ac=mix(ac,mix(mix(sc,snd,dz),snv,sz),hole);gv=mix(mix(gv,snd,dz),snv,sz);al=mix(al,mix(mix(mix(vec3(.4,.3,.19),vec3(.5,.39,.25),fine),vec3(.69,.53,.32),dz),mix(vec3(.4,.31,.22),snv,smoothstep(.4,.7,mid)),sz),tq*.92);"
    "al=mix(al,mix(gv,ac,ra),rg);al=mix(al,vec3(.55,.55,.54)*(.8+.35*fine),pa);al=mix(al,rv.b>.5?vec3(.92,.74,.1):vec3(.9,.82,.5),mq*.8*(1.-hole)*max(ra,pa));}"
    "float shg=1.;if(ss>.5)shg=1.-(1.-shw(.004)*psh())*smoothstep(-.9,-.15,hh);c=al*(.86+.28*k)*lgt(N,ao,shg);if(hh<-.2)c=mix(c*mix(vec3(1.),vec3(.74,1.05,1.14),smoothstep(0.,.2,-.2-hh)),vec3(.015,.42,.445)*lmo.z*mix(vec3(1.),vec3(.55,.7,1.25),lmo.x),1.-exp((hh+.2)*1.34));}"
    "else c=vec3(.015,.42,.445)*lmo.z*mix(vec3(1.),vec3(.55,.7,1.25),lmo.x);}"));
  if (!gqWa) liteSea(f);
  swapPart(f, "else if(tx>9.5){", "else if(tx>8.5){", string("else if(tx>9.5){vec2 p=wp.xz;if(wp.y<-.12){") + LWATER + "c=mix(vec3(.012,.31,.36)*mix(lit,.62,lmo.x)*mix(vec3(1.),vec3(.55,.7,1.25),lmo.x),skr,.15+.62*fr);}"
    "else{vec3 N=vec3(vc.r,0.,vc.g);N.y=sqrt(max(.01,1.-dot(N.xz,N.xz)));vec4 A=texture2D(sw,p*.0041+.13);float bio=vc.b,sl=1.-N.y,big=clamp((A.a-.5)*1.7+.5,0.,1.),lar=clamp((A.r-.5)*1.6+.5,0.,1.),dz=smoothstep(.2,.8,bio),sz=smoothstep(1.2,1.8,-bio),ao=1.;"
    "float rkm=max(smoothstep(.12,.23,sl+(big-.5)*.07),smoothstep(42.,66.,wp.y+(big-.5)*24.)*smoothstep(.04,.11,sl)),sf=1.-smoothstep(.8,2.3,wp.y);vec3 al=mix(vec3(.17,.235,.068),vec3(.25,.27,.1),big*.7);al=mix(al,vec3(.08,.145,.04),smoothstep(.5,.85,lar)*.6);al=mix(al,vec3(.33,.24,.15),smoothstep(.52,.7,n(p*.1+vec2(9.,2.))+sl)*.8);"
    "al=mix(al,vec3(.045,.085,.03)*(.7+.9*lar),vsn*(.6+.4*big)*(1.-sz*.55));al=mix(al,vec3(.64,.55,.41),sf);al=mix(al,vec3(.62,.49,.32),dz);al=mix(al,vec3(.57,.605,.665),sz*(1.-.55*vsn));al=mix(al,vec3(.3,.28,.25),clamp(wo,0.,1.)*.75);"
    "if(rkm>.01){vec3 nr;float oc;vec3 rb=rkA(wp*.45,N,bio,nr,oc);al=mix(al,rb,rkm);N=normalize(mix(N,nr,rkm*.8));ao=mix(1.,oc,rkm);}al=mix(al,vec3(.57,.61,.67),smoothstep(54.,72.,wp.y+(big-.5)*22.)*smoothstep(.6,.8,N.y)*(1.-dz));c=al*lgt(N,ao,1.);}}");
  f = strRep(f, "c=vc*(.8+.4*n(wp.xz*4.));", "c=vc;"); f = strRep(f, "g=n(wp.xz*5.+wp.y*3.)*.55+.225;if(d<(pc?9.:28.))g+=n(wp.xz*19.+wp.y*11.)*.45-.225;", "g=.5;");
  f = strRep(f, "float ff=(tx>3.5&&tx<7.5)?0.:fgf();gl_FragColor=vec4(mix(c,fgc(),ff),a);", "float ff=(tx>3.5&&tx<7.5)?0.:fv.a;gl_FragColor=vec4(mix(c,fv.rgb,ff),a);");
}
static const char* const LITE_VS = "wo=o;{vec3 r=w4.xyz-ey;float D=max(length(r),.01);r/=D;vec3 f=fog*(1.-.2*wsn);if(tw>.001){float q=max(dot(r,normalize(sd)),0.);q*=q;q*=q;f=mix(f,vec3(1.,.5,.22),clamp(q*tw*.85*exp(-abs(r.y)*2.2),0.,.9));}"
  "float q=gl_Position.w/mix(360.,85.,wsn);fv=vec4(f,max((1.-exp(-pow(max(q,0.),1.3)))*(1.-.22*smoothstep(15.,90.,w4.y)*(1.-wsn)),smoothstep(720.,900.,gl_Position.w)));}}";
static void buildWorldProgs(bool wait) {   // one program per material: tx becomes a constant, the alpha test (leaf cards) and the horizon cut (clouds) stay only where they are needed
  string fs0 = FS;
  { GLint mu = 8; glGetIntegerv(GL_MAX_TEXTURE_IMAGE_UNITS, &mu); nzOn = mu >= 9 && !nzOff(); dmOn = mu >= 10; rpOn = mu >= 13; rkOn = mu >= 15;
    if (nzOn) { fs0 = strRep(fs0, NALU, NTEX);
      if (!nzTex) { static unsigned char nb[512*512]; for (int y = 0; y < 512; y++) for (int x = 0; x < 512; x++) { unsigned u = (unsigned)x*374761393u + (unsigned)y*668265263u + 977u; u = (u ^ (u >> 13))*1274126177u; u ^= u >> 16; nb[y*512 + x] = (unsigned char)(u & 255); }
        glGenTextures(1, &nzTex); glActiveTexture(GL_TEXTURE8); glBindTexture(GL_TEXTURE_2D, nzTex); glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE, 512, 512, 0, GL_LUMINANCE, GL_UNSIGNED_BYTE, nb);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT); glPixelStorei(GL_UNPACK_ALIGNMENT, 4); glActiveTexture(GL_TEXTURE0); } } }
  fs0 = strRep(fs0, "@DMU@", dmOn ? "uniform sampler2D dm;float dmf(vec2 w){vec2 u=w*33.3333,ui=floor(u),uf=u-ui;uf=uf*uf*(3.-2.*uf);return (texture2D(dm,(ui+uf+.5)*.0009765625).r*255.-128.)*.007874;}" : "");
  fs0 = strRep(fs0, "@OCN@", string(rpOn ? "uniform sampler2D rp;uniform sampler2D mr;uniform sampler2D sw;uniform mat4 mvp;vec3 rpw(vec2 a){vec3 t=texture2D(rp,fract(a*.0625)*.987654+.006173).rgb;return t-.502;}float swn(vec2 a){return texture2D(sw,a).r;}float afb(vec2 v){return texture2D(sw,v*.0625).a;}vec4 mir(vec2 u){return texture2D(mr,u);}"
    : "uniform mat4 mvp;vec3 rpw(vec2 a){return vec3(0.);}float swn(vec2 a){return n(a*3.)*.55+n(a*7.)*.3+.1;}float afb(vec2 v){return n(v)*.62+n(v*3.7)*.38;}vec4 mir(vec2 u){return vec4(0.);}")
    + (rpOn ? "vec3 swellg(vec2 a){vec2 t=vec2(.021,-.014)*tm;vec3 p=texture2D(sw,a*vec2(.115,.204)+t).rgb,q=texture2D(sw,a*vec2(.28,.51)-t*1.31).rgb,r=texture2D(sw,a*.86+t*2.).rgb;float ph=a.x*1.6+a.y*2.3+tm*1.7;return vec3(p.r+.49*q.r+.21*r.r+.15*sin(ph),(vec2(.115,.204)*(p.gb-.502)+vec2(.1372,.2499)*(q.gb-.502)+.1806*(r.gb-.502))*64.+.15*cos(ph)*vec2(1.6,2.3));}"   // height and slope from one tap an octave (the slope is baked in G and B)
      : "float swell(vec2 a){vec2 t=vec2(.021,-.014)*tm;return swn(a*vec2(.115,.204)+t)+.49*swn(a*vec2(.28,.51)-t*1.31)+.21*swn(a*.86+t*2.)+.15*sin(a.x*1.6+a.y*2.3+tm*1.7);}vec3 swellg(vec2 a){float h=swell(a);return vec3(h,(vec2(swell(a+vec2(.04,0.)),swell(a+vec2(0.,.04)))-h)*25.);}"));   // the sea of the "Дикий берег" project: the swell is a baked fractal noise texture (unit 12), the wave grid (unit 10) holds the rings of steps and splashes, the mirror picture (unit 11) the reflection
  fs0 = strRep(fs0, "@RKT@", rkOn ? "uniform sampler2D rkt;vec4 rkx(vec2 u){return texture2D(rkt,u);}" : "vec4 rkx(vec2 u){u*=16.;float a=n(u),b=n(u*3.1+4.);return vec4(n(u+vec2(.5,0.))-a+.5,n(u+vec2(0.,.5))-a+.5,.35+.3*b,a*.6+b*.4);}");
  if (rpOn && !rpTex) oceanInit();
  if (rkOn && !rkTex) rockTexInit();
  fs0 = strRep(fs0, "@DMF@", dmOn ? "if(d<16.){float fd=1.-smoothstep(9.,12.,length(wp.xz-ey.xz));dep=dmf(wp.xz)*fd;gd=vec2(dmf(wp.xz+vec2(.03,0.))*fd-dep,dmf(wp.xz+vec2(0.,.03))*fd-dep)*33.3333;}" : "");
  // lighter shadows: 4 samples instead of 6..22; lighter clouds: 3 noise octaves instead of 5 (only on the levels below "Максимальное")
#ifdef PROF   // profiling experiments (?dbgx=<bits> in the address): 1 = one shadow tap, 2 = no shadow sampling, 8 = no player shadow, 32 = flat ground, 64 = flat rocks / pieces / trees
  { int dx = dbgxGet(); const char* M = "void main(){";
    if (dx & 1) { fs0 = strRep(fs0, M, string("float shwA(float bs){vec3 q=ls.xyz/ls.w*.5+.5;if(q.x<0.||q.x>1.||q.y<0.||q.y>1.||q.z>1.)return 1.;return sc1(q.xy,q.z-bs);}") + M); for (size_t q; (q = fs0.find("shw(.")) != string::npos;) fs0.replace(q, 5, "shwA(."); }
    if (dx & 2) { for (size_t q; (q = fs0.find("shw(.")) != string::npos;) fs0.replace(q, 5, "shwB(."); fs0 = strRep(fs0, M, string("float shwB(float bs){return 1.;}") + M); }
    if (dx & 8) fs0 = strRep(fs0, "float psh(){if(ss<.5||pj[0].w<.5)return 1.;", "float psh(){return 1.;float dmy=0.;if(ss<.5||pj[0].w<.5)return 1.;");
    if (dx & 32) fs0 = strRep(fs0, "else if(tx<1.5){vec2 p=wp.xz;", "else if(tx<1.5){c=vec3(.3,.42,.2)*(.4+.6*max(normalize(sd).y,0.));}else if(false){vec2 p=wp.xz;");
    if (dx & 64) fs0 = strRep(fs0, "if(tx<.5){vec3 al=vc;", "if(tx<.5){c=vc.rrr*.1+.3;if(vc.b>19.5&&vc.b<29.5){vec2 tc=vc.rg;vec4 tq=texture2D(t0,tc);if(tq.a<.5)discard;c=tq.rgb;}}else if(false){vec3 al=vc;"); }
#endif
  if (gqGl < 2 || gqNS) fs0 = strRep(fs0, "if(tx<1.5)c+=sc3(normalize(sd).y)*sv(normalize(sd).y)*vray()*@G@;", "");
  if (gqNS) fs0 = strRep(fs0, "uniform float ss;", "const float ss=0.;");   // no shadows: everything that looks at the shadow map drops out of the shaders
  if (gqSh) fs0 = strRep(fs0, "if(d<18.){k=1.-smoothstep(7.,18.,d);", "if(false){float k=0.;");   // the third layer of the stone (close up)
  if (gqSh) fs0 = strRep(fs0, "if(d>70.||((c0<.001||c0>.999)&&sc1(q.xy+o1,z)==c0&&sc1(q.xy-o1,z)==c0))s=c0;else s=(c0*2.+sc1(q.xy+o1,z)+sc1(q.xy-o1,z)+sc1(q.xy+o2,z)+sc1(q.xy-o2,z))/6.;", "s=c0;");   // lighter shadows: only the 4 texels around the point (bilinear), no softened edge
  { char b[32]; snprintf(b, sizeof b, "%.4f", rayK(0, .07f)); fs0 = strRep(fs0, "@D@", b); snprintf(b, sizeof b, "%.4f", rayK(1, 1.f)); for (int k = 0; k < 2; k++) fs0 = strRep(fs0, "@G@", b); }
  { char b[8]; snprintf(b, sizeof b, "%d", gqLo ? 1024 : 2048); while (fs0.find("@SN@") != string::npos) fs0 = strRep(fs0, "@SN@", b); }
  bool lite = gqLo && rpOn && rkOn && nzOn; if (lite) liteFS(fs0); else if (!gqWa && rpOn) { fs0 = strRep(fs0, "varying float vsn;", LITEU); liteSea(fs0); }
  if (!gqGl) { fs0 = strRep(fs0, "c+=sh*sgc*slv*(pow(spc,130.)*2.+pow(spc,13.)*.165);", ""); fs0 = strRep(fs0, "float s8=m2*m2;s8*=s8;s8*=s8;c+=lsu*(s8*.12+pow(m2,130.)*1.6);", ""); fs0 = strRep(fs0, "bool sn=vc.z<.5;", "bool sn=vc.z<.5;if(sn)r*=.35;"); fs0 = strRep(fs0, "hz=clamp(exp(-r*6.)*.46+exp(-r*2.4)*.15,0.,1.)", "hz=0."); }   // no glitter on the water, no big halo round the sun
  { static char fb1[20000], fb2[20000]; for (int i = 0; fsxGet(i, 0, fb1, sizeof fb1) >= 0; i++) { fsxGet(i, 1, fb2, sizeof fb2); size_t q = fs0.find(fb1); if (q == string::npos) fprintf(stderr, "FSR %d not found\n", i); else fs0 = strRep(fs0, fb1, fb2); } }
  string vs0 = lite ? strRep(strRep(VS, "varying float vsn;", "varying float vsn;varying vec4 fv;uniform vec3 fog;uniform vec3 sd;uniform float tw;uniform float wsn;"), "wo=o;}", LITE_VS) : string(VS); const string LEAFCUT = "if(lq){vec3 ma=wp-ey,mb=mkp-ey;float mt=dot(ma,mb)/dot(mb,mb),mr=length(ma-mb*mt),ig=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));if(tq.a<.5||(d<1.2&&ig>d*.83)||(mt<1.04&&mr<(.1+.3*mt)*(.75+.5*ig)))discard;}", CLOUDCUT = "if(rd.y<.02)discard;";
  if (gqFar < 2) { char a[64], b[64]; snprintf(a, sizeof a, "mix(%d.,%d.,wsn)", gqFar ? 250 : 130, gqFar ? 80 : 70); snprintf(b, sizeof b, "smoothstep(%d.,%d.,", gqFar ? 470 : 230, gqFar ? 620 : 340);   // a shorter view: thicker haze, and nothing beyond farR
    for (string* q : {&fs0, &vs0}) { *q = strRep(*q, "mix(360.,85.,wsn)", a); *q = strRep(*q, "smoothstep(720.,900.,", b); } }
  const float txs[11] = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11};
  for (int k = 0; k <= V_LEAF; k++) { float t = k == V_LEAF ? 0.f : txs[k]; char c[40]; snprintf(c, sizeof c, "const float tx=%d.;", (int)t);
    string vs = strRep(vs0, "uniform float tx;", c), fs = strRep(fs0, "uniform float tx;", c);
    if (k != V_LEAF) fs = strRep(fs, LEAFCUT, ""); if (k != V_T7) fs = strRep(fs, CLOUDCUT, "");
    if (k == V_LEAF) fs = strRep(fs, "rk=vc.r>5.&&!pc;", "rk=false;");   // the leaf cards / alpha-tested pieces are never rocks: the compiler drops the whole rock block from this program
    GLuint old = PV[k].p; mkProg(k, vs, fs, false); if (old) glDeleteProgram(old); }
  glFlush(); if (!wait) return; for (int k = 0; k <= V_LEAF; k++) mkDone(k);
}
int main() {
  EmscriptenWebGLContextAttributes a; emscripten_webgl_init_context_attributes(&a); a.majorVersion = 1; a.antialias = 0; a.alpha = 0; a.stencil = wcf(5, 0) > .5;   // (the shadows of the figures on the training ground)
    // opaque canvas: the page compositor does not blend it with the black page behind (it was drawn over black anyway)
  meter = meterOn(); gqV = gqVer(); gqRead(); gqAuto = gqGet(3) > .5f; if (gqAuto) autoReset(); cloudCfg();
  auto gctx = emscripten_webgl_create_context("#canvas", &a); emscripten_webgl_make_context_current(gctx); emscripten_webgl_enable_extension(gctx, "OES_standard_derivatives"); instOk = emscripten_webgl_enable_extension(gctx, "ANGLE_instanced_arrays");
#ifdef NO_INST
  instOk = false;
#endif
  {   // the programs go to the graphics driver first, and while it compiles them the world is worked out
    const char* svs = "attribute vec3 p;attribute vec3 c;attribute vec4 i0;attribute vec4 i1;attribute vec4 i2;attribute vec4 i3;uniform mat4 lm;uniform mat4 mm;uniform float inst;varying float z;varying vec3 vc;void main(){mat4 M=inst>.5?mat4(i0,i1,i2,i3):mm;vec4 w=M*vec4(p,1.);w.w=1.;gl_Position=lm*w;z=gl_Position.z*.5+.5;vc=c;}";
    const char* sfs = "precision highp float;varying float z;varying vec3 vc;uniform sampler2D t0;uniform sampler2D t1;uniform sampler2D t2;uniform sampler2D t3;"
      "void main(){if(vc.b>29.5){float id=vc.b-29.5;vec2 tc=vc.rg;float a=id<1.?texture2D(t0,tc).a:(id<2.?texture2D(t1,tc).a:(id<3.?texture2D(t2,tc).a:texture2D(t3,tc).a));if(a<.5)discard;}vec4 e=fract(z*vec4(1.,255.,65025.,16581375.));e-=e.yzww*vec4(1./255.,1./255.,1./255.,0.);gl_FragColor=e;}";
    const string SHCUT = "if(vc.b>29.5){float id=vc.b-29.5;vec2 tc=vc.rg;float a=id<1.?texture2D(t0,tc).a:(id<2.?texture2D(t1,tc).a:(id<3.?texture2D(t2,tc).a:texture2D(t3,tc).a));if(a<.5)discard;}";
    mkProg(V_SH, svs, strRep(sfs, SHCUT, ""), true); mkProg(V_SHLEAF, svs, sfs, true);   // casters without / with the alpha test (only leaf cards have vc.b > 29.5)
    buildWorldProgs(false); clInit();   // (the shapes of the big rocks first: they are the same in every world, so they are made before the world's seed is set)
    worldPre = worldCfg(); genWorld(worldPre); worldRdy = true; for (int k = 0; k < V_N; k++) mkDone(k);
  }
  cloudInit(); sparkInit(); snowInit(); dustInit(); wpInit();
  uF(U_RM, 0.f); uMat(U_MM, ID4);
  { GLuint dt; glGenTextures(1, &dt); dummyTex = dt; glBindTexture(GL_TEXTURE_2D, dt); unsigned char w4[4] = {255, 255, 255, 255}; glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, w4); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST); for (int k = 2; k <= 7; k++) { glActiveTexture(GL_TEXTURE0 + k); glBindTexture(GL_TEXTURE_2D, dt); } glActiveTexture(GL_TEXTURE0); }
  { glGenTextures(1, &rTex); glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, rTex); glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, RWN, RWN, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE); }   // road / trail / platform mask
  GLuint bf; glGenBuffers(1, &bf); glBindBuffer(GL_ARRAY_BUFFER, bf); streamVbo = bf; tcIndices(); glGenBuffers(8, instVbo); glBindBuffer(GL_ARRAY_BUFFER, bf);
  glEnableVertexAttribArray(0); glEnableVertexAttribArray(1);
  glVertexAttribPointer(0, 3, GL_FLOAT, 0, 24, (void*)0); glVertexAttribPointer(1, 3, GL_FLOAT, 0, 24, (void*)12);
  {
    uMat(U_SMM, ID4); useV(V_T1);
    shAlloc();
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
  }
  {   // warm every program once with the state it is drawn with (drivers finish compiling on the first draw: that hitch now happens while loading)
    V d[3] = {{0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}}; glBindBuffer(GL_ARRAY_BUFFER, streamVbo); glBufferData(GL_ARRAY_BUFFER, sizeof d, d, GL_STREAM_DRAW); attribs();
    for (int k = 0; k < V_N; k++) { bool sh_ = k >= V_SH; if (sh_ && !shOk) continue; if (sh_) glBindFramebuffer(GL_FRAMEBUFFER, shFbo);
      bool bl = k == V_T2 || k == V_T4 || k == V_T6 || k == V_T7; if (bl) { glEnable(GL_BLEND); glBlendFunc((k == V_T4 || k == V_T6) ? GL_ONE : GL_SRC_ALPHA, (k == V_T4 || k == V_T6) ? GL_ONE : GL_ONE_MINUS_SRC_ALPHA); }
      useV(k); glDrawArrays(GL_TRIANGLES, 0, 3); if (bl) glDisable(GL_BLEND); if (sh_) glBindFramebuffer(GL_FRAMEBUFFER, 0); }
    useV(V_T1);
  }
  py = meshH(0, 0);
  emscripten_set_main_loop(loop, 0, 1);
}
