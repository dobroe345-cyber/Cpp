// Models of the things that are placed in a house: the door, the leaves of the double door, the wardrobe (tool cupboard), the furnace, the sleeping bag.
// Everything is made here from scratch: the geometry (planks, stones, iron straps, rivets, cloth) and one 1024 x 1024 texture per file
// (the material of every part is painted by a small function, then small bumps, worn edges and the shade between the parts are baked in by ray casting).
// The iron doors are made the same way (an iron frame, corrugated sheets, a hatch to look through, a pull).
//   g++ -O3 -std=c++17 -pthread tools/make_items.cpp -o /tmp/make_items && /tmp/make_items <out dir>      (tools/make_items.sh does it all and puts the files in their places)
// writes <name>.glb, item_<tex>.ppm and icon_<name>.pam. Sizes are in metres (the size in the game); the game scales models by .5, doors also by 0.9259 across.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <map>
#include <functional>
#include <array>
#include <algorithm>
#include <thread>
#include <atomic>
using namespace std;
struct v3 { float x, y, z; };
static v3 operator+(v3 a, v3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static v3 operator-(v3 a, v3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static v3 operator*(v3 a, float k) { return {a.x*k, a.y*k, a.z*k}; }
static v3 operator*(v3 a, v3 b) { return {a.x*b.x, a.y*b.y, a.z*b.z}; }
static float dot(v3 a, v3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static v3 cross(v3 a, v3 b) { return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x}; }
static float len(v3 a) { return sqrtf(dot(a, a)); }
static v3 nrm(v3 a) { float l = len(a); return l > 1e-12f ? a*(1.f/l) : v3{0, 1, 0}; }
static v3 mix(v3 a, v3 b, float k) { return a + (b - a)*k; }
static float mixf(float a, float b, float k) { return a + (b - a)*k; }
static float cl(float v, float a = 0.f, float b = 1.f) { return v < a ? a : v > b ? b : v; }
static float sst(float a, float b, float v) { float k = cl((v - a)/(b - a)); return k*k*(3.f - 2.f*k); }
// ---- noise ----
static uint32_t hs(int x, int y, int s) { uint32_t h = (uint32_t)x*374761393u + (uint32_t)y*668265263u + (uint32_t)s*2147483647u*3u + 974711u; h = (h ^ (h >> 13))*1274126177u; h ^= h >> 16; h *= 2246822519u; return h ^ (h >> 13); }
static float h1(int x, int y, int s) { return (hs(x, y, s) & 0xffffff)/16777216.f; }
static float vn(float x, float y, int s) { int i = (int)floorf(x), j = (int)floorf(y); float u = x - i, v = y - j; u *= u*(3.f - 2.f*u); v *= v*(3.f - 2.f*v);
  return mixf(mixf(h1(i, j, s), h1(i + 1, j, s), u), mixf(h1(i, j + 1, s), h1(i + 1, j + 1, s), u), v); }
static float fbm(float x, float y, int s, int o = 4) { float a = .5f, r = 0.f, n = 0.f; for (int k = 0; k < o; k++) { r += a*vn(x, y, s + k*17); n += a; a *= .5f; x = x*2.03f + 3.1f; y = y*2.03f + 1.7f; } return r/n; }
static float worley(float x, float y, int s, float* id = 0) { int i = (int)floorf(x), j = (int)floorf(y); float d1 = 9, d2 = 9; for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) { float cx = i + a + h1(i + a, j + b, s), cy = j + b + h1(i + a, j + b, s + 7), d = hypotf(x - cx, y - cy); if (d < d1) { d2 = d1; d1 = d; if (id) *id = h1(i + a, j + b, s + 13); } else if (d < d2) d2 = d; } return d2 - d1; }
// ---- materials ----
enum { WOOD, WOOD_D, WOOD_W, BATTEN, CLAY, IRON, STONE, MORTAR, SOOT, CANVAS, LINING, LINEN, LEATHER, PAPER, BLUEP, EMBER, FLAME, LOGB, BLACK, ASH, BRASS, STEEL, LOCKB, BURLAP, SHEET, FRAME, PATCH };
struct Ctx { float s, t, L, W, e; int sd; v3 P, N; };   // s across, t along the grain (metres) of a patch L long, W wide; e distance to the nearest worn edge
typedef function<void(const Ctx&, v3&, float&)> Mat;
static v3 rgb(int r, int g, int b) { return {r/255.f, g/255.f, b/255.f}; }
static void woodM(const Ctx& c, v3& col, float& h, v3 lo, v3 mid, v3 hi, float worn) {
  float s = c.s*1.f, t = c.t; int sd = c.sd;
  float kx = 0.f, dk = 1e9f;   // knots: the grain flows round them
  for (int k = 0; k < 2; k++) { if (h1(sd, k, 5) > .40f) continue; float ks = (.18f + .64f*h1(sd, k, 6))*c.W, kt = h1(sd, k, 7)*c.L, r = .008f + .012f*h1(sd, k, 8), dx = (s - ks)/r, dy = (t - kt)/(r*1.7f), d = sqrtf(dx*dx + dy*dy); dk = min(dk, d); kx += (dx > 0 ? 1.f : -1.f)*r*1.6f*expf(-d*.62f)*(1.f - expf(-d*2.f)); }
  float x = s - kx + .010f*(fbm(t*2.1f, s*3.f, sd + 3, 3) - .5f)*2.f;
  float ring = fbm(x*46.f, t*1.6f, sd + 21, 3), fine = vn(x*330.f, t*9.f, sd + 31), fine2 = vn(x*150.f, t*4.f, sd + 41), big = fbm(s*5.f, t*1.4f, sd + 51, 3);
  float g = .5f + (ring - .5f)*1.15f + (fine - .5f)*.30f + (fine2 - .5f)*.24f;
  float lines = powf(1.f - fabsf(2.f*vn(x*75.f, t*1.1f, sd + 61) - 1.f), 5.f);   // dark growth lines
  g -= lines*.20f; h = (g - .5f)*.0014f;
  col = g < .5f ? mix(lo, mid, cl(g*2.f)) : mix(mid, hi, cl(g*2.f - 1.f));
  float tone = .90f + .20f*h1(sd, 1, 71); col = col*tone*(.86f + .28f*big);
  col = mix(col, col*v3{1.06f, .98f, .88f}, h1(sd, 2, 72));
  if (dk < 3.f) { float k = expf(-dk*dk*.9f); col = mix(col, lo*.75f, k*.65f); float rg = sst(.75f, 1.f, dk)*sst(1.45f, 1.1f, dk); col = mix(col, lo*.7f, rg*.4f); h -= k*.0012f; }
  float cr = 0.f;   // cracks along the grain, from the ends mostly
  for (int k = 0; k < 3; k++) { float cs = (.12f + .76f*h1(sd, k, 81))*c.W, len0 = (.1f + .22f*h1(sd, k, 82))*c.L, end = h1(sd, k, 83) > .5f ? 0.f : c.L, dt = fabsf(t - end)/len0; if (h1(sd, k, 84) < .6f || dt > 1.f) continue; float w = .0016f*(1.f - dt), dx = fabsf(x - cs - .004f*(vn(t*22.f, 0.f, sd + k) - .5f)); cr = max(cr, sst(w + .0012f, w*.4f, dx)); }
  col = mix(col, lo*.3f, cr*.9f); h -= cr*.002f;
  float dirt = sst(.52f, .8f, fbm(s*9.f + 7.f, t*4.f, sd + 91, 4)); col = mix(col, col*v3{.62f, .58f, .55f}, dirt*.5f);
  float w = sst(.0065f, .0f, c.e + .005f*(fbm(s*30.f, t*30.f, sd + 95, 3) - .55f)*2.f); col = mix(col, hi*1.12f, w*worn);
}
static void ironM(const Ctx& c, v3& col, float& h) {
  float m = fbm(c.s*26.f, c.t*26.f, c.sd + 5, 4), f = vn(c.s*420.f, c.t*420.f, c.sd + 6), d = fbm(c.s*70.f, c.t*70.f, c.sd + 9, 2);
  col = mix(rgb(52, 53, 57), rgb(96, 97, 101), cl((m - .3f)*1.7f))*(.93f + .14f*f); h = (d - .5f)*.0024f;   // hammered
  float r = sst(.52f, .72f, fbm(c.s*17.f + 3.f, c.t*17.f, c.sd + 15, 4) + .18f*sst(.012f, 0.f, c.e)); col = mix(col, mix(rgb(104, 58, 32), rgb(140, 82, 44), f), r*.72f);
  float w = sst(.0045f, .0f, c.e + .003f*(d - .5f)); col = mix(col, rgb(158, 156, 150), w*.55f);
}
static void stoneM(const Ctx& c, v3& col, float& h) {
  int sd = c.sd; float k = h1(sd, 0, 3), k2 = h1(sd, 0, 4); v3 base = mix(mix(rgb(112, 107, 100), rgb(142, 134, 121), k), rgb(120, 103, 88), k2 > .62f ? .7f : 0.f); if (k2 < .16f) base = rgb(88, 87, 88);
  float a = fbm(c.s*16.f, c.t*16.f, sd + 5, 5), b = fbm(c.s*60.f, c.t*60.f, sd + 8, 3), f = vn(c.s*430.f, c.t*430.f, sd + 9), id, w = worley(c.s*13.f + .3f*a, c.t*13.f, sd + 11, &id);
  col = base*(.72f + .56f*a)*(.9f + .2f*b)*(.93f + .14f*f)*(.93f + .14f*id); float cr = sst(.09f, .0f, w)*sst(.45f, .65f, a); col = mix(col, base*.42f, cr*.7f);
  h = (a - .5f)*.012f + (b - .5f)*.005f - cr*.0035f + (id - .5f)*.002f;
  float sp = sst(.76f, .84f, vn(c.s*190.f, c.t*190.f, sd + 19)); col = mix(col, rgb(196, 190, 178), sp*.35f);
  float e = sst(.018f, .0f, c.e); col = mix(col, base*1.25f, e*.22f);
}
static void clothM(const Ctx& c, v3& col, float& h, v3 a, v3 b) {
  float m = fbm(c.s*5.f, c.t*5.f, c.sd + 3, 4), f = vn(c.s*360.f, c.t*360.f, c.sd + 5), wv = .5f + .25f*sinf(c.s*1250.f) + .25f*sinf(c.t*1250.f), fold = fbm(c.s*11.f, c.t*26.f, c.sd + 9, 3);
  col = mix(a, b, cl(.5f + (m - .5f)*1.6f))*(.92f + .10f*f + .07f*wv); h = (fold - .5f)*.010f + (f - .5f)*.0006f; float st = sst(.62f, .78f, fbm(c.s*4.f + 9.f, c.t*4.f, c.sd + 13, 4)); col = mix(col, col*v3{.66f, .6f, .52f}, st*.45f);
}
static void clayAt(float s, float t, v3& o, float& h) {
  float a = fbm(s*5.f, t*6.f, 6, 4), b = fbm(s*26.f, t*34.f, 8, 4), f = vn(s*380.f, t*380.f, 10), sm = fbm(s*9.f, t*80.f, 12, 3), id, w = worley(s*6.5f + .5f*a, t*6.5f + .5f*b, 14, &id);
  o = mix(rgb(108, 70, 52), rgb(168, 118, 87), cl(.5f + (a - .5f)*1.4f + (b - .5f)*.5f)); o = mix(o, rgb(152, 131, 112), sst(.55f, .78f, fbm(s*8.f + 4.f, t*7.f, 16, 4))*.55f); o = o*(.90f + .10f*f)*(.93f + .14f*sm);
  float cr = sst(.026f, .008f, w)*sst(.57f, .68f, fbm(s*4.f + 2.f, t*4.f, 20, 3)); o = mix(o, rgb(62, 42, 34), cr*.75f); h = (b - .5f)*.006f + (sm - .5f)*.0030f + (a - .5f)*.010f - cr*.0018f;
}
static void clayM(const Ctx& c, v3& o, float& h) {   // clay smoothed by hand and burnt: brown-red, ashen spots, hairline cracks. Painted round the pot (not along a patch), so its parts have no seams between them
  float a = atan2f(c.P.x, c.P.z), k = .5f*sst(2.55f, 3.1416f, fabsf(a)); clayAt(a*.36f, c.P.y, o, h); if (k > 0.f) { v3 o2; float h2; clayAt((a > 0 ? a - 6.28318f : a + 6.28318f)*.36f, c.P.y, o2, h2); o = mix(o, o2, k); h = mixf(h, h2, k); }
}
static Mat mats(int m) {
  switch (m) {
    case WOOD: return [](const Ctx& c, v3& o, float& h) { woodM(c, o, h, rgb(78, 58, 44), rgb(126, 98, 75), rgb(160, 130, 102), .40f); };      // doors: plain weathered planks
    case BATTEN: return [](const Ctx& c, v3& o, float& h) { woodM(c, o, h, rgb(92, 71, 52), rgb(142, 113, 84), rgb(174, 144, 110), .45f); };   // the rails and braces nailed on their inner side: lighter
    case WOOD_D: return [](const Ctx& c, v3& o, float& h) { woodM(c, o, h, rgb(56, 40, 29), rgb(98, 71, 50), rgb(132, 100, 72), .5f); };       // dark frames
    case WOOD_W: return [](const Ctx& c, v3& o, float& h) { woodM(c, o, h, rgb(98, 71, 47), rgb(150, 114, 77), rgb(184, 147, 105), .40f); };   // the light boards of the wardrobe
    case IRON: return ironM;
    case CLAY: return clayM;
    case STEEL: return [](const Ctx& c, v3& o, float& h) { float n = fbm(c.s*60.f, c.t*60.f, c.sd + 5, 3), g = fbm(c.s*22.f, c.t*22.f, c.sd + 9, 4), b = vn(c.s*900.f, c.t*70.f, c.sd + 3); o = mix(rgb(108, 112, 117), rgb(160, 164, 168), cl(n*.6f + b*.4f)); o = mix(o, rgb(96, 84, 74), sst(.60f, .82f, g)*.45f); h = (n - .5f)*.0006f; };
    case BRASS: return [](const Ctx& c, v3& o, float& h) { ironM(c, o, h); o = mix(o, rgb(204, 160, 78), .82f); };
    case LOCKB: return [](const Ctx& c, v3& o, float& h) {   // old steel: pale where it was rubbed, rust in clouds and specks
      v3 p = c.P*30.f; float n = fbm(p.x + p.z*.6f, p.y - p.z*.5f, 41, 5), g = fbm(p.x*.55f + 7.f, p.y*.55f + p.z*.4f, 47, 4), f = vn(c.P.x*900.f, c.P.y*900.f + c.P.z*500.f, 43), sp = fbm(p.x*3.1f + 2.f, p.y*3.1f + p.z, 53, 3);
      o = mix(rgb(84, 80, 76), rgb(150, 145, 136), cl(.5f + (n - .5f)*1.9f))*(.93f + .14f*f); o = mix(o, rgb(74, 70, 68), sst(.56f, .76f, fbm(p.x*.8f + 3.f, p.y*.8f + p.z, 57, 4))*.55f);
      float r = sst(.50f, .66f, g + .22f*(sp - .5f)); o = mix(o, mix(rgb(88, 52, 31), rgb(134, 88, 50), sp), r*.66f); o = mix(o, rgb(74, 42, 27), sst(.62f, .74f, sp)*.5f); h = (n - .5f)*.0010f - sst(.64f, .74f, sp)*.0006f; };
    case SHEET: case FRAME: case PATCH: return [m](const Ctx& c, v3& o, float& h) {   // the iron doors: an old zinc sheet with rust that ran down it, the painted angle irons round it, a plate riveted over a hole
      v3 p = c.P; float z = p.z < 0 ? 17.f : 3.f, n = fbm(p.x*9.f + z, p.y*7.f, 61, 5), f = vn(p.x*520.f, p.y*520.f + z, 63), sp = fbm(p.x*52.f + z, p.y*52.f, 65, 3), run = fbm(p.x*26.f + z*3.f, p.y*1.3f, 67, 4), cl2 = fbm(p.x*3.4f + z*2.f, p.y*2.6f, 69, 4);
      v3 a = m == SHEET ? rgb(112, 116, 116) : m == PATCH ? rgb(112, 84, 62) : rgb(74, 62, 54), b = m == SHEET ? rgb(164, 167, 163) : m == PATCH ? rgb(152, 116, 86) : rgb(112, 95, 81); o = mix(a, b, cl(.5f + (n - .5f)*1.7f))*(.94f + .12f*f);
      if (m == SHEET) { float id, w = worley(p.x*17.f, p.y*17.f, 71, &id); o = o*(.94f + .12f*id); (void)w; }   // the flowers of zinc
      float r = sst(m == FRAME ? .44f : .50f, m == FRAME ? .66f : .68f, .52f*cl2 + .48f*run + .22f*(sp - .5f)); v3 ru = mix(rgb(96, 52, 30), rgb(158, 92, 50), cl(.5f + (sp - .5f)*1.6f)); o = mix(o, ru, r*(m == SHEET ? .80f : .72f)); o = mix(o, rgb(66, 38, 26), sst(.62f, .76f, sp)*(.25f + .6f*r));
      float e = sst(.0055f, .0f, c.e + .004f*(sp - .5f)); o = mix(o, m == SHEET ? rgb(184, 184, 178) : rgb(150, 142, 132), e*.5f); h = (sp - .5f)*.0012f + (n - .5f)*.0010f; };
    case BURLAP: return [](const Ctx& c, v3& o, float& h) { clothM(c, o, h, rgb(104, 82, 55), rgb(150, 122, 86)); float a = .5f + .5f*sinf(c.s*760.f), b = .5f + .5f*sinf(c.t*760.f); o = o*(.84f + .16f*max(a, b)); h += .0006f*(a + b); };   // coarse jute
    case STONE: return stoneM;
    case MORTAR: return [](const Ctx& c, v3& o, float& h) { float a = fbm(c.s*22.f, c.t*22.f, c.sd, 4), f = vn(c.s*300.f, c.t*300.f, 7); o = mix(rgb(74, 66, 57), rgb(112, 101, 87), a)*(.88f + .24f*f); h = (a - .5f)*.01f + (f - .5f)*.0015f; };
    case SOOT: return [](const Ctx& c, v3& o, float& h) { float a = fbm(c.s*14.f, c.t*14.f, c.sd, 4); o = mix(rgb(17, 15, 14), rgb(48, 41, 36), a); h = (a - .5f)*.01f; };
    case BLACK: return [](const Ctx&, v3& o, float& h) { o = rgb(12, 11, 11); h = 0; };
    case ASH: return [](const Ctx& c, v3& o, float& h) { float a = fbm(c.s*30.f, c.t*30.f, c.sd, 4); o = mix(rgb(42, 38, 35), rgb(132, 126, 118), a*a*1.5f); h = (a - .5f)*.02f; };
    case LOGB: return [](const Ctx& c, v3& o, float& h) { float id, w = worley(c.s*46.f, c.t*24.f, c.sd, &id), a = fbm(c.s*40.f, c.t*20.f, c.sd + 3, 3); o = mix(rgb(24, 20, 18), rgb(74, 62, 53), a*(.5f + .7f*id)); o = mix(o, rgb(10, 9, 8), sst(.16f, 0.f, w)*.85f); h = -sst(.2f, 0.f, w)*.004f; };
    case CANVAS: return [](const Ctx& c, v3& o, float& h) { clothM(c, o, h, rgb(88, 84, 60), rgb(121, 114, 83)); };   // coarse olive cloth
    case LINING: return [](const Ctx& c, v3& o, float& h) { clothM(c, o, h, rgb(132, 118, 93), rgb(166, 151, 121)); };   // undyed
    case LINEN: return [](const Ctx& c, v3& o, float& h) { clothM(c, o, h, rgb(163, 151, 125), rgb(192, 180, 153)); float f = c.s/.052f - floorf(c.s/.052f); o = mix(o, rgb(120, 122, 118), sst(.09f, .06f, fabsf(f - .5f))*.55f); };
    case LEATHER: return [](const Ctx& c, v3& o, float& h) { float a = fbm(c.s*60.f, c.t*30.f, c.sd, 4), id, w = worley(c.s*120.f, c.t*120.f, c.sd + 3, &id); o = mix(rgb(74, 45, 27), rgb(118, 76, 46), a); o = mix(o, o*.7f, sst(.2f, 0.f, w)*.5f); h = -sst(.2f, 0.f, w)*.0006f; float e = min(c.s, c.W - c.s), q = c.t/.012f - floorf(c.t/.012f); if (e > .004f && e < .0062f && q < .6f) o = rgb(206, 184, 140); o = mix(o, rgb(156, 110, 72), sst(.003f, 0.f, c.e)*.5f); };
    case PAPER: return [](const Ctx& c, v3& o, float& h) {
      float a = fbm(c.s*14.f, c.t*14.f, c.sd, 4); o = mix(rgb(196, 181, 146), rgb(226, 215, 187), a); h = (a - .5f)*.004f; float u = c.s/c.W, v = c.t/c.L; o = mix(o, rgb(150, 124, 84), sst(.13f, 0.f, min(min(u, 1 - u), min(v, 1 - v)) + .06f*(a - .5f))*.6f);
      float ln = v*11.f, f = ln - floorf(ln); int row = (int)floorf(ln); if (row > 0 && row < 10 && u > .12f && u < .55f + .36f*h1(row, c.sd, 3) && fabsf(f - .5f) < .13f && vn(u*60.f, (float)row, c.sd) > .32f) o = mix(o, rgb(52, 48, 58), .75f); if (row >= 9 && v < .92f && u > .3f && u < .7f) o = mix(o, rgb(52, 48, 58), .3f); };
    case BLUEP: return [](const Ctx& c, v3& o, float& h) {   // a drawing of a house, white on blue
      float a = fbm(c.s*12.f, c.t*12.f, c.sd, 4); o = mix(rgb(34, 72, 122), rgb(58, 104, 158), a); h = (a - .5f)*.004f; float u = c.s/c.W, v = c.t/c.L; auto gl = [](float x, float n, float w) { float f = x*n - floorf(x*n); return f < w || f > 1.f - w; }; if (gl(u, 12.f, .05f) || gl(v, 16.f, .05f)) o = mix(o, rgb(150, 190, 226), .28f);
      auto seg = [&](float ax, float ay, float bx, float by) { float px = u - ax, py = (v - ay)*1.33f, dx = bx - ax, dy = (by - ay)*1.33f, k = cl((px*dx + py*dy)/(dx*dx + dy*dy)); return hypotf(px - k*dx, py - k*dy); };
      float d = 9; const float S[][4] = {{.2f, .2f, .8f, .2f}, {.2f, .2f, .2f, .52f}, {.8f, .2f, .8f, .52f}, {.2f, .52f, .8f, .52f}, {.14f, .52f, .5f, .8f}, {.86f, .52f, .5f, .8f}, {.14f, .52f, .2f, .52f}, {.8f, .52f, .86f, .52f}, {.44f, .2f, .44f, .4f}, {.6f, .2f, .6f, .4f}, {.44f, .4f, .6f, .4f}, {.26f, .3f, .36f, .3f}, {.26f, .4f, .36f, .4f}, {.26f, .3f, .26f, .4f}, {.36f, .3f, .36f, .4f}, {.2f, .12f, .8f, .12f}, {.2f, .1f, .2f, .14f}, {.8f, .1f, .8f, .14f}, {.62f, .87f, .88f, .87f}, {.62f, .91f, .82f, .91f}};
      for (auto& q : S) d = min(d, seg(q[0], q[1], q[2], q[3])); o = mix(o, rgb(222, 236, 248), sst(.014f, .006f, d)*.9f); float b = min(min(u, 1 - u), min(v, 1 - v)); if (b > .035f && b < .05f) o = mix(o, rgb(210, 228, 244), .7f); o = mix(o, rgb(150, 170, 190), sst(.03f, 0.f, b + .02f*(a - .5f))*.6f); if (fabsf(u - .5f) < .006f || fabsf(v - .5f) < .005f) o = o*.86f; };
    case EMBER: return [](const Ctx& c, v3& o, float& h) { float id, w = worley(c.s*26.f, c.t*26.f, c.sd, &id), a = fbm(c.s*18.f, c.t*18.f, c.sd + 3, 4), k = cl(sst(.42f, .0f, w)*.8f + (a - .42f)*1.5f); o = mix(rgb(62, 20, 8), rgb(232, 84, 16), k); o = mix(o, rgb(255, 196, 70), sst(.62f, 1.f, k)); h = 0; };
    default: return [](const Ctx& c, v3& o, float& h) { float k = c.t/c.L, a = fbm(c.s*30.f, c.t*16.f, c.sd, 3); k = cl(k + (a - .5f)*.35f); o = mix(rgb(255, 236, 140), rgb(255, 172, 40), sst(0.f, .5f, k)); o = mix(o, rgb(236, 84, 18), sst(.45f, 1.f, k)); h = 0; };   // a flame: light at the root, red at the tip
  }
}
// ---- a patch: a grid of points (S knots across, T knots along) with one piece of the texture ----
struct Patch { vector<v3> p; vector<float> ks, kt; int ns, nt, mat, sd; float dens; unsigned worn; bool glow, flip, nobake; vector<char> wk; int node; int chart; vector<char> hole; float rs, rt; };   // worn bits: 1 s = 0, 2 s = max, 4 t = 0, 8 t = max; wk: the knots across that are worn edges
struct Chart { float w, h, dens; int patch; int x, y, pw, ph; bool rot; };
struct Tri { v3 a, b, c; };
struct Scene {
  string name; vector<Patch> P; vector<Chart> C; map<string, int> reuse; int node = 0, seed = 1; float ground = -1e9f; function<void(const Ctx&, int, v3&)> post; int TW = 1024;
  int add(Patch q, const string& key = "") { q.sd = q.sd ? q.sd : seed++*37; q.node = node; q.chart = -1;
    if (!key.empty()) { auto it = reuse.find(key); if (it != reuse.end()) q.chart = it->second; }
    if (q.chart < 0) { Chart c; c.w = q.ks.back(); c.h = q.kt.back(); c.dens = q.dens; c.patch = (int)P.size(); q.chart = (int)C.size(); C.push_back(c); if (!key.empty()) reuse[key] = q.chart; }
    P.push_back(q); return (int)P.size() - 1; }
};
static Patch mk(int ns, int nt, int mat, float dens) { Patch q; q.ns = ns; q.nt = nt; q.mat = mat; q.dens = dens; q.sd = 0; q.worn = 0; q.glow = q.flip = q.nobake = false; q.p.resize((ns + 1)*(nt + 1)); q.rs = q.rt = 0; return q; }
static void knots(Patch& q) {   // the texture coordinates: mean lengths across / along
  q.ks.assign(q.ns + 1, 0.f); q.kt.assign(q.nt + 1, 0.f); int W = q.ns + 1;
  for (int i = 1; i <= q.ns; i++) { float l = 0; for (int j = 0; j <= q.nt; j++) l += len(q.p[j*W + i] - q.p[j*W + i - 1]); q.ks[i] = q.ks[i - 1] + max(l/(q.nt + 1), 1e-4f); }
  for (int j = 1; j <= q.nt; j++) { float l = 0; for (int i = 0; i <= q.ns; i++) l += len(q.p[j*W + i] - q.p[(j - 1)*W + i]); q.kt[j] = q.kt[j - 1] + max(l/(q.ns + 1), 1e-4f); }
}
static int grid(Scene& S, int ns, int nt, int mat, float dens, function<v3(float, float)> f, bool flip = false, unsigned worn = 0, const string& key = "") {
  Patch q = mk(ns, nt, mat, dens); for (int j = 0; j <= nt; j++) for (int i = 0; i <= ns; i++) q.p[j*(ns + 1) + i] = f((float)i/ns, (float)j/nt); q.flip = flip; q.worn = worn; knots(q); return S.add(q, key);
}
static int quad(Scene& S, v3 a, v3 b, v3 c, v3 d, int mat, float dens = 1.f, unsigned worn = 0, const string& key = "") {   // a b along s, a d along t; the normal is (b - a) x (d - a)
  return grid(S, 1, 1, mat, dens, [&](float u, float v) { return mix(mix(a, b, u), mix(d, c, u), v); }, false, worn, key);
}
struct Fr { v3 o, x, y, z; v3 at(float a, float b, float c) const { return o + x*a + y*b + z*c; } };   // a frame: x across, y along, z out
static Fr fr(v3 o, v3 y, v3 z) { Fr f; f.o = o; f.y = nrm(y); f.x = nrm(cross(f.y, z)); f.z = cross(f.x, f.y); return f; }
// a bar: the cross-section (x, z) swept along y from 0 to L; open or closed profile; k0, k1 scale the section at the ends
static int sweep(Scene& S, const Fr& f, const vector<pair<float, float>>& prof, float L, bool closed, int mat, float dens = 1.f, unsigned worn = 0, const string& key = "", float k0 = 1.f, float k1 = 1.f, int nt = 1) {
  vector<pair<float, float>> a = prof; if (closed) a.push_back(prof[0]); int ns = (int)a.size() - 1; Patch q = mk(ns, nt, mat, dens);
  for (int j = 0; j <= nt; j++) { float v = (float)j/nt, k = mixf(k0, k1, v); for (int i = 0; i <= ns; i++) q.p[j*(ns + 1) + i] = f.at(a[i].first*k, v*L, a[i].second*k); }
  q.worn = worn; q.wk.assign(ns + 1, 0); for (int i = 0; i <= ns; i++) { int m = (int)prof.size(); int p0 = closed ? (i - 1 + m) % m : i - 1, p1 = closed ? (i + 1) % m : i + 1, c = closed ? i % m : i; if (!closed && (i == 0 || i == ns)) continue;
    float ax = prof[c].first - prof[p0].first, ay = prof[c].second - prof[p0].second, bx = prof[p1].first - prof[c].first, by = prof[p1].second - prof[c].second; if (fabsf(ax*by - ay*bx) > .2f*hypotf(ax, ay)*hypotf(bx, by) && ax*by - ay*bx < 0) q.wk[i] = 1; }
  knots(q); return S.add(q, key);
}
static int poly(Scene& S, const vector<v3>& v, int mat, float dens = 1.f, unsigned worn = 0, const string& key = "") {   // a flat convex shape as a patch of quads (v goes round it); the texture is flat
  int n = (int)v.size(), nt = (n - 1)/2; v3 X = nrm(v[1] - v[0]), N = {0, 0, 0}; for (int i = 1; i + 1 < n; i++) N = N + cross(v[i] - v[0], v[i + 1] - v[0]); N = nrm(N); v3 Y = cross(N, X); float x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
  for (auto& p : v) { float a = dot(p - v[0], X), b = dot(p - v[0], Y); x0 = min(x0, a); x1 = max(x1, a); y0 = min(y0, b); y1 = max(y1, b); }
  (void)nt; Patch q = mk(1, 1, mat, dens); v3 o = v[0]; q.p = {o + X*x0 + Y*y0, o + X*x1 + Y*y0, o + X*x0 + Y*y1, o + X*x1 + Y*y1}; q.worn = worn; knots(q); q.rs = 1.f;   // rs = 1: drawn as the fan below, the grid only carries the texture
  int id = S.add(q, key); extern map<pair<Scene*, int>, vector<v3>> FAN; FAN[{&S, id}] = v; return id;
}
map<pair<Scene*, int>, vector<v3>> FAN;
static void box(Scene& S, const Fr& f, float w, float L, float d, float ch, int mat, float dens = 1.f, int skip = 0, const string& key = "") {   // a bar w wide (x), L long (y), d thick (z from 0 to d) with bevelled long edges; skip: 1 the back, 2 start cap, 4 end cap
  float a = w*.5f; string k = key;
  if (skip & 1) sweep(S, f, {{-a, 0}, {-a, d - ch}, {-a + ch, d}, {a - ch, d}, {a, d - ch}, {a, 0}}, L, false, mat, dens, 12, k);
  else sweep(S, f, {{-a + ch, 0}, {-a, ch}, {-a, d - ch}, {-a + ch, d}, {a - ch, d}, {a, d - ch}, {a, ch}, {a - ch, 0}}, L, true, mat, dens, 12, k);
  auto cap = [&](float y, bool up) { vector<v3> v = (skip & 1) ? vector<v3>{f.at(-a, y, 0), f.at(a, y, 0), f.at(a, y, d - ch), f.at(a - ch, y, d), f.at(-a + ch, y, d), f.at(-a, y, d - ch)} : vector<v3>{f.at(-a + ch, y, 0), f.at(a - ch, y, 0), f.at(a, y, ch), f.at(a, y, d - ch), f.at(a - ch, y, d), f.at(-a + ch, y, d), f.at(-a, y, d - ch), f.at(-a, y, ch)}; if (up) reverse(v.begin(), v.end()); poly(S, v, mat, dens, 15, k.empty() ? k : k + (up ? "u" : "d")); };
  if (!(skip & 2)) cap(0, false); if (!(skip & 4)) cap(L, true);
}
static void rivet(Scene& S, v3 c, v3 n, float r, float h, int mat = IRON) {   // a low dome with six sides
  v3 y = fabsf(n.y) < .9f ? v3{0, 1, 0} : v3{1, 0, 0}; Fr f = fr(c, y, n);
  grid(S, 6, 1, mat, 1.f, [&](float u, float v) { float a = -u*6.28318f, k = v < .5f ? r : r*.45f; return f.at(cosf(a)*k, sinf(a)*k, v < .5f ? 0.f : h); }, true, 0, "rivet" + to_string(mat));
  vector<v3> t; for (int i = 0; i < 6; i++) { float a = i*1.0472f; t.push_back(f.at(cosf(a)*r*.45f, sinf(a)*r*.45f, h)); } if (dot(cross(t[1] - t[0], t[2] - t[0]), n) < 0) reverse(t.begin(), t.end()); poly(S, t, mat, 1.f, 0, "rivtop" + to_string(mat));
}
static void disc(Scene& S, const Fr& f, float R, float h, int n, int mat, float ch, const string& key = "") {   // a flat round plate with a bevel
  grid(S, n, 2, mat, 1.f, [&](float u, float v) { float a = u*6.28318f, k = v > .75f ? R - ch : R, z = v < .25f ? 0.f : v < .75f ? h - ch : h; return f.at(cosf(a)*k, sinf(a)*k, z); }, false, 8, key);
  vector<v3> t; for (int i = 0; i < n; i++) { float a = i*6.28318f/n; t.push_back(f.at(cosf(a)*(R - ch), sinf(a)*(R - ch), h)); } if (dot(cross(t[1] - t[0], t[2] - t[0]), f.z) < 0) reverse(t.begin(), t.end()); poly(S, t, mat, 1.f, 0, key.empty() ? key : key + "t");
}
// ---- ray casting ----
struct Bvh { struct N { v3 a, b; int l, r, s, n; }; vector<N> n; vector<Tri> t;
  int build(int s, int e) { N q; q.a = {1e9, 1e9, 1e9}; q.b = {-1e9, -1e9, -1e9}; for (int i = s; i < e; i++) for (v3 p : {t[i].a, t[i].b, t[i].c}) { q.a = {min(q.a.x, p.x), min(q.a.y, p.y), min(q.a.z, p.z)}; q.b = {max(q.b.x, p.x), max(q.b.y, p.y), max(q.b.z, p.z)}; }
    q.s = s; q.n = e - s; q.l = q.r = -1; int id = (int)n.size(); n.push_back(q); if (e - s <= 4) return id; v3 d = q.b - q.a; int ax = d.x > d.y && d.x > d.z ? 0 : d.y > d.z ? 1 : 2; auto key = [&](const Tri& k) { return ax == 0 ? k.a.x + k.b.x + k.c.x : ax == 1 ? k.a.y + k.b.y + k.c.y : k.a.z + k.b.z + k.c.z; };
    int m = (s + e)/2; nth_element(t.begin() + s, t.begin() + m, t.begin() + e, [&](const Tri& u, const Tri& v) { return key(u) < key(v); }); int l = build(s, m), r = build(m, e); n[id].l = l; n[id].r = r; n[id].n = 0; return id; }
  float hit(v3 o, v3 d, float mx, int* id = 0) const { if (n.empty()) return mx; v3 iv = {1.f/(d.x == 0 ? 1e-9f : d.x), 1.f/(d.y == 0 ? 1e-9f : d.y), 1.f/(d.z == 0 ? 1e-9f : d.z)}; int st[64], sp = 0; st[sp++] = 0;
    while (sp) { const N& q = n[st[--sp]]; float ax = (q.a.x - o.x)*iv.x, bx = (q.b.x - o.x)*iv.x, ay = (q.a.y - o.y)*iv.y, by = (q.b.y - o.y)*iv.y, az = (q.a.z - o.z)*iv.z, bz = (q.b.z - o.z)*iv.z; float lo = max(max(min(ax, bx), min(ay, by)), max(min(az, bz), 0.f)), hi = min(min(max(ax, bx), max(ay, by)), min(max(az, bz), mx)); if (lo > hi) continue;
      if (q.n) { for (int i = q.s; i < q.s + q.n; i++) { v3 e1 = t[i].b - t[i].a, e2 = t[i].c - t[i].a, p = cross(d, e2); float det = dot(e1, p); if (fabsf(det) < 1e-12f) continue; float inv = 1.f/det; v3 s = o - t[i].a; float u = dot(s, p)*inv; if (u < 0 || u > 1) continue; v3 k = cross(s, e1); float v = dot(d, k)*inv; if (v < 0 || u + v > 1) continue; float z = dot(e2, k)*inv; if (z > 1e-5f && z < mx) { mx = z; if (id) *id = i; } } }
      else { st[sp++] = q.l; st[sp++] = q.r; } }
    return mx; } };
static void par(int n, function<void(int)> f) { atomic<int> k{0}; vector<thread> th; for (int i = 0; i < 4; i++) th.emplace_back([&] { for (int j; (j = k++) < n;) f(j); }); for (auto& t : th) t.join(); }
// ---- the texture: charts packed into a square, painted, baked ----
struct Img { int w; vector<v3> c; vector<char> on; };
static bool pack(Scene& S, float scale, int pad) {
  vector<int> o; for (size_t i = 0; i < S.C.size(); i++) { Chart& c = S.C[i]; float k = scale*c.dens; int a = max(2, (int)ceilf(c.w*k)), b = max(2, (int)ceilf(c.h*k)); c.rot = b > a; c.pw = c.rot ? b : a; c.ph = c.rot ? a : b; if (c.pw + pad*2 > S.TW) { c.pw = S.TW - pad*2; } o.push_back((int)i); }
  sort(o.begin(), o.end(), [&](int a, int b) { return S.C[a].ph != S.C[b].ph ? S.C[a].ph > S.C[b].ph : S.C[a].pw > S.C[b].pw; });
  struct Sh { int x, y, h; }; vector<Sh> sh; int top = 0;
  for (int i : o) { Chart& c = S.C[i]; int w = c.pw + pad*2, h = c.ph + pad*2; int best = -1; for (size_t k = 0; k < sh.size(); k++) if (sh[k].h >= h && sh[k].x + w <= S.TW && (best < 0 || sh[k].h < sh[best].h)) best = (int)k; if (best < 0) { if (top + h > S.TW) return false; sh.push_back({0, top, h}); top += h; best = (int)sh.size() - 1; } c.x = sh[best].x + pad; c.y = sh[best].y + pad; sh[best].x += w; }
  return true;
}
static void patchTris(Scene& S, int i, vector<Tri>& T) { Patch& q = S.P[i]; if (q.rs == 1.f) { auto& v = FAN[{&S, i}]; for (size_t k = 1; k + 1 < v.size(); k++) T.push_back({v[0], v[k], v[k + 1]}); return; }
  int W = q.ns + 1; for (int j = 0; j < q.nt; j++) for (int k = 0; k < q.ns; k++) { if (!q.hole.empty() && q.hole[j*q.ns + k]) continue; v3 a = q.p[j*W + k], b = q.p[j*W + k + 1], c = q.p[(j + 1)*W + k + 1], d = q.p[(j + 1)*W + k]; if (q.flip) swap(b, d); if (len(cross(b - a, c - a)) > 1e-9f) T.push_back({a, b, c}); if (len(cross(c - a, d - a)) > 1e-9f) T.push_back({a, c, d}); } }
static Img bake(Scene& S) {
  float lo = 20, hi = 4000; for (int i = 0; i < 24; i++) { float m = (lo + hi)*.5f; if (pack(S, m, 3)) lo = m; else hi = m; } pack(S, lo, 3); fprintf(stderr, "%s: %zu charts, %.0f texels per metre\n", S.name.c_str(), S.C.size(), lo);
  vector<Bvh> BN(8); for (size_t i = 0; i < S.P.size(); i++) patchTris(S, (int)i, BN[S.P[i].node & 7].t); for (Bvh& b : BN) if (!b.t.empty()) b.build(0, (int)b.t.size());   // the models of one file do not shade each other
  Img I; I.w = S.TW; I.c.assign(S.TW*S.TW, {0, 0, 0}); I.on.assign(S.TW*S.TW, 0);
  static const int NR = 64; static v3 dir[NR]; for (int k = 0; k < NR; k++) { float u = (k + .5f)/NR, a = k*2.399963f, r = sqrtf(u); dir[k] = {r*cosf(a), r*sinf(a), sqrtf(1.f - u)}; }
  const v3 LB = nrm({.22f, .9f, .0f});
  par((int)S.C.size(), [&](int ci) { const Chart& c = S.C[ci]; const Patch& q = S.P[c.patch]; const Bvh& B = BN[q.node & 7]; Mat M = mats(q.mat); float W = q.ks.back(), L = q.kt.back(); int w = c.rot ? c.ph : c.pw, h = c.rot ? c.pw : c.ph, GW = q.ns + 1;
    auto pos = [&](float s, float t, v3& P, v3& ds, v3& dt) { int i = 0, j = 0; while (i < q.ns - 1 && s > q.ks[i + 1]) i++; while (j < q.nt - 1 && t > q.kt[j + 1]) j++; float u = (s - q.ks[i])/(q.ks[i + 1] - q.ks[i]), v = (t - q.kt[j])/(q.kt[j + 1] - q.kt[j]); u = cl(u); v = cl(v); v3 a = q.p[j*GW + i], b = q.p[j*GW + i + 1], e = q.p[(j + 1)*GW + i + 1], d = q.p[(j + 1)*GW + i]; if (u >= v) { P = a + (b - a)*u + (e - b)*v; ds = nrm(b - a); dt = nrm(e - b); } else { P = a + (d - a)*v + (e - d)*u; ds = nrm(e - d); dt = nrm(d - a); } if (len(cross(ds, dt)) < 1e-4f) { ds = nrm(mix(b - a, e - d, v)); dt = nrm(mix(d - a, e - b, u)); } };   // on the triangles that are drawn (a cell is split from a to e)
    auto ctx = [&](float s, float t, Ctx& x) { x.s = s; x.t = t; x.W = W; x.L = L; x.sd = q.sd; float e = 1e9; if (q.worn & 1) e = min(e, s); if (q.worn & 2) e = min(e, W - s); if (q.worn & 4) e = min(e, t); if (q.worn & 8) e = min(e, L - t); for (size_t k = 0; k < q.wk.size(); k++) if (q.wk[k]) e = min(e, fabsf(s - q.ks[k])); x.e = e; };
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { float s = (x + .5f)/w*W, t = (y + .5f)/h*L; Ctx k; ctx(s, t, k); v3 ds, dt; pos(s, t, k.P, ds, dt); v3 N = nrm(cross(ds, dt)); if (q.flip) N = N*-1.f; k.N = N; v3 col; float h0; M(k, col, h0);
      if (!q.glow) { float e = .0022f, ha, hb; v3 dm; Ctx k2 = k; k2.s = min(s + e, W); k2.P = k.P + ds*e; M(k2, dm, ha); k2 = k; k2.t = min(t + e, L); k2.P = k.P + dt*e; M(k2, dm, hb); v3 nb = nrm(N - ds*((ha - h0)/e) - dt*((hb - h0)/e)); float sh = 1.f + 1.15f*dot(nb - N, LB); v3 F = nrm({0.f, .25f, 1.f}); sh += .25f*(dot(nb, F*(N.z < 0 ? -1.f : 1.f)) - dot(N, F*(N.z < 0 ? -1.f : 1.f))); col = col*cl(sh, .45f, 1.6f);
        float ao = 0.f; int nr = 0; v3 X = nrm(fabsf(N.x) > .8f ? cross(N, v3{0, 1, 0}) : cross(N, v3{1, 0, 0})), Y = cross(N, X), O = k.P + N*.0015f; int rs = (x*7 + y*13) & 15; float ca = cosf(rs*.3927f), sa = sinf(rs*.3927f), MX = .55f;
        for (int r = 0; r < NR; r += 1) { float a = dir[r].x*ca - dir[r].y*sa, b = dir[r].x*sa + dir[r].y*ca; v3 d = X*a + Y*b + N*dir[r].z; float mx = MX; if (d.y < 0) { float g = (O.y - S.ground)/-d.y; if (g < mx) mx = max(g, 1e-4f); } float z = B.hit(O, d, mx); ao += sqrtf(z/MX); nr++; }
        ao /= nr; float A = mixf(.34f, 1.f, sst(0.f, .92f, ao)); if (S.post) S.post(k, q.mat, col); col = col*mix(v3{A*.98f, A*.96f, A*.95f}, {A, A, A}, A); }
      int px = c.rot ? c.x + y : c.x + x, py = c.rot ? c.y + x : c.y + y; I.c[py*I.w + px] = {cl(col.x), cl(col.y), cl(col.z)}; I.on[py*I.w + px] = 1; } });
  for (int pass = 0; pass < 24; pass++) { vector<char> on = I.on; bool any = false;   // the gaps between the charts take the colour of their neighbours: no seams when the texture gets smaller
    for (int y = 0; y < I.w; y++) for (int x = 0; x < I.w; x++) if (!on[y*I.w + x]) { v3 s = {0, 0, 0}; int n = 0; for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) { int X = x + a, Y = y + b; if (X < 0 || Y < 0 || X >= I.w || Y >= I.w || !on[Y*I.w + X]) continue; s = s + I.c[Y*I.w + X]; n++; } if (n) { I.c[y*I.w + x] = s*(1.f/n); I.on[y*I.w + x] = 1; any = true; } } if (!any) break; }
  return I;
}
static void ppm(const string& f, const Img& I) { FILE* o = fopen(f.c_str(), "wb"); fprintf(o, "P6\n%d %d\n255\n", I.w, I.w); for (auto& c : I.c) { unsigned char b[3] = {(unsigned char)(c.x*255.f + .5f), (unsigned char)(c.y*255.f + .5f), (unsigned char)(c.z*255.f + .5f)}; fwrite(b, 1, 3, o); } fclose(o); }
static void uvOf(const Scene& S, const Patch& q, float s, float t, float& u, float& v) { const Chart& c = S.C[q.chart]; float a = s/q.ks.back(), b = t/q.kt.back(); if (c.rot) swap(a, b); u = (c.x + a*c.pw)/S.TW; v = (c.y + b*c.ph)/S.TW; }
// ---- glTF ----
struct Vt { float x, y, z, u, v; };
static void meshOf(Scene& S, int node, bool glow, vector<Vt>& V, vector<unsigned short>& I, v3 sc, bool mirror = false) {
  for (size_t i = 0; i < S.P.size(); i++) { const Patch& q = S.P[i]; if (q.node != node || q.glow != glow) continue; int b = (int)V.size(); float u, v; auto put = [&](v3 p) { V.push_back({p.x*sc.x*(mirror ? -1.f : 1.f), p.y*sc.y, p.z*sc.z, u, v}); }; auto tri = [&](int a, int c, int d) { if (mirror) swap(c, d); I.push_back((unsigned short)a); I.push_back((unsigned short)c); I.push_back((unsigned short)d); };
    if (q.rs == 1.f) { auto& f = FAN[{&S, (int)i}]; v3 X = q.p[1] - q.p[0], Y = q.p[2] - q.p[0]; float lx = len(X), ly = len(Y); X = X*(1.f/lx); Y = Y*(1.f/ly); for (auto& p : f) { uvOf(S, q, cl(dot(p - q.p[0], X)/lx)*q.ks.back(), cl(dot(p - q.p[0], Y)/ly)*q.kt.back(), u, v); put(p); } for (size_t k = 1; k + 1 < f.size(); k++) tri(b, b + (int)k, b + (int)k + 1); continue; }
    int W = q.ns + 1; for (int j = 0; j <= q.nt; j++) for (int k = 0; k <= q.ns; k++) { uvOf(S, q, q.ks[k], q.kt[j], u, v); put(q.p[j*W + k]); }
    for (int j = 0; j < q.nt; j++) for (int k = 0; k < q.ns; k++) { if (!q.hole.empty() && q.hole[j*q.ns + k]) continue; int a = b + j*W + k, c = a + 1, d = a + W + 1, e = a + W; if (q.flip) swap(c, e); v3 A = q.p[j*W + k], B = q.p[j*W + k + 1], C = q.p[(j + 1)*W + k + 1], D = q.p[(j + 1)*W + k]; if (len(cross(B - A, C - A)) > 1e-9f && len(cross(C - B, C - A)) > 1e-9f) tri(a, c, d); if (len(cross(C - A, D - A)) > 1e-9f) tri(a, d, e); } }
}
struct Nd { string name, child; float tx; int node; bool mirror; };   // a node at (tx, 0, 0) with a child at (-tx, 0, 0) that holds the mesh (tx = 0: one node)
static void glb(Scene& S, const string& f, const string& tex, const vector<Nd>& nd, v3 sc) {
  vector<unsigned char> bin; string acc, bv, me, no, roots; int na = 0, nb = 0, nm = 0, nn = 0; int tris = 0;
  auto view = [&](const void* p, size_t n, int tgt) { while (bin.size() & 3) bin.push_back(0); size_t o = bin.size(); bin.insert(bin.end(), (const unsigned char*)p, (const unsigned char*)p + n); char b[160]; snprintf(b, sizeof b, "%s{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":%d}", nb ? "," : "", o, n, tgt); bv += b; return nb++; };
  for (auto& q : nd) { string pr; for (int g = 0; g < 2; g++) { vector<Vt> V; vector<unsigned short> I; meshOf(S, q.node, g == 1, V, I, sc, q.mirror); if (I.empty()) continue; tris += (int)I.size()/3; v3 mn = {1e9, 1e9, 1e9}, mx = {-1e9, -1e9, -1e9}; vector<float> P, U; for (auto& v : V) { P.insert(P.end(), {v.x, v.y, v.z}); U.insert(U.end(), {v.u, v.v}); mn = {min(mn.x, v.x), min(mn.y, v.y), min(mn.z, v.z)}; mx = {max(mx.x, v.x), max(mx.y, v.y), max(mx.z, v.z)}; }
      int a = view(P.data(), P.size()*4, 34962), b = view(U.data(), U.size()*4, 34962), c = view(I.data(), I.size()*2, 34963); char s[700];
      snprintf(s, sizeof s, "%s{\"bufferView\":%d,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\",\"min\":[%.5f,%.5f,%.5f],\"max\":[%.5f,%.5f,%.5f]},{\"bufferView\":%d,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC2\",\"min\":[0,0],\"max\":[1,1]},{\"bufferView\":%d,\"componentType\":5123,\"count\":%zu,\"type\":\"SCALAR\"}", na ? "," : "", a, V.size(), mn.x, mn.y, mn.z, mx.x, mx.y, mx.z, b, V.size(), c, I.size()); acc += s;
      snprintf(s, sizeof s, "%s{\"attributes\":{\"POSITION\":%d,\"TEXCOORD_0\":%d},\"indices\":%d,\"material\":%d}", pr.empty() ? "" : ",", na, na + 1, na + 2, g); pr += s; na += 3; }
    me += (nm ? "," : "") + ("{\"primitives\":[" + pr + "]}"); char s[400]; if (q.tx != 0.f) { snprintf(s, sizeof s, "%s{\"name\":\"%s\",\"translation\":[%.6f,0,0],\"children\":[%d]},{\"name\":\"%s\",\"translation\":[%.6f,0,0],\"mesh\":%d}", nn ? "," : "", q.name.c_str(), q.tx, nn + 1, q.child.c_str(), -q.tx, nm); roots += (nn ? "," : "") + to_string(nn); nn += 2; } else { snprintf(s, sizeof s, "%s{\"name\":\"%s\",\"mesh\":%d}", nn ? "," : "", q.name.c_str(), nm); roots += (nn ? "," : "") + to_string(nn); nn++; } no += s; nm++; }
  while (bin.size() & 3) bin.push_back(0);
  string j = "{\"asset\":{\"version\":\"2.0\",\"generator\":\"tools/make_items.cpp\"},\"scene\":0,\"scenes\":[{\"nodes\":[" + roots + "]}],\"nodes\":[" + no + "],\"meshes\":[" + me + "],\"materials\":[{\"name\":\"item\",\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0},\"metallicFactor\":0,\"roughnessFactor\":0.9}},{\"name\":\"glow\",\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0},\"metallicFactor\":0,\"roughnessFactor\":1}}],\"textures\":[{\"source\":0,\"sampler\":0}],\"samplers\":[{\"magFilter\":9729,\"minFilter\":9987}],\"images\":[{\"uri\":\"../textures/" + tex + ".jpg\",\"name\":\"" + tex + "\"}],\"accessors\":[" + acc + "],\"bufferViews\":[" + bv + "],\"buffers\":[{\"byteLength\":" + to_string(bin.size()) + "}]}";
  while (j.size() & 3) j += ' '; FILE* o = fopen(f.c_str(), "wb"); uint32_t h[3] = {0x46546C67u, 2u, (uint32_t)(12 + 8 + j.size() + 8 + bin.size())}, c1[2] = {(uint32_t)j.size(), 0x4E4F534Au}, c2[2] = {(uint32_t)bin.size(), 0x004E4942u}; fwrite(h, 4, 3, o); fwrite(c1, 4, 2, o); fwrite(j.data(), 1, j.size(), o); fwrite(c2, 4, 2, o); fwrite(bin.data(), 1, bin.size(), o); fclose(o); fprintf(stderr, "%s: %d triangles, %u bytes\n", f.c_str(), tris, h[2]);
}
// ---- the icon: a small picture of the model (RGBA), a camera in front of it, a warm light from the left, a soft sky ----
struct RT { v3 p[3]; float u[3], v[3]; bool glow; const Img* I; };
static void icon(const string& f, const vector<RT>& R, float yaw, float pitch, int N, float fov = 22.f, bool check = false) {
  Bvh B; vector<int> id; for (auto& r : R) B.t.push_back({r.p[0], r.p[1], r.p[2]}); map<array<float, 9>, int> back; auto kk = [](const Tri& t) { return array<float, 9>{t.a.x, t.a.y, t.a.z, t.b.x, t.b.y, t.b.z, t.c.x, t.c.y, t.c.z}; }; for (size_t i = 0; i < R.size(); i++) back[kk(B.t[i])] = (int)i; B.build(0, (int)B.t.size()); id.resize(B.t.size()); for (size_t i = 0; i < B.t.size(); i++) id[i] = back[kk(B.t[i])];
  v3 mn = {1e9, 1e9, 1e9}, mx = {-1e9, -1e9, -1e9}; for (auto& t : B.t) for (v3 p : {t.a, t.b, t.c}) { mn = {min(mn.x, p.x), min(mn.y, p.y), min(mn.z, p.z)}; mx = {max(mx.x, p.x), max(mx.y, p.y), max(mx.z, p.z)}; } v3 c = (mn + mx)*.5f;
  v3 fw = {-sinf(yaw)*cosf(pitch), -sinf(pitch), -cosf(yaw)*cosf(pitch)}, rt = nrm(cross(fw, {0, 1, 0})), up = cross(rt, fw); float tn = tanf(fov*.00872665f);
  float D = 1.f; for (int it = 0; it < 40; it++) { float m = 0; for (auto& t : B.t) for (v3 p : {t.a, t.b, t.c}) { v3 q = p - (c - fw*D); float z = dot(q, fw); m = max(m, max(fabsf(dot(q, rt)), fabsf(dot(q, up)))/max(z, .01f)/tn); } D *= mixf(1.f, m/.965f, .8f); }
  v3 lo = {1e9, 0, 0}, E = c - fw*D; { float x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9; for (auto& t : B.t) for (v3 p : {t.a, t.b, t.c}) { v3 q = p - E; float z = dot(q, fw), a = dot(q, rt)/z, b = dot(q, up)/z; x0 = min(x0, a); x1 = max(x1, a); y0 = min(y0, b); y1 = max(y1, b); } E = E + rt*((x0 + x1)*.5f*D) + up*((y0 + y1)*.5f*D); } (void)lo;
  vector<unsigned char> O(N*N*4); v3 L = nrm(rt*-.55f + up*.75f - fw*.75f); const int SS = 4;
  par(N, [&](int y) { for (int x = 0; x < N; x++) { v3 s = {0, 0, 0}; float a = 0; for (int k = 0; k < SS*SS; k++) { float px = ((x + (k % SS + .5f)/SS)/N*2.f - 1.f)*tn, py = (1.f - (y + (k/SS + .5f)/SS)/N*2.f)*tn; v3 d = nrm(fw + rt*px + up*py); int h = -1; float z = B.hit(E, d, 99.f, &h); if (h < 0) continue; const RT& r = R[id[h]]; v3 P = E + d*z, e1 = r.p[1] - r.p[0], e2 = r.p[2] - r.p[0], n = cross(e1, e2); float ar = dot(n, n); v3 q = P - r.p[0]; float w1 = dot(cross(q, e2), n)/ar, w2 = dot(cross(e1, q), n)/ar, U = r.u[0] + (r.u[1] - r.u[0])*w1 + (r.u[2] - r.u[0])*w2, V = r.v[0] + (r.v[1] - r.v[0])*w1 + (r.v[2] - r.v[0])*w2; n = nrm(n); bool bk = dot(n, d) > 0; if (bk) n = n*-1.f;
        int tx = (int)cl(U*r.I->w, 0, r.I->w - 1.f), ty = (int)cl(V*r.I->w, 0, r.I->w - 1.f); v3 C = r.I->c[ty*r.I->w + tx]; if (check && bk) C = {1, 0, 1}; float df = max(dot(n, L), 0.f), sh = 1.f; if (df > 0 && B.hit(P + n*.002f, L, 9.f) < 9.f) sh = .25f; v3 li = v3{1.12f, 1.05f, .94f}*(df*sh*1.05f) + mix(v3{.34f, .32f, .31f}, v3{.62f, .68f, .76f}, n.y*.5f + .5f); if (r.glow) li = {1.15f, 1.15f, 1.15f}; s = s + v3{cl(C.x*li.x), cl(C.y*li.y), cl(C.z*li.z)}; a += 1; }
      unsigned char* o = &O[(y*N + x)*4]; if (a > 0) { s = s*(1.f/a); o[0] = (unsigned char)(s.x*255.f + .5f); o[1] = (unsigned char)(s.y*255.f + .5f); o[2] = (unsigned char)(s.z*255.f + .5f); } o[3] = (unsigned char)(a/(SS*SS)*255.f + .5f); } });
  FILE* o = fopen(f.c_str(), "wb"); fprintf(o, "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", N, N); fwrite(O.data(), 1, O.size(), o); fclose(o);
}
static void rts(Scene& S, int node, const Img& I, vector<RT>& R, float dx = 0.f, bool mirror = false) { for (int g = 0; g < 2; g++) { vector<Vt> V; vector<unsigned short> X; meshOf(S, node, g == 1, V, X, {1, 1, 1}, mirror); for (size_t i = 0; i + 2 < X.size(); i += 3) { RT r; for (int k = 0; k < 3; k++) { const Vt& v = V[X[i + k]]; r.p[k] = {v.x + dx, v.y, v.z}; r.u[k] = v.u; r.v[k] = v.v; } r.glow = g == 1; r.I = &I; R.push_back(r); } } }
#include "make_items_models.h"
int main(int ac, char** av) { string o = ac > 1 ? av[1] : "."; string only = ac > 2 ? av[2] : ""; build(o + "/", only); return 0; }
