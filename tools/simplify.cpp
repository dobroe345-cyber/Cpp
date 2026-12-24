// Triangle mesh simplifier for tools/make_monuments.py: half-edge collapse with quadric error metrics.
// A vertex only ever moves onto one of its neighbours, so no new positions or texture coordinates are invented:
// the result is a list of triangles that point into the original vertex array.
//
//   int simplify(const float* V /* nv x (x y z u v) */, int nv, const int* T, int nt,
//                int target, float maxErr /* metres */, int* out /* room for nt x 3 */)  -> triangles written
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <queue>
#include <unordered_map>
#include <vector>

namespace {

struct V3 {
    double x, y, z;
    V3 operator-(const V3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator+(const V3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator*(double s) const { return {x * s, y * s, z * s}; }
};
double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double len(const V3& a) { return std::sqrt(dot(a, a)); }

struct Q {
    double a[10] = {0};
    double w = 0;
    void plane(const V3& n, double d, double wt) {
        double p[4] = {n.x, n.y, n.z, d};
        int k = 0;
        for (int i = 0; i < 4; i++)
            for (int j = i; j < 4; j++) a[k++] += wt * p[i] * p[j];
        w += wt;
    }
    void add(const Q& o) {
        for (int i = 0; i < 10; i++) a[i] += o.a[i];
        w += o.w;
    }
    double at(const V3& v) const {
        double p[4] = {v.x, v.y, v.z, 1.0};
        double s = 0;
        int k = 0;
        for (int i = 0; i < 4; i++)
            for (int j = i; j < 4; j++) s += (i == j ? 1.0 : 2.0) * a[k++] * p[i] * p[j];
        return s;
    }
};

struct Tri {
    int p[3];  // position ids
    int w[3];  // wedge ids (position + texture coordinate)
    bool dead;
};

struct Item {
    double cost;
    int a, b, va, vb;
    bool operator<(const Item& o) const { return cost > o.cost; }
};

}  // namespace

extern "C" int simplify(const float* V, int nv, const int* T, int nt, int target, float maxErr, int* out) {
    // weld positions, then wedges (position, uv)
    std::vector<V3> P;
    std::vector<int> wedgeVert, wedgePos;
    std::vector<double> wu, wv;
    std::vector<int> vw(nv), vp(nv);
    {
        std::map<std::array<long long, 3>, int> pm;
        std::map<std::array<long long, 3>, int> wm;
        for (int i = 0; i < nv; i++) {
            const float* s = V + i * 5;
            std::array<long long, 3> pk = {llround(s[0] * 2000.0), llround(s[1] * 2000.0), llround(s[2] * 2000.0)};
            auto it = pm.find(pk);
            int pid;
            if (it == pm.end()) {
                pid = (int)P.size();
                pm[pk] = pid;
                P.push_back({s[0], s[1], s[2]});
            } else
                pid = it->second;
            std::array<long long, 3> wk = {pid, llround(s[3] * 4096.0), llround(s[4] * 4096.0)};
            auto jt = wm.find(wk);
            int wid;
            if (jt == wm.end()) {
                wid = (int)wedgeVert.size();
                wm[wk] = wid;
                wedgeVert.push_back(i);
                wedgePos.push_back(pid);
                wu.push_back(s[3]);
                wv.push_back(s[4]);
            } else
                wid = jt->second;
            vp[i] = pid;
            vw[i] = wid;
        }
    }
    int np = (int)P.size();
    std::vector<Tri> tris;
    tris.reserve(nt);
    std::vector<std::vector<int>> adj(np);
    for (int t = 0; t < nt; t++) {
        Tri tr;
        for (int k = 0; k < 3; k++) {
            int v = T[t * 3 + k];
            tr.p[k] = vp[v];
            tr.w[k] = vw[v];
        }
        if (tr.p[0] == tr.p[1] || tr.p[1] == tr.p[2] || tr.p[2] == tr.p[0]) continue;
        tr.dead = false;
        for (int k = 0; k < 3; k++) adj[tr.p[k]].push_back((int)tris.size());
        tris.push_back(tr);
    }
    // quadrics
    std::vector<Q> q(np);
    std::vector<char> border(np, 0);
    std::unordered_map<uint64_t, std::vector<int>> edges;
    auto ekey = [](int a, int b) { return ((uint64_t)std::min(a, b) << 32) | (uint32_t)std::max(a, b); };
    for (int t = 0; t < (int)tris.size(); t++) {
        Tri& tr = tris[t];
        V3 n = cross(P[tr.p[1]] - P[tr.p[0]], P[tr.p[2]] - P[tr.p[0]]);
        double l = len(n);
        if (l > 1e-12) {
            V3 u = n * (1.0 / l);
            double d = -dot(u, P[tr.p[0]]);
            for (int k = 0; k < 3; k++) q[tr.p[k]].plane(u, d, l * 0.5);
        }
        for (int k = 0; k < 3; k++) edges[ekey(tr.p[k], tr.p[(k + 1) % 3])].push_back(t);
    }
    for (auto& e : edges) {
        int a = (int)(e.first >> 32), b = (int)(uint32_t)e.first;
        bool isBorder = e.second.size() == 1;
        bool seam = false;
        if (e.second.size() == 2) {
            const Tri &t0 = tris[e.second[0]], &t1 = tris[e.second[1]];
            for (int end : {a, b}) {
                int w0 = -1, w1 = -1;
                for (int k = 0; k < 3; k++) {
                    if (t0.p[k] == end) w0 = t0.w[k];
                    if (t1.p[k] == end) w1 = t1.w[k];
                }
                if (w0 != w1) seam = true;
            }
        }
        if (isBorder) border[a] = border[b] = 1;
        if (!isBorder && !seam) continue;
        V3 ed = P[b] - P[a];
        double el = len(ed);
        if (el < 1e-9) continue;
        for (int t : e.second) {
            const Tri& tr = tris[t];
            V3 n = cross(P[tr.p[1]] - P[tr.p[0]], P[tr.p[2]] - P[tr.p[0]]);
            V3 pn = cross(ed, n);
            double l = len(pn);
            if (l < 1e-12) continue;
            V3 u = pn * (1.0 / l);
            double d = -dot(u, P[a]);
            double wt = el * el * (isBorder ? 4.0 : 0.5);
            q[a].plane(u, d, wt);
            q[b].plane(u, d, wt);
        }
    }

    std::vector<int> ver(np, 0);
    std::vector<char> gone(np, 0);
    std::priority_queue<Item> pq;
    auto cost = [&](int a, int b) {
        Q s = q[a];
        s.add(q[b]);
        double v = s.at(P[b]);
        return std::sqrt(std::fabs(v) / std::max(s.w, 1e-12));
    };
    auto push = [&](int a, int b) {
        double c = cost(a, b);
        if (c <= maxErr) pq.push({c, a, b, ver[a], ver[b]});
    };
    for (auto& e : edges) {
        int a = (int)(e.first >> 32), b = (int)(uint32_t)e.first;
        push(a, b);
        push(b, a);
    }

    int live = (int)tris.size();
    const double uvTol = 0.12;
    std::vector<int> shared, na, nb;
    while (!pq.empty() && live > target) {
        Item it = pq.top();
        pq.pop();
        int a = it.a, b = it.b;
        if (gone[a] || gone[b] || ver[a] != it.va || ver[b] != it.vb) continue;
        shared.clear();
        na.clear();
        nb.clear();
        for (int t : adj[a]) {
            if (tris[t].dead) continue;
            bool hasB = false;
            for (int k = 0; k < 3; k++) {
                if (tris[t].p[k] == b) hasB = true;
                if (tris[t].p[k] != a) na.push_back(tris[t].p[k]);
            }
            if (hasB) shared.push_back(t);
        }
        if (shared.empty()) continue;
        for (int t : adj[b]) {
            if (tris[t].dead) continue;
            for (int k = 0; k < 3; k++)
                if (tris[t].p[k] != b) nb.push_back(tris[t].p[k]);
        }
        if (border[a] && !(border[b] && shared.size() == 1)) continue;
        std::sort(na.begin(), na.end());
        na.erase(std::unique(na.begin(), na.end()), na.end());
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
        bool ok = true;
        {
            std::vector<int> common;
            std::set_intersection(na.begin(), na.end(), nb.begin(), nb.end(), std::back_inserter(common));
            for (int c : common) {
                bool found = false;
                for (int t : shared)
                    for (int k = 0; k < 3; k++)
                        if (tris[t].p[k] == c) found = true;
                if (!found) ok = false;
            }
        }
        if (!ok) continue;
        // a-wedge -> b-wedge, taken from the triangles that contain the edge
        std::map<int, int> wmap;
        for (int t : shared) {
            int wa = -1, wb = -1;
            for (int k = 0; k < 3; k++) {
                if (tris[t].p[k] == a) wa = tris[t].w[k];
                if (tris[t].p[k] == b) wb = tris[t].w[k];
            }
            wmap[wa] = wb;
        }
        for (int t : adj[a]) {
            if (tris[t].dead) continue;
            Tri& tr = tris[t];
            bool hasB = tr.p[0] == b || tr.p[1] == b || tr.p[2] == b;
            if (hasB) continue;
            int ka = tr.p[0] == a ? 0 : tr.p[1] == a ? 1 : 2;
            auto m = wmap.find(tr.w[ka]);
            if (m == wmap.end()) {
                ok = false;
                break;
            }
            V3 p0 = P[tr.p[0]], p1 = P[tr.p[1]], p2 = P[tr.p[2]];
            V3 n0 = cross(p1 - p0, p2 - p0);
            V3 r[3] = {p0, p1, p2};
            r[ka] = P[b];
            V3 n1 = cross(r[1] - r[0], r[2] - r[0]);
            double l0 = len(n0), l1 = len(n1);
            if (l1 < 1e-10 || dot(n0, n1) < 0.25 * l0 * l1) {
                ok = false;
                break;
            }
            // texture swim: what the old triangle's mapping says about the new point against the wedge we keep
            V3 e1 = p1 - p0, e2 = p2 - p0, d = P[b] - p0;
            double g11 = dot(e1, e1), g12 = dot(e1, e2), g22 = dot(e2, e2);
            double det = g11 * g22 - g12 * g12;
            if (det <= 1e-12 * g11 * g22) continue;
            double r1 = dot(d, e1), r2 = dot(d, e2);
            double s = (g22 * r1 - g12 * r2) / det, u = (g11 * r2 - g12 * r1) / det;
            double pu = wu[tr.w[0]] + s * (wu[tr.w[1]] - wu[tr.w[0]]) + u * (wu[tr.w[2]] - wu[tr.w[0]]);
            double pv = wv[tr.w[0]] + s * (wv[tr.w[1]] - wv[tr.w[0]]) + u * (wv[tr.w[2]] - wv[tr.w[0]]);
            if (std::fabs(pu - wu[m->second]) > uvTol || std::fabs(pv - wv[m->second]) > uvTol) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        // collapse a -> b
        for (int t : adj[a]) {
            if (tris[t].dead) continue;
            Tri& tr = tris[t];
            bool hasB = tr.p[0] == b || tr.p[1] == b || tr.p[2] == b;
            if (hasB) {
                tr.dead = true;
                live--;
                continue;
            }
            int ka = tr.p[0] == a ? 0 : tr.p[1] == a ? 1 : 2;
            tr.p[ka] = b;
            tr.w[ka] = wmap[tr.w[ka]];
            adj[b].push_back(t);
        }
        gone[a] = 1;
        adj[a].clear();
        q[b].add(q[a]);
        border[b] |= border[a];
        ver[b]++;
        std::vector<int> nbr;
        int m = 0;
        for (int t : adj[b]) {
            if (tris[t].dead) continue;
            adj[b][m++] = t;
            for (int k = 0; k < 3; k++)
                if (tris[t].p[k] != b) nbr.push_back(tris[t].p[k]);
        }
        adj[b].resize(m);
        std::sort(nbr.begin(), nbr.end());
        nbr.erase(std::unique(nbr.begin(), nbr.end()), nbr.end());
        for (int c : nbr) {
            push(b, c);
            push(c, b);
        }
    }

    int n = 0;
    for (const Tri& tr : tris) {
        if (tr.dead) continue;
        for (int k = 0; k < 3; k++) out[n * 3 + k] = wedgeVert[tr.w[k]];
        n++;
    }
    return n;
}
