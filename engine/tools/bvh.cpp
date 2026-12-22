// Search trees for the rays: one 8-wide compressed tree per mesh (tinybvh, MIT, Jacco Bikker) and a 2-wide one over the instances.
// bvh <folder>, called by pack.ts. Reads verts.bin (32 bytes each, place first), tris.bin (u32 x4: corners, material), meshes.bin (u32 x2: first triangle, how many),
// place.bin (16 words: rows of the matrix f32 x12, mesh, x, tint, name), mats.bin (32 words, the second is the flags).
// Writes nodes.bin, btris.bin, tlas.bin, inst.bin and meshat.bin (node, triangle, low and high corner of every mesh) as engine/wgsl/rays.wgsl wants them.
#define ENABLE_THREADED_BUILDS
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
using namespace tinybvh; using std::vector; using std::string;
struct V { float p[3]; uint32_t n; float uv[2]; uint32_t c, x; };
struct T { uint32_t a, b, c, m; };
struct M { uint32_t first, count; };
struct P { float m[12]; uint32_t mesh, x, tint, name; };
struct G { float inv[12], m[12]; uint32_t node, tri, x, tint, name, pad[3]; };                       // 128 bytes
template <class X> static vector<X> load(const string& f) { FILE* h = fopen(f.c_str(), "rb"); if (!h) { fprintf(stderr, "no %s\n", f.c_str()); exit(2); } fseek(h, 0, SEEK_END); long n = ftell(h); rewind(h); vector<X> v(n / sizeof(X)); if (n && fread(v.data(), 1, n, h) != (size_t)n) exit(3); fclose(h); return v; }
static void save(const string& f, const void* p, size_t n) { FILE* h = fopen(f.c_str(), "wb"); if (!h || fwrite(p, 1, n, h) != n) exit(4); fclose(h); }
struct Box { float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
  void add(const float* p) { for (int i = 0; i < 3; i++) lo[i] = std::min(lo[i], p[i]), hi[i] = std::max(hi[i], p[i]); }
  void add(const Box& b) { for (int i = 0; i < 3; i++) lo[i] = std::min(lo[i], b.lo[i]), hi[i] = std::max(hi[i], b.hi[i]); }
  float area() const { float x = hi[0] - lo[0], y = hi[1] - lo[1], z = hi[2] - lo[2]; return x < 0 ? 0 : x * y + y * z + z * x; } };
static vector<float> tl; static vector<Box> ib;
static uint32_t top(vector<uint32_t>& ids, int a, int b, Box& out) {      // returns the word that names this node
  for (int i = a; i < b; i++) out.add(ib[ids[i]]);
  if (b - a == 1) return 0x80000000u | ids[a];
  float best = 1e38f; int bx = 0, bs = a + (b - a) / 2; vector<float> right(b - a);
  auto by = [&](int ax) { std::sort(ids.begin() + a, ids.begin() + b, [&](uint32_t p, uint32_t q) { return ib[p].lo[ax] + ib[p].hi[ax] < ib[q].lo[ax] + ib[q].hi[ax]; }); };
  for (int ax = 0; ax < 3; ax++) {
    by(ax);
    Box r; for (int i = b - 1; i > a; i--) { r.add(ib[ids[i]]); right[i - a] = r.area() * (b - i); }
    Box l; for (int i = a; i < b - 1; i++) { l.add(ib[ids[i]]); float c = l.area() * (i - a + 1) + right[i - a + 1]; if (c < best) best = c, bx = ax, bs = i + 1; }
  }
  by(bx);
  size_t n = tl.size() / 16; tl.resize(tl.size() + 16);
  Box l, r; uint32_t li = top(ids, a, bs, l), ri = top(ids, bs, b, r);
  float* d = &tl[n * 16]; memcpy(d, l.lo, 12); memcpy(d + 3, &li, 4); memcpy(d + 4, l.hi, 12); memcpy(d + 7, &ri, 4); memcpy(d + 8, r.lo, 12); d[11] = 0; memcpy(d + 12, r.hi, 12); d[15] = 0;
  return (uint32_t)n;
}
static float num(const char* k, float d) { const char* v = getenv(k); return v ? (float)atof(v) : d; }
int main(int argc, char** argv) {
  const int BINS = (int)num("SF_BINS", 32); const float OVERLAP = num("SF_OVERLAP", 1e-6f), COST = num("SF_COST", 1); const bool CUT = num("SF_CUT", 1) > 0, SKIP = num("SF_SKIP", 1) > 0; const int BETTER = (int)num("SF_BETTER", 25);
  if (argc < 2) return 2;
  const string d = string(argv[1]) + "/"; const uint32_t split = argc > 2 ? atoi(argv[2]) : 3000000;   // bigger meshes are built without splitting triangles
  auto verts = load<V>(d + "verts.bin"); auto tris = load<T>(d + "tris.bin"); auto meshes = load<M>(d + "meshes.bin"); auto place = load<P>(d + "place.bin"); auto mats = load<uint32_t>(d + "mats.bin");
  FILE* fn = fopen((d + "nodes.bin").c_str(), "wb"); FILE* ft = fopen((d + "btris.bin").c_str(), "wb"); if (!fn || !ft) return 4;
  vector<uint32_t> nodeAt(meshes.size()), triAt(meshes.size()); size_t nn = 0, nt = 0; vector<Box> mb(meshes.size());
  std::vector<uint32_t> whole; if (FILE* fw = fopen((d + "whole.bin").c_str(), "rb")) { fclose(fw); whole = load<uint32_t>(d + "whole.bin"); }      // meshes that bend: their boxes are worked out anew from whole triangles, so none may be cut in two
  const auto t0 = std::chrono::steady_clock::now(); auto sec = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  for (size_t k = 0; k < meshes.size(); k++) {
    const M& m = meshes[k];
    const uint32_t count = std::max(m.count, 4u);          // the tree wants a few triangles: tiny meshes are filled up with points
    bvhvec4* v = (bvhvec4*)malloc64((size_t)count * 48);
    for (uint32_t i = 0; i < count; i++) { const T& t = tris[m.first + std::min(i, m.count - 1)]; const uint32_t c[3] = {t.a, t.b, t.c}; for (int j = 0; j < 3; j++) { const V& q = verts[c[i < m.count ? j : 0]]; v[(size_t)i * 3 + j] = bvhvec4(q.p[0], q.p[1], q.p[2], 0); if (i < m.count) mb[k].add(q.p); } }
    // how finely it looks for places to cut, from how much overlap on (as a share of the whole box) a triangle may be cut in two, and what a step costs beside a triangle
    BVH8_CWBVH b; b.bvh8.bvh.hqbvhbins = BINS; b.settings.minSpatialOverlap = OVERLAP; b.settings.binnedBVH = CUT; b.settings.bonsaiTopTree = CUT ? BONSAI_TOP_BINNED : BONSAI_TOP_CHEAPEST; b.settings.postOptimize = BETTER > 0; b.settings.optimizeIterations = BETTER; b.settings.spatialSkipSmallestAxis = SKIP; b.c_int = COST;
    const double b0 = sec(); const bool bends = std::find(whole.begin(), whole.end(), (uint32_t)k) != whole.end(); if (m.count < split && !bends) b.BuildHQ(v, count); else b.Build(v, count);
    if (getenv("SF_TRY")) {                               // how many steps do rays need that leave its surfaces in all directions?
      uint32_t r = 7; auto rnd = [&] { r ^= r << 13; r ^= r >> 17; r ^= r << 5; return (r & 0xffffff) / 16777216.0f; }; double steps = 0; const int N = 300000; int hit = 0;
      for (int k2 = 0; k2 < N; k2++) { const uint32_t i = (uint32_t)(rnd() * count); const bvhvec3 A = v[i * 3], B = v[i * 3 + 1], C = v[i * 3 + 2]; bvhvec3 n = tinybvh_cross(B - A, C - A); const float l = tinybvh_length(n); if (!(l > 1e-9f)) continue; n = n * (1 / l); float u = rnd(), w = rnd(); if (u + w > 1) u = 1 - u, w = 1 - w; bvhvec3 d; do d = bvhvec3(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1); while (tinybvh_dot(d, d) > 1); d = tinybvh_normalize(tinybvh_normalize(d) * 0.999f + n); Ray ray(A + (B - A) * u + (C - A) * w + n * 1e-3f, d); steps += b.bvh8.bvh.Intersect(ray); hit += ray.hit.t < 1e29f; }
      printf("  %7u triangles: %7u tested, %6u nodes, sah %6.2f, %6.2f steps a ray, %.0f %% hit, %.1f s\n", m.count, (uint32_t)b.usedTriBlocks / 3, (uint32_t)b.usedBlocks / 5, b.bvh8.bvh.SAHCost(), steps / N, hit * 100.0 / N, sec() - b0); }
    nodeAt[k] = (uint32_t)(nn / 5); triAt[k] = (uint32_t)(nt / 3);
    uint32_t* w = (uint32_t*)b.bvh8Data; for (uint32_t i = 0; i + 4 < b.usedBlocks; i += 5) w[i * 4 + 5] /= 3;      // counted in triangles
    for (uint32_t i = 0; i + 2 < b.usedTriBlocks; i += 3) {
      bvhvec4* q = &b.bvh8Tris[i]; uint32_t prim; memcpy(&prim, &q[2].w, 4); prim = std::min(prim, m.count - 1) + m.first;
      const T& t = tris[prim]; const float *A = verts[t.a].p, *B = verts[t.b].p, *C = verts[t.c].p; const uint32_t fl = (size_t)t.m * 32 + 1 < mats.size() ? mats[(size_t)t.m * 32 + 1] : 0;
      for (int j = 0; j < 3; j++) q[0][j] = B[j] - A[j], q[1][j] = C[j] - A[j], q[2][j] = A[j];
      memcpy(&q[0].w, &fl, 4); memcpy(&q[1].w, &t.m, 4); memcpy(&q[2].w, &prim, 4);
    }
    if (fwrite(b.bvh8Data, 16, b.usedBlocks, fn) != b.usedBlocks || fwrite(b.bvh8Tris, 16, b.usedTriBlocks, ft) != b.usedTriBlocks) return 4;
    nn += b.usedBlocks; nt += b.usedTriBlocks; free64(v);
    if (m.count > 200000) { printf("  %.2f M triangles, ready after %.0f s\n", m.count / 1e6, sec()); fflush(stdout); }
  }
  fclose(fn); fclose(ft);
  { vector<uint32_t> at; for (size_t k = 0; k < meshes.size(); k++) { uint32_t w[8] = {nodeAt[k], triAt[k]}; memcpy(w + 2, mb[k].lo, 12); memcpy(w + 5, mb[k].hi, 12); at.insert(at.end(), w, w + 8); } save(d + "meshat.bin", at.data(), at.size() * 4); }   // for what moves
  vector<G> g(place.size()); ib.resize(place.size()); vector<uint32_t> ids;
  for (size_t i = 0; i < place.size(); i++) {
    const P& s = place[i]; G& o = g[i]; const float* m = s.m; memset(&o, 0, sizeof o); memcpy(o.m, m, 48);
    const double a = m[0], b = m[1], c = m[2], e = m[4], f = m[5], h = m[6], p = m[8], q = m[9], r = m[10];
    const double A = f * r - h * q, B = h * p - e * r, C = e * q - f * p, k = 1 / (a * A + b * B + c * C);
    const double n[9] = {A * k, (c * q - b * r) * k, (b * h - c * f) * k, B * k, (a * r - c * p) * k, (c * e - a * h) * k, C * k, (b * p - a * q) * k, (a * f - b * e) * k};
    for (int y = 0; y < 3; y++) { for (int x = 0; x < 3; x++) o.inv[y * 4 + x] = (float)n[y * 3 + x]; o.inv[y * 4 + 3] = (float)-(n[y * 3] * m[3] + n[y * 3 + 1] * m[7] + n[y * 3 + 2] * m[11]); }
    o.node = nodeAt[s.mesh]; o.tri = triAt[s.mesh]; o.x = s.x; o.tint = s.tint; o.name = s.name;
    const Box& w = mb[s.mesh];
    for (int j = 0; j < 8; j++) { const float x = j & 1 ? w.hi[0] : w.lo[0], y = j & 2 ? w.hi[1] : w.lo[1], z = j & 4 ? w.hi[2] : w.lo[2]; const float t[3] = {m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7], m[8] * x + m[9] * y + m[10] * z + m[11]}; ib[i].add(t); }
    for (int j = 0; j < 3; j++) ib[i].lo[j] -= 1e-3f, ib[i].hi[j] += 1e-3f;
    ids.push_back((uint32_t)i);
  }
  Box all;
  if (ids.size() == 1) { tl.assign(16, 0); const uint32_t l = 0x80000000u; memcpy(&tl[0], ib[0].lo, 12); memcpy(&tl[3], &l, 4); memcpy(&tl[4], ib[0].hi, 12); memcpy(&tl[7], &l, 4); memcpy(&tl[8], all.lo, 12); memcpy(&tl[12], all.hi, 12); }
  else {
    // what stands still comes first, as the left child of the root: it holds the walls that end most rays, before anybody asks the thousands of single things
    size_t big = 0; for (size_t i = 0; i < place.size(); i++) if (meshes[place[i].mesh].count > meshes[place[big].mesh].count) big = i;
    std::swap(ids[0], ids[big]); tl.resize(16); Box a = ib[ids[0]], b; const uint32_t l = 0x80000000u | ids[0], r = top(ids, 1, (int)ids.size(), b);
    memcpy(&tl[0], a.lo, 12); memcpy(&tl[3], &l, 4); memcpy(&tl[4], a.hi, 12); memcpy(&tl[7], &r, 4); memcpy(&tl[8], b.lo, 12); tl[11] = 0; memcpy(&tl[12], b.hi, 12); tl[15] = 0;
  }
  save(d + "tlas.bin", tl.data(), tl.size() * 4); save(d + "inst.bin", g.data(), g.size() * sizeof(G));
  printf("  %zu trees, %zu instances, nodes %.0f MB, triangles %.0f MB, %.0f s\n", meshes.size(), place.size(), nn * 16 / 1e6, nt * 16 / 1e6, sec());
}
