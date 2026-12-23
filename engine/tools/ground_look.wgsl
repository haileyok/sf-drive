// tools/ground_look.mjs: the parts' triangles traced through a plan grid, lit by a plain sun and sky; one strip of lines per call.
struct Found { t: f32, u: f32, v: f32, tri: u32, inst: u32 }
struct Look {
  eye: vec4f,                                             // w: the whole picture's width (all views)
  right: vec4f, up: vec4f, ahead: vec4f,                  // right and up: times half the view's width and height at distance 1
  sun: vec4f,                                             // w: exposure
  grid: vec4f,                                            // x0, z0 (scene), cell, top
  n: vec4u,                                               // cells across, down; picture width, height
  more: vec4u,                                            // samples, first line, where this view lies in the picture: x, y
}
@group(2) @binding(0) var<uniform> look: Look;
@group(2) @binding(1) var<storage, read> grid: array<u32>;
@group(2) @binding(2) var<storage, read_write> outp: array<u32>;

fn corner(i: u32) -> vec3f { return bitcast<vec3f>(verts[i * 2u].xyz); }

// Moller-Trumbore: (t, u, v), t < 0 for none
fn tri_hit(o: vec3f, d: vec3f, k: u32) -> vec3f {
  let q = tris[k]; let a = corner(q.x); let e1 = corner(q.y) - a; let e2 = corner(q.z) - a;
  let p = cross(d, e2); let det = dot(e1, p); if (abs(det) < 1e-12) { return vec3f(-1.0); }
  let inv = 1.0 / det; let s = o - a; let u = dot(s, p) * inv; if (u < 0.0 || u > 1.0) { return vec3f(-1.0); }
  let qq = cross(s, e1); let v = dot(d, qq) * inv; if (v < 0.0 || u + v > 1.0) { return vec3f(-1.0); }
  return vec3f(dot(e2, qq) * inv, u, v);
}

// through the plan grid (Amanatides and Woo); `any`: the first thing found will do
fn trace(o: vec3f, d: vec3f, tmax: f32, any: bool) -> Found {
  var f = Found(tmax, 0.0, 0.0, NONE, 0u);
  let c = look.grid.z; let n = look.n.xy; let g0 = look.grid.xy;
  let dp = d.xz; let op = o.xz - g0;
  let size = vec2f(n) * c;
  // where the ray comes into the grid and leaves it
  var t0 = 0.0; var t1 = tmax;
  for (var a = 0; a < 2; a++) {
    if (abs(dp[a]) < 1e-9) { if (op[a] < 0.0 || op[a] > size[a]) { return f; } continue; }
    let ta = (0.0 - op[a]) / dp[a]; let tb = (size[a] - op[a]) / dp[a];
    t0 = max(t0, min(ta, tb)); t1 = min(t1, max(ta, tb));
  }
  if (t0 > t1) { return f; }
  let p = op + dp * (t0 + 1e-5);
  var cell = vec2i(clamp(floor(p / c), vec2f(0.0), vec2f(n) - 1.0));
  let stp = vec2i(select(-1, 1, dp.x >= 0.0), select(-1, 1, dp.y >= 0.0));
  let inv = vec2f(select(1e30, 1.0 / dp.x, abs(dp.x) > 1e-9), select(1e30, 1.0 / dp.y, abs(dp.y) > 1e-9));
  var tn = vec2f(((vec2f(cell) + select(vec2f(0.0), vec2f(1.0), vec2<bool>(stp.x > 0, stp.y > 0))) * c - op) * inv);
  tn = select(vec2f(1e30), tn, abs(dp) > vec2f(1e-9));
  let dt = abs(vec2f(c) * inv);
  for (var guard = 0; guard < 4096; guard++) {
    let id = u32(cell.y) * n.x + u32(cell.x);
    let a = grid[id]; let b = grid[id + 1u]; let base = n.x * n.y + 1u;
    for (var k = a; k < b; k++) {
      let tri = grid[base + k]; let r = tri_hit(o, d, tri);
      if (r.x > 1e-4 && r.x < f.t) { f = Found(r.x, r.y, r.z, tri, 0u); if (any) { return f; } }
    }
    let te = min(tn.x, tn.y);
    if (f.tri != NONE && f.t <= te) { return f; }
    if (te > t1) { return f; }
    // above everything and going up: nothing more
    if (d.y > 0.0 && o.y + d.y * te > look.grid.w + 0.5) { return f; }
    if (tn.x < tn.y) { cell.x += stp.x; tn.x += dt.x; } else { cell.y += stp.y; tn.y += dt.y; }
    if (cell.x < 0 || cell.y < 0 || cell.x >= i32(n.x) || cell.y >= i32(n.y)) { return f; }
  }
  return f;
}

// a clear sky of afternoon: radiance by the height of the direction (the sun's light on a plane facing it is 1)
fn sky_of(d: vec3f) -> vec3f {
  let up = max(d.y, 0.0);
  let c = mix(vec3f(0.95, 0.97, 1.0), vec3f(0.42, 0.58, 0.95), pow(up, 0.6));
  let s = max(dot(d, look.sun.xyz), 0.0); let glow = 0.4 * pow(s, 8.0) + 0.6 * pow(s, 64.0);
  if (d.y < 0.0) { return vec3f(0.06, 0.055, 0.05) / PI; }
  return (c * 0.2 + vec3f(1.0, 0.95, 0.85) * glow * 0.1) / PI;
}
fn env_brdf(f0: vec3f, rough: f32, nv: f32) -> vec3f {           // Karis 2014, for the sky's light off a rough surface
  let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022); let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
  let r = rough * c0 + c1; let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y; let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + ab.y;
}
fn ggx_d_(a2: f32, nh: f32) -> f32 { let q = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * q * q); }
fn ggx_v_(a2: f32, nl: f32, nv: f32) -> f32 { return 0.5 / max(1e-7, nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2)); }

fn shade(o: vec3f, d: vec3f, width: f32) -> vec3f {
  let f = trace(o, d, 2000.0, false);
  if (f.tri == NONE) { return sky_of(d); }
  let h = hit_of(f, o, d, width * f.t);
  let m = material(h.mat);
  var s: Surface;
  if (m.family == 1u) { s = surface_ground(h, m); } else if (m.family == 2u) { s = surface_water(h, m); } else { s = surface_pbr(h, m); }
  let l = look.sun.xyz; let n = s.n; let v = h.v;
  let nl = max(dot(n, l), 0.0); let nv = max(dot(n, v), 1e-4);
  var lit = 0.0;
  if (nl > 0.0 && dot(h.ng, l) > 0.0) { let g = trace(h.p + h.ng * (2e-3 + h.lift), l, 500.0, true); lit = select(1.0, 0.0, g.tri != NONE); }
  let f0 = mix(vec3f(s.f0), s.base, s.metal); let diff = s.base * (1.0 - s.metal);
  let a = max(s.rough * s.rough, 0.002); let a2 = a * a; let hv = normalize(l + v); let nh = max(dot(n, hv), 0.0);
  let F = f0 + (1.0 - f0) * pow(1.0 - max(dot(v, hv), 0.0), 5.0);
  var c = (diff / PI + F * ggx_d_(a2, nh) * ggx_v_(a2, nl, nv)) * nl * lit;
  // the sky: what the normal sees of it (half the sky for a wall), and its reflection, blurred by the roughness
  let sky_irr = PI * (sky_of(vec3f(0.0, 1.0, 0.0)) * (0.5 + 0.5 * n.y) * 0.9 + vec3f(0.05) / PI * (0.5 - 0.5 * n.y));
  c += diff / PI * sky_irr;
  let r = reflect(-v, n);
  let env_l = mix(sky_of(r), sky_of(normalize(vec3f(0.0, 1.0, 0.0) + r)), clamp(s.rough * 1.3, 0.0, 1.0));
  c += env_l * env_brdf(f0, s.rough, nv);
  return c;
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let w = look.n.z; let hh = look.n.w; let y = g.y + look.more.y; if (g.x >= w || y >= hh) { return; }
  let ns = look.more.x; var c = vec3f(0.0);
  let width = 2.0 * length(look.right.xyz) / f32(w);
  for (var k = 0u; k < ns; k++) {
    let j = vec2f(fract(f32(k) * 0.618034 + 0.31), fract(f32(k) * 0.754878 + 0.17));
    let q = (vec2f(f32(g.x), f32(y)) + select(vec2f(0.5), j, ns > 1u)) / vec2f(f32(w), f32(hh)) * 2.0 - 1.0;
    let d = normalize(look.ahead.xyz + look.right.xyz * q.x - look.up.xyz * q.y);
    c += shade(look.eye.xyz, d, width);
  }
  c = film(c / f32(ns) * look.sun.w);
  let o = clamp(shown(c), vec3f(0.0), vec3f(1.0));
  outp[(y + look.more.w) * u32(look.eye.w) + g.x + look.more.z] = pack4x8unorm(vec4f(o, 1.0));
}
