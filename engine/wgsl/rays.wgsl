// Rays through the scene: a tree over cells and things (src/tree.ts, wgsl/place.wgsl), one in each of their meshes, both with eight branches and compressed. The way through follows Ylitie, Karras and Laine 2017
// and the kernels of tinybvh (MIT, Jacco Bikker; after CUDA code by AlanWBFT). Written once, made twice: @closest and @shadow (src/programs.ts puts in NAME and SHADOW).
struct Found { t: f32, u: f32, v: f32, tri: u32, inst: u32 }
var<private> st: array<u32, 32>;       // what waits: a node and its branches; with the top bit: a node and its things
var<private> passed: vec3f;          // what glass left of the light, for shadow rays
// Behind the first pane of glass a ray may go through all others at once instead of beginning anew at each: `closest` then notes up to four of them, what they let through and how far off they are.
var<private> through_: bool = false; var<private> panes: array<vec4f, 4>; var<private> paned: u32 = 0u;
/** What the panes before `t` let through; w: whether their number is odd (one is in a room then, or out of one). */
fn through_panes(t: f32) -> vec4f { var T = vec3f(1.0); var odd = 0.0; for (var k = 0u; k < paned; k++) { let q = panes[k]; if (q.w < t) { T *= q.rgb; odd = 1.0 - odd; } } return vec4f(T, odd); }
var<private> spread: vec2f;          // width of the ray: at its start, and more per metre

/** Is a cut-out surface there at this place? `E1`, `E2`: two edges of the triangle. The way to a picture is long (a ray through a tree goes it again and again, and the whole pass waits for the slowest),
 *  so each such picture has a mask of 128 x 128 bits in `words` (src/pictures.ts), and the picture itself is asked only from so near that the mask would show. */
fn there(prim: u32, mat: u32, E1: vec3f, E2: vec3f, uv: vec2f, t: f32) -> bool {
  let q = tris[prim]; let ta = bitcast<vec2f>(verts[q.x * 2u + 1u].xy); let e1 = bitcast<vec2f>(verts[q.y * 2u + 1u].xy) - ta; let e2 = bitcast<vec2f>(verts[q.z * 2u + 1u].xy) - ta; let at = ta + e1 * uv.x + e2 * uv.y;
  let w = sqrt(abs(e1.x * e2.y - e1.y * e2.x) / max(1e-12, length(cross(E1, E2)))) * (spread.x + spread.y * t);      // width of the ray in the picture
  let M = bitcast<u32>(env.mist.w);
  if (M != 0u && w > 1.0 / 128.0) { let k = words[M + (mat >> 2u)][mat & 3u]; if (k != NONE) { let x = min(vec2u(fract(at) * 128.0), vec2u(127u)); return ((words[M + k + x.y][x.x >> 5u] >> (x.x & 31u)) & 1u) != 0u; } }
  return tex_alpha(words[env.at0.y + mat * 8u].z, at, w) >= 0.5;
}
fn inverse(d: vec3f) -> vec3f { return 1.0 / select(d, select(vec3f(-1e-12), vec3f(1e-12), d >= vec3f(0.0)), abs(d) < vec3f(1e-12)); }

/** No ray looks at more nodes than this: the longest honest ones need some hundreds, and one that goes astray must not hold up the card. */
const STEPS = 4000u;
fn NAME(o0: vec3f, d0: vec3f, far: f32) -> Found {
  if (bad(o0) || bad(d0) || dot(d0, d0) < 1e-12) { if (!SHADOW) { paned = 0u; } return Found(far, 0.0, 0.0, NONE, 0u); }      // with numbers that are none every box seems to be hit
  var f = Found(far, 0.0, 0.0, NONE, 0u); if (!SHADOW) { paned = 0u; } let r0 = inverse(d0); let n0_ = r0 < vec3f(0.0); let oct0 = 7u - (select(0u, 4u, n0_.x) | select(0u, 2u, n0_.y) | select(0u, 1u, n0_.z));
  // first among cells and things (inst NONE), then in one of them, in its own space
  var O = o0; var D = d0; var R = r0; var neg = n0_; var octinv = oct0 * 0x01010101u; var len = 1.0; var base = vec2u(env.start, 0u); var inst = NONE;
  var sp = 0u; var ground_ = 0u; var parent = 0u; var ng = vec2u(0u, 0x80000000u); var tg = 0u; var tb = 0u;
  var hole = 0u; var mid = vec2f(0.0);      // of a cell that has given way in part: the quarters where rays pass through it, and its middle
  var fuel = STEPS;
  var next = 32u;                        // above the things: the branch to go on with, the nearest of those just found (inside them, and for shadows, the ray's direction says enough)
  loop {
    fuel--; if (fuel == 0u) { break; }
    if (ng.y > 0x00ffffffu) {
      let imask = ng.y; var bit = firstLeadingBit(ng.y); if (!SHADOW && next < 32u) { bit = next; next = 32u; } let cbase = ng.x;
      ng.y &= ~(1u << bit);
      if (ng.y > 0x00ffffffu && sp < 32u) { st[sp] = (parent << 8u) | (ng.y >> 24u); sp++; }
      let slot = (bit - 24u) ^ (octinv & 255u);
      let node = cbase + countOneBits(imask & ~(0xffffffffu << slot));
      let a = (base.x + node) * 5u;
      let n0 = nodes[a]; let n1 = nodes[a + 1u]; let n2 = nodes[a + 2u]; let n3 = nodes[a + 3u]; let n4 = nodes[a + 4u];
      parent = node; ng.x = n1.x; tb = n1.y;
      let step = bitcast<vec3f>((vec3u(n0.w, n0.w >> 8u, n0.w >> 16u) & vec3u(255u)) << vec3u(23u)) * R;
      let from_ = (bitcast<vec3f>(n0.xyz) - O) * R;
      var hits = 0u; var nearest = 1e30;
      for (var h = 0u; h < 2u; h++) {
        let what = select(n1.z, n1.w, h == 1u); let inner = (what & (what << 1u)) & 0x10101010u; let mask = (inner << 4u) - (inner >> 4u);
        let index = (what ^ (octinv & mask)) & 0x1f1f1f1fu; let bits = (what >> 5u) & 0x07070707u;
        let lx = select(n2.x, n2.y, h == 1u); let ly = select(n2.z, n2.w, h == 1u); let lz = select(n3.x, n3.y, h == 1u);
        let hx = select(n3.z, n3.w, h == 1u); let hy = select(n4.x, n4.y, h == 1u); let hz = select(n4.z, n4.w, h == 1u);
        let ax = vec4f(unpack4xU8(select(lx, hx, neg.x))) * step.x + from_.x; let bx = vec4f(unpack4xU8(select(hx, lx, neg.x))) * step.x + from_.x;
        let ay = vec4f(unpack4xU8(select(ly, hy, neg.y))) * step.y + from_.y; let by = vec4f(unpack4xU8(select(hy, ly, neg.y))) * step.y + from_.y;
        let az = vec4f(unpack4xU8(select(lz, hz, neg.z))) * step.z + from_.z; let bz = vec4f(unpack4xU8(select(hz, lz, neg.z))) * step.z + from_.z;
        let near = max(max(ax, ay), max(az, vec4f(0.0))); let away = min(min(bx, by), min(bz, vec4f(f.t)));
        let ok = near <= away * 1.0000004;
        let w = (vec4u(bits, bits >> 8u, bits >> 16u, bits >> 24u) & vec4u(255u)) << (vec4u(index, index >> 8u, index >> 16u, index >> 24u) & vec4u(31u));
        let k = select(vec4u(0u), w, ok); hits |= k.x | k.y | k.z | k.w;
        if (!SHADOW && inst == NONE) { let q = select(vec4f(1e30), near, k > vec4u(0x00ffffffu)); let a = min(min(q.x, q.y), min(q.z, q.w)); if (a < nearest) { nearest = a; let b = select(vec4u(0u), k, q == vec4f(a)); next = firstLeadingBit(b.x | b.y | b.z | b.w); } }
      }
      ng.y = (hits & 0xff000000u) | (n0.w >> 24u);
      tg = hits & 0x00ffffffu;
    }
    if (inst == NONE) {
      if (tg != 0u) {
        // the thing whose branch lies nearest along the ray: the branch numbers turned by its direction, like those of the forks
        var q = tg; if ((oct0 & 1u) != 0u) { q = ((q & 0x55u) << 1u) | ((q >> 1u) & 0x55u); } if ((oct0 & 2u) != 0u) { q = ((q & 0x33u) << 2u) | ((q >> 2u) & 0x33u); } if ((oct0 & 4u) != 0u) { q = ((q & 0x0fu) << 4u) | (q >> 4u); }
        let k = firstLeadingBit(q) ^ oct0; tg &= ~(1u << k);
        if (ng.y > 0x00ffffffu && sp < 32u) { st[sp] = (parent << 8u) | (ng.y >> 24u); sp++; }
        if (tg != 0u && sp < 32u) { st[sp] = 0x80000000u | (parent << 8u) | tg; sp++; }
        let at = tb + k; let which = words[env.at1.x + (at >> 2u)][at & 3u]; inst = which & 0x1ffffu; let ii = env.at0.x + inst * 8u;
        let m0 = bitcast<vec4f>(words[ii]); let m1 = bitcast<vec4f>(words[ii + 1u]); let m2 = bitcast<vec4f>(words[ii + 2u]); base = words[ii + 6u].xy; let part = words[ii + 7u]; hole = part.w; mid = bitcast<vec2f>(part.yz);
        O = vec3f(dot(m0, vec4f(o0, 1.0)), dot(m1, vec4f(o0, 1.0)), dot(m2, vec4f(o0, 1.0))); D = vec3f(dot(m0.xyz, d0), dot(m1.xyz, d0), dot(m2.xyz, d0));
        R = inverse(D); neg = R < vec3f(0.0); len = length(D); octinv = (7u - (select(0u, 4u, neg.x) | select(0u, 2u, neg.y) | select(0u, 1u, neg.z))) * 0x01010101u;
        ground_ = sp; parent = 0u; ng = vec2u(which >> 17u, 0x80000000u); tg = 0u; next = 32u; continue;      // it goes on at the node in there which the tree above names
      }
    } else {
      while (tg != 0u) {
        let k = firstLeadingBit(tg); tg &= ~(1u << k);
        let ta = (base.y + tb + k) * 3u; let w0 = btris[ta]; let w1 = btris[ta + 1u]; let w2 = btris[ta + 2u];
        let e1 = bitcast<vec3f>(w0.xyz); let e2 = bitcast<vec3f>(w1.xyz);
        let P = cross(D, e2); let det = dot(e1, P); let id = 1.0 / det; let T = O - bitcast<vec3f>(w2.xyz);
        let u = dot(T, P) * id; let Q = cross(T, e1); let v = dot(D, Q) * id; let t = dot(e2, Q) * id;
        if (!(u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0 && t < f.t)) { continue; }
        if (hole != 0u && ((hole >> (select(0u, 1u, O.x + D.x * t > mid.x) | select(0u, 2u, O.z + D.z * t > mid.y))) & 1u) != 0u) { continue; }
        if ((w0.w & (CUTOUT | GLASS | NOCAST | LIT | INWARD)) != 0u) {
          if ((w0.w & INWARD) != 0u && det < 0.0) { continue; }      // from behind a room's walls aren't there
          if ((w0.w & CUTOUT) != 0u && !there(w2.w, w1.w, e1, e2, vec2f(u, v), t)) { continue; }
          if (!SHADOW && through_ && (w0.w & (GLASS | LIT)) == GLASS) {
            if (paned < 4u) { let c = abs(dot(normalize(cross(e1, e2)), normalize(D))); let r = 0.04 + 0.96 * pow(1.0 - c, 5.0); panes[paned] = vec4f(bitcast<vec3f>(words[env.at0.y + w1.w * 8u + 2u].xyz) * (1.0 - r) / (1.0 + r), t); paned++; } continue;
          }
          if (SHADOW && (w0.w & (NOCAST | LIT)) != 0u) { continue; }      // a shade doesn't stand in the way of the lamp in it
          if (SHADOW && (w0.w & GLASS) != 0u) {
            let n = normalize(cross(e1, e2)); let c = abs(dot(n, normalize(D))); let r = 0.04 + 0.96 * pow(1.0 - c, 5.0);
            passed *= bitcast<vec3f>(words[env.at0.y + w1.w * 8u + 2u].xyz) * (1.0 - r) / (1.0 + r); continue;
          }
        }
        f = Found(t, u, v, w2.w, inst);
        if (SHADOW) { return f; }
      }
    }
    if (ng.y <= 0x00ffffffu) {
      if (inst != NONE && sp == ground_) { inst = NONE; O = o0; D = d0; R = r0; neg = n0_; octinv = oct0 * 0x01010101u; base = vec2u(env.start, 0u); }
      if (sp == 0u) { break; }
      sp--; let e = st[sp]; parent = (e >> 8u) & 0x7fffffu; let pa = (base.x + parent) * 5u; let p1 = nodes[pa + 1u];
      if ((e & 0x80000000u) != 0u) { tg = e & 255u; tb = p1.y; ng = vec2u(0u); } else { tg = 0u; ng = vec2u(p1.x, ((e & 255u) << 24u) | (nodes[pa].w >> 24u)); }
    }
  }
  _ = len; return f;
}
