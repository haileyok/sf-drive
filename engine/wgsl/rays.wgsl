// Rays through the scene: a 2-wide tree over the instances, an 8-wide compressed one in each mesh. The way through the 8-wide nodes follows Ylitie, Karras and Laine 2017
// and the kernels of tinybvh (MIT, Jacco Bikker; after CUDA code by AlanWBFT). Written once, made twice: @closest and @shadow (src/programs.ts puts in NAME and SHADOW).
struct Found { t: f32, u: f32, v: f32, tri: u32, inst: u32 }
var<private> st: array<u32, 40>;       // what waits: first branches of the tree over the instances, above them those of the mesh one is in (one list is quicker than two)
var<private> passed: vec3f;          // what glass left of the light, for shadow rays
var<private> spread: vec2f;          // width of the ray: at its start, and more per metre

fn opening(prim: u32, uv: vec2f, t: f32, len: f32) -> f32 {      // opacity of a cut-out surface at this place
  let q = tris[prim]; let a = verts[q.x * 2u + 1u]; let b = verts[q.y * 2u + 1u]; let c = verts[q.z * 2u + 1u];
  let ta = bitcast<vec2f>(a.xy); let e1 = bitcast<vec2f>(b.xy) - ta; let e2 = bitcast<vec2f>(c.xy) - ta;
  let pa = bitcast<vec3f>(verts[q.x * 2u].xyz); let pb = bitcast<vec3f>(verts[q.y * 2u].xyz); let pc = bitcast<vec3f>(verts[q.z * 2u].xyz);
  let k = sqrt(abs(e1.x * e2.y - e1.y * e2.x) / max(1e-12, length(cross(pb - pa, pc - pa))));      // uv per metre
  return tex_alpha(words[env.at0.y + q.w * 8u].z, ta + e1 * uv.x + e2 * uv.y, k * (spread.x + spread.y * t) * len);
}
fn inverse(d: vec3f) -> vec3f { return 1.0 / select(d, select(vec3f(-1e-12), vec3f(1e-12), d >= vec3f(0.0)), abs(d) < vec3f(1e-12)); }

fn NAME(o0: vec3f, d0: vec3f, far: f32) -> Found {
  var f = Found(far, 0.0, 0.0, NONE, 0u);
  let r0 = inverse(d0);
  var tn = 0u; var cur = env.start;
  loop {
    if ((cur & 0x80000000u) != 0u) {
      let ii = env.at0.x + (cur & 0x7fffffffu) * 8u;
      let m0 = bitcast<vec4f>(words[ii]); let m1 = bitcast<vec4f>(words[ii + 1u]); let m2 = bitcast<vec4f>(words[ii + 2u]); let base = words[ii + 6u];
      let O = vec3f(dot(m0, vec4f(o0, 1.0)), dot(m1, vec4f(o0, 1.0)), dot(m2, vec4f(o0, 1.0)));
      let D = vec3f(dot(m0.xyz, d0), dot(m1.xyz, d0), dot(m2.xyz, d0));
      let R = inverse(D); let neg = R < vec3f(0.0); let len = length(D);
      let octinv = (7u - (select(0u, 4u, neg.x) | select(0u, 2u, neg.y) | select(0u, 1u, neg.z))) * 0x01010101u;
      var sp = tn; var parent = 0u; var ng = vec2u(0u, 0x80000000u);
      loop {
        let imask = ng.y; let bit = firstLeadingBit(ng.y); let cbase = ng.x;
        ng.y &= ~(1u << bit);
        if (ng.y > 0x00ffffffu && sp < 40u) { st[sp] = (parent << 8u) | (ng.y >> 24u); sp++; }
        let slot = (bit - 24u) ^ (octinv & 255u);
        let node = cbase + countOneBits(imask & ~(0xffffffffu << slot));
        let a = (base.x + node) * 5u;
        let n0 = nodes[a]; let n1 = nodes[a + 1u]; let n2 = nodes[a + 2u]; let n3 = nodes[a + 3u]; let n4 = nodes[a + 4u];
        parent = node; ng.x = n1.x;
        let step = bitcast<vec3f>((vec3u(n0.w, n0.w >> 8u, n0.w >> 16u) & vec3u(255u)) << vec3u(23u)) * R;
        let from_ = (bitcast<vec3f>(n0.xyz) - O) * R;
        var hits = 0u;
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
        }
        ng.y = (hits & 0xff000000u) | (n0.w >> 24u);
        var tg = hits & 0x00ffffffu;
        while (tg != 0u) {
          let k = firstLeadingBit(tg); tg &= ~(1u << k);
          let ta = (base.y + n1.y + k) * 3u; let w0 = btris[ta]; let w1 = btris[ta + 1u]; let w2 = btris[ta + 2u];
          let e1 = bitcast<vec3f>(w0.xyz); let e2 = bitcast<vec3f>(w1.xyz);
          let P = cross(D, e2); let det = dot(e1, P); let id = 1.0 / det; let T = O - bitcast<vec3f>(w2.xyz);
          let u = dot(T, P) * id; let Q = cross(T, e1); let v = dot(D, Q) * id; let t = dot(e2, Q) * id;
          if (!(u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0 && t < f.t)) { continue; }
          if ((w0.w & (CUTOUT | GLASS | NOCAST | LIT)) != 0u) {
            if ((w0.w & CUTOUT) != 0u && opening(w2.w, vec2f(u, v), t, 1.0) < 0.5) { continue; }
            if (SHADOW && (w0.w & (NOCAST | LIT)) != 0u) { continue; }      // a shade doesn't stand in the way of the lamp in it
            if (SHADOW && (w0.w & GLASS) != 0u) {
              let n = normalize(cross(e1, e2)); let c = abs(dot(n, normalize(D))); let r = 0.04 + 0.96 * pow(1.0 - c, 5.0);
              passed *= bitcast<vec3f>(words[env.at0.y + w1.w * 8u + 2u].xyz) * (1.0 - r) / (1.0 + r); continue;
            }
          }
          f = Found(t, u, v, w2.w, cur & 0x7fffffffu);
          if (SHADOW) { return f; }
        }
        if (ng.y <= 0x00ffffffu) {
          if (sp == tn) { break; }
          sp--; let e = st[sp]; parent = e >> 8u; let pa = (base.x + parent) * 5u;
          ng.x = nodes[pa + 1u].x; ng.y = ((e & 255u) << 24u) | (nodes[pa].w >> 24u);
        }
      }
      if (tn == 0u) { break; }
      tn--; cur = st[tn]; continue;
    }
    let a = env.at1.x + cur * 4u; let ll = words[a]; let lh = words[a + 1u]; let rl = words[a + 2u]; let rh = words[a + 3u];
    let a0 = (bitcast<vec3f>(ll.xyz) - o0) * r0; let a1 = (bitcast<vec3f>(lh.xyz) - o0) * r0; let b0 = (bitcast<vec3f>(rl.xyz) - o0) * r0; let b1 = (bitcast<vec3f>(rh.xyz) - o0) * r0;
    let an = min(a0, a1); let af = max(a0, a1); let bn = min(b0, b1); let bf = max(b0, b1);
    let na = max(max(an.x, an.y), max(an.z, 0.0)); let fa = min(min(af.x, af.y), min(af.z, f.t)); let nb = max(max(bn.x, bn.y), max(bn.z, 0.0)); let fb = min(min(bf.x, bf.y), min(bf.z, f.t));
    let ha = na <= fa; let hb = nb <= fb;
    if (ha && hb) { let first = na <= nb; st[tn] = select(ll.w, lh.w, first); tn++; cur = select(lh.w, ll.w, first); }
    else if (ha) { cur = ll.w; } else if (hb) { cur = lh.w; }
    else { if (tn == 0u) { break; } tn--; cur = st[tn]; }
  }
  return f;
}
