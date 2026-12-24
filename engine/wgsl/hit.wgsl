// From what a ray found to what a surface program wants to know.
fn hit_of(f: Found, o: vec3f, d: vec3f, width: f32) -> Hit {
  let q = tris[f.tri]; let i = env.at0.x + f.inst * 8u;
  let a0 = verts[q.x * 2u]; let a1 = verts[q.x * 2u + 1u]; let b0 = verts[q.y * 2u]; let b1 = verts[q.y * 2u + 1u]; let c0 = verts[q.z * 2u]; let c1 = verts[q.z * 2u + 1u];
  let w = vec3f(1.0 - f.u - f.v, f.u, f.v);
  let r0 = bitcast<vec4f>(words[i]); let r1 = bitcast<vec4f>(words[i + 1u]); let r2 = bitcast<vec4f>(words[i + 2u]);      // world to mesh
  let m0 = bitcast<vec4f>(words[i + 3u]); let m1 = bitcast<vec4f>(words[i + 4u]); let m2 = bitcast<vec4f>(words[i + 5u]); let info = words[i + 6u];
  let pa = bitcast<vec3f>(a0.xyz); let e1 = bitcast<vec3f>(b0.xyz) - pa; let e2 = bitcast<vec3f>(c0.xyz) - pa;
  let go = cross(e1, e2); var na = from_oct(a0.w); var nb = from_oct(b0.w); var nc = from_oct(c0.w);
  // A corner whose normal stands more than some forty degrees off its triangle has it from something that is no longer there: a joint, a frame, a crease that was thinned out of the mesh. It drew dark
  // wedges over whole walls and blots over car doors. Such a corner takes the triangle's own.
  let gl = length(go); if (gl > 1e-12) { let g1 = go * (select(-1.0, 1.0, dot(na + nb + nc, go) >= 0.0) / gl); na = select(g1, na, dot(na, g1) > 0.78); nb = select(g1, nb, dot(nb, g1) > 0.78); nc = select(g1, nc, dot(nc, g1) > 0.78); }
  let no = na * w.x + nb * w.y + nc * w.z;
  let world = mat3x3f(m0.xyz, m1.xyz, m2.xyz);                   // rows as columns: vector * world = matrix * vector
  let back = mat3x3f(r0.xyz, r1.xyz, r2.xyz);
  var h: Hit;
  let po = pa + e1 * f.u + e2 * f.v; h.p = vec3f(dot(m0, vec4f(po, 1.0)), dot(m1, vec4f(po, 1.0)), dot(m2, vec4f(po, 1.0)));
  h.v = -d; let g_ = back * go; var ng = g_ / max(max(abs(g_.x), max(abs(g_.y), abs(g_.z))), 1e-37); ng = select(-d, normalize(ng), dot(ng, ng) > 1e-6); var ns = normalize(back * no); if (bad(ns)) { ns = ng; }      // a sliver has no normal to speak of
  if (dot(ng, ns) < 0.0) { ng = -ng; }
  h.front = dot(ng, h.v) > 0.0; if (!h.front) { ng = -ng; ns = -ns; }
  let bend = dot(ns, h.v); if (bend < 0.02) { ns = normalize(ns + h.v * (0.02 - bend)); }
  h.ng = ng; h.ns = ns;
  let ta = bitcast<vec2f>(a1.xy); let t1 = bitcast<vec2f>(b1.xy) - ta; let t2 = bitcast<vec2f>(c1.xy) - ta;
  h.uv = ta + t1 * f.u + t2 * f.v;
  // how u and v grow over the surface, per metre
  let E1 = e1 * world; let E2 = e2 * world; let N = cross(E1, E2); let k = 1.0 / max(dot(N, N), 1e-24); let G1 = cross(E2, N) * k; let G2 = cross(N, E1) * k;
  let gu = G1 * t1.x + G2 * t2.x; let gv = G1 * t1.y + G2 * t2.y;
  var t = gu - ns * dot(gu, ns); if (dot(t, t) < 1e-16) { t = basis(ns)[0]; } h.t = normalize(t);
  var b = gv - ns * dot(gv, ns); b -= h.t * dot(b, h.t) * 0.999; if (dot(b, b) < 1e-16) { b = cross(ns, h.t); } h.b = normalize(b);
  h.px = width; let c = max(dot(ng, h.v), 0.03); let along = h.v - ng * dot(h.v, ng); let la = length(along);
  let A = select(basis(ng)[0], along / max(la, 1e-9), la > 1e-4) * width / c; let B = cross(ng, normalize(A)) * width;
  h.ddx = vec2f(dot(gu, A), dot(gv, A)); h.ddy = vec2f(dot(gu, B), dot(gv, B));
  let ca = unpack4x8unorm(a1.z) * w.x + unpack4x8unorm(b1.z) * w.y + unpack4x8unorm(c1.z) * w.z;
  h.col = vec4f(to_linear(ca.rgb) * to_linear(unpack4x8unorm(info.w).rgb), ca.a);
  h.x = a1.w; h.ix = info.z; h.mat = q.w;
  // Rays that leave from a flat triangle of something round see its neighbours, and the edge of the light becomes a staircase. So they leave from where the round thing would be
  // (Hanika 2021, "Hacking the Shadow Terminator").
  let pb = pa + e1; let pc = pa + e2; let da = po - pa; let db = po - pb; let dc = po - pc; let side = select(-1.0, 1.0, dot(no, go) >= 0.0);
  let up = -(na * min(0.0, dot(da, na)) * w.x + nb * min(0.0, dot(db, nb)) * w.y + nc * min(0.0, dot(dc, nc)) * w.z) * side; h.lift = select(0.0, clamp(dot(up * world, h.ng), 0.0, 0.1), h.front);
  return h;
}
