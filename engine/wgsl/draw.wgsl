// Draws which triangle each pixel of the finished picture shows: 1 + its place in the block + 128 times the block's place in `lists` (wgsl/cull.wgsl). What it looks like is asked later (wgsl/fill.wgsl).
struct Which { base: u32, kind: u32, a: u32, b: u32 }                            // first block of this drawing; 0 solid, 1 cut out or with holes, 2 glass
@group(2) @binding(0) var<uniform> which: Which;
@group(2) @binding(1) var<storage, read> lists: array<vec2u>;
struct Corner { @builtin(position) at: vec4f, @location(0) @interpolate(flat) id: u32 }
struct Cut { @builtin(position) at: vec4f, @location(0) @interpolate(flat) id: u32, @location(1) uv: vec2f, @location(2) @interpolate(flat) mat: u32, @location(3) @interpolate(flat) part: vec3u, @location(4) own: vec2f }      // part: middle and quarters that have given way
fn placed(p: vec3f, ii: u32) -> vec4f {
  let q = vec4f(p, 1.0); let v = vec3f(dot(bitcast<vec4f>(words[ii + 3u]), q), dot(bitcast<vec4f>(words[ii + 4u]), q), dot(bitcast<vec4f>(words[ii + 5u]), q)) - env.eye.xyz; let z = dot(v, env.ahead.xyz);
  return vec4f(dot(v, env.right.xyz) / dot(env.right.xyz, env.right.xyz) - 2.0 * env.full.z / env.full.x * z, dot(v, env.up.xyz) / dot(env.up.xyz, env.up.xyz) + 2.0 * env.full.w / env.full.y * z, env.more.w, z);
}
@vertex fn solid(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> Corner {
  var o: Corner; o.at = vec4f(2.0, 2.0, 2.0, 1.0); let at = which.base + k; let e = lists[at]; let t = vi / 3u; if (t > ((e.x >> 17u) & 127u)) { return o; } let tri = e.y + t; if ((btris[tri * 3u].w & select(GLASS | CUTOUT, 0u, which.kind == 2u)) != 0u || (which.kind == 2u && (btris[tri * 3u].w & GLASS) == 0u)) { return o; }
  let ii = env.at0.x + (e.x & 0x1ffffu) * 8u; let c = verts[tris[tri][vi % 3u] * 2u]; var p = bitcast<vec3f>(c.xyz);
  // a room's own walls are there for whoever looks into it, not for whoever stands behind them
  if ((btris[tri * 3u].w & INWARD) != 0u) { let k = tri * 3u; let n = cross(bitcast<vec3f>(btris[k].xyz), bitcast<vec3f>(btris[k + 1u].xyz)); let O = vec4f(env.eye.xyz, 1.0); let eye = vec3f(dot(bitcast<vec4f>(words[ii]), O), dot(bitcast<vec4f>(words[ii + 1u]), O), dot(bitcast<vec4f>(words[ii + 2u]), O)); if (dot(n, eye - bitcast<vec3f>(btris[k + 2u].xyz)) <= 0.0) { return o; } }
  if ((btris[tri * 3u].w & 64u) != 0u) { p += from_oct(c.w) * max(0.0, 0.55 * env.up.w * env.more.x * placed(p, ii).w - 0.006); }      // a wire: at least a pixel wide, or it comes apart into dots
  o.at = placed(p, ii); o.id = ((at << 7u) | t) + 1u; return o;
}
@fragment fn mark(i: Corner) -> @location(0) u32 { return i.id; }
@fragment fn pane(i: Corner) -> @location(1) u32 { return i.id; }
@vertex fn cut(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> Cut {
  var o: Cut; o.at = vec4f(2.0, 2.0, 2.0, 1.0); let at = which.base + k; let e = lists[at]; let t = vi / 3u; if (t > ((e.x >> 17u) & 127u)) { return o; } let tri = e.y + t; let inst = e.x & 0x1ffffu; let ii = env.at0.x + inst * 8u; let f = btris[tri * 3u].w; let w7 = words[ii + 7u]; let hole = select(0u, w7.w, inst < env.moving);
  if ((f & GLASS) != 0u || ((f & CUTOUT) == 0u && hole == 0u)) { return o; } let q = tris[tri]; let c = q[vi % 3u] * 2u; let p = bitcast<vec3f>(verts[c].xyz); o.at = placed(p, ii); o.id = ((at << 7u) | t) + 1u; o.uv = bitcast<vec2f>(verts[c + 1u].xy); o.mat = select(NONE, q.w, (f & CUTOUT) != 0u); o.part = vec3u(w7.y, w7.z, hole); o.own = p.xz; return o;
}
@fragment fn trim(i: Cut) -> @location(0) u32 {
  let w = max(length(dpdx(i.uv)), length(dpdy(i.uv))); if (i.part.z != 0u) { let m = bitcast<vec2f>(i.part.xy); if (((i.part.z >> (select(0u, 1u, i.own.x > m.x) | select(0u, 2u, i.own.y > m.y))) & 1u) != 0u) { discard; } }
  if (i.mat != NONE) {
    // A sprig is lace: averaged over a pixel and cut at a half it becomes a solid blot, and whole crowns hung full of leaves half a metre wide. So it is looked at four times as finely as the pixel is wide: one point of
    // it in every picture, another in the next, and together they are as thin as the sprig.
    let sprig = (words[env.at0.y + i.mat * 8u].y & SPRIG) != 0u;
    let M = bitcast<u32>(env.mist.w); var is = true; var known = false; if (!sprig && M != 0u && w > 1.0 / 128.0) { let k = words[M + (i.mat >> 2u)][i.mat & 3u]; if (k != NONE) { let x = min(vec2u(fract(i.uv) * 128.0), vec2u(127u)); is = ((words[M + k + x.y][x.x >> 5u] >> (x.x & 31u)) & 1u) != 0u; known = true; } }
    if (!known) { is = tex_alpha(words[env.at0.y + i.mat * 8u].z, i.uv, select(w, w * 0.25, sprig)) >= 0.5; } if (!is || (sprig && tufts(i.uv) < 0.43)) { discard; }
  }
  return i.id;
}
