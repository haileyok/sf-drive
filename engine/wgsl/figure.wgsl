// People whose bodies bend. Script says for each figure where it stands and which clips it is in (src/figures.ts); everything per bone, corner, triangle and node happens here, anew in every frame:
//   pose   blends the clips, turns the bones, sets the feet on sloping ground (legs()), and notes for each bone the way from now to one frame ago (the picture's memory follows every limb by it)
//   skin   bends the corners   faces  the triangles as rays want them   fit  the boxes of the search tree, from its lowest nodes to its root   stand  puts body and head among the things that move
// A bent body is a copy of its unit (stream.ts) at a place of its own in the big lists, which are given out anew in every frame.
struct How { bones: u32, frame: u32, figures: u32, head: u32, round: u32, firstNode: u32, back: u32, legs: u32 }       // round: how many times `fit` has run before; firstNode: where the copies' nodes begin; back: number of the first bone among what moves;
                                                                                                                        // legs: the left and right thigh, the cloth between the legs, by eights of bits (shin, foot, toe follow each thigh); 255: none
struct Fig {
  m: array<vec4f, 3>,           // where it stands: three rows, body to scene
  clip: vec4u,                  // first frames of three clips; w: a bit for each that goes in circles
  long: vec4u,                  // how many frames each has; w: number of the person
  at: vec4f,                    // frame of each, with a fraction
  share: vec4f,                 // how much each counts
  turn: vec4f,                  // leaning forward and to its left, looking right and up (radians)
  src: vec4u,                   // the unit's first corner, triangle, node; w: its colour set (figures.ts; people[].sets)
  num: vec4u,                   // how many of each; w: how many tiers its tree has
  dst: vec4u,                   // the copy's first corner, triangle, node; w: number among the moving meshes
  slot: vec4u,                  // places of body and head among what moves; the head's mesh + 1; number of the figure, the same from frame to frame
  first: vec4u,                 // first group of 64 corners and of 64 triangles; number of the entry whose bones it hangs on; 1 + three bones by eights of bits: it is a tail (long hair), whose corners say how far down it they are
  tier: array<vec4u, 4>,        // first node of each tier, from the root on
  fit: array<vec4u, 4>,         // first group of 64 nodes in each round
  ground: vec4f,                // the ground under it in its own space: how it rises along x and along z, its height under the origin, how much the legs follow it (0: as the clips have them)
}
struct Slot { m: array<vec4f, 3>, what: vec4u }
@group(0) @binding(0) var<uniform> H: How;
@group(0) @binding(1) var<storage, read> figs: array<Fig>;
@group(0) @binding(2) var<storage, read> clips: array<vec2u>;                 // per frame: place of the hips by hip height, then a turn for each bone
@group(0) @binding(3) var<storage, read> people: array<vec4f>;                // per person 64 times: from the parent's joint to this one, its number (behind the bones: colour sets, four garments each); then 64 times: joint at rest, share of leaning; w of bone 0: height of the hips
@group(0) @binding(4) var<storage, read_write> bones: array<vec4f>;           // per figure 64 times three rows, rest to posed in the body's space
@group(0) @binding(5) var<storage, read_write> was: array<vec4f>;             // the same in the scene, one frame ago; per figure one row more: which frame and person
@group(0) @binding(6) var<storage, read_write> back: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> verts: array<vec4u>;
@group(0) @binding(8) var<storage, read_write> tris: array<vec4u>;
@group(0) @binding(9) var<storage, read_write> btris: array<vec4u>;
@group(0) @binding(10) var<storage, read_write> nodes: array<vec4u>;
@group(0) @binding(11) var<storage, read_write> boxes: array<vec4f>;          // two for each node of the copies
@group(0) @binding(12) var<storage, read_write> meshes: array<vec4u>;
@group(0) @binding(13) var<storage, read_write> now: array<Slot>;
const B = 64u; const ROWS = 193u;

fn times(a: vec4f, b: vec4f) -> vec4f { return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
fn turned(q: vec4f, v: vec3f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn about(axis: vec3f, a: f32) -> vec4f { return vec4f(axis * sin(a * 0.5), cos(a * 0.5)); }
fn conj(q: vec4f) -> vec4f { return vec4f(-q.xyz, q.w); }
fn nlerp(a: vec4f, b: vec4f, t: f32) -> vec4f { return normalize(mix(a, select(b, -b, dot(a, b) < 0.0), t)); }
/** the shortest turn that takes the way a (of length 1) to b */
fn shortest(a: vec3f, b: vec3f) -> vec4f { let c = dot(a, b); if (c < -0.9999) { return vec4f(normalize(cross(a, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(a.x) > 0.9))), 0.0); } return normalize(vec4f(cross(a, b), 1.0 + c)); }
var<workgroup> local: array<vec4f, 64>; var<workgroup> turn_: array<vec4f, 64>; var<workgroup> joint: array<vec4f, 64>; var<workgroup> hips: vec3f; var<workgroup> dropped: f32;
/**
 * Feet on sloping ground (Fig.ground `g`), on the bones as the clips have them (turn_, joint): where a clip puts a foot over its flat ground, it goes as high over the slope
 * where it touches it (under the ankle, or under the ball of the foot once the heel is up more than the ball). The body comes down as far as the lower of the planted feet
 * needs to reach it (the clip's own stretch of the leg or a little short of its whole length; a foot planted as far as heel or ball is near its height at rest): towards
 * that quickly and back up slowly from the last picture's (`before`, -1: none), so that it does not bob with every step. Each leg reaches with its two bones: the knee bends
 * in the plane it bent in, the leg swings about the hip, and it stretches no farther than the clip had it but softly towards its whole length, so that it never snaps
 * straight. A foot keeps its own turn, tilted with the ground as far as it is planted; the toe goes with it; the cloth between the legs takes half of each thigh's
 * change. On flat ground all stays as it was. Returns how far the body came down.
 */
fn legs(g: vec4f, who: u32, n: u32, before: f32) -> f32 {
  let th = vec2u(H.legs & 255u, (H.legs >> 8u) & 255u); let spare = (H.legs >> 16u) & 255u; var T: array<vec3f, 2>; var plant = vec2f(0.0); var drop = 0.0;
  for (var s = 0u; s < 2u; s++) {
    let t = th[s]; let A = joint[t + 2u].xyz; let ball = joint[t + 3u].xyz; let heel = A.y - people[who + B + t + 2u].y; let lift = ball.y - people[who + B + t + 3u].y;
    let c = mix(A, ball, smoothstep(0.005, 0.03, heel - lift)); T[s] = A + vec3f(0.0, (g.z + g.x * c.x + g.y * c.z) * g.w, 0.0);
    plant[s] = 1.0 - smoothstep(0.02, 0.1, min(heel, lift));
    let d = T[s] - joint[t].xyz; let reach = max(0.97 * (length(people[who + t + 1u].xyz) + length(people[who + t + 2u].xyz)), length(A - joint[t].xyz));
    drop = max(drop, plant[s] * (-d.y - sqrt(max(reach * reach - d.x * d.x - d.z * d.z, 0.0))));
  }
  drop = min(drop, 0.3 * people[who + B].w); if (before >= 0.0) { drop = before + (drop - before) * select(0.06, 0.3, drop > before); }
  for (var i = 0u; i < n; i++) { joint[i].y -= drop; }
  var thigh: array<vec4f, 2>; let up = normalize(vec3f(-g.x, 1.0, -g.y));
  for (var s = 0u; s < 2u; s++) {
    let t = th[s]; let hip = joint[t].xyz; let K = joint[t + 1u].xyz; let A = joint[t + 2u].xyz; let l1 = length(K - hip); let l2 = length(A - K); let L = l1 + l2; thigh[s] = turn_[t];
    var dl = length(T[s] - hip); let top = 0.999 * L; let a0 = min(max(length(A - hip), 0.97 * L), top);
    if (dl > a0) { dl = a0 + (top - a0) * (1.0 - exp(-(dl - a0) / max(top - a0, 1e-5))); }
    dl = max(dl, abs(l1 - l2) + 1e-3);
    // the knee's axis: the plane it bends in, the way the thigh's hinge goes (a knee bent the wrong way a little comes forward); straight: the hinge
    let hinge = turned(turn_[t], vec3f(1.0, 0.0, 0.0)); let c = cross(K - hip, A - K); let side = select(-1.0, 1.0, dot(c, hinge) >= 0.0);
    let axis = select(hinge, normalize(c * side + hinge * 1e-9), dot(c, c) > 1e-6 * l1 * l1 * l2 * l2);
    let bent = side * (3.14159265 - acos(clamp(dot(hip - K, A - K) / (l1 * l2), -1.0, 1.0))); let want = 3.14159265 - acos(clamp((l1 * l1 + l2 * l2 - dl * dl) / (2.0 * l1 * l2), -1.0, 1.0));
    let qk = about(axis, want - bent); let A1 = K + turned(qk, A - K); let qh = shortest(normalize(A1 - hip), normalize(T[s] - hip));
    let foot = turn_[t + 2u]; let toe = turn_[t + 3u]; let qt = nlerp(vec4f(0.0, 0.0, 0.0, 1.0), shortest(vec3f(0.0, 1.0, 0.0), up), plant[s] * g.w);
    turn_[t] = times(qh, turn_[t]); turn_[t + 1u] = times(qh, times(qk, turn_[t + 1u])); turn_[t + 2u] = times(qt, foot); turn_[t + 3u] = times(qt, toe);
    let A2 = hip + turned(qh, A1 - hip);
    joint[t + 1u] = vec4f(hip + turned(qh, K - hip), joint[t + 1u].w); joint[t + 2u] = vec4f(A2, joint[t + 2u].w); joint[t + 3u] = vec4f(A2 + turned(turn_[t + 2u], people[who + t + 3u].xyz), joint[t + 3u].w);
  }
  if (spare < n) { turn_[spare] = times(nlerp(times(turn_[th.x], conj(thigh[0])), times(turn_[th.y], conj(thigh[1])), 0.5), turn_[spare]); }
  return drop;
}
@compute @workgroup_size(64) fn pose(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) b: u32) {
  let f = figs[g.x]; let mine = f.first.z == g.x; let n = select(0u, H.bones, mine); let who = f.long.w * 128u;      // a tail takes the bones of its figure
  if (b < n) {
    var q = vec4f(0.0); var h = vec3f(0.0); var like = vec4f(0.0);
    for (var k = 0u; k < 3u; k++) {
      let s = f.share[k]; if (!(s > 0.0)) { continue; } let i = min(u32(max(f.at[k], 0.0)), f.long[k] - 1u); let part = clamp(f.at[k] - f32(i), 0.0, 1.0); let next = select(min(i + 1u, f.long[k] - 1u), (i + 1u) % f.long[k], ((f.clip.w >> k) & 1u) != 0u);
      for (var e = 0u; e < 2u; e++) {
        let row = (f.clip[k] + select(i, next, e == 1u)) * (n + 1u); let w = s * select(1.0 - part, part, e == 1u); let c = clips[row + 1u + b]; let t = vec4f(unpack2x16snorm(c.x), unpack2x16snorm(c.y));
        if (dot(like, like) == 0.0) { like = t; } q += t * w * select(1.0, -1.0, dot(like, t) < 0.0); if (b == 0u) { let p = clips[row]; h += vec3f(unpack2x16snorm(p.x), unpack2x16snorm(p.y).x) * (32767.0 / 8192.0) * w; }
      }
    }
    q = normalize(q + vec4f(0.0, 0.0, 0.0, 1e-9)); let bend = people[who + B + b].w; let own = people[who + b].w; if (b == 0u) { hips = h; }
    // leaning is spread over the spine (a share below 1), looking over neck and head (1 and more); the shoulders come along by a quarter, or the neck, few triangles high, is wrung through itself
    if (b > 0u && bend > 0.0) { if (bend < 1.0) { q = times(times(times(about(vec3f(0.0, 1.0, 0.0), f.turn.z * bend * 0.25), about(vec3f(1.0, 0.0, 0.0), f.turn.x * bend)), about(vec3f(0.0, 0.0, 1.0), f.turn.y * bend)), q); } else { q = times(times(about(vec3f(0.0, 1.0, 0.0), f.turn.z * (bend - 1.0) * 0.75), about(vec3f(1.0, 0.0, 0.0), -f.turn.w * (bend - 1.0))), q); } }
    local[b] = q; joint[b] = vec4f(people[who + b].xyz, own);
  }
  workgroupBarrier();
  if (b == 0u && mine) {
    turn_[0] = local[0]; let high = people[who + B].w; joint[0] = vec4f(hips * high, 0.0); for (var i = 1u; i < n; i++) { let p = u32(joint[i].w); turn_[i] = times(turn_[p], local[i]); joint[i] = vec4f(joint[p].xyz + turned(turn_[p], joint[i].xyz), joint[i].w); }
    // the body's drop in the last picture, kept beside its stamp (below): -1 where it wasn't there, or was somebody else
    dropped = 0.0; let s = bitcast<vec4u>(was[f.slot.w * ROWS + 192u]); let before = select(-1.0, bitcast<f32>(s.z), s.x + 1u == H.frame && s.y == f.long.w);
    if (f.ground.w > 0.0 && H.legs != 0xffffffffu) { dropped = legs(f.ground, who, n, before); }
  }
  workgroupBarrier();
  let p = f.slot.w * ROWS; let old = vec4u(bitcast<vec4u>(was[p + 192u]));
  if (b < n) {
  let q = turn_[b]; let x = turned(q, vec3f(1.0, 0.0, 0.0)); let y = turned(q, vec3f(0.0, 1.0, 0.0)); let z = turned(q, vec3f(0.0, 0.0, 1.0)); let t = joint[b].xyz - turned(q, people[who + B + b].xyz); let o = (g.x * B + b) * 3u;
  let S = array<vec4f, 3>(vec4f(x.x, y.x, z.x, t.x), vec4f(x.y, y.y, z.y, t.y), vec4f(x.z, y.z, z.z, t.z)); var W: array<vec4f, 3>;
  for (var r = 0u; r < 3u; r++) { bones[o + r] = S[r]; let m = f.m[r]; W[r] = vec4f(m.x * S[0].xyz + m.y * S[1].xyz + m.z * S[2].xyz, dot(m.xyz, t) + m.w); }
  // one frame ago; whoever was not there then, or was somebody else, stands still. The stamp is read by all before one writes it
  let there = old.x + 1u == H.frame && old.y == f.long.w; var A = W; if (there) { for (var r = 0u; r < 3u; r++) { A[r] = was[p + b * 3u + r]; } }
  let X = cross(W[1].xyz, W[2].xyz); let Y = cross(W[2].xyz, W[0].xyz); let Z = cross(W[0].xyz, W[1].xyz); let d = 1.0 / dot(W[0].xyz, X); let T = vec3f(W[0].w, W[1].w, W[2].w); let at = (H.back + f.slot.w * B + b) * 3u;
  for (var r = 0u; r < 3u; r++) { let a = A[r]; let row = (a.x * vec3f(X.x, Y.x, Z.x) + a.y * vec3f(X.y, Y.y, Z.y) + a.z * vec3f(X.z, Y.z, Z.z)) * d; back[at + r] = vec4f(row, a.w - dot(row, T)); was[p + b * 3u + r] = W[r]; }
  }
  storageBarrier(); workgroupBarrier(); if (b == 0u && mine) { was[p + 192u] = bitcast<vec4f>(vec4u(H.frame, f.long.w, bitcast<u32>(dropped), 0u)); }
}

fn unoct(w: u32) -> vec3f { let e = unpack2x16snorm(w); var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y)); let t = max(-n.z, 0.0); n.x += select(t, -t, n.x >= 0.0); n.y += select(t, -t, n.y >= 0.0); return normalize(n); }
fn octed(n0: vec3f) -> u32 { let n = n0 / (abs(n0.x) + abs(n0.y) + abs(n0.z)); var e = n.xy; if (n.z < 0.0) { e = (1.0 - abs(n.yx)) * select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0)); } return pack2x16snorm(e); }
@compute @workgroup_size(64) fn skin(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
  var a = 0u; var z = H.figures; while (z - a > 1u) { let k = (a + z) >> 1u; if (figs[k].first.x <= g.x) { a = k; } else { z = k; } }      // whose group is this?
  let i = (g.x - figs[a].first.x) * 64u + l; if (i >= figs[a].num.x) { return; } let from_ = (figs[a].src.x + i) * 2u; let to = (figs[a].dst.x + i) * 2u; let v = verts[from_]; let w = verts[from_ + 1u];
  let q = w.w; var ka = f32((q >> 18u) & 127u) / 127.0; var kb = f32(q >> 25u) / 127.0; var which = vec3u(q, q >> 6u, q >> 12u) & vec3u(63u); let tail = figs[a].first.w;
  if (tail != 0u) { let down = f32(q >> 24u) / 127.5; which = (vec3u(tail - 1u) >> vec3u(0u, 8u, 16u)) & vec3u(63u); ka = max(0.0, 1.0 - down); kb = 1.0 - abs(1.0 - down); }
  let kc = max(0.0, 1.0 - ka - kb); let of_ = (figs[a].first.z * B + which) * 3u; let oa = of_.x; let ob = of_.y; let oc = of_.z;
  let r0 = bones[oa] * ka + bones[ob] * kb + bones[oc] * kc; let r1 = bones[oa + 1u] * ka + bones[ob + 1u] * kb + bones[oc + 1u] * kc; let r2 = bones[oa + 2u] * ka + bones[ob + 2u] * kb + bones[oc + 2u] * kc;
  let p = vec4f(bitcast<vec3f>(v.xyz), 1.0); let n = unoct(v.w); verts[to] = vec4u(bitcast<vec3u>(vec3f(dot(r0, p), dot(r1, p), dot(r2, p))), octed(normalize(vec3f(dot(r0.xyz, n), dot(r1.xyz, n), dot(r2.xyz, n)) + vec3f(0.0, 1e-9, 0.0))));
  // the figure's colour set (its tint) on the corners of a garment (their colour's alpha 1 to 4): the person's colour for it, in the rows behind the bones
  var c = w; let part = w.z >> 24u; let set_ = H.bones + figs[a].src.w * 4u + part - 1u; let row = select(set_, set_ + H.bones, set_ >= B);      // sixteen sets: eight behind the bones, eight behind their joints
  if (part >= 1u && part <= 4u && figs[a].src.w < 16u && row < B * 2u) { let k = people[figs[a].long.w * 128u + row]; if (k.w > 0.0) { c.z = pack4x8unorm(vec4f(unpack4x8unorm(w.z).rgb * k.rgb, 1.0)); } }
  verts[to + 1u] = c;
}
fn corner(i: u32) -> vec3f { return bitcast<vec3f>(verts[i * 2u].xyz); }
@compute @workgroup_size(64) fn faces(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
  var a = 0u; var z = H.figures; while (z - a > 1u) { let k = (a + z) >> 1u; if (figs[k].first.y <= g.x) { a = k; } else { z = k; } }
  let i = (g.x - figs[a].first.y) * 64u + l; if (i >= figs[a].num.y) { return; } let from_ = figs[a].src.y + i; let to = figs[a].dst.y + i; let t = tris[from_]; let q = t.xyz - figs[a].src.x + figs[a].dst.x; tris[to] = vec4u(q, t.w);
  let A = corner(q.x); btris[to * 3u] = vec4u(bitcast<vec3u>(corner(q.y) - A), btris[from_ * 3u].w); btris[to * 3u + 1u] = vec4u(bitcast<vec3u>(corner(q.z) - A), t.w); btris[to * 3u + 2u] = vec4u(bitcast<vec3u>(A), to);
}
/** The lowest tier of every tree first: a node's boxes are those of its triangles, or of the nodes below it. */
@compute @workgroup_size(32) fn fit(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
  let r = H.round; var a = 0u; var z = H.figures; while (z - a > 1u) { let k = (a + z) >> 1u; if (figs[k].fit[r >> 2u][r & 3u] <= g.x) { a = k; } else { z = k; } }
  let tiers = figs[a].num.w; if (r >= tiers) { return; } let tier = tiers - 1u - r; let begin = figs[a].tier[tier >> 2u][tier & 3u]; var end = figs[a].num.z; if (tier + 1u < tiers) { end = figs[a].tier[(tier + 1u) >> 2u][(tier + 1u) & 3u]; }
  let i = begin + (g.x - figs[a].fit[r >> 2u][r & 3u]) * 32u + l; if (i >= end) { return; }
  let s = (figs[a].src.z + i) * 5u; let n0 = nodes[s]; let n1 = nodes[s + 1u]; let mask = n0.w >> 24u; let own = figs[a].dst.z - H.firstNode; let T = figs[a].dst.y + n1.y;
  var lo = vec3f(1e30); var hi = vec3f(-1e30); var p: array<vec3f, 8>; var q: array<vec3f, 8>; var some = 0u;
  for (var k = 0u; k < 8u; k++) {
    let what = (select(n1.z, n1.w, k > 3u) >> ((k & 3u) * 8u)) & 255u; if (what == 0u) { continue; } var A = vec3f(1e30); var Z = vec3f(-1e30);
    if (((mask >> k) & 1u) != 0u) { let o = (own + n1.x + countOneBits(mask & ((1u << k) - 1u))) * 2u; A = boxes[o].xyz; Z = boxes[o + 1u].xyz; }
    else { let c = countOneBits(what >> 5u); for (var t = 0u; t < c; t++) { let o = (T + (what & 31u) + t) * 3u; let c0 = bitcast<vec3f>(btris[o + 2u].xyz); let c1 = c0 + bitcast<vec3f>(btris[o].xyz); let c2 = c0 + bitcast<vec3f>(btris[o + 1u].xyz); A = min(A, min(c0, min(c1, c2))); Z = max(Z, max(c0, max(c1, c2))); } A -= 1e-5; Z += 1e-5; }
    p[k] = A; q[k] = Z; some |= 1u << k; lo = min(lo, A); hi = max(hi, Z);
  }
  boxes[(own + i) * 2u] = vec4f(lo, 0.0); boxes[(own + i) * 2u + 1u] = vec4f(hi, 0.0);
  let e = ceil(log2(max(hi - lo, vec3f(1e-5)) / 254.0)); let step = exp2(e); var w: array<u32, 12>;
  for (var k = 0u; k < 8u; k++) { if (((some >> k) & 1u) == 0u) { continue; } let x = k >> 2u; let sh = (k & 3u) * 8u; let l8 = vec3u(clamp(floor((p[k] - lo) / step), vec3f(0.0), vec3f(255.0))); let h8 = vec3u(clamp(ceil((q[k] - lo) / step), vec3f(0.0), vec3f(255.0))); for (var c = 0u; c < 3u; c++) { w[c * 2u + x] |= l8[c] << sh; w[6u + c * 2u + x] |= h8[c] << sh; } }
  let d = (figs[a].dst.z + i) * 5u; let ex = vec3u(vec3i(e) + 127); nodes[d] = vec4u(bitcast<vec3u>(lo), ex.x | (ex.y << 8u) | (ex.z << 16u) | (mask << 24u)); nodes[d + 1u] = n1; nodes[d + 2u] = vec4u(w[0], w[1], w[2], w[3]); nodes[d + 3u] = vec4u(w[4], w[5], w[6], w[7]); nodes[d + 4u] = vec4u(w[8], w[9], w[10], w[11]);
}
@compute @workgroup_size(16) fn stand(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= H.figures) { return; } let f = figs[i]; let o = (f.dst.z - H.firstNode) * 2u; let e = f.dst.w * 3u;
  meshes[e] = vec4u(f.dst.z, f.dst.y, f.num.y, 0u); meshes[e + 1u] = bitcast<vec4u>(boxes[o]); meshes[e + 2u] = bitcast<vec4u>(boxes[o + 1u]);
  let bone = H.back + f.slot.w * B + 1u; now[f.slot.x] = Slot(f.m, vec4u(f.dst.w + 1u, 0u, 0xffffffffu, select(bone, 0x80000000u | (bone + ((f.first.w - 1u) & 63u)), f.first.w != 0u)));
  if (f.slot.z != 0u) { let h = (i * B + H.head) * 3u; var W: array<vec4f, 3>; let a = bones[h]; let b = bones[h + 1u]; let c = bones[h + 2u]; for (var r = 0u; r < 3u; r++) { let m = f.m[r]; W[r] = m.x * a + m.y * b + m.z * c + vec4f(0.0, 0.0, 0.0, m.w); } now[f.slot.y] = Slot(W, vec4u(f.slot.z, 0u, 0xffffffffu, 0u)); }
}
