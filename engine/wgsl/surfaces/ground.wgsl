// The ground (part ground): asphalt, walks, kerbs, paint, joints, soil, grass and steel, all from full-size scans at their real size.
// uv is in metres (flat: x and -z of the world, walls: along and down), so every scan is laid at its own size and turned as the program likes:
// two or three scans at different sizes and angles, mixed by their heights under large noise, so that no repeat shows.
// The pictures' detail has the height (0..1) in its alpha. The ground map of ring A (fine/map.py) adds tyre polish, oil, grime and hollows.
//   m.p[0]  kind: 0 plain scan, 1 asphalt, 2 walk, 3 paint, 4 kerb, 5 joint, 6 steel, 7 tar strip (asphalt with a sealed or open crack on it),
//           8 warning plate (its domes are geometry), 9 concrete gutter (ring A), 10 walk scored by the program, 11 plain scan in fields
//           (10 and 11 where the ground is not cut into slabs, the plain finish: their uv is the round's own, see ground_score and ground_fields),
//           12 units laid by the program: slabs, brick, setts, pavers (ground_units), 13 a walk's concrete in fields (ground_fields)
//   m.p[1]  metres of the material's own scan            m.p[2]  its gain (reflectance wanted / mean of the picture)
//   m.p[3]  second scan: number of its colour in the part's textures (its detail is the next one), -1 for none
//   m.p[4]  its metres                                    m.p[5]  its gain
//   m.p[6]  third scan, as the second                     m.p[7], m.p[8]  its metres and gain
//           (ring A's kerbs instead: the stencils' picture, its width and the height of a row in metres; their uv is their own, metres along
//           the line and up the profile from the foot, and x says what is stencilled: id << 18 | reads backwards << 17 | start in cm)
//   m.p[9]  how much the reflectance strays at large (share)
//   m.p[10] -1: no ground map; else which map: a city tile's (256 m, CONTRACT.md) 512 ((i + 64) 128 + j + 64), ring A's less than 512. The map is
//           the material's own picture (m.height), so that the materials that read none are the same in every tile; in parts made before that
//           (m.height none) it is a picture of the part's, its number p[10] % 512
//   m.p[11] wetness that soaks in: how much darker the scan gets when wet (porous concrete 0.45, asphalt 0.3, paint 0.1)
// col: rgb tint (per slab, per patch, the colour of a painted kerb), a: per kind (walk: dirt, kerb: paint 0..1); paint: rg the way cars go over
//      it (cos and sin of twice its angle), a its age 0..0.3; warning plate: r its number, b 0 where uv is the plate's own (metres from its
//      middle), a 1 on the plate and at a dome's foot, 0 on its top
// A gutter's uv is its own (fine/gutters.py): metres along the kerb and out from its foot; col the panel's tone (its grooves darker), a how
// near the asphalt's edge (1 at it).
// A tar strip's uv is its own (roadwear.py): metres along, -1..1 across + 4 * code (0 sealed, 1 open crack, 2 broken to pieces, 3 and up the
// sealed joint of a patch); its asphalt is laid by the world's plan as everywhere else.

const GROUND_MAP0 = vec2f(670.0, 1975.0);     // ring A's map
const GROUND_MAP_SIZE = 320.0;
const GROUND_CITY0 = vec2f(702.0, 2007.0);    // the corner of city tile 0, 0 (world)
const GROUND_CITY = 256.0;

struct GroundLayer { c: vec3f, n: vec2f, h: f32, r: f32 }

fn ground_rot(a: f32) -> mat2x2f { let c = cos(a); let s = sin(a); return mat2x2f(vec2f(c, s), vec2f(-s, c)); }

// one scan at `metres`, turned by `a` and moved by `o` (in pictures); its normal is turned back into the frame of uv
fn ground_layer(h: Hit, at: vec2f, cref: u32, dref: u32, metres: f32, gain: f32, a: f32, o: vec2f) -> GroundLayer {
  let R = ground_rot(a);
  let uv = R * at / metres + o;
  let dx = R * h.ddx / metres; let dy = R * h.ddy / metres;
  let c = tex_color(cref, uv, dx, dy).rgb * gain;
  let d = tex_detail(dref, uv, dx, dy);
  let n = transpose(R) * (d.xy * 2.0 - 1.0);
  return GroundLayer(c, n, d.w, d.z);
}
// The scans a surface is laid from: 0 its own, 1 its own again, larger and turned, 2 and 3 others of the part (m.p[3], m.p[6]). All in one loop with one place where pictures are read:
// written out for every kind of ground they made the program ten times as long.
var<private> GL: array<GroundLayer, 4>;
// Walls of concrete are cast between boards: the scan shows four by two of them, 1.22 m by 2.44 with their joints and the holes of their ties. Laid as it comes it repeats every five
// metres; here every board of a wall is one of the eight by chance, so that joints meet joints and no two stretches are alike.
const CAST = vec2f(4.88, 4.88); const CAST_AT = vec2f(0.016, 0.288);                      // metres of the scan, and where in it a board begins
fn ground_cast(h: Hit, m: Material) -> bool { return m.p[0] < 0.5 && abs(m.p[1] - 2.71) < 0.01 && abs(h.ns.y) < 0.6; }
fn ground_board(uv: vec2f) -> vec2f { return floor(uv / (CAST / vec2f(4.0, 2.0))); }
fn ground_cast_uv(uv: vec2f) -> vec2f {
  let q = uv / (CAST / vec2f(4.0, 2.0)); let b = floor(q); let r = hash2(vec3f(b, 77.0));
  return (CAST_AT + (floor(r * vec2f(4.0, 2.0)) + q - b) / vec2f(4.0, 2.0)) * CAST;
}
fn ground_layers(h: Hit, m: Material, kind: u32) {
  var turn = vec4f(0.0, 0.0, 0.0, 0.0); var o1 = vec2f(0.0); var o2 = vec2f(0.0); var o3 = vec2f(0.0); var k = 1.0; var ask = 1u;           // turn: angles of the four
  if (kind == 1u || kind == 3u || kind == 7u) { ask |= 14u; k = 1.37; turn = vec4f(0.0, 2.13, 0.83, 0.52); o1 = vec2f(0.37, 0.71); o2 = vec2f(0.19, 0.53); }
  else if (kind == 2u) { ask |= 12u; turn = vec4f(0.0, 0.0, 1.31, 2.7); o2 = vec2f(0.61, 0.17); o3 = vec2f(0.33, 0.9); }
  else if (kind == 4u) { ask |= 4u; turn.z = 1.9; o2 = vec2f(0.4, 0.2); }
  else if (kind == 9u) { ask |= 4u; turn.z = 1.3; o2 = vec2f(0.21, 0.67); }
  else if (kind == 8u) { turn.x = 0.7; }
  else if (kind != 6u) { ask |= 6u; k = 1.41; turn = vec4f(0.0, 1.7, 0.6, 0.0); o1 = vec2f(0.29, 0.63); o2 = vec2f(0.5, 0.1); }
  if (m.p[3] < 0.0) { ask &= ~4u; } if (m.p[6] < 0.0) { ask &= ~8u; }
  // the second scan of concrete is a floor with heaps of old leaves on it: on what looks up, never on a wall or under a bridge
  let boards = ground_cast(h, m); var at = h.uv; if (boards) { ask = 1u; at = ground_cast_uv(h.uv); } else if (kind == 0u && abs(m.p[1] - 2.71) < 0.01 && h.ns.y < 0.6) { ask &= ~4u; }
  while (ask != 0u) {
    let i = firstTrailingBit(ask); ask &= ask - 1u; var c = m.color; var d = m.detail; var metres = select(m.p[1], CAST.x, boards); var gain = m.p[2]; var o = vec2f(0.0);
    if (i == 0u && kind == 8u) { metres *= 0.5; gain = 1.0; o = vec2f(0.3, 0.6); } else if (i == 1u) { metres *= k; o = o1; }
    else if (i == 2u) { let n = u32(m.p[3]); c = texref(m, n); d = texref(m, n + 1u); metres = m.p[4]; gain = m.p[5]; o = o2; } else if (i == 3u) { let n = u32(m.p[6]); c = texref(m, n); d = texref(m, n + 1u); metres = m.p[7]; gain = 1.0; o = o3; }
    GL[i] = ground_layer(h, at, c, d, metres, gain, turn[i], o);
  }
}
// height blend: the layer that stands higher (its own height plus its share) wins, softly over `s`
fn ground_mix(a: GroundLayer, b: GroundLayer, w: f32, s: f32) -> GroundLayer {
  let ha = a.h + (1.0 - w) * 1.2; let hb = b.h + w * 1.2;
  let t = smoothstep(-s, s, hb - ha);
  return GroundLayer(mix(a.c, b.c, t), mix(a.n, b.n, t), mix(a.h, b.h, t), mix(a.r, b.r, t));
}
fn ground_world(h: Hit) -> vec3f { return h.p + ORIGIN; }
// large, slow noise 0..1 over the world's plan
fn ground_noise(p: vec2f, scale: f32) -> f32 { return noise2(p / scale); }
fn ground_fbm(p: vec2f, scale: f32) -> f32 { return 0.55 * noise2(p / scale) + 0.3 * noise2(p / (scale * 0.43) + 17.3) + 0.15 * noise2(p / (scale * 0.19) + 41.7); }

// r tyre polish, g oil, b grime, a hollow in units of 25.5 mm, from the ground map where there is one, at `w` (world plan) seen `px` metres wide
fn ground_map_at(m: Material, w: vec2f, px0: f32) -> vec4f {
  if (m.p[10] < 0.0) { return vec4f(0.0); }
  let code = u32(m.p[10] + 0.5);
  var o = GROUND_MAP0;
  var size = GROUND_MAP_SIZE;
  if (code >= 512u) {
    let t = code / 512u;
    o = GROUND_CITY0 + GROUND_CITY * (vec2f(f32(t / 128u), f32(t % 128u)) - 64.0);
    size = GROUND_CITY;
  }
  let uv = (w - o) / size;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec4f(0.0); }
  let px = vec2f(px0 / size, 0.0);
  if (m.height != NONE) { return tex_detail(m.height, uv, px, px.yx); }
  return tex_part_detail(m, code % 512u, uv, px, px.yx);
}
fn ground_map(h: Hit, m: Material) -> vec4f { return ground_map_at(m, ground_world(h).xz, h.px); }

// small things lying about on a walk: chewing gum pressed flat, bits of leaves. A cell of 30 cm holds at most one.
struct GroundSpot { k: f32, c: vec3f, r: f32 }
fn ground_spots(w: vec2f, dens: f32) -> GroundSpot {
  let g = w / 0.3; let cell = floor(g);
  let rr = hash3(vec3f(cell, 7.0));
  if (rr.x > dens) { return GroundSpot(0.0, vec3f(0.0), 1.0); }
  let ctr = cell + 0.2 + 0.6 * hash2(vec3f(cell, 11.0));
  let rad = (0.006 + 0.01 * rr.y) / 0.3;
  let d = length((g - ctr) * vec2f(1.0, 0.8 + 0.4 * rr.z));
  let wob = 0.85 + 0.3 * noise2(g * 40.0);
  let k = 1.0 - smoothstep(rad * wob * 0.8, rad * wob, d);
  if (rr.z < 0.75) { return GroundSpot(k, vec3f(0.07, 0.068, 0.065) * (0.8 + 0.5 * rr.y), 0.45); }    // gum: dark, a little shiny
  return GroundSpot(k * 0.9, vec3f(0.11, 0.07, 0.035) * (0.7 + 0.6 * rr.y), 0.8);                     // a bit of leaf
}

// water: what soaks in darkens and smooths, what stands is a mirror. depth: how deep the place lies below what water could stand on, mm
fn ground_wet(s0: Surface, h: Hit, soak: f32, depth: f32) -> Surface {
  var s = s0;
  let wet = env.wet;
  if (wet <= 0.0) { return s; }
  let flat = smoothstep(0.75, 0.95, h.ns.y);
  let damp = clamp(wet * 1.6, 0.0, 1.0);
  s.base *= 1.0 - soak * damp;
  s.rough = mix(s.rough, s.rough * 0.45 + 0.08, damp);
  // standing water: the level rises with `wet` to 2.5 mm over the hollows' floor
  let level = wet * 2.5 - 1.0;
  let film = clamp((depth + level) / 0.6, 0.0, 1.0) * flat;
  s.n = normalize(mix(s.n, h.ns, film));
  s.rough = mix(s.rough, 0.03, film);
  s.base *= 1.0 - 0.25 * film;
  s.coat = max(s.coat, film);
  return s;
}

// The asphalt's chippings close up, where the scans hold too little (from some 4 m in): stones of 8 to 12 mm in black binder and sand, some
// still coated, some rubbed bare by tyres (`bare` of them), lighter, a few warm or white, each tipped its own way, the bare ones smoother, a
// few with a face that catches the sun. f colours (its mean 1, so that the road's tone is the same near and far), n slope in uv, r roughness
// (a factor, mean 1), h height (0 in the gaps), v how much of it the pixel sees (fp: its footprint, metres)
struct GroundGrit { f: vec3f, n: vec2f, r: f32, h: f32, v: f32 }
// --- also baked into a map by src/grit.ts, up to the line below: only hash2 and hash3 from outside
const GRIT_CELL = 0.0095; const GRIT_CELLS = 432.0;         // metres a stone has; the pattern repeats after so many (4.1 m)
fn ground_stones(uv: vec2f, fp: f32, bare: f32) -> GroundGrit {
  let q = (uv / GRIT_CELL) - GRIT_CELLS * floor(uv / (GRIT_CELL * GRIT_CELLS)); let i = floor(q);
  var d1 = 9.0; var d2 = 9.0; var o1 = vec2f(0.0); var c1 = vec2f(0.0);
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let c = i + vec2f(f32(x), f32(y)); let cw = c - GRIT_CELLS * floor(c / GRIT_CELLS);
      let o = c + 0.1 + 0.8 * hash2(vec3f(cw, 21.0)); let d = length(q - o);
      if (d < d1) { d2 = d1; d1 = d; o1 = o; c1 = cw; } else if (d < d2) { d2 = d; }
    }
  }
  let e = 0.5 * (d2 - d1);                                  // how far in from the stone's edge, in cells
  let r = hash3(vec3f(c1, 23.0)); let t = hash2(vec3f(c1, 29.0)) - 0.5;
  let gap = 0.02 + 0.05 * r.y; let px = max(fp / GRIT_CELL, 0.02);
  let stone = smoothstep(gap - px, gap + px, e);
  let rim = smoothstep(gap, gap + 0.18, e);
  let b = select(0.0, 1.0, r.x < bare);
  var tint = vec3f(0.98, 1.0, 1.03);
  if (r.z < 0.16) { tint = vec3f(1.14, 0.96, 0.8); } else if (r.z > 0.96) { tint = vec3f(1.22); }
  let fs = mix(vec3f(0.86 + 0.14 * r.y), tint * (1.0 + 0.45 * r.y * r.y), b) * (0.88 + 0.12 * rim);
  let f = mix(vec3f(0.62 * (0.8 + 0.4 * hash2(vec3f(floor(q * 3.7), 41.0)).x)), fs, stone) / (0.83 + 0.166 * bare);     // (means from a count over many stones)
  let n = (normalize(q - o1 + vec2f(1e-4)) * (1.0 - rim) * mix(0.3, 0.42, b) + t * 0.5 * b * rim) * stone;
  let rr = mix(0.95, mix(0.8, select(0.45 + 0.3 * t.x, 0.22, r.z > 0.85), b), stone) / (0.833 - 0.298 * bare);
  return GroundGrit(f, n, rr, stone * (0.4 + 0.6 * rim), 1.0);
}
// --- baked up to here
// Close up stone by stone; from where the pixels grow longer than half a stone (they lie flat on the road: at 8 m ten times as long as wide) from the map, which the card reads along the pixel's whole length.
// Worked out here for one point of it that would draw ripples, so the road used to go soft and smeared from 4 m on.
fn ground_grit(uv: vec2f, fp: f32, bare: f32, dx: vec2f, dy: vec2f) -> GroundGrit {
  let vis = 1.0 - smoothstep(0.003, 0.0085, fp); var g = GroundGrit(vec3f(1.0), vec2f(0.0), 1.0, 0.5, vis);
  if (vis < 1.0) { let k = 1.0 / (GRIT_CELL * GRIT_CELLS); let t = textureSampleGrad(gritMap, smp, uv * k, 0, dx * k, dy * k); let much = 0.3 + 0.85 * bare; g.f = vec3f(1.0 + (t.r * 2.0 - 1.0) * much); g.n = (t.gb * 2.0 - 1.0) * much; g.r = 1.0 + (t.a * 2.0 - 1.0) * much; }
  if (vis > 0.0) { let c = ground_stones(uv, fp, bare); g.f = mix(g.f, c.f, vis); g.n = mix(g.n, c.n, vis); g.r = mix(g.r, c.r, vis); g.h = c.h; }
  return g;
}

// the asphalt before water: its surface and the height of its stones (0..1), for paint and for where water stands
struct GroundDry { s: Surface, h: f32 }
fn ground_asphalt_dry(h: Hit, m: Material, mp: vec4f) -> GroundDry {
  let w = ground_world(h).xz;
  // three asphalts: the material's own at its size, the same 1.37 times larger and turned, a finer one of the same lightness (fresher
  // asphalt is darker, but it comes in patches with straight edges: those are geometry); under the road's own 30 m scan
  let a = GL[0]; let b = GL[1];
  var l = ground_mix(a, b, ground_fbm(w + vec2f(13.0, 7.0), 2.6), 0.08);
  var fresh = 0.0;
  if (m.p[3] >= 0.0) {
    let c = GL[2];
    fresh = smoothstep(0.4, 0.8, ground_fbm(w + vec2f(71.0, 3.0), 7.0));
    l = ground_mix(l, c, fresh, 0.1);
  }
  var col = l.c;
  if (m.p[6] >= 0.0) {
    let big = GL[3];
    col *= mix(vec3f(1.0), big.c / m.p[8], 0.55);
    l.n += big.n * 0.15;
  }
  // age at large: some stretches are lighter, older and greyer
  let age = ground_fbm(w, 23.0);
  col *= 1.0 + m.p[9] * (age - 0.5) * 2.0;
  col = mix(col, vec3f(lum(col)), 0.25 * age);
  var rough = l.r * m.rough;
  // close up the stones themselves: more of them bare where the road is old and in the wheel paths, fewer in fresh patches
  let fp = sqrt(length(h.ddx) * length(h.ddy));
  let g = ground_grit(h.uv, max(length(h.ddx), length(h.ddy)), clamp(0.25 + 0.4 * age + 0.6 * mp.r - 0.2 * fresh, 0.1, 0.9), h.ddx, h.ddy);
  col *= g.f; l.n = l.n * (1.0 - 0.5 * g.v) + g.n; rough *= g.r; l.h = mix(l.h, g.h, 0.25 * g.v);
  // tyre polish: lighter, smoother; grime: browner, darker, rougher
  col *= 1.0 + 0.18 * mp.r;
  rough = mix(rough, rough * 0.72, mp.r);
  var oil = mp.g;
  if (h.px < 0.04) {
    // the map round about, 2 and 8 m wide: lanes near a stop line (their drip line is heavier) and parking lanes (oil but no wheel paths)
    let b1 = ground_map_at(m, w, 2.0); let b2 = ground_map_at(m, w, 8.0);
    // tyres that brake and pull away leave rubber in the wheel paths before the line, in dark smeared bands
    let stop = smoothstep(0.045, 0.1, b1.g) * smoothstep(0.12, 0.5, mp.r);
    let smear = smoothstep(0.3, 0.75, noise2(w * 1.7 + 4.1) * 0.7 + noise2(w * 6.3) * 0.3);
    col = mix(col, vec3f(0.03, 0.029, 0.028), stop * smear * 0.35);
    rough = mix(rough, rough * 0.85, stop * smear);
    // down a parking lane (beside a kerb) oil has dripped between the bays too: a faint run of stains
    let park = smoothstep(0.015, 0.05, b2.g) * (1.0 - smoothstep(0.01, 0.04, b1.r)) * smoothstep(0.01, 0.03, b1.b);
    oil = max(oil, park * 0.25 * smoothstep(0.4, 0.75, ground_fbm(w + 21.0, 0.5)));
  }
  // oil: drips that run together into stains with an edge, darker than the road round them, and single drops beside them
  var stain = smoothstep(0.3, 0.36, oil * (0.45 + noise2(w * 4.1 + 3.7) * 0.7 + select(0.175, noise2(w * 13.0) * 0.35, h.px < 0.05)));
  if (h.px < 0.02 && oil > 0.02) {
    let gd = w / 0.07; let cd = floor(gd); let rd = hash3(vec3f(cd, 31.0));
    if (rd.x < oil * 0.7) {
      let rad = (0.006 + 0.016 * rd.y) / 0.07;
      stain = max(stain, (1.0 - smoothstep(rad * 0.8, rad, length(gd - cd - 0.2 - 0.6 * hash2(vec3f(cd, 37.0))))) * (0.5 + 0.4 * rd.z));
    }
  }
  col *= (1.0 - 0.5 * stain) * (1.0 - 0.2 * oil);
  rough = mix(rough, rough * 0.94, stain);                 // old oil has soaked in: smoother, it mirrored the pale sky and looked like spilt milk
  col = mix(col, col * vec3f(0.78, 0.72, 0.64), mp.b);
  rough = min(1.0, rough + 0.1 * mp.b);
  // old asphalt cracks into blocks a metre or so across: hairlines with a crisp edge, open a few mm, ravelled darker along their rims; water
  // stands in them
  let old = smoothstep(0.55, 0.75, age) * (1.0 - fresh);
  if (old > 0.01 && h.px < 0.05) {
    let qc = w / 0.95 + vec2f(noise2(w * 0.6), noise2(w * 0.6 + 7.7)) * 0.6 + vec2f(noise2(w * 4.0), noise2(w * 4.0 + 3.1)) * 0.05;
    let bc = ground_cells(qc); let dc = bc.x * 0.95;
    let open = old * smoothstep(0.42, 0.58, noise2(w * 0.9 + 11.3)) * step(0.25, bc.y);
    let hw = 0.0007 + 0.0025 * smoothstep(0.3, 0.8, noise2(w * 2.7 + 5.1));
    let k = ground_cover(dc, hw, max(fp, 0.0005)) * open;
    let rimc = (1.0 - smoothstep(hw, hw + 0.012, dc)) * open * 0.35;
    col = mix(col * (1.0 - rimc), vec3f(0.011, 0.0105, 0.01), k * 0.92);
    rough = mix(rough, 0.95, k);
    l.h = mix(l.h, 0.0, k);
  }
  var s = default_surface(h);
  s.base = clamp(col * m.base * h.col.rgb, vec3f(0.02), vec3f(0.85));
  s.n = normal_from(h, l.n, m.bump);
  s.rough = clamp(rough, 0.18, 1.0);
  return GroundDry(s, l.h);
}
// how deep water could stand on asphalt here (mm): the map's hollows (sags, ruts, gutters' dips), a little more in the wheel paths, less on
// the stones' tips; the small noise only breaks the rim, it makes no pools of its own
fn ground_asphalt_depth(w: vec2f, mp: vec4f, hs: f32) -> f32 {
  return mp.a * 25.5 + mp.r * 0.8 + (ground_fbm(w + 5.0, 0.35) - 0.5) * 0.8 - (hs - 0.5) * 0.8 - 0.5;
}
fn ground_asphalt(h: Hit, m: Material, mp: vec4f, d: GroundDry) -> Surface {
  return ground_wet(d.s, h, m.p[11], ground_asphalt_depth(ground_world(h).xz, mp, d.h));
}

// Joints that the program draws where the ground is not cut into slabs (the plain finish): j how much of the pixel lies in a joint, band a
// darker rim along it, tone the slab's own lightness, deep how much lower a joint lies (mm: water stands in it)
struct GroundJoint { j: f32, band: f32, tone: f32, deep: f32 }

// A walk scored in squares of 3 ft (uv: the round's frame of the block's side, metres along it and across): a tooled joint 9 mm wide that
// wanders a little and is filled with dirt, a wider one where one lot's walk ends and the next begins (every 8 squares), each owner's walk a
// little lighter or darker, here and there a single square poured anew
fn ground_score(h: Hit) -> GroundJoint {
  let S = 0.914;
  let q = h.uv + (vec2f(noise2(h.uv * 0.9), noise2(h.uv * 0.9 + vec2f(5.1, 1.7))) - 0.5) * 0.008;
  let g = q / S; let id = floor(g); let e = (0.5 - abs(fract(g) - 0.5)) * S;
  let w = max(h.px, 2e-4);
  let hl = hash1(vec3f(floor(g.x / 8.0), 3.0, 11.0));
  let seam = abs(g.x - 8.0 * round(g.x / 8.0)) * S;
  let hw = 0.0045 * (0.7 + 0.6 * noise2(q * 0.37));
  let j = max(max(ground_cover(e.x, hw, w), ground_cover(e.y, hw, w)), ground_cover(seam, 0.008, w));
  let band = max(ground_cover(e.x, 0.022, w + 0.012), ground_cover(e.y, 0.022, w + 0.012));
  let hs = hash3(vec3f(id, 5.0));
  // each owner's walk was poured in another year: from old and dark (0.75) to new and light (1.3); now and then a square poured again
  var tone = mix(0.75, 1.3, hl * hl * (3.0 - 2.0 * hl)) * (0.96 + 0.08 * hs.x);
  if (hs.y > 0.975) { tone *= 1.18 + 0.1 * hs.z; } else if (hs.y < 0.015) { tone *= 0.8 + 0.08 * hs.z; }
  return GroundJoint(j, band, tone, 2.0 * j);
}

// Concrete poured in fields (lots, yards; uv.y the round's code: the slabs' direction in radians + 4 * their size, 1 for 5 ft, 2 for 10,
// 3 for 13, 4 for 16; below 4 none): sawn joints, each slab a little other, now and then one darker
fn ground_fields(h: Hit) -> GroundJoint {
  let v = floor(h.uv.y / 4.0 + 0.01);
  if (v < 0.5 || v > 4.5) { return GroundJoint(0.0, 0.0, 1.0, 0.0); }
  let size = select(select(select(4.88, 3.96, v < 3.5), 3.05, v < 2.5), 1.52, v < 1.5);
  let q = ground_rot(4.0 * v - h.uv.y) * ground_world(h).xz;
  let g = q / size; let e = (0.5 - abs(fract(g) - 0.5)) * size;
  let w = max(h.px, 2e-4);
  let j = max(ground_cover(e.x, 0.005, w), ground_cover(e.y, 0.005, w));
  let band = max(ground_cover(e.x, 0.03, w + 0.015), ground_cover(e.y, 0.03, w + 0.015)) * 0.5;
  let hs = hash3(vec3f(floor(g), 9.0));
  return GroundJoint(j, band, mix(0.8, 1.22, hs.x) * select(1.0, 0.78, hs.y > 0.95), 1.5 * j);
}
// Units laid by the program, for squares and paths (fine/squares.py; uv as the round gave it, x the pattern, y its direction + 4 * variant):
//   6  granite slabs 3 ft square in panels of 13 ft, round each panel a band 6 in wide of darker stones 26 in long (variant 0..7: how light)
//   7  brick 8 x 4 in in running bond (variant 1: a band of soldiers every 20 ft, 2: the dark brick at the foot of a wall)
//   8  setts in stripes of light and dark (variant 1: wide stripes), sawn stone 60 x 40 cm in courses (2), a course of darker ones (3)
//   9  a reservoir's lid: panels 24 x 20 ft with sealed joints (variant: how light)
//   12 concrete pavers 20 x 10 cm in herringbone      13 granite pavers 60 x 30 cm in running bond      14 brick 8 x 4 in in herringbone
// e: distance to the unit's edge across and along (m), id its number, w the joint's half width and the chamfer's width, tint its own colour
// (the stones of a band, a darker course), stone: a stone among brick
struct GroundUnit { e: vec2f, id: vec2f, w: vec2f, tint: vec3f, stone: f32, pattern: u32 }
fn ground_bond(q: vec2f, L: f32, H: f32, shift: f32, w: vec2f) -> GroundUnit {
  let row = floor(q.y / H); let x = q.x + shift * row * L; let c = floor(x / L);
  return GroundUnit(vec2f((0.5 - abs(fract(x / L) - 0.5)) * L, (0.5 - abs(fract(q.y / H) - 0.5)) * H), vec2f(c, row), w, vec3f(1.0), 0.0, 0u);
}
// herringbone of units W x 2W: one across [0, 2] x [0, 1] and one along [1, 2] x [1, 3] (in W), repeated by (1, -1) and (2, 2)
fn ground_herring(q0: vec2f, W: f32, w: vec2f) -> GroundUnit {
  let q = q0 / W; let a0 = floor(0.25 * (2.0 * q.x - 2.0 * q.y)); let b0 = floor(0.25 * (q.x + q.y));
  for (var da = -1; da <= 1; da++) {
    for (var db = -1; db <= 1; db++) {
      let a = a0 + f32(da); let b = b0 + f32(db); let r = q - vec2f(a + 2.0 * b, -a + 2.0 * b);
      if (r.x >= 0.0 && r.x < 2.0 && r.y >= 0.0 && r.y < 1.0) { return GroundUnit(vec2f(min(r.y, 1.0 - r.y), min(r.x, 2.0 - r.x)) * W, vec2f(a * 2.0, b), w, vec3f(1.0), 0.0, 0u); }
      let s = r - vec2f(1.0, 1.0);
      if (s.x >= 0.0 && s.x < 1.0 && s.y >= 0.0 && s.y < 2.0) { return GroundUnit(vec2f(min(s.x, 1.0 - s.x), min(s.y, 2.0 - s.y)) * W, vec2f(a * 2.0 + 1.0, b), w, vec3f(1.0), 0.0, 0u); }
    }
  }
  return GroundUnit(vec2f(1.0), vec2f(0.0), w, vec3f(1.0), 0.0, 0u);
}
fn ground_units(h: Hit, code: vec2f) -> GroundUnit {
  let pat = u32(code.x + 0.5); let v = floor(code.y / 4.0 + 0.01); let turn = code.y - 4.0 * v;
  let q = ground_rot(-turn) * ground_world(h).xz;
  var u: GroundUnit;
  if (pat == 6u) {
    // panels of 13 ft: a band of 6 in round each of darker stones 26 in long, inside it 3 ft slabs; how light the granite is goes by the variant
    let P = 3.962; let B = 0.152; let a = q / P; let i = floor(a); let f = (a - i) * P; let e = min(f, P - f); let m = min(e.x, e.y);
    if (m < B) {
      let along = select(f.x, f.y, e.x < e.y);
      u = GroundUnit(vec2f(min(B - m, m), (0.5 - abs(fract(along / 0.66) - 0.5)) * 0.66), i * 7.0 + vec2f(floor(along / 0.66), select(5.0, 6.0, e.x < e.y)), vec2f(0.0035, 0.004), vec3f(0.6, 0.585, 0.59), 0.0, pat);
    } else {
      let g = (f - B) / 0.9145;
      u = GroundUnit((0.5 - abs(fract(g) - 0.5)) * 0.9145, i * 7.0 + floor(g), vec2f(0.0035, 0.004), vec3f(1.0), 0.0, pat);
    }
    u.tint *= mix(0.6, 1.4, v / 7.0);
  } else if (pat == 7u) {
    u = ground_bond(q, 0.2032, 0.1016, 0.5, vec2f(0.003, 0.006));
    if (v > 1.5) { u.tint = vec3f(0.38, 0.46, 0.52); }                                       // the dark brick at the foot of a wall
    else if (v > 0.5) {
      // bands of grey stone 24 cm wide every 20 ft, laid in pieces of 2 ft
      let e = abs(fract(q / 6.1) - 0.5) * 6.1; let m = 3.05 - max(e.x, e.y);
      if (m < 0.24) { let along = select(q.y, q.x, e.x < e.y); u = GroundUnit(vec2f(min(m, 0.24 - m), (0.5 - abs(fract(along / 0.61) - 0.5)) * 0.61), vec2f(floor(along / 0.61), floor(q.x / 6.1) * 31.0 + floor(q.y / 6.1)), vec2f(0.003, 0.004), vec3f(1.0), 1.0, pat); }
    }
  } else if (pat == 8u) {
    if (v > 1.5) {
      // sawn stone in courses, or a single course of darker ones along its edge
      u = ground_bond(vec2f(q.y, q.x), 0.6, 0.4, 0.5, vec2f(0.003, 0.003)); u.e = u.e.yx;
      if (v > 2.5) { u.tint = vec3f(0.43); }
    } else {
      // stripes of light and dark setts
      let s = select(0.5125, 1.025, v > 0.5); u = ground_bond(vec2f(q.y, q.x), 0.77, s, 0.5, vec2f(0.005, 0.008)); u.e = u.e.yx;
      if (u.id.y - 8.0 * floor(u.id.y / 8.0) < select(4.0, 3.0, v > 0.5)) { u.tint = vec3f(0.36, 0.37, 0.4); }
    }
  } else if (pat == 9u) {
    u = ground_bond(q, 7.32, 6.1, 0.0, vec2f(0.016, 0.0)); u.tint = vec3f(mix(0.65, 1.35, v / 7.0));
  } else if (pat == 12u) {
    u = ground_herring(q, 0.1, vec2f(0.0015, 0.005));
  } else if (pat == 14u) {
    u = ground_herring(q, 0.1016, vec2f(0.003, 0.006));
  } else {
    u = ground_bond(q, 0.6, 0.3, 0.5, vec2f(0.0025, 0.003));
  }
  u.pattern = pat;
  return u;
}

// What a material is made of, as far as its colour goes, from what every part already holds (kind, the scan's size p[1] and gain p[2]):
// 1 concrete and stone, 2 grass (Grass004 at a lawn's reflectance), 3 the open hills' wild grass (Grass004 at 0.06), 4 ivy, 5 earth, 0 the rest
fn ground_what(m: Material) -> u32 {
  let kind = u32(m.p[0] + 0.5);
  if (kind == 2u || kind == 4u || kind == 5u || kind == 9u || kind == 10u || kind == 11u || kind == 12u || kind == 13u) { return 1u; }
  if (kind != 0u) { return 0u; }
  let me = m.p[1]; let g = m.p[2];
  if (abs(me - 2.71) < 0.01 || abs(me - 2.4) < 0.01 || abs(me - 2.12) < 0.01) { return 1u; }      // concrete_wall_008, granular_ and gravel_concrete
  // park_dirt: earth (0.83) and the beds' soil (0.55) on their own, weeds (0.69) over grass; not the far land (0.69 alone)
  if (abs(me - 3.0) < 0.01 && ((m.p[3] < 0.0 && (abs(g - 0.827) < 0.01 || abs(g - 0.551) < 0.01)) || (m.p[3] >= 0.0 && abs(g - 0.689) < 0.01))) { return 5u; }
  if (abs(me - 2.0) < 0.01) {
    if (abs(g - 1.318) < 0.015) { return 1u; }                                 // floor_pavement as plain paving
    if (g < 0.35) { return 4u; }                                               // ivy
    if (g < 0.47) { return 3u; }
    if (g < 0.6) { return 2u; }
  }
  return 0u;
}
// The scans' concrete, stains and all, is sand-coloured (on a walk (1.24, 0.965, 0.62) times its lightness): San Francisco's is grey and a
// little warm, (0.30, 0.28, 0.25) on average. Each pixel keeps a quarter of how far its colour strays from that, so the stones still show.
fn ground_grey(c: vec3f) -> vec3f {
  let y = lum(c);
  return max(y * vec3f(1.063, 0.993, 0.886) + 0.25 * (c - y * vec3f(1.24, 0.965, 0.62)), vec3f(0.0));
}
// mid September: lawns that are watered stay green, a little duller than the scan (0.06, 0.075, 0.025 on average)
fn ground_lawn(c: vec3f) -> vec3f { return c * vec3f(0.862, 0.838, 1.37); }
// park_dirt is a red earth (its colour (1.41, 0.95, 0.35) times its lightness): the parks' paths and beds here are a grey-brown loam and
// weathered rock, tan to brown. Two fifths of how far each pixel strays stays, so its clods, pebbles and leaves still show
fn ground_earth(c: vec3f) -> vec3f { let y = lum(c); return max(y * vec3f(1.27, 0.97, 0.62) + 0.4 * (c - y * vec3f(1.41, 0.95, 0.35)), vec3f(0.0)); }
// Close up ivy is leaves and dry grass a mat of stalks (undergrowth.wgsl, painted into gritMap's layers 1 and 2): f how light (its mean 1), n slope in uv, id which leaf or stalk
// (0 in the gaps), v how much of a single one the pixel sees. The pattern repeats after 2 m: in patches it lies another way
struct GroundBed { f: f32, n: vec2f, id: f32, v: f32 }
fn ground_bed(h: Hit, layer: i32) -> GroundBed {
  let other = noise2(ground_world(h).xz * 0.9 + 17.0) + 0.35 * noise2(ground_world(h).xz * 3.1) > 0.67;
  let R = ground_rot(select(0.0, 2.2, other)) * 0.5;
  let t = textureSampleGrad(gritMap, smp, R * h.uv + select(0.0, 0.37, other), layer, R * h.ddx, R * h.ddy);
  let mean = textureSampleLevel(gritMap, smp, vec2f(0.5), layer, 11.0).r;      // 0 as long as it isn't painted
  return GroundBed(select(1.0, t.r / max(mean, 0.01), mean > 0.02), transpose(R) * 2.0 * (t.gb * 2.0 - 1.0), t.a, 1.0 - smoothstep(0.004, 0.03, max(length(h.ddx), length(h.ddy))));
}
// the open hills' grass, dry: straw to light brown (0.32, 0.26, 0.15), the scan only for its blades' light and dark; green left in hollows
// and on slopes that face north, where the fog keeps it damp, and in patches
fn ground_dry(h: Hit, c: vec3f, bed: GroundBed) -> vec3f {
  let w = ground_world(h).xz;
  let blade = (1.0 + 0.35 * (pow(clamp(lum(c) / 0.06, 0.0, 3.0), 0.8) - 1.0)) * bed.f * mix(vec3f(1.0), mix(vec3f(1.12, 1.0, 0.8), vec3f(0.86, 0.96, 1.1), bed.id), 0.5 * bed.v);
  let straw = mix(vec3f(0.38, 0.31, 0.185), vec3f(0.27, 0.205, 0.115), smoothstep(0.3, 0.75, ground_fbm(w + vec2f(31.0, 5.0), 9.0)));
  let north = clamp(h.ns.z * 2.5, 0.0, 1.0) * smoothstep(0.85, 0.6, h.ns.y);
  let green = clamp(smoothstep(0.66, 0.85, ground_fbm(w + vec2f(7.0, 61.0), 14.0)) + 0.5 * north, 0.0, 0.8);
  return mix(straw, vec3f(0.075, 0.085, 0.032), green * 0.6) * blade * (0.9 + 0.2 * ground_fbm(w, 1.7));
}

fn ground_joints(s0: Surface, jn: GroundJoint) -> Surface {
  var s = s0;
  s.base *= jn.tone * (1.0 - 0.12 * jn.band);
  s.base = mix(s.base, s.base * vec3f(0.33, 0.31, 0.28), jn.j * 0.88);
  s.rough = mix(s.rough, 0.95, jn.j);
  return s;
}

fn ground_walk(h: Hit, m: Material, mp: vec4f, jn: GroundJoint) -> Surface {
  let w = ground_world(h).xz;
  var l = GL[0];
  if (m.p[3] >= 0.0) {
    let b = GL[2];
    l = ground_mix(l, b, ground_fbm(w + vec2f(3.0, 29.0), 3.3), 0.1);
  }
  var col = l.c;
  // stains: the old floor's mottle, only where large noise wants it, and the slab's own dirt
  if (m.p[6] >= 0.0) {
    let st = GL[3];
    let k = smoothstep(0.45, 0.75, ground_fbm(w + vec2f(51.0, 11.0), 4.0)) * 0.7 + h.col.a * 0.5;
    col *= mix(vec3f(1.0), st.c / m.p[8], k);
  }
  col *= 1.0 + m.p[9] * (ground_fbm(w, 17.0) - 0.5) * 2.0;
  col = ground_grey(col);
  col = mix(col, col * vec3f(0.72, 0.68, 0.6), mp.b * 0.8);
  // the fine finish's slabs bring their tint in col (fine/slabs.py), the same for all of a slab: it seeds how old the slab is, from old and
  // dark (0.7) to poured last year (1.4); most lie between
  if (any(h.col.rgb < vec3f(0.999))) {
    let b = floor(h.col * 255.0 + 0.5); let r = hash1(vec3f(b.x + 256.0 * b.w, b.y, b.z + 17.0));
    col *= select(select(mix(0.86, 1.14, r * 1.0 / 0.84), mix(1.22, 1.4, (r - 0.92) / 0.08), r > 0.92), mix(0.7, 0.8, (r - 0.84) / 0.08), r > 0.84 && r <= 0.92);
  }
  var s = default_surface(h);
  s.base = clamp(col * m.base * h.col.rgb, vec3f(0.02), vec3f(0.85));
  s.n = normal_from(h, l.n, m.bump);
  s.rough = clamp(l.r * m.rough, 0.3, 1.0);
  if (h.ns.y > 0.7) {
    let g = ground_spots(w, 0.05 + 0.1 * h.col.a);
    s.base = mix(s.base, g.c, g.k);
    s.rough = mix(s.rough, g.r, g.k);
  }
  s = ground_joints(s, jn);
  let depth = mp.a * 25.5 + (ground_fbm(w + 9.0, 0.3) - 0.5) * 0.6 - (l.h - 0.5) * 0.6 - 0.6 + jn.deep;
  return ground_wet(s, h, m.p[11], depth);
}

fn ground_paint(h: Hit, m: Material, mp: vec4f, a: GroundDry) -> Surface {
  let w = ground_world(h).xz;
  // col: rg the way cars go over it (cos and sin of twice its angle), a its age (0..0.3)
  let age = h.col.a; let k = age / 0.3;
  let d2 = h.col.rg * 2.0 - 1.0; let th = 0.5 * atan2(d2.y, d2.x);
  let along = vec2f(cos(th), sin(th));
  let q = vec2f(dot(w, along), dot(w, vec2f(-along.y, along.x)));
  // wear, from large to small: patches that weather and feet wear (a few metres), the wheel paths (the map's polish), streaks that tyres rub
  // along the way they go (1 to 3 cm wide, a metre long), flakes of 2 to 10 cm that let go each at its own time (cells of a warped Voronoi),
  // and last the tips of the stones, where paint goes first
  let large = ground_fbm(w + 3.0, 1.6) - 0.5;
  let mid = ground_fbm(w * 3.1 + 7.0, 0.5) - 0.5;
  let streak = noise2(vec2f(q.x / 0.9, q.y / 0.021)) * 0.6 + noise2(vec2f(q.x / 0.3, q.y / 0.008) + 13.1) * 0.4 - 0.5;
  let fw = w / 0.055 + vec2f(noise2(w * 6.0), noise2(w * 6.0 + 3.7)) * 1.3;
  let f1 = ground_cells(fw);
  let f2 = ground_cells(w / 0.021 + vec2f(5.3, 1.1));
  var wear = 0.06 + 0.55 * mp.r + 0.2 * large + 0.1 * mid + age;
  wear += streak * (0.1 + 0.5 * mp.r) + (f1.y - 0.5) * 0.3 + (f2.y - 0.5) * 0.12;
  // the transit lanes' red is a methacrylate with grit in it, not paint: it lasts, and goes first in the wheel paths, little at large
  let red = m.base.r > 4.0 * m.base.g && m.base.g < 0.1;
  if (red) { wear = 0.55 * mp.r + 0.08 * large + 0.6 * age + streak * (0.05 + 0.4 * mp.r) + (f1.y - 0.5) * 0.12 + (f2.y - 0.5) * 0.1 - 0.04; }
  wear = clamp(wear, 0.0, 1.0);
  let cover = 1.0 - smoothstep(1.0 - wear - 0.035, 1.0 - wear + 0.035, a.h * 0.8 + 0.2 * noise2(w * 90.0));
  // the paint: older a little greyer and yellower; rubber off the tyres darkens what is left in streaks, most in the wheel paths and where cars
  // brake; dust greys it everywhere
  var paint = m.base * vec3f(1.0 - 0.05 * k, 1.0 - 0.07 * k, 1.0 - 0.14 * k) * (0.94 + 0.08 * ground_fbm(w, 0.35));
  let rub = clamp((mp.r * 0.8 + mp.g * 0.5) * (0.6 + 1.2 * max(streak, 0.0)) + 0.12 * max(streak, 0.0), 0.0, 1.0);
  paint *= mix(vec3f(1.0), vec3f(0.62, 0.6, 0.58), rub);
  paint = mix(paint, paint * vec3f(0.86, 0.83, 0.78), mp.b * 0.8 + 0.08);
  if (red) { paint *= 0.8 + 0.4 * a.h; }                     // a thin coat: the stones under it show through as grit
  var s = a.s;
  s.base = clamp(mix(a.s.base, paint, cover), vec3f(0.02), vec3f(0.85));
  s.n = normalize(mix(a.s.n, normal_from(h, vec2f(0.0), 0.0), cover * 0.6));
  s.rough = clamp(mix(a.s.rough, m.rough, cover), 0.2, 1.0);
  // paint stands 2.5 mm proud of the asphalt beside it: water stands on it only where the road's own hollow is deeper than that
  let depth = ground_asphalt_depth(w, mp, a.h) - 2.5 * cover;
  return ground_wet(s, h, mix(0.3, m.p[11], cover), depth);
}

fn ground_kerb(h: Hit, m: Material, mp: vec4f) -> Surface {
  let w = ground_world(h);
  var l = GL[0];
  if (m.p[3] >= 0.0) {
    let b = GL[2];
    l = ground_mix(l, b, ground_fbm(w.xz + vec2f(5.0, 2.0), 1.9), 0.1);
  }
  var col = ground_grey(l.c * (1.0 + m.p[9] * (ground_fbm(w.xz, 9.0) - 0.5) * 2.0));
  // the gutter's grime climbs the face
  col = mix(col, col * vec3f(0.75, 0.7, 0.62), clamp(mp.b * 0.8, 0.0, 1.0));
  // a painted kerb: its colour in col.rgb, how much paint in col.a, worn through where the arris is and on the stone's tips
  let arris = smoothstep(0.25, 0.6, h.ns.y) * (1.0 - smoothstep(0.85, 0.97, h.ns.y));
  let worn = clamp(0.2 + 0.6 * arris + 0.4 * (ground_fbm(w.xz * 2.0 + w.y, 0.9) - 0.5), 0.0, 1.0);
  var paint = h.col.a * (1.0 - smoothstep(1.0 - worn - 0.1, 1.0 - worn + 0.1, l.h));
  var rub = 0.0; var ink = 0.0; var box = 0.0;
  if (m.p[6] >= 0.0) {
    let su = h.uv.x; let tu = h.uv.y;
    // tyres that rubbed the face: black rubber low on it, streaked along the line, in the stretches where cars stand; it takes paint off
    let spot = smoothstep(0.52, 0.78, ground_noise(vec2f(su * 0.4, 7.3), 1.0)) * (0.5 + 0.5 * h.col.a);
    let band = smoothstep(0.008, 0.02, tu) * (1.0 - smoothstep(0.045, 0.085, tu));
    let streak = smoothstep(0.3, 0.85, noise2(vec2f(su * 1.7, tu * 160.0))) * (0.6 + 0.4 * noise2(vec2f(su * 9.0, tu * 30.0)));
    rub = clamp(spot * band * streak * 1.2, 0.0, 0.9);
    paint *= 1.0 - 0.6 * rub;
    if (h.x != 0u) {
      // a stencil: which row of the picture (a zone's words, or a quarter of a row with a house number), which way it reads, where it starts
      let id = h.x >> 18u; let back = ((h.x >> 17u) & 1u) == 1u; let s0 = f32(h.x & 0x1ffffu) * 0.01;
      let dir = select(1.0, -1.0, back);
      let num = id >= 16u;
      let lu = (su - s0) * dir / m.p[7];
      let lv = (tu - 0.02) / m.p[8];
      let uw = select(1.0, 0.25, num);
      if (lu >= 0.0 && lu <= uw && lv >= 0.0 && lv <= 1.0) {
        let row = select(f32(id) - 1.0, 12.0 + f32((id - 16u) / 4u), num);
        let u0 = select(0.0, f32((id - 16u) % 4u) * 0.25, num);
        let a = tex_part_detail(m, u32(m.p[6]), vec2f(u0 + lu, (row + 1.0 - lv) / 16.0),
                                vec2f(h.ddx.x * dir / m.p[7], -h.ddx.y / (m.p[8] * 16.0)), vec2f(h.ddy.x * dir / m.p[7], -h.ddy.y / (m.p[8] * 16.0)));
        // stencil paint: thinner than the zone's, a speckled edge where the spray missed, worn on the stone's tips and where tyres rub
        let wear = clamp(0.15 + 0.35 * (ground_fbm(w.xz * 3.0 + w.y * 2.0, 0.4) - 0.5) + 0.8 * rub, 0.0, 1.0);
        let keep = 1.0 - smoothstep(1.0 - wear - 0.12, 1.0 - wear + 0.12, l.h);
        let speck = 0.75 + 0.25 * noise2(w.xz * 700.0 + w.y * 500.0);
        ink = clamp(a.r * 1.3 - 0.15, 0.0, 1.0) * keep * speck * 0.92;
        box = clamp(a.g * 1.3 - 0.15, 0.0, 1.0) * keep * 0.9;
      }
    }
  }
  var s = default_surface(h);
  s.base = mix(col * m.base, h.col.rgb * 0.9, paint);
  // a house number's white box under black digits; a zone's words white on red, green and blue, black on yellow and white
  s.base = mix(s.base, vec3f(0.74, 0.74, 0.71), box);
  let dark = box > 0.0 || (h.col.a > 0.5 && lum(h.col.rgb) > 0.3);
  s.base = mix(s.base, select(vec3f(0.78, 0.78, 0.75), vec3f(0.035, 0.035, 0.035), dark), ink);
  s.base = clamp(mix(s.base, vec3f(0.035, 0.034, 0.032), rub), vec3f(0.02), vec3f(0.85));
  let coat = max(paint, max(box, ink));
  s.n = normal_from(h, l.n * mix(1.0, 0.4, coat), m.bump);
  s.rough = clamp(mix(mix(l.r * m.rough, 0.55, coat), 0.62, rub), 0.3, 1.0);
  let depth = (ground_fbm(w.xz + 9.0, 0.3) - 0.5) * 0.6 - 1.2;
  return ground_wet(s, h, mix(m.p[11], 0.1, paint), depth);
}

fn ground_plain(h: Hit, m: Material, mp: vec4f, jn: GroundJoint) -> Surface {
  let w = ground_world(h).xz;
  var l = GL[0];
  let b = GL[1];
  let boards = ground_cast(h, m);
  if (!boards) {
    l = ground_mix(l, b, ground_fbm(w + vec2f(23.0, 1.0), 3.0), 0.1);
    if (m.p[3] >= 0.0 && !(abs(m.p[1] - 2.71) < 0.01 && h.ns.y < 0.6)) {
      let c = GL[2];
      l = ground_mix(l, c, ground_fbm(w + vec2f(2.0, 41.0), 6.0), 0.1);
    }
  }
  var s = default_surface(h);
  let what = ground_what(m);
  if (boards) {
    // each board its own tone, each pour (two boards high) too; rain has drawn dark runs down it, broad ones and thin ones in them, and years have made it uneven at large
    let q = ground_board(h.uv); let r = hash2(vec3f(q, 5.0)); let pour = hash1(vec3f(floor(q.y * 0.5), floor(q.x / 6.0), 9.0)); let y = h.uv.y;
    let run = smoothstep(0.46, 0.84, noise2(vec2f(h.uv.x * 0.9 + 31.0, y * 0.11))) * (0.35 + 0.65 * smoothstep(0.25, 0.8, noise2(vec2f(h.uv.x * 6.5, y * 0.3 + 9.0))));
    let large = ground_fbm(vec2f(h.uv.x, y * 0.8) + 63.0, 5.5) - 0.5;
    l.c *= (1.0 + 0.15 * (r.x - 0.5) + 0.1 * (pour - 0.5) + 0.42 * large) * mix(vec3f(1.0), vec3f(0.56, 0.565, 0.555), run);
    l.r += 0.08 * run;
  }
  var c = l.c * (1.0 + m.p[9] * (ground_fbm(w, 15.0) - 0.5) * 2.0);
  if (what == 1u) { c = ground_grey(c); } else if (what == 2u || what == 4u) { c = ground_lawn(c); } else if (what == 5u) { c = ground_earth(c); }
  s.base = clamp(c * m.base * h.col.rgb, vec3f(0.02), vec3f(0.85));
  // the open hills are dry; so is grass (the round's meadows share the lawns' material) on a steep bank or high up, where nobody waters it
  var dry = select(0.0, 1.0, what == 3u);
  if (what == 2u) { dry = max(smoothstep(95.0, 135.0, ground_world(h).y), smoothstep(0.95, 0.87, h.ns.y)); }
  // the parks' weedy earth: litter lies in drifts, darker, and where the sun comes in dry grass stands in patches
  if (what == 5u && m.p[3] >= 0.0) { s.base *= mix(0.72, 1.12, ground_fbm(w + vec2f(5.0, 83.0), 2.6)); dry = 0.85 * smoothstep(0.5, 0.62, ground_fbm(w + vec2f(71.0, 13.0), 8.0) + 0.05 * (ground_fbm(w, 0.5) - 0.5)); }
  var slope = l.n; var bed = GroundBed(1.0, vec2f(0.0), 0.0, 0.0);
  if (what == 4u || dry > 0.0) { bed = ground_bed(h, select(2, 1, what == 4u)); }
  if (dry > 0.0) { s.base = mix(s.base, clamp(ground_dry(h, l.c / max(m.p[2], 1e-3) * 0.408, bed) * h.col.rgb, vec3f(0.02), vec3f(0.85)), dry); slope = mix(slope, slope * 0.4 + bed.n, dry); }
  if (what == 4u) {
    // old leaves dark, young ones a lighter yellower green, a few turned; earth and litter in the gaps
    let young = smoothstep(0.55, 1.0, bed.id) * smoothstep(0.3, 0.7, ground_fbm(w + vec2f(3.0, 91.0), 2.3));
    var leaf = mix(vec3f(0.036, 0.054, 0.021), vec3f(0.088, 0.108, 0.034), young) * mix(0.75, 1.25, bed.id); leaf = mix(leaf, vec3f(0.12, 0.08, 0.035), bed.v * smoothstep(0.03, 0.0, abs(bed.id - 0.2)) * 0.8);
    /* it lies in mounds and hollows a hand deep */ let mound = 0.45 + 1.1 * smoothstep(0.25, 0.75, ground_fbm(w + vec2f(11.0, 47.0), 0.6)); s.base = clamp(leaf * (0.8 + 0.4 * ground_fbm(w, 5.0)) * mound * bed.f * (0.6 + 0.4 * h.col.rgb), vec3f(0.004), vec3f(0.6)); slope = bed.n + l.n * 0.25;
  }
  s.n = normal_from(h, slope, m.bump);
  s.rough = clamp(l.r * m.rough, 0.05, 1.0);
  // Grass004's roughness is a blade's own (0.26 on average): a lawn's blades stand every way, so it is three times as rough (else it glints)
  if (what >= 2u && what <= 4u) { s.rough = clamp(l.r * 3.2, 0.6, 1.0); s.f0 = 0.006; }      // nor does the sky mirror in it, however flat one looks (light.wgsl edge)
  if (what == 4u) { s.rough = mix(s.rough, 0.7, bed.v); }
  // loose stuff (earth, chips, sand, gravel) is all small faces every way: the scans' roughness is a grain's own, and with it the sky lay on a hillside like snow
  if (m.p[0] < 0.5 && (what == 5u || what == 0u)) { s.rough = max(s.rough, 0.9); s.f0 = 0.01; }
  if (m.p[0] > 4.5 && m.p[0] < 5.5) {                       // a joint: grit and dirt fill it
    s.base *= vec3f(0.55, 0.52, 0.47);
    s.rough = 0.95;
  }
  s = ground_joints(s, jn);
  let depth = mp.a * 25.5 + (ground_fbm(w + 9.0, 0.3) - 0.5) * 0.6 - 0.4 + select(0.0, 1.5, m.p[0] > 4.5 && m.p[0] < 5.5) + jn.deep;
  return ground_wet(s, h, m.p[11], depth);
}

// Units (ground_units): each its own piece of the scan (moved by its number), its own tone and a tilt of a few mm, a chamfer or arris round it
// that catches the light, sand and dirt in the joint below; brick each its own firing, granite its own block
fn ground_unit_surface(h: Hit, m: Material, mp: vec4f, u: GroundUnit) -> Surface {
  let w = ground_world(h).xz;
  var l = GL[0];
  if (m.p[3] >= 0.0) { l = ground_mix(l, GL[2], ground_fbm(w + vec2f(3.0, 29.0), 2.1), 0.1); }
  let r = hash3(vec3f(u.id, f32(u.pattern)));
  var col = l.c;
  if ((u.pattern == 7u || u.pattern == 14u) && u.stone < 0.5) {
    // fired clay: the scan only for its grain, each brick its own firing between orange-red and red-brown, a few dark ones
    let fire = mix(vec3f(1.12, 1.0, 0.95), vec3f(0.82, 0.66, 0.6), r.x) * select(1.0, 0.6, r.y > 0.9);
    col = vec3f(lum(l.c)) * fire * (0.85 + 0.3 * r.z);
  } else {
    col = ground_grey(col) * (0.88 + 0.24 * r.x);
  }
  var base = m.base;
  if (u.stone > 0.5) { base = vec3f(0.96, 0.95, 0.93) * 1.9; }                            // grey stone in brick: as light as the stone, not the clay
  col *= u.tint;
  col *= 1.0 + m.p[9] * (ground_fbm(w, 13.0) - 0.5) * 2.0;
  col = mix(col, col * vec3f(0.72, 0.68, 0.6), mp.b * 0.8);
  // the joint and the arris: h.px is how much ground a pixel covers, so that from afar they fade into a tone
  let px = max(h.px, 1e-4);
  let d = min(u.e.x, u.e.y);
  let j = ground_cover(d, u.w.x, px);
  let bev = clamp(1.0 - (d - u.w.x) / max(u.w.y, 1e-4), 0.0, 1.0) * step(u.w.x, d) * step(1e-4, u.w.y);
  // dirt that gathers along the joints, more in some places than others
  let dirt = (1.0 - smoothstep(0.0, 0.03, d - u.w.x)) * (0.4 + 0.6 * ground_fbm(w + 7.0, 1.3));
  col *= 1.0 - 0.18 * dirt;
  var s = default_surface(h);
  s.base = clamp(col * base * h.col.rgb, vec3f(0.02), vec3f(0.85));
  // the unit's tilt of a few mm and its arris: the normal leans away from the nearer edge
  let tilt = (r.yz - 0.5) * 0.03;
  let toward = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), u.e.x < u.e.y);
  s.n = normal_from(h, l.n + tilt + toward * bev * 0.35, m.bump);
  s.rough = clamp(l.r * m.rough * (0.93 + 0.14 * r.y), 0.3, 1.0);
  if (h.ns.y > 0.7) {
    let g = ground_spots(w, 0.03);
    s.base = mix(s.base, g.c, g.k);
    s.rough = mix(s.rough, g.r, g.k);
  }
  // the joint: sand and grit, dark, a few mm down; a lid's joints sealed black
  s.base = mix(s.base, select(vec3f(0.11, 0.1, 0.085), vec3f(0.035, 0.034, 0.035), u.pattern == 9u), j * 0.88);
  s.rough = mix(s.rough, 0.95, j);
  let depth = mp.a * 25.5 + (ground_fbm(w + 9.0, 0.3) - 0.5) * 0.6 - (l.h - 0.5) * 0.6 - 0.8 + 3.0 * j + (r.y - 0.5) * 1.2;
  return ground_wet(s, h, m.p[11], depth);
}

// steel: bare where it is grey, rusty where the scan is brown. m.p[9] > 0: a kerb's steel angle, its arris polished bright by tyres and
// shoes, and painted with the kerb (col) except where it is polished
fn ground_steel(h: Hit, m: Material) -> Surface {
  let l = GL[0];
  let w = ground_world(h);
  var rust = clamp((l.c.r - l.c.b) / max(lum(l.c), 0.02) * 1.5, 0.0, 1.0);
  var polish = 0.0; var paint = 0.0;
  if (m.p[9] > 0.0) {
    let arris = smoothstep(0.2, 0.6, h.ns.y) * (1.0 - smoothstep(0.85, 0.98, h.ns.y));
    polish = m.p[9] * arris * smoothstep(0.3, 0.7, ground_fbm(w.xz * 3.0 + w.y, 0.5));
    paint = h.col.a * (1.0 - smoothstep(0.25, 0.75, arris * 0.7 + 0.6 * (ground_fbm(w.xz * 2.0 + w.y, 0.6) - 0.5) + 0.2));
  }
  rust *= 1.0 - polish;
  var s = default_surface(h);
  let bare = mix(vec3f(0.55, 0.55, 0.53), vec3f(0.75, 0.74, 0.72), polish);
  s.base = clamp(mix(mix(bare, l.c, rust) * m.base, h.col.rgb * 0.85, paint), vec3f(0.02), vec3f(0.85));
  s.metal = (1.0 - rust) * (1.0 - paint) * m.metal;
  s.n = normal_from(h, l.n * (1.0 - 0.7 * max(polish, paint)), m.bump);
  s.rough = clamp(mix(mix(mix(0.35, l.r, rust), 0.22, polish), 0.5, paint) * m.rough, 0.15, 1.0);
  return ground_wet(s, h, 0.1, -3.0);
}

// the yellow warning plates: cast polymer with grit in it, its domes as geometry (col.a 1 at their feet and on the plate, 0 on their tops).
// In ring A each plate (2 by 4 ft) brings uv in metres from its middle, x along its long side, its number in col.r and col.b 0: the sun has
// faded some more than others, dirt settles between the domes and round their feet, along the plate's edges and most in its corners, and
// now and then one has cracked across. Shoes scuff and grey the tops and polish them a little.
fn ground_tactile(h: Hit, m: Material, mp: vec4f) -> Surface {
  let w = ground_world(h).xz;
  let own = h.col.b < 0.5;
  let rr = hash3(vec3f(h.col.r * 255.0, 3.0, select(floor(w.x * 0.5), 7.0, own)));
  let l = GL[0];
  let top = 1.0 - h.col.a;
  let n1 = ground_fbm(w + 3.0, 0.7); let n2 = ground_fbm(w * 1.7 + 11.0, 0.12); let n3 = ground_fbm(w + 17.0, 0.05);
  // faded: from the new yellow to a pale, greyish mustard, unevenly
  let fade = clamp(rr.x * 0.9 + 0.3 * (n1 - 0.5), 0.0, 1.0);
  var col = mix(m.base, vec3f(0.42, 0.34, 0.16), fade * 0.6) * (0.93 + 0.12 * n2);
  var edge = 0.0; var corner = 0.0; var crack = 0.0;
  if (own) {
    let ex = 0.61 - abs(h.uv.x); let ey = 0.305 - abs(h.uv.y);
    edge = 1.0 - smoothstep(0.0, 0.035 + 0.05 * n3, min(ex, ey));
    corner = (1.0 - smoothstep(0.0, 0.12 + 0.08 * n1, ex)) * (1.0 - smoothstep(0.0, 0.1 + 0.06 * n2, ey));
    if (rr.y < 0.22) {
      // a crack across, from one long side to the other, wandering; a few millimetres of dirt in it and its rims chipped
      let x0 = (rr.z - 0.5) * 0.9; let sl = (fract(rr.y * 41.3) - 0.5) * 1.2;
      let d = h.uv.x - x0 - sl * h.uv.y - 0.012 * (noise2(vec2f(h.uv.y * 30.0, rr.z * 9.0)) - 0.5) - 0.004 * (noise2(vec2f(h.uv.y * 140.0, 3.0)) - 0.5);
      let hw = 0.0007 + 0.0012 * noise2(vec2f(h.uv.y * 20.0, 5.0));
      crack = ground_cover(d, hw, max(h.px, 1e-4));
      edge = max(edge, (1.0 - smoothstep(hw, hw + 0.006, abs(d))) * 0.6);
    }
  }
  let dirt = clamp((0.2 + 0.6 * mp.b + 0.5 * (n1 - 0.5) + 0.25 * (0.5 - l.h) + 0.25 * fade) * (1.0 - top) + 0.65 * edge + 0.9 * corner, 0.0, 1.0);
  col = mix(col, col * vec3f(0.42, 0.39, 0.34) + vec3f(0.018, 0.016, 0.013), dirt);
  let scuff = top * clamp(0.35 + 0.5 * (n2 - 0.5) + 0.3 * (n1 - 0.5) + 0.2 * fade, 0.0, 1.0);
  col = mix(col, vec3f(lum(col)) * vec3f(0.92, 0.9, 0.86), scuff * 0.45);
  col = mix(col, vec3f(0.015, 0.014, 0.012), crack);
  var s = default_surface(h);
  s.base = clamp(col, vec3f(0.02), vec3f(0.85));
  s.n = normal_from(h, l.n, 0.35 * m.bump);
  s.rough = clamp(mix(m.rough, m.rough * 0.78, scuff) + 0.12 * dirt + 0.1 * fade + crack, 0.25, 1.0);
  let depth = mp.a * 25.5 - 0.8 - 5.0 * top + (n2 - 0.5) * 0.6 + 2.0 * corner;
  return ground_wet(s, h, m.p[11], depth);
}

// the same hit, but with uv as the plan lays it on flat ground (x and -z of the scene), its pixel's footprint and directions to match
fn ground_plan_hit(h: Hit) -> Hit {
  var g = h;
  g.uv = vec2f(h.p.x, -h.p.z);
  let c = max(dot(h.ng, h.v), 0.03); let along = h.v - h.ng * dot(h.v, h.ng); let la = length(along);
  let A = select(basis(h.ng)[0], along / max(la, 1e-9), la > 1e-4) * h.px / c; let B = cross(h.ng, normalize(A)) * h.px;
  g.ddx = vec2f(A.x, -A.z); g.ddy = vec2f(B.x, -B.z);
  g.t = normalize(vec3f(1.0, 0.0, 0.0) - h.ns * h.ns.x);
  g.b = normalize(vec3f(0.0, 0.0, -1.0) + h.ns * h.ns.z);
  return g;
}
// (distance to the nearest border between cells, a number of the cell) of a Voronoi pattern
fn ground_cells(q: vec2f) -> vec2f {
  let i = floor(q); var d1 = 9.0; var d2 = 9.0; var id = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let c = i + vec2f(f32(x), f32(y)); let o = c + hash2(vec3f(c, 3.0)); let d = length(q - o);
      if (d < d1) { d2 = d1; d1 = d; id = hash1(vec3f(c, 5.0)); } else if (d < d2) { d2 = d; }
    }
  }
  return vec2f((d2 - d1) * 0.5, id);
}
// share of a pixel `w` wide that a band of half width `hw` round 0 covers at distance d
fn ground_cover(d: f32, hw: f32, w: f32) -> f32 { return clamp((hw - abs(d)) / max(w, 1e-6) + 0.5, 0.0, 1.0); }

fn ground_tar(h: Hit, m: Material, mp: vec4f, road: Surface) -> Surface {
  var s = road;
  let wp = ground_world(h).xz;
  var code = floor((h.uv.y + 2.0) * 0.25); let v = h.uv.y - 4.0 * code; let sl = h.uv.x;
  if (code > 2.5) { code = 0.0; }
  // metres per unit of v across the strip, and how much of v a pixel spans
  let dv = length(vec2f(h.ddx.y, h.ddy.y)); let W = clamp(h.px / max(dv, 1e-6), 0.01, 1.0); let w = max(dv, 0.0012 / W);
  let side = h.b;
  let n = noise2(wp * 5.3 + 0.3);
  if (code < 0.5) {
    // rubber and bitumen poured from a wand: it swells and thins, runs into the stones at its rim, stands up a little; tyres rub it off the
    // highest stones and dust greys it. Here and in the cracks the road's own roughness stays and the rims lean only a little: smoother,
    // rougher or leaning more, the dark band reads as a pale line in sun from eye height
    let one = select(0.63, 0.17, v > 0.0);
    let e = 0.66 + 0.55 * (noise2(vec2f(sl * 0.42, one)) - 0.5) + 0.0045 / W * (n - 0.5) * 2.0;
    let k = ground_cover(v, e, w);
    let x = min(abs(v) / max(e, 0.05), 1.0);
    let old = smoothstep(0.35, 0.7, noise2(wp * 0.047 + 0.4));
    let worn = smoothstep(0.44, 0.66, noise2(wp * 0.9 + 0.7) * 0.6 + 0.4 * n) * (0.25 + 0.5 * old);
    let tar = mix(vec3f(0.0125, 0.0125, 0.0135), vec3f(0.036, 0.035, 0.034), old) * (0.8 + 0.4 * n);
    s.base = mix(s.base, mix(tar, s.base, worn * 0.55), k);
    s.n = normalize(mix(s.n, normalize(h.ns + side * sign(v) * x * x * x * 0.12), k * (1.0 - worn)));
  } else if (code < 1.5) {
    // the road has torn: a jagged line a few millimetres wide, its rims broken away here and there
    let c = clamp((noise2(vec2f(sl * 0.37, 0.23)) - 0.5) * 1.6 + (noise2(vec2f(sl * 2.3, 0.71)) - 0.5) * 1.1, -0.72, 0.72);
    let d = (v - c) * W;
    let hw = 0.0009 + 0.0062 * smoothstep(0.36, 0.72, noise2(vec2f(sl * 0.8, 0.47)) * 0.65 + 0.35 * n);
    let k = ground_cover(d, hw, w * W);
    let rim = (1.0 - smoothstep(hw, hw + 0.013, abs(d))) * smoothstep(0.35, 0.65, n + 0.12);
    s.base = mix(s.base * (1.0 - 0.42 * rim), vec3f(0.012, 0.011, 0.010), k * 0.95);
    s.n = normalize(s.n + side * sign(c - v) * rim * 0.1);
  } else {
    // where wheels have bent a tired road too often it breaks into pieces a hand wide, the more the nearer the middle
    let much = 1.0 - smoothstep(0.3, 0.98, abs(v) + (noise2(wp * 0.33 + 0.1) - 0.5) * 1.1);
    if (much > 0.01) {
      let q = wp / 0.155 + vec2f(noise2(wp * 0.83), noise2(wp * 0.83 + 0.51)) * 1.5 + vec2f(n, noise2(wp * 5.3 + 0.81)) * 0.34;
      let b = ground_cells(q); let d = b.x * 0.155;
      let more = smoothstep(0.35, 0.65, noise2(wp * 0.71 + 0.33)) * much; let hw = 0.0007 + 0.0038 * more;
      let k = ground_cover(d, hw, w * W) * smoothstep(0.02, 0.3, much);
      let rim = (1.0 - smoothstep(hw, hw + 0.006 + 0.016 * more, d)) * much;
      s.base *= 1.0 + (b.y - 0.5) * 0.16 * much;
      s.base = mix(s.base, vec3f(0.036, 0.033, 0.029), rim * (0.3 + 0.45 * more));
      s.base = mix(s.base, vec3f(0.012, 0.011, 0.010), k * 0.92);
      s.n = normalize(s.n + vec3f(b.y - 0.5, 0.0, fract(b.y * 31.7) - 0.5) * 0.05 * much);
    }
  }
  return s;
}

// a concrete gutter beside the kerb, lower than the asphalt by its lip
fn ground_gutter(h: Hit, m: Material, mp: vec4f) -> Surface {
  let w = ground_world(h);
  let su = h.uv.x; let o = h.uv.y;
  var l = GL[0];
  if (m.p[3] >= 0.0) {
    let b = GL[2];
    l = ground_mix(l, b, ground_fbm(w.xz + vec2f(9.0, 4.0), 1.7), 0.1);
  }
  var col = ground_grey(l.c * (1.0 + m.p[9] * (ground_fbm(w.xz, 5.0) - 0.5) * 2.0));
  // the flow line: water runs along the kerb's foot and leaves silt in streaks along it, browner and darker the nearer the kerb, and a tide
  // line where it stood
  let reach = 0.16 + 0.12 * ground_noise(vec2f(su, 3.1), 2.3);
  let near = 1.0 - smoothstep(0.0, reach, o);
  let streak = noise2(vec2f(su * 0.35, o * 45.0)) * 0.6 + noise2(vec2f(su * 1.3, o * 140.0)) * 0.4;
  let tq = (o - reach) / 0.012;
  let tide = exp(-tq * tq) * smoothstep(0.4, 0.7, noise2(vec2f(su * 0.8, 5.7)));
  let silt = clamp(near * (0.35 + 0.8 * streak) + mp.b * 0.5 + 0.35 * tide, 0.0, 1.0);
  col = mix(col, col * vec3f(0.6, 0.55, 0.47), silt);
  // the asphalt's edge: its fines and tar have bled onto the concrete in a dark, ragged rim
  let rim = smoothstep(0.55, 1.0, h.col.a) * (0.5 + 0.5 * noise2(w.xz * 37.0));
  col = mix(col, col * vec3f(0.45, 0.44, 0.43), rim);
  // oil run off parked cars
  let oil = mp.g * (0.6 + 0.4 * noise2(w.xz * 3.1));
  col *= 1.0 - 0.4 * oil;
  // tyres that rubbed the pan while parking: black streaks along it near the kerb, in the stretches where cars stand
  let spot = smoothstep(0.55, 0.8, ground_noise(vec2f(su * 0.3, 1.7), 1.0));
  let band = smoothstep(0.02, 0.06, o) * (1.0 - smoothstep(0.18, 0.32, o));
  let rs = smoothstep(0.35, 0.85, noise2(vec2f(su * 1.1, o * 55.0))) * (0.6 + 0.4 * noise2(vec2f(su * 7.0, o * 20.0)));
  let rub = clamp(spot * band * rs, 0.0, 0.7);
  col = mix(col, vec3f(0.04, 0.039, 0.037), rub);
  var s = default_surface(h);
  s.base = clamp(col * m.base * h.col.rgb, vec3f(0.02), vec3f(0.85));
  s.n = normal_from(h, l.n, m.bump);
  s.rough = clamp(mix(l.r * m.rough, 0.65, rub) - 0.08 * oil, 0.3, 1.0);
  // grit and bits of leaf the water left at the foot
  if (h.ns.y > 0.7) {
    let g = ground_spots(w.xz, 0.03 + 0.25 * near);
    s.base = mix(s.base, g.c, g.k);
    s.rough = mix(s.rough, g.r, g.k);
  }
  // water stands along the foot and where the pan sags (to the map the gutters are road), less on the stones' tips
  let depth = mp.a * 25.5 + (ground_fbm(w.xz + 9.0, 0.3) - 0.5) * 0.6 - (l.h - 0.5) * 0.6 - 0.5;
  return ground_wet(s, h, m.p[11], depth);
}

// A steep face (the side of a slab, the edge of a tree's bed): the plan's pictures would be drawn out down it like a bar code. It gets them along itself and upwards.
fn ground_upright(h0: Hit) -> Hit {
  var h = h0; let a = normalize(vec3f(-h.ng.z, 0.0, h.ng.x)); let w = ground_world(h); h.uv = vec2f(dot(w, a), w.y); h.ddx = vec2f(h.px, 0.0); h.ddy = vec2f(0.0, h.px / max(abs(dot(h.ng, h.v)), 0.2)); h.t = a; h.b = vec3f(0.0, 1.0, 0.0); return h;
}
// Where the map has a street or a lot climb a bank steeper than any that is paved, the bank is held by sprayed concrete, stained by the rain
fn ground_sprayed(h: Hit, s0: Surface) -> Surface {
  let steep = smoothstep(0.87, 0.76, h.ns.y); if (steep <= 0.0) { return s0; }
  var s = s0; let w = ground_world(h); let run = smoothstep(0.45, 0.8, noise3(vec3f(w.x * 1.1, w.y * 0.13, w.z * 1.1))) * (0.4 + 0.6 * noise3(vec3f(w.x * 6.0, w.y * 0.4, w.z * 6.0)));
  let c = vec3f(0.29, 0.275, 0.245) * (0.72 + 0.56 * fbm3(w * 0.45)) * (0.72 + 0.28 * clamp(lum(s0.base) / 0.12, 0.3, 2.0)) * (1.0 - 0.45 * run);
  s.base = mix(s0.base, c, steep); s.rough = mix(s0.rough, 0.95, steep); return s;
}

fn surface_ground(h0: Hit, m: Material) -> Surface {
  let kind = u32(m.p[0] + 0.5); let mp = ground_map(h0, m); var h = h0; let own = kind == 4u || kind == 8u || kind == 9u;
  // where a picture lies follows from the place itself: at rounded edges the corners' own numbers were half plan, half wall, and drew the picture out into streaks
  var laid = h0; if (abs(h0.ng.y) < 0.5) { laid = ground_upright(h0); } else { laid = ground_plan_hit(h0); } if (!own) { h = laid; }
  // units: each lays its own piece of the scans (moved by its number, 37 m apart)
  var unit: GroundUnit; if (kind == 12u) { unit = ground_units(h, h0.uv); h.uv += (hash2(vec3f(unit.id, 3.0)) - 0.5) * 74.0; }
  if (kind == 8u) { laid = h; } else if (!own) { laid = h; } ground_layers(laid, m, select(kind, 2u, kind == 10u || kind == 12u || kind == 13u));
  let none = GroundJoint(0.0, 0.0, 1.0, 0.0);
  if (kind == 1u || kind == 3u || kind == 7u) {
    // under paint and tar lies the asphalt exactly as the road beside it is laid: where the paint has gone it is that asphalt
    var ma = m; var ha = h; if (kind == 3u) { ma.base = vec3f(1.0); ma.rough = 1.0; ha.col = vec4f(1.0); } let dry = ground_asphalt_dry(ha, ma, mp); if (kind == 3u) { return ground_paint(h, m, mp, dry); }
    let road = ground_asphalt(h, m, mp, dry); if (kind == 7u) { return ground_tar(h0, m, mp, road); } return ground_sprayed(h, road);
  }
  switch (kind) {
    case 2u: { return ground_walk(h, m, mp, none); }
    case 10u: { return ground_walk(h, m, mp, ground_score(h0)); }
    case 11u: { return ground_plain(h, m, mp, ground_fields(h0)); }
    case 12u: { return ground_unit_surface(h, m, mp, unit); }
    case 13u: { return ground_walk(h, m, mp, ground_fields(h0)); }
    case 4u: { return ground_kerb(h, m, mp); }
    case 6u: { return ground_steel(h, m); }
    case 8u: { return ground_tactile(h, m, mp); }
    case 9u: { return ground_gutter(h, m, mp); }
    default: { return ground_plain(h, m, mp, none); }
  }
}
