// Walls, roofs and trim of the houses (part houses): one of the tiling layers of the facades, tinted per vertex.
// uv is in pictures (metres / m.p[0]), so the pictures tile as they come. The pictures are grey with a mean of 0.5 (brick and slats keep their own colour):
// m.p[1] is how much a white tint brightens them, so that tint times picture times gain is the reflectance. m.p[2]: the layer (LAYERS in layers.ts).
// Scans (brick, stone, stucco) also have a height, 0 deepest: m.p[3] is its depth in metres and m.p[4] how much its hollows darken. Seen close, the picture moves with the
// eye as if it were that deep (8 steps along the ray into it), and dirt gathers in the joints.
// col.rgb: tint. col.a: height above the pavement, col.a * 255 * 0.15 - 2 metres.
// x, all of the triangle's first corner: layer | seed << 8 | byte 2 << 16 | wear 0..127 << 24 | under a sill << 31. Where bit 31 is set byte 2 is the height of the
// sill's underside above the pavement (as col.a); in paint (p[5] set) how much of the paint is left; in spray (bit 7 of the layer's byte) its colour and how much is
// left; else the height in decimetres or a sign's mark.
// What a street does to a wall is drawn here: a dirty band at its foot with splashes, patches of other paint over cleaned tags, streaks under sills and from rain,
// dirt on the ledges of trim and paint flaking from it, and large unevenness in every coat.

/** Streaks that run down: noise drawn out up and down, k across per metre. */
fn wall_streak(p: vec3f, k: f32) -> f32 { return noise3(vec3f(p.x * k, p.y * 0.3, p.z * k)); }

/** Where the eye's ray, gone into a surface of this height, meets it: uv, and the height there. `dz`: depth in metres, `size`: metres per picture. */
fn wall_relief(h: Hit, r: u32, dz: f32, size: f32) -> vec3f {
  let top = tex_detail(r, h.uv, h.ddx, h.ddy).r;
  if (dz <= 0.0 || top >= 0.999) { return vec3f(h.uv, top); }
  let vt = vec3f(dot(h.v, h.t), dot(h.v, h.b), max(dot(h.v, h.ns), 0.25));
  let dir = -vt.xy / vt.z * (dz / size);
  var prev = h.uv;
  var pd = 0.0;
  var ph = top;
  for (var i = 1; i <= 8; i++) {
    let fd = f32(i) / 8.0;
    let q = h.uv + dir * fd;
    let hh = tex_detail(r, q, h.ddx, h.ddy).r;
    if (1.0 - hh <= fd) {
      let a = (1.0 - ph) - pd;
      let b = fd - (1.0 - hh);
      let w = a / max(a + b, 1e-5);
      return vec3f(mix(prev, q, w), mix(ph, hh, w));
    }
    prev = q;
    pd = fd;
    ph = hh;
  }
  return vec3f(prev, ph);
}

fn surface_wall(h: Hit, m: Material) -> Surface {
  var uv = h.uv;
  var hgt = 0.6;
  let relief = m.height != NONE;
  if (relief) {
    // the relief only where a pixel is finer than about twice its depth, and only seen from the front
    let dz = select(0.0, m.p[3] * (1.0 - smoothstep(m.p[3] * 0.7, m.p[3] * 2.0, h.px)), h.front);
    let r = wall_relief(h, m.height, dz, m.p[0]);
    uv = r.xy;
    hgt = r.z;
  }
  let c = tex_color(m.color, uv, h.ddx, h.ddy);
  let d = tex_detail(m.detail, uv, h.ddx, h.ddy);
  var s = default_surface(h);
  let layer = u32(m.p[2] + 0.5);
  let seed = f32((h.x >> 8u) & 255u);
  let wear = f32((h.x >> 24u) & 127u) / 127.0;
  let hag = h.col.a * 255.0 * 0.15 - 2.0;
  let P = h.p + vec3f(seed * 7.13, 0.0, seed * 3.71);
  let up = h.ng.y;
  let roof = layer >= 15u && layer <= 19u;
  let wall = (1.0 - smoothstep(0.35, 0.6, abs(up))) * select(1.0, 0.0, roof);
  let fine = clamp(1.0 - h.px * 20.0, 0.0, 1.0);
  let mid = clamp(1.0 - h.px * 4.0, 0.0, 1.0);

  var base = c.rgb * m.p[1] * h.col.rgb * m.base;
  var rough = d.b * m.rough;
  var bump = m.bump;
  var tilt = vec3f(0.0);
  if (layer >= 4u && layer <= 7u && !relief) { bump *= 1.6; }
  // paint over the wall (houses.ts lays it on walls towards neighbours: old signs, the rooms of a house torn down, patches): its colour is p[6..8], and byte 2 of x says
  // how much of it is left. It is gone in blotches where it was thin and faded where it is left, and the picture shows in it as light and shade (p[9]: one over its mean)
  // A mural (p[5] = 2) is paint whose colour is a picture, texture p[10] of the part, laid over p[8] x p[9] metres from (p[6], p[7]) in the wall's uv times p[0]; then
  // p[11] is the one over the mean.
  if (m.p[5] > 0.5) {
    let cover = f32((h.x >> 16u) & 255u) / 255.0;
    let pn = noise3(P * 1.7 + vec3f(13.0)) * 0.45 + noise3(P * 6.5 + vec3f(29.0)) * 0.35 + (noise3(P * 27.0) - 0.5) * 0.4 * fine + 0.1;
    let tq = 0.5 + (0.5 - cover) * 0.6;
    var pk = smoothstep(tq - 0.07, tq + 0.07, pn) * (0.55 + 0.45 * cover);
    var pc = vec3f(m.p[6], m.p[7], m.p[8]);
    var shade = clamp(lum(c.rgb) * m.p[9], 0.7, 1.25);
    if (m.p[5] > 1.5) {
      let mu = (uv * m.p[0] - vec2f(m.p[6], m.p[7])) / vec2f(m.p[8], m.p[9]);
      let sc = vec2f(m.p[0] / m.p[8], m.p[0] / m.p[9]);
      pc = tex_part(m, u32(m.p[10] + 0.5), vec2f(mu.x, 1.0 - mu.y), h.ddx * sc, h.ddy * sc).rgb;
      shade = clamp(lum(c.rgb) * m.p[11], 0.7, 1.25);
      pk *= select(0.0, 1.0, all(mu >= vec2f(0.0)) && all(mu <= vec2f(1.0)));
    }
    base = mix(base, pc * shade * m.base, pk);
    rough = mix(rough, 0.95, pk * 0.5);
  }
  // spray paint (houses.ts sprays tags at the street, bit 7 of x's first byte): byte 2 holds the colour (its low four bits, from the list below), how much of it is
  // left (the next three) and whether it is fresh, sprayed over the painted out patches further down (the top bit). Thin spray sits on the high points and misses the
  // joints, old spray is bleached. Silver is aluminium flakes
  let spray = (h.x & 128u) != 0u;
  let sb = (h.x >> 16u) & 255u;
  var metal = 0.0;
  if (spray) {
    var pal = array<vec3f, 12>(vec3f(0.025, 0.024, 0.023), vec3f(0.78, 0.78, 0.76), vec3f(0.5, 0.52, 0.53), vec3f(0.45, 0.03, 0.025), vec3f(0.03, 0.09, 0.35),
      vec3f(0.55, 0.06, 0.22), vec3f(0.05, 0.3, 0.1), vec3f(0.75, 0.55, 0.05), vec3f(0.7, 0.2, 0.03), vec3f(0.18, 0.06, 0.3), vec3f(0.15, 0.45, 0.7), vec3f(0.32, 0.3, 0.27));
    let ci = min(sb & 15u, 11u);
    let left = f32(((sb >> 4u) & 7u) + 1u) / 8.0;
    let sn = noise3(P * 31.0) * 0.45 + noise3(P * 7.0 + vec3f(41.0)) * 0.25 + hgt * 0.3;
    let thr = 1.0 - left * 1.1;
    let sk = smoothstep(thr - 0.08, thr + 0.08, sn) * wall;
    var pc = pal[ci];
    pc = mix(pc, vec3f(lum(pc)) * 0.9 + vec3f(0.05), (1.0 - left) * 0.5);
    base = mix(base, pc * m.base, sk);
    rough = mix(rough, select(0.75, 0.42, ci == 2u), sk);
    metal = select(0.0, 0.55 * sk, ci == 2u);
  }
  let fresh = spray && (sb & 128u) != 0u;

  // the hollows of a scan: joints and pits get less light than the faces (the paths do not see this relief), and hold dirt
  let hollow = select(0.0, 1.0 - smoothstep(0.08, 0.55, hgt), relief);
  base *= 1.0 - m.p[4] * hollow;

  // no coat is even: large soft blotches, a little warmer or cooler
  let big = noise3(P * 0.31) - 0.5 + 0.5 * (noise3(P * 1.3 + vec3f(5.0)) - 0.5);
  base *= vec3f(1.0 + 0.16 * big, 1.0 + 0.14 * big, 1.0 + 0.11 * big);

  // each house its own dice (from its seed) and its own years (wear: 0 new, 1 run down)
  let dice = hash3(vec3f(seed, 7.0, 3.0));
  let painted = layer <= 3u || layer == 7u || layer == 10u || layer == 12u;
  let boards = layer <= 1u || layer == 13u;
  // how much a wall faces the afternoon sun, south-south-west
  let sw = max(dot(normalize(h.ng.xz + vec2f(1e-5, 0.0)), vec2f(-0.55, -0.83)), 0.0) * wall;

  // stucco mended here and there: patches of a slightly other tone, more on worn houses
  if (layer == 2u && wall > 0.5) {
    let rn = noise3(P * 0.33 + vec3f(seed * 0.37)) + 0.04 * (noise3(P * 6.0) - 0.5);
    let tq = 0.74 - 0.1 * wear;
    let rp = smoothstep(tq, tq + 0.006, rn) * wall;
    let tone = select(0.955, 1.045, noise3(P * 0.11 + vec3f(31.0)) > 0.5);
    base *= mix(1.0, tone, rp);
    rough = mix(rough, rough * 0.9 + 0.1, rp);
  }

  // paint the sun has worked on: bleached towards a chalky grey on the sides that face south and west, more the older the coat
  if (painted && !roof) {
    let fade = clamp(sw * sw * (0.12 + 0.6 * wear) * (0.75 + 0.5 * noise3(P * 0.23 + vec3f(3.0))), 0.0, 0.6);
    base = mix(base, vec3f(lum(base)) * 1.06 + vec3f(0.045), fade);
    rough = mix(rough, 1.0, fade);
  }

  // boards on some worn houses: the paint lifted and gone to the grey wood under it, most on the sunny sides; the lifted edge a dark line
  if (boards && wall > 0.5 && wear > 0.3 && dice.x < 0.3 + 0.5 * wear) {
    // ragged at every size, and longer along the grain than across it
    let L = P * vec3f(1.0, 2.1, 1.0); let q = L + (vec3f(noise3(L * 6.0 + vec3f(5.0)), noise3(L * 6.0 + vec3f(17.0)), noise3(L * 6.0 + vec3f(41.0))) - 0.5) * 0.24 + (vec3f(noise3(L * 23.0), noise3(L * 23.0 + vec3f(9.0)), noise3(L * 23.0 + vec3f(3.0))) - 0.5) * 0.07 * mid;
    let pn = noise3(q * 1.9 + vec3f(seed)) * 0.55 + noise3(q * 6.7) * 0.27 + noise3(q * 21.0) * 0.14 + (noise3(q * 71.0) - 0.5) * 0.12 * fine + 0.03;
    let tq = 0.8 - 0.35 * (wear - 0.3) * (0.35 + 0.65 * sw);
    let peel = smoothstep(tq, tq + 0.012, pn) * wall;
    let rim = (smoothstep(tq - 0.025, tq, pn) - peel) * mid;
    let grain = noise3(vec3f((h.uv.x * m.p[0] + seed) * 1.5, P.y * 60.0, seed));
    let wood = vec3f(0.33, 0.29, 0.24) * (0.75 + 0.5 * grain);
    base = mix(base, wood, peel);
    base *= 1.0 - 0.3 * max(rim, 0.0);
    rough = mix(rough, 0.95, peel);
  }

  if (layer == 3u) {
    // trim: brushed paint over wood, sheet metal or cast stone, never flat
    base *= 1.0 + (noise3(P * 2.7) - 0.5) * 0.16 + (noise3(P * 11.0) - 0.5) * 0.08 * fine;
    tilt = (vec3f(noise3(P * 5.0), noise3(P * 5.0 + vec3f(17.0)), noise3(P * 5.0 + vec3f(31.0))) - 0.5) * 0.1;
    // dirt settles on what faces up, more where the house is worn
    let dirt = smoothstep(0.5, 0.85, up) * (0.35 + 0.4 * wear) * (0.6 + 0.4 * noise3(P * 3.0));
    base *= 1.0 - dirt * vec3f(0.55, 0.58, 0.62);
    rough = mix(rough, 1.0, dirt);
    // flakes: the paint gone from small spots, the grey coat under it or bare wood
    let fl = noise3(P * 9.0) * 0.65 + noise3(P * 31.0) * 0.35;
    let flake = smoothstep(0.8 - 0.08 * wear, 0.83 - 0.08 * wear, fl) * smoothstep(0.55, 0.7, noise3(P * 0.9 + vec3f(9.0))) * fine * (0.4 + wear);
    base = mix(base, vec3f(0.22, 0.2, 0.17), flake * 0.8);
    rough = mix(rough, 0.95, flake);
  }

  // patches of other paint up to 2.6 m: tags painted over, repairs. In cells 2.3 m along the wall, more of them where the house is worn
  if (layer != 3u && wall > 0.5 && hag < 2.6 && hag > 0.04 && !fresh) {                     // nobody rolls over the panels of a shop front
    // how far along the wall: from the picture's place, not from the triangle's own plane, whose tenths of a degree are metres at the far end of the city; and which of a house's four sides it is
    // (turned by 22 degrees, so that no street of the city runs where one side becomes the next)
    let sa = h.uv.x * m.p[0] + seed * 7.13;
    let cell = floor(sa / 2.3);
    let q4 = vec2f(h.ng.x * 0.927 + h.ng.z * 0.375, h.ng.z * 0.927 - h.ng.x * 0.375); let row = select(select(0.0, 2.0, q4.y < 0.0), select(1.0, 3.0, q4.x < 0.0), abs(q4.x) > abs(q4.y));
    let r = hash3(vec3f(cell, seed + row * 17.0, 11.0));
    if (r.x < 0.16 + 0.3 * wear) {
      let r2 = hash3(vec3f(cell, seed + row * 17.0, 23.0));
      let cx = (cell + 0.15 + 0.7 * r.y) * 2.3;
      let edge = 0.015 * (noise3(P * 23.0) - 0.5);
      if (abs(sa - cx) < 0.3 + 0.7 * r.z + edge && hag < 0.7 + 1.6 * r2.x + edge) {
        let flat_ = h.col.rgb * m.p[1] * 0.5 * m.base;
        var pc = flat_ * select(0.84, 1.12, r2.y < 0.25);
        if (r2.y >= 0.5 && r2.y < 0.75) { pc = select(vec3f(0.3, 0.3, 0.29), vec3f(0.44, 0.4, 0.33), r2.z < 0.5); }
        if (r2.y >= 0.75) { pc = select(vec3f(0.12, 0.11, 0.1), vec3f(0.55, 0.53, 0.49), r2.z < 0.4); }
        base = pc * mix(1.0, clamp(lum(c.rgb) * 2.0, 0.6, 1.4), 0.35);
        rough = 0.8;
      }
    }
  }

  // the foot of the wall: splashed from the pavement, kicked and wiped. A dark band about 40 cm high with a ragged top, darkest at the bottom, specks above it
  if (wall > 0.0 && hag < 1.2) {
    let hz = vec3f(P.x, 0.0, P.z);
    let top = 0.4 + (noise3(hz * 1.9) - 0.5) * 0.24 + (noise3(hz * 7.0 + vec3f(3.0)) - 0.5) * 0.08 * mid;
    let band = (1.0 - smoothstep(top - 0.15, top + 0.04, hag)) * wall;
    let foot = (1.0 - smoothstep(0.0, 0.16, hag)) * wall;
    let k = ((0.5 + 0.3 * wear) * band * (0.65 + 0.7 * noise3(P * 4.0)) + 0.3 * foot) * (1.0 + 0.6 * hollow);
    base *= 1.0 - clamp(k, 0.0, 0.85) * vec3f(0.6, 0.63, 0.68);
    rough = mix(rough, 1.0, band * 0.5);
    // drops of a few millimetres, many at the bottom and hardly any above the knee: from three sizes of noise, for one alone shows its squares
    let sp = smoothstep(0.6, 0.78, noise3(P * 137.0) * 0.5 + noise3(P.zxy * 71.0) * 0.3 + noise3(P.yzx * 263.0) * 0.2) * (1.0 - smoothstep(0.02, 0.3 + 0.2 * noise3(hz * 3.0), hag)) * wall * clamp(1.0 - h.px * 300.0, 0.0, 1.0);
    base *= 1.0 - 0.3 * sp;
  }

  // the street's soot and the dust of tyres, up to a metre or two, fading upwards
  if (wall > 0.0 && hag < 2.6) {
    let reach = 1.2 + 0.8 * noise3(vec3f(P.x, 0.0, P.z) * 0.6);
    let k = (1.0 - smoothstep(0.1, reach, hag)) * (0.05 + 0.15 * wear) * wall * (0.8 + 0.4 * noise3(P * 1.1));
    base *= 1.0 - k * vec3f(0.62, 0.64, 0.68);
  }

  // under a sill, a cornice, a belt or a bay (houses.ts finds what hangs over each piece of wall): what rain washes off it runs down in streaks, and a shadow of dirt
  // just under it
  if ((h.x & 0x80000000u) != 0u && wall > 0.0) {
    let below = max(f32((h.x >> 16u) & 255u) * 0.15 - 2.0 - hag, 0.0);
    let st = smoothstep(0.42, 0.78, wall_streak(P, 7.0)) * exp(-below * 1.3) * (0.35 + 0.65 * wear);
    let k = clamp((st * 0.85 + exp(-below * 7.0) * 0.15) * (1.0 + 0.5 * hollow), 0.0, 0.75) * wall;
    base *= 1.0 - k * vec3f(0.55, 0.57, 0.6);
    rough = mix(rough, 1.0, k * 0.5);
  }

  // rain down the whole face, faint
  base *= 1.0 - smoothstep(0.55, 0.9, wall_streak(P, 2.2)) * wall * (0.04 + 0.08 * wear);

  // wet: the foot soaks it up, and what faces up
  if (env.wet > 0.0) {
    let w = env.wet * max((1.0 - smoothstep(0.0, 0.5, hag)) * wall, smoothstep(0.5, 0.9, up) * select(1.0, 0.6, roof));
    base *= 1.0 - 0.35 * w;
    rough = mix(rough, 0.25, w * 0.6);
  }

  s.base = clamp(base, vec3f(0.02), vec3f(0.85));
  s.n = normalize(normal_from(h, d.xy * 2.0 - 1.0, bump) + tilt);
  s.rough = clamp(rough, 0.04, 1.0);
  s.metal = metal;
  s.f0 = 0.04;
  return s;
}
