// What covers the ground close to the eye where no scan holds it: a bed of ivy and a mat of dry grass. Painted once into the layers of gritMap when the page opens
// (src/grit.ts; hash1, hash2 and hash3 come from lib.wgsl), each repeating after BED metres. Both give: r lightness (0 in the gaps), g b slope along u and v
// (half is flat), a which leaf or stalk it is (0 in the gaps).
const BED = 2.0;
const IVY_LAYERS = 4;          // each with a leaf to every one of its cells (ivy_cells() to BED), of 4 to 6.5 cm
const MAT_CELLS = 32.0;        // cells of 6.25 cm
const MAT_STALKS = 15;         // dry stalks to each

fn bed_wrap(c: vec2f, n: f32) -> vec2f { return c - n * floor(c / n); }

fn ivy_cells(layer: i32) -> f32 { return array<f32, 4>(49.0, 31.0, 43.0, 37.0)[layer]; }
struct BedLeaf { d: f32, rank: f32, p: vec2f, turn: vec2f, radius: f32, r: vec3f, th: f32 }
// a leaf of ivy with five lobes: how far inside its outline q lies (cells; negative outside), and the rest of it
fn ivy_leaf(q: vec2f, c: vec2f, layer: i32) -> BedLeaf {
  let k = vec3f(bed_wrap(c, ivy_cells(layer)), 3.0 + f32(layer) * 7.0);
  let r = hash3(k); let s = hash3(k + vec3f(0.0, 0.0, 71.0));
  let o = c + 0.5 + 0.64 * (r.xy - 0.5); let a = 6.2831853 * r.z; let turn = vec2f(cos(a), sin(a));
  let e = q - o; let p = vec2f(e.x * turn.x + e.y * turn.y, -e.x * turn.y + e.y * turn.x);      // x towards the tip
  let l = length(p); let th = atan2(p.y, p.x); let size = 0.4 + 0.27 * s.x;
  let lobe = abs(cos(2.5 * th));
  let rim = size * (0.6 + 0.4 * pow(lobe, 0.8)) * (0.86 + 0.24 * cos(th)) * (1.0 + 0.03 * sin(th * 17.0 + r.z * 30.0));
  var b: BedLeaf; b.d = rim - l; b.rank = 0.45 * f32(layer) + 1.6 * s.y; b.p = p; b.turn = turn; b.radius = size; b.r = vec3f(s.z, r.x, r.y); b.th = th;
  return b;
}
fn ivy_bed(uv: vec2f) -> vec4f {
  var top: BedLeaf; top.rank = -1.0;
  for (var layer = 0; layer < IVY_LAYERS; layer++) { let q = uv / BED * ivy_cells(layer); let i = floor(q); for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let b = ivy_leaf(q, i + vec2f(f32(x), f32(y)), layer); if (b.d > 0.0 && b.rank > top.rank) { top = b; }
  } } }
  // what lies over it shades it round its edge
  var shade = 0.0;
  for (var layer = 0; layer < IVY_LAYERS; layer++) { let q = uv / BED * ivy_cells(layer); let i = floor(q); for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let b = ivy_leaf(q, i + vec2f(f32(x), f32(y)), layer); if (b.rank > top.rank) { shade = max(shade, smoothstep(-0.2, 0.0, b.d) * min(1.0, 0.45 + 0.4 * (b.rank - top.rank))); }
  } } }
  if (top.rank < 0.0) { let n = hash1(vec3f(bed_wrap(floor(uv / BED * 340.0), 340.0), 5.0)); return vec4f(0.05 + 0.06 * n * (1.0 - shade), 0.5, 0.5, 0.0); }
  // veins along the lobes, pale and a little sunken; the leaf bulges between them and is tipped its own way
  let near = round(top.th / 1.2566371) * 1.2566371; let off = abs(sin(top.th - near)) * length(top.p); let vein = (1.0 - smoothstep(0.006, 0.022, off)) * step(length(top.p), top.radius * 0.8);
  let deep = mix(0.42, 1.0, clamp(top.rank / 2.6, 0.0, 1.0));
  let light = deep * (1.0 - 0.62 * shade) * (0.72 + 0.4 * top.r.x) * (1.0 + 0.45 * vein) * (0.88 + 0.12 * smoothstep(0.0, 0.08, top.d));
  let along = top.p / top.radius; var n = along * 0.42 + (top.r.yz - 0.5) * 0.95 + vec2f(0.0, sign(sin(top.th - near)) * 0.35 * (1.0 - smoothstep(0.0, 0.09, off)));
  n = vec2f(n.x * top.turn.x - n.y * top.turn.y, n.x * top.turn.y + n.y * top.turn.x);
  return vec4f(light * 0.7, clamp(n, vec2f(-0.9), vec2f(0.9)) * 0.5 + 0.5, 0.15 + 0.85 * top.r.x);
}

// dry grass lying: stalks every way in several depths over litter and earth
fn dry_mat(uv: vec2f) -> vec4f {
  let q = uv / BED * MAT_CELLS; let i = floor(q); var top = vec4f(-1.0, 0.0, 0.0, 0.0); var id = 0.0; var over = 0.0;      // rank, across, along, half width of the topmost
  var side = vec2f(0.0);
  for (var round = 0; round < 2; round++) {
    for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let c = i + vec2f(f32(x), f32(y)); for (var k = 0; k < MAT_STALKS; k++) {
      let key = vec3f(bed_wrap(c, MAT_CELLS), 100.0 + f32(k)); let r = hash3(key); let s = hash3(key + vec3f(0.0, 0.0, 300.0));
      let e = q - (c + r.xy); let a = 3.1415927 * (r.z + 0.35 * sin(r.z * 6.2831853)); let u = vec2f(cos(a), sin(a)); let reach = 0.45 + 0.5 * s.x;
      let t = dot(e, u); if (abs(t) > reach) { continue; }
      let w = (0.014 + 0.026 * s.y * s.y) * (1.0 - 0.6 * t * t / (reach * reach)); let across = dot(e, vec2f(-u.y, u.x)) - (s.z - 0.5) * 0.5 * (t * t - 0.3 * reach * reach);
      if (round == 0) { if (abs(across) < w && s.z * 0.5 + r.x * 0.5 > top.x) { top = vec4f(s.z * 0.5 + r.x * 0.5, across, t, w); id = r.y; side = vec2f(-u.y, u.x); } }
      else if (s.z * 0.5 + r.x * 0.5 > top.x) { over = max(over, 1.0 - smoothstep(w, w + 0.05, abs(across))); }
    } } }
  }
  if (top.x < 0.0) { let n = hash1(vec3f(bed_wrap(floor(q * 21.0), MAT_CELLS * 21.0), 9.0)); let m = hash2(vec3f(bed_wrap(floor(q * 21.0), MAT_CELLS * 21.0), 13.0)) - 0.5; return vec4f((0.13 + 0.13 * n) * (1.0 - 0.5 * over), m * 0.5 + 0.5, 0.0); }
  let light = mix(0.5, 1.0, smoothstep(0.1, 0.8, top.x)) * (1.0 - 0.5 * over) * (0.7 + 0.45 * id) * (0.8 + 0.2 * sqrt(max(0.0, 1.0 - top.y * top.y / (top.w * top.w))));
  return vec4f(light * 0.8, side * (top.y / top.w) * 0.35 + 0.5, 0.15 + 0.85 * id);
}
