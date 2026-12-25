// Items (part items): every thing the ITEMS track places, shaded as in the game (src/world/items.ts, blender/items/look.py), without its painted light.
// One material per surface layer or label; what changes within it comes per corner:
//   col.rgb  tint, the true mean colour (sRGB in the file)        col.a  byte 128 + dirt * 127, or 128 - wear * 128
//   x        metal | roughness << 8, bytes (on a label the metal byte 17 or 34 marks a twig of a bush: no metal there)
// Layers (p[3] = 0): uv in their pictures (metres / p[1], v down). color = colour / its mean * 0.3, so base = picture / 0.3 * tint.
//   detail: r,g = normal x,y with green UP in the picture (OpenGL); b = roughness around 0.5, added to the corner's. height: r.
// Labels (p[3] = 1): their own picture, uv 0..1, p[1], p[2] its size in metres; no detail, no height.
// Lenses (p[3] = 4 on a layer, 5 on a label): shine with m.emit cd/m² in the colour of their tint (labels: of their picture) at the material's
//   hours (`when`); they are `lit` when a light in `lights` stands for them.
// p: [0] share of light that comes through (thin)  [1] [2] metres of the picture  [3] mode  [4..6] colour under the paint
//    [7] its metal  [8] its roughness  [9..11] colour of what settles on it.
// textures[0]: the grime's height, read at uv in metres / 0.65: it breaks up wear and dirt, so that they gather in hollows and leave the high spots.
fn surface_items(h: Hit, m: Material) -> Surface {
  var s = default_surface(h);
  let mode = u32(m.p[3] + 0.5);
  let label = (mode & 1u) != 0u;
  let lens = mode >= 4u;
  let c = tex_color(m.color, h.uv, h.ddx, h.ddy);
  var d = vec4f(0.5, 0.5, 0.5, 1.0);
  var hgt = 0.5;
  if (!label) { d = tex_detail(m.detail, h.uv, h.ddx, h.ddy); hgt = tex_detail(m.height, h.uv, h.ddx, h.ddy).r; }
  let k = vec2f(m.p[1], m.p[2]) / 0.65;
  let g = tex_part_detail(m, 0u, h.uv * k, h.ddx * k, h.ddy * k).r;
  let mb = h.x & 255u;
  let twig = label && mb > 7u && mb < 40u;
  var base = select(c.rgb / 0.3, c.rgb, label) * h.col.rgb;
  var metal = select(f32(mb) / 255.0, 0.0, twig);
  var rough = f32((h.x >> 8u) & 255u) / 255.0 + select(d.b - 0.5, 0.0, label);
  let sg = h.col.a * 255.0;
  let dirt = max(0.0, sg - 128.0) / 127.0;
  let wear = max(0.0, 128.0 - sg) / 128.0;
  if (!lens) {                                     // worn through to what is under the paint, at edges and where hands go (not on glass)
    let W = smoothstep(0.0, 0.15, wear * 1.15 - 0.45 * (1.0 - hgt) - 0.55 * (1.0 - g));
    base = mix(base, vec3f(m.p[4], m.p[5], m.p[6]), W);
    metal = mix(metal, m.p[7], W);
    rough = mix(rough, m.p[8], W);
  }
  let D = smoothstep(0.0, 0.60, dirt * 1.60 - 0.40 * hgt - 0.60 * g) * 0.85;      // dirt in the hollows, at the foot and where water runs
  base = mix(base, vec3f(m.p[9], m.p[10], m.p[11]) * (0.6 + 0.8 * g), D);
  rough = mix(rough, 0.95, D);
  metal *= 1.0 - D;
  if (env.wet > 0.0 && (m.flags & THIN) == 0u) {   // rain: what looks up soaks it up and goes darker and slick; iron only slick
    let w = min(1.0, env.wet * 1.5) * smoothstep(0.25, 0.9, h.ns.y);
    base *= 1.0 - 0.45 * w * rough * (1.0 - 0.7 * metal);
    rough = mix(rough, min(rough, 0.22 + 0.20 * hgt), 0.85 * w);
  }
  s.base = clamp(base * m.base, vec3f(0.02), vec3f(0.85));
  s.metal = clamp(metal * m.metal, 0.0, 1.0);
  s.rough = clamp(rough * m.rough, 0.04, 1.0);
  if (!label) { s.n = normal_from(h, vec2f(d.x * 2.0 - 1.0, 1.0 - d.y * 2.0), m.bump); }
  if ((m.flags & THIN) != 0u) { s.through = s.base * m.p[0]; }
  if (label && (m.flags & THIN) != 0u && (m.flags & CUTOUT) != 0u) { s.f0 = 0.02; s.rough = max(s.rough, 0.62); }      // leaves and petals: their wax is no lacquer (they looked grey where the sky lay in them)
  // the solid body in a bush (a label 0.7 m square that isn't thin): near by it stands for the shade between the twigs, matt and dark; the sky in it made it a grey stone
  if (label && (m.flags & THIN) == 0u && abs(m.p[1] - 0.7) < 1e-3 && abs(m.p[2] - 0.7) < 1e-3) { s.base = clamp(base * vec3f(1.05, 1.0, 0.8) * mix(0.45, 1.0, smoothstep(0.003, 0.02, h.px)), vec3f(0.004), vec3f(0.85)); s.f0 = 0.004; s.rough = 1.0; }
  if (twig) { s.f0 = 0.02; s.rough = max(s.rough, 0.75); }
  if (lens) {
    let t = h.col.rgb / max(max(h.col.r, h.col.g), max(h.col.b, 1e-4));
    s.emit = select(vec3f(0.0), m.emit * select(t, c.rgb * t, label), burns(m, h.x));
  }
  return s;
}
