// Water (family water): the bay, the lakes and ponds of the ground parts (engine/export/ground.mjs). A surface one sees a little into, raised
// by the wind into waves; the rays do the rest: what it mirrors (the sky, the hills, the city's lights at night) is stretched into streaks by
// the waves and by the roughness that stands for the ones smaller than a pixel.
//   waves: twenty trains, their lengths from 6 cm to 14 m (a fetch of a few km at 3-8 m/s: the bay's chop, no swell), the way the wind
//          blows give or take a spread that is wider for the short ones; each as steep as the others (an equilibrium range: every octave
//          the same share of the slopes, Cox and Munk's 0.003 + 0.00512 U all told), moving at the speed deep water gives its length.
//          Gusts pass over in patches that roughen the short ones (cat's paws). Trains shorter than three pixels are not drawn: their
//          slopes go into the roughness (GGX alpha = the square root of their mean square slope, the capillaries' always).
//   colour: what the water sends back from below, darker and greener out deep, lighter and browner where the shore is near (the ground map's
//          b on water: the distance to the shore, 16 b^2 m, fine/map.py); none beyond the maps: deep
//   foam: a lacy band where the water meets the shore, the rocks and the piers' edges, that comes and goes with the waves running up
// m.p[0] wind m/s (0: by the hour, 3 at night to 7 in the afternoon's sea breeze), p[1] the way the waves go (radians in the plan, 0 = +z,
// the prevailing westerly: east), p[2..4] colour deep, p[5..7] colour by the shore, p[8] foam 0..1, p[9] 0, p[10] the ground map (as ground's
// p[10]), p[11] fetch: 1 the bay, small for a pond (its waves shorter and lower)
const WATER_MAP0 = vec2f(670.0, 1975.0);
const WATER_CITY0 = vec2f(702.0, 2007.0);

fn water_map(m: Material, w: vec2f, px0: f32) -> vec4f {
  if (m.p[10] < 0.0 || m.height == NONE) { return vec4f(0.0, 0.0, 1.0, 0.0); }
  let code = u32(m.p[10] + 0.5);
  var o = WATER_MAP0; var size = 320.0;
  if (code >= 512u) { let t = code / 512u; o = WATER_CITY0 + 256.0 * (vec2f(f32(t / 128u), f32(t % 128u)) - 64.0); size = 256.0; }
  let uv = (w - o) / size;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec4f(0.0, 0.0, 1.0, 0.0); }
  let px = vec2f(max(px0, 0.25) / size, 0.0);
  return tex_detail(m.height, uv, px, px.yx);
}

struct WaterWaves { g: vec2f, s2: f32, crest: f32 }
// the slope (dh/dx, dh/dz) of the resolved trains at plan point w, the mean square slope of those left out, how near a crest of the long ones
fn water_waves(w: vec2f, t: f32, wind: f32, dir: f32, fetch: f32, px: f32) -> WaterWaves {
  let total = 0.003 + 0.00512 * wind;                         // Cox and Munk, all slopes
  let cap = 0.004 + 0.001 * wind;                             // the capillaries', never drawn
  let n = 20.0;
  let each = (total - cap) / n;                               // mean square slope of one train
  let amp = sqrt(2.0 * each);                                 // its slope's amplitude (a k)
  let top = mix(1.5, 14.0, clamp(fetch, 0.0, 1.0)) * clamp(wind / 6.0, 0.4, 1.3);
  // gusts: patches some 30 m across drifting with the wind, the short trains up to half again as steep in them, half as steep between
  let wd = vec2f(sin(dir), cos(dir));
  let gust = smoothstep(0.25, 0.8, noise2((w - wd * wind * 0.7 * t) / 28.0 + vec2f(3.1, 7.7)));
  var g = vec2f(0.0); var left = cap; var crest = 0.0;
  for (var i = 0; i < 20; i++) {
    let fi = f32(i);
    let r = hash3(vec3f(fi, 11.0, 5.0));
    let lam = top * exp2(-fi * 0.4 - r.x * 0.3);              // 14 m down to some 6 cm, not in a fixed ratio
    let spread = mix(0.4, 1.4, clamp(fi / 19.0, 0.0, 1.0));
    let th = dir + (r.y - 0.5) * 2.0 * spread;
    let d = vec2f(sin(th), cos(th));
    let k = 6.2831853 / lam;
    let om = sqrt(9.81 * k + 7.4e-5 * k * k * k);             // gravity and, for the shortest, surface tension
    // each train comes in groups: its height swells and fades over a few of its lengths, so that no two places repeat
    let e = noise2(w / (lam * 4.0) + r.xy * 97.0);
    var a = amp * 1.2 * (0.2 + 1.6 * e * e) * select(1.0, mix(0.5, 1.5, gust), lam < 1.2);
    let vis = smoothstep(3.0 * px, 8.0 * px, lam);
    left += (1.0 - vis) * a * a * 0.5;
    let ph = k * dot(d, w) - om * t + r.z * 6.2831853;
    g += d * (a * vis * cos(ph));
    if (lam > 2.0) { crest += sin(ph) * a; }
  }
  return WaterWaves(g, left, crest);
}

fn surface_water(h: Hit, m: Material) -> Surface {
  var s = default_surface(h);
  let w = (h.p + ORIGIN).xz;
  var wind = m.p[0];
  if (wind <= 0.0) { wind = 3.0 + 4.0 * smoothstep(11.0, 15.0, env.hour) * (1.0 - smoothstep(19.0, 23.0, env.hour)); }
  let fetch = select(1.0, m.p[11], m.p[11] > 0.0);
  wind *= mix(0.4, 1.0, fetch);                               // a pond lies in the lee of its trees and banks
  let t = env.time;
  let px = max(h.px, 0.002);
  let wv = water_waves(w, t, wind, m.p[1], fetch, px);
  // the plan's slopes into a normal (h.t and h.b of a flat ground are x and -z of the world)
  let n = normalize(vec3f(-wv.g.x, 1.0, -wv.g.y));
  s.n = select(n, h.ns, h.ns.y < 0.5);
  s.f0 = 0.02;
  s.rough = clamp(sqrt(sqrt(wv.s2)), 0.12, 0.6);
  // what comes back from under the surface: by how far the shore is (16 b^2 m)
  let mp = water_map(m, w, h.px);
  let shore = 16.0 * mp.b * mp.b;
  let near = 1.0 - smoothstep(0.5, 14.0, shore);
  let deep = vec3f(m.p[2], m.p[3], m.p[4]); let shallow = vec3f(m.p[5], m.p[6], m.p[7]);
  var base = mix(deep, shallow, near * near);
  // silt stirred up and the bottom showing in the first metre or two
  base = mix(base, shallow * 1.6, (1.0 - smoothstep(0.0, 2.0, shore)) * 0.5 * (0.6 + 0.4 * noise2(w * 0.7)));
  // foam: where the water meets the shore, a band that runs up and draws back with the long waves, lacy, thinning outwards
  var foam = 0.0;
  if (m.p[8] > 0.0 && shore < 4.0) {
    let run = 0.5 + 0.5 * sin(wv.crest * 9.0 + t * 0.9 + noise2(w * 0.11) * 6.0);
    let reach = (0.6 + 1.6 * run) * (0.5 + 0.5 * noise2(w * 0.23 + vec2f(5.0, 1.0))) * clamp(wind / 5.0, 0.4, 1.4);
    let lace = smoothstep(0.42, 0.62, noise2(w * 3.1 + vec2f(t * 0.05, 0.0)) * 0.6 + noise2(w * 9.7) * 0.4);
    let band = 1.0 - smoothstep(reach * 0.35, reach, shore);
    foam = clamp(band * mix(lace, 1.0, 1.0 - smoothstep(0.0, 0.25, shore)) * m.p[8], 0.0, 1.0);
  }
  // whitecaps out in the open when the wind is up: a crest breaks here and there (some 0.1 % of the water at 7 m/s, a few % at 10), in
  // streaks across the wind that last a few seconds
  if (wind > 6.0 && shore > 3.0) {
    let wd = vec2f(sin(m.p[1]), cos(m.p[1])); let q = vec2f(dot(w, wd), dot(w, vec2f(wd.y, -wd.x)));
    let at = noise2(vec2f(q.x / 1.6 - t * 0.9, q.y / 5.0) + vec2f(0.0, floor(t / 4.0) * 7.3));
    let cap = smoothstep(0.0, 0.05, wv.crest) * smoothstep(0.985 - 0.03 * smoothstep(7.0, 10.0, wind), 0.998, at);
    foam = max(foam, cap * smoothstep(6.0, 9.0, wind));
  }
  s.base = mix(base, vec3f(0.62, 0.64, 0.63), foam);
  s.rough = mix(s.rough, 0.75, foam);
  s.n = normalize(mix(s.n, h.ns, foam));
  s.f0 = mix(0.02, 0.04, foam);
  return s;
}
