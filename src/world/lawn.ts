import { mapUv } from "../core/extent";

/**
 * One rule for lawns, shared by the ground (groundMaterial.ts, kinds 4 and 5) and the blades on it (grass.ts), so that they always agree.
 * The aerial picture only says how green a place is over several metres: read finer, it would paint the shadows of trees into the lawn.
 * Needs the samplers `gAerial` and `gNoise`.
 * Where a lawn passes into bare soil the two are mixed by the blue of `gRoad` (pipeline/roadwear.py: 0 a lawn, 0.25 grass that nobody waters,
 * 1 soil) and by noise, on both sides of the line between their meshes, so that the line itself doesn't show.
 */
export const LAWN_GLSL = /* glsl */ `
float lawnNoise(vec2 q) { return textureLod(gNoise, q, 0.0).r; }
/**
 * x: 1 = lush, 0 = dry; y: is there a lawn at all (always in parks). m = slow noise, kerb = metres from the kerb, below zero on the lot (the map ends at -6.4).
 * On a lot only where the picture is green, and near the street only where it is very green: front gardens are drawn by themselves (ground_yards.py), and what
 * is left between a front and the sidewalk is paved, though the crowns of the street's trees hang over it in the picture.
 */
vec2 lawnAt(vec2 p, bool lot, float m, float kerb) {
  vec3 air = pow(textureLod(gAerial, ${mapUv("p")}, lot ? 2.0 : 4.5).rgb, vec3(2.2));
  float green = (air.g * 2.0 - air.r - air.b) / max(air.g, 0.02) * 2.2;
  if (lot) return vec2(0.7, smoothstep(0.20, 0.45, green + (m - 0.5) * 0.4 - 0.25 * smoothstep(-6.3, -4.5, kerb)));
  green = clamp(green + 0.35, 0.0, 1.0);
  // no lawn is even: worn and dry patches of one to ten metres, more of them where the picture is paler
  float a = lawnNoise(p * 0.021 + 0.37), b = lawnNoise(p * 0.093), c = lawnNoise(p * 0.41 + 0.11);
  return vec2(clamp(0.52 + 0.45 * smoothstep(0.2, 0.8, green + (m - 0.5) * 0.6) - 0.75 * smoothstep(0.50, 0.78, a * 0.45 + b * 0.35 + c * 0.2), 0.0, 1.0), 1.0);
}
/** x: how bare the soil is, y: 1 where nobody tends the grass. road: x = metres to the kerb, y = the blue of gRoad; soil, wild: what the mesh is; n: noise in 0..1. */
vec2 bareAt(vec2 road, bool soil, bool wild, float n) {
  float t = mix(soil ? 1.0 : wild ? 0.25 : 0.0, road.y, smoothstep(-2.9, -3.5, road.x)), s = clamp((t - 0.25) / 0.75, 0.0, 1.0);
  if (s <= 0.0 || s >= 1.0) return vec2(s, smoothstep(0.0, 0.25, t));
  return vec2(smoothstep(0.40, 0.60, s + (n - 0.5) * 1.6 * min(1.0, 4.0 * s * (1.0 - s) + 0.15)), 1.0);
}
/**
 * Hills that nobody tends, as the picture from the air shows them; no trees stand in the way there. x: 1 = green scrub, 0 = dry grass; y: how light the
 * place is against its surroundings; z: tussocks, 0 between them, 1 on them.
 */
vec3 wildAt(vec2 p, float n, float t1, float t2) {
  vec3 a = pow(textureLod(gAerial, ${mapUv("p")}, 1.0).rgb, vec3(2.2)), b = pow(textureLod(gAerial, ${mapUv("p")}, 5.5).rgb, vec3(2.2));
  const vec3 L = vec3(0.3, 0.6, 0.1);
  return vec3(smoothstep(-0.25, 0.60, (a.g * 2.0 - a.r - a.b) / max(a.g, 0.02) + (n - 0.5) * 0.8), pow(clamp(dot(a, L) / max(dot(b, L), 0.02), 0.45, 1.8), 0.7), smoothstep(0.34, 0.66, t1 * 0.6 + t2 * 0.4));
}
const vec3 LAWN_LUSH = vec3(0.047, 0.059, 0.0295), LAWN_DRY = vec3(0.126, 0.110, 0.061), WILD_DRY = vec3(0.225, 0.176, 0.094);
/**
 * Light that comes through the blades towards the eye when the sun stands behind them; a factor on what the sun gives. c: their colour. Green ones let
 * through yellow and green; straw is thick and lets through little, of all colours.
 */
vec3 lawnThrough(vec3 toPoint, vec2 toSun, vec3 c) {
  float f = max(dot(normalize(toPoint.xz + 1e-5), toSun), 0.0);
  return vec3(1.0) + mix(vec3(0.62, 0.68, 0.26), vec3(0.42, 0.40, 0.36), clamp(4.5 * (c.r - c.g) / max(c.g, 0.01) + 0.25, 0.0, 1.0)) * f * f * f;
}`;
