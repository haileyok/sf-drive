import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { Env } from "../core/env";

/**
 * Light that belongs to places rather than to objects, shared by every city material:
 *  - street lamps, baked top-down into a 1 m per pixel map (`env.lampMap`);
 *  - how much sky a spot sees between the buildings (`env.skyMap`: visibility at the ground, roof height around).
 * GLSL functions: lampLight(worldPos, normal) -> irradiance over pi, skyVisibility(worldPos, normal) -> 0..1.
 */
/** Irradiance over pi right under a street lamp, in scene units (the sun gives about 3). */
export const LAMP_E = 0.1;

export const CITY_LIGHT_SAMPLERS = ["cityLampMap", "citySkyMap"];
export const CITY_LIGHT_UNIFORMS = {
  ubo: [
    { name: "cityRect", size: 4, type: "vec4" },
    { name: "cityLamp", size: 4, type: "vec4" },
    { name: "cityWet", size: 4, type: "vec4" },
  ],
  fragment: "uniform vec4 cityRect; uniform vec4 cityLamp; uniform vec4 cityWet;",
};
export const CITY_LIGHT_GLSL = /* glsl */ `
uniform sampler2D cityLampMap; uniform sampler2D citySkyMap;
vec2 cityUv(vec2 p) { return (p - cityRect.xy) * cityRect.zw; }
vec3 lampLight(vec3 P, vec3 N) {
  if (cityLamp.x < 0.001) return vec3(0.0);
  // a wall is lit by the pool in front of it, less so towards the lamp head and above it
  vec2 at = P.xz + N.xz * 2.2;
  vec2 uv = cityUv(at);
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return vec3(0.0);
  vec3 e = texture2D(cityLampMap, uv).rgb; e *= e;
  vec4 s = texture2D(citySkyMap, uv);
  float h = max(0.0, P.y - s.b);
  float up = exp(-max(0.0, h - 4.5) * 0.24);
  float face = mix(0.75, 1.0, clamp(N.y, 0.0, 1.0)) * (0.35 + 0.65 * clamp(1.0 + N.y, 0.0, 1.0));
  return e * up * face * cityLamp.x;
}
float skyVisibility(vec3 P, vec3 N) {
  if (cityLamp.w < 0.5) return 1.0;
  vec2 uv = cityUv(P.xz + N.xz * 2.5);
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return 1.0;
  vec4 s = texture2D(citySkyMap, uv);
  float t = clamp((P.y - s.b) / max(s.g, 3.0), 0.0, 1.0);
  return mix(s.r, 1.0, t * t * (3.0 - 2.0 * t));
}`;

export function bindCityLight(u: UniformBuffer, env: Env): void {
  const [x0, z0, x1, z1] = env.lampRect;
  u.updateFloat4("cityRect", x0, z0, 1 / (x1 - x0), 1 / (z1 - z0));
  u.updateFloat4("cityLamp", env.lampMap ? LAMP_E * env.night : 0, 0, 0, env.skyMap ? 1 : 0);
  u.updateFloat4("cityWet", env.wetness, 0, 0, 0);
  u.setTexture("cityLampMap", env.lampMap ?? env.blackTexture);
  u.setTexture("citySkyMap", env.skyMap ?? env.blackTexture);
}
