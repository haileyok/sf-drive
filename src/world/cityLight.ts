import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { Env } from "../core/env";
import { FIELD_CELL, FIELD_END, FIELD_FADE, FIELD_GLSL, FIELD_LAYERS, FIELD_N, SKY_CALM } from "../core/skyField";

/**
 * Light that belongs to places rather than to objects, shared by every city material:
 *  - street lamps, baked top-down into a 1 m per pixel map (`env.lampMap`);
 *  - how much sky a spot sees between the buildings (`env.skyMap`: visibility at the ground, roof height around).
 * GLSL functions: lampLight(worldPos, normal) -> irradiance over pi from lamps plus daylight bounced off the street,
 * skyVisibility(worldPos, normal) -> 0..1, skyFactor and fieldMirror: see there. Add the first to the diffuse light, multiply the sky's light by the second.
 */
/** Irradiance over pi right under a street lamp, in scene units (the sun gives about 3). */
export const LAMP_E = 0.1;

export const CITY_LIGHT_SAMPLERS = ["cityLampMap", "citySkyMap", "cityField"];
export const CITY_LIGHT_UNIFORMS = {
  ubo: [
    { name: "cityRect", size: 4, type: "vec4" },
    { name: "cityLamp", size: 4, type: "vec4" },
    { name: "cityWet", size: 4, type: "vec4" },
    { name: "cityBounce", size: 4, type: "vec4" },
    { name: "cityNear", size: 4, type: "vec4" },
  ],
  fragment: "uniform vec4 cityRect; uniform vec4 cityLamp; uniform vec4 cityWet; uniform vec4 cityBounce; uniform vec4 cityNear;",
};
export const CITY_LIGHT_GLSL = /* glsl */ `
uniform sampler2D cityLampMap; uniform sampler2D citySkyMap; uniform highp sampler3D cityField;
${FIELD_GLSL}
/** How far the field of light (skyField.ts) is to be trusted here: 1 around the viewer, 0 where it ends. */
float fieldTrust(vec3 P) { vec2 d = abs(P.xz - cityNear.xy); return cityNear.z * (1.0 - smoothstep(${FIELD_FADE.toFixed(1)}, ${FIELD_END.toFixed(1)}, max(d.x, d.y))); }
vec2 cityUv(vec2 p) { return (p - cityRect.xy) * cityRect.zw; }
float skyShare(vec4 s, float y) {
  float t = clamp((y - s.b) / max(s.g, 3.0), 0.0, 1.0);
  return mix(s.r, 1.0, t * t * (3.0 - 2.0 * t));
}
float skyVisibility(vec3 P, vec3 N) {
  if (cityLamp.w < 0.5) return 1.0;
  vec2 uv = cityUv(P.xz + N.xz * 2.5);
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return 1.0;
  return skyShare(texture2D(citySkyMap, uv), P.y);
}
/** What the light of an open sky, env, has to be multiplied with here: the part of it one sees, and what the walls and streets around add. */
vec3 skyFactor(vec3 P, vec3 N, vec3 env) {
  float k = fieldTrust(P); vec3 plain = k < 0.999 ? skyVisibility(P, N) * skyCalm(env, cityNear.w) / max(env, vec3(1e-4)) : vec3(1.0);
  if (k < 0.001) return plain;
  vec3 e = fieldLight(cityField, P.xz + N.xz * 2.6, P.y + max(N.y, 0.0) * 0.5 - texture2D(citySkyMap, cityUv(P.xz + N.xz * 2.6)).b, N);
  return mix(plain, e / max(env, vec3(1e-4)), k);
}
/** What something rough mirrors here: the light from around the direction R, over pi, and how far that is to be believed. */
vec4 fieldMirror(vec3 P, vec3 N, vec3 R) {
  float k = fieldTrust(P);
  if (k < 0.001) return vec4(0.0);
  vec2 q = P.xz + N.xz * 2.6;
  return vec4(fieldLight(cityField, q, P.y + 0.5 - texture2D(citySkyMap, cityUv(q)).b, R), k);
}
/** What of the light in the lamp map comes out of houses and stays low (x), and what it is to be multiplied with at this hour (y): shops close, porch lamps stay on. */
vec2 lampHouses(float a) {
  if (cityLamp.z < 0.5) return vec2(clamp((1.0 - a) * 1.275, 0.0, 1.0), 1.0);
  float s = a * 2.0 - 1.004;
  return vec2(min(abs(s), 1.0), mix(1.0, cityLamp.y, clamp(s, 0.0, 1.0)));
}
/** A colour of the lamp map as light, in units of 32 lux: its square, and in the newer kind of map with the top bent up to 192 lux, for the lamps that hang low over an entrance. */
vec3 lampLux(vec3 q) { vec3 e = q * q, t = e * e; return cityLamp.z > 1.5 ? e * (1.0 + 5.0 * t * t) : e; }
/** How the light of street lamps, whose heads hang about 4 m up, falls off up a wall over their pool: all of it up to the heads, a tenth 8 m above them. */
float lampUp(float h) { return exp(-max(0.0, h - 4.0) * 0.288); }
/** The light of the lamp map's spot q at the height h over the street. */
vec3 lampFall(vec4 q, float h, vec3 N) {
  vec3 e = lampLux(q.rgb); vec2 w = lampHouses(q.a); h = max(0.0, h);
  e *= mix(1.0, exp(-h * 0.5), w.x) * w.y;   // what falls out of shops and porches stays low
  return e * lampUp(h) * mix(0.75, 1.0, clamp(N.y, 0.0, 1.0)) * (0.35 + 0.65 * clamp(1.0 + N.y, 0.0, 1.0));
}
vec3 lampLight(vec3 P, vec3 N) {
  // a wall is lit by the pool in front of it, less so towards the lamp head and above it
  vec2 uv = cityUv(P.xz + N.xz * 2.2);
  if (cityLamp.w < 0.5 || uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return vec3(0.0);
  vec4 s = texture2D(citySkyMap, uv);
  vec3 sum = cityBounce.rgb * (1.0 - skyShare(s, P.y)) * (1.0 - fieldTrust(P));
  if (cityLamp.x < 0.001) return sum;
  return sum + lampFall(texture2D(cityLampMap, uv), P.y - s.b, N) * cityLamp.x;
}
/** skyVisibility, skyFactor, fieldMirror and lampLight for one spot in one go: they all look up the same place, which is read once here instead of ten times. */
void cityAround(vec3 P, vec3 N, vec3 R, vec3 env, out float vis, out vec3 sky, out vec4 mirror, out vec3 lamp) {
  vec2 at = P.xz + N.xz * 2.5, uv = cityUv(at); vec4 s = texture2D(citySkyMap, uv);
  bool known = cityLamp.w > 0.5 && uv.x > 0.0 && uv.y > 0.0 && uv.x < 1.0 && uv.y < 1.0; float k = fieldTrust(P);
  vis = known ? skyShare(s, P.y) : 1.0; mirror = vec4(0.0);
  sky = k < 0.999 ? vis * skyCalm(env, cityNear.w) / max(env, vec3(1e-4)) : vec3(1.0);
  lamp = known ? cityBounce.rgb * (1.0 - vis) * (1.0 - k) : vec3(0.0);
  if (k > 0.001) {
    vec3 q = vec3(at / ${(FIELD_CELL * FIELD_N).toFixed(1)}, (fieldLayer(P.y + max(N.y, 0.0) * 0.5 - s.b) + 0.5) / ${(FIELD_LAYERS * 3).toFixed(1)});
    vec4 a = textureLod(cityField, q, 0.0), b = textureLod(cityField, q + vec3(0.0, 0.0, 1.0 / 3.0), 0.0), c = textureLod(cityField, q + vec3(0.0, 0.0, 2.0 / 3.0), 0.0);
    sky = mix(sky, vec3(fieldShare(a, N), fieldShare(b, N), fieldShare(c, N)) / max(env, vec3(1e-4)), k);
    mirror = vec4(fieldShare(a, R), fieldShare(b, R), fieldShare(c, R), k);
  }
  if (known && cityLamp.x > 0.001) lamp += lampFall(texture2D(cityLampMap, uv), P.y - s.b, N) * cityLamp.x;
}
// For cars, people and other round things, which show at once whether light has a direction: from above, and from where the pool on the road grows brighter.
// side: what a surface gets that stands upright, of the light that falls on the road.
vec3 lampShape(vec3 P, vec3 N, float side) {
  vec2 at = cityUv(P.xz), uv = cityUv(P.xz + N.xz * 2.2);
  if (cityLamp.w < 0.5 || uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return vec3(0.0);
  vec4 s = texture2D(citySkyMap, uv);
  vec3 sum = cityBounce.rgb * (1.0 - skyShare(s, P.y)) * (1.0 - fieldTrust(P));
  if (cityLamp.x < 0.001) return sum;
  vec4 q = texture2D(cityLampMap, uv), o = texture2D(cityLampMap, at); vec2 w = lampHouses(q.a); vec3 e = lampLux(q.rgb) * w.y, here = lampLux(o.rgb) * lampHouses(o.a).y;
  float h = max(0.0, P.y - s.b), lean = clamp(log((e.g + 0.02) / (here.g + 0.02)), -1.0, 1.0);
  vec3 low = e * exp(-h * 0.5);                                         // shops and porches: from the side
  float down = N.y > 0.0 ? mix(side, 1.0, N.y) : mix(side, side * 0.2, -N.y);
  float face = clamp(down + 0.7 * lean, 0.05, 1.1);
  return sum + mix(mix(here, e, 0.5) * face, low * mix(0.75, 0.3, abs(N.y)), w.x) * lampUp(h) * cityLamp.x;
}`;

export function bindCityLight(u: UniformBuffer, env: Env): void {
  const [x0, z0, x1, z1] = env.lampRect;
  u.updateFloat4("cityRect", x0, z0, 1 / (x1 - x0), 1 / (z1 - z0));
  u.updateFloat4("cityLamp", env.lampMap ? LAMP_E * env.night : 0, env.shops, env.shopMap ? (env.lampBent ? 2 : 1) : 0, env.skyMap ? 1 : 0);
  u.updateFloat4("cityWet", env.wetness, 0, 0, 0);
  u.updateFloat4("cityBounce", env.bounce.r, env.bounce.g, env.bounce.b, 0);
  const f = env.field;
  u.updateFloat4("cityNear", env.eye.x, env.eye.z, f ? 1 : 0, SKY_CALM * (1 - env.night));
  u.setTexture("cityField", f ?? env.blackBlock);
  u.setTexture("cityLampMap", env.lampMap ?? env.blackTexture);
  u.setTexture("citySkyMap", env.skyMap ?? env.blackTexture);
}
