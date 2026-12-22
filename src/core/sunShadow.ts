import { Constants } from "@babylonjs/core/Engines/constants";
import { ShaderStore } from "@babylonjs/core/Engines/shaderStore";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import "@babylonjs/core/Shaders/ShadersInclude/lightFragment";
import "@babylonjs/core/Shaders/ShadersInclude/lightFragmentDeclaration";
import "@babylonjs/core/Shaders/ShadersInclude/lightUboDeclaration";
import "@babylonjs/core/Shaders/ShadersInclude/shadowsFragmentFunctions";
import "@babylonjs/core/Shaders/ShadersInclude/vertexColorMixing";

/**
 * Shadows of the sun and the moon with the edge they have in life: sharp where a thing touches the ground, wider with its distance (the sun is
 * half a degree across). Babylon reads each map through a comparing sampler, four times in a fixed pattern of 4 cm squares, and pushes every
 * caster 10 cm away from the light so that nothing shades itself: teeth along the folds of a car, and shadows that begin beside their thing.
 * Here the maps are read as they are. Six reads look for what stands in the way and how far off it is, eight more fill a disc of the right
 * size, turned differently in each pixel and frame; the averaging of frames makes it smooth. Each read is compared with the height of the
 * receiving surface at the middle of that very texel, so hardly any offset is needed.
 *
 * Import this before any material compiles: it changes Babylon's shader texts.
 */
const SUN_SHADOW_GLSL = /* glsl */ `
#ifdef SHADOWS
/** 1 = in the light. M: world -> this map; n: normal of the surface without its small bumps; size: texels of the map; plane_: n is the same all round, as on a wall */
float sunShadow(float layer, mat4 M, vec3 p, vec3 n, highp sampler2DArray map, float size, float noise, bool plane_) {
  const float SUN = 0.0056;                                             // half the sun's width at one metre, a little more for its glow
  vec3 rx = vec3(M[0][0], M[1][0], M[2][0]), ry = vec3(M[0][1], M[1][1], M[2][1]), rz = vec3(M[0][2], M[1][2], M[2][2]);
  float lx = length(rx), lz = length(rz), nl = dot(n, rz) / lz, texel = 2.0 / (lx * size);
  vec3 c = (M * vec4(p, 1.0)).xyz;
  if (max(abs(c.x), abs(c.y)) >= 1.0) return 1.0;
  // how the surface rises towards the light per metre sideways in the map
  // (on a wall that the sun only grazes, all of it: with less the wall shades itself in stripes. On what is round, no more than its facets agree with)
  float least = plane_ ? 0.02 : 0.16; vec2 slope = nl > least * 0.25 ? -vec2(dot(n, rx), dot(n, ry)) / (lx * max(nl, least)) : vec2(0.0);
  vec2 at = (c.xy * 0.5 + 0.5) * size;
  float bias = 0.012 + texel * (0.3 + 0.25 * min(length(slope), plane_ ? 50.0 : 4.0)), far = min(1.2, 110.0 * texel), a0 = noise * 6.2831853, sum = 0.0, w = 1e-4;
  for (int i = 0; i < 6; i++) {
    float r = far * (float(i) + noise) / 6.0, a = a0 + float(i) * 2.3999632;
    vec2 t = floor(at + vec2(cos(a), sin(a)) * r / texel) + 0.5;
    float h = (texelFetch(map, ivec3(clamp(t, vec2(0.0), vec2(size - 1.0)), layer), 0).x - c.z) / lz - dot(slope, (t - at) * texel);
    if (h > bias && r <= h * SUN + texel) { sum += h * (r + texel); w += r + texel; }
  }
  float R = clamp(sum / w * SUN, texel * 1.1, far), lit = 0.0;
  a0 += 1.7;
  for (int i = 0; i < 8; i++) {
    float r = R * sqrt((float(i) + fract(noise * 7.13 + 0.37)) / 8.0), a = a0 + float(i) * 2.3999632;
    vec2 t = floor(at + vec2(cos(a), sin(a)) * r / texel) + 0.5;
    float h = (texelFetch(map, ivec3(clamp(t, vec2(0.0), vec2(size - 1.0)), layer), 0).x - c.z) / lz - dot(slope, (t - at) * texel);
    lit += h > bias ? 0.0 : 1.0;
  }
  return lit / 8.0;
}
#endif`;

const CASCADES = /* glsl */ `#ifdef SHADOWCSM{X}
{
  vec2 sf_at = gl_FragCoord.xy + 5.588238 * light{X}.shadowsInfo.w;
  float sf_n = fract(52.9829189 * fract(dot(sf_at, vec2(0.06711056, 0.00583715))));
  // the border between two maps isn't blended but scattered, so only one of them is read
  index{X} = -1;
  for (int i = 0; i < SHADOWCSMNUM_CASCADES{X}; i++) {
    diff{X} = viewFrustumZ{X}[i] - vPositionFromCamera{X}.z;
    if (diff{X} >= 0.0 && diff{X} * cascadeBlendFactor{X} >= sf_n * frustumLengths{X}[i]) { index{X} = i; break; }
  }
#ifdef PBR_FRAGMENT_SHADER
  vec3 sf_normal = geometricNormalW;
#else
  vec3 sf_normal = normalW;
#endif
  bool sf_plane = dot(fwidth(sf_normal), vec3(1.0)) < 0.002;
  // a map that is drawn every few frames may lie a little behind: past its border the next one takes over
  if (index{X} >= 0 && index{X} < SHADOWCSMNUM_CASCADES{X} - 1) {
    vec2 sf_c = abs((lightMatrix{X}[index{X}] * vec4(vPositionW, 1.0)).xy);
    if (max(sf_c.x, sf_c.y) > 0.995) index{X}++;
  }
  if (index{X} >= 0) shadow = sunShadow(float(index{X}), lightMatrix{X}[index{X}], vPositionW, sf_normal, shadowTexture{X}, light{X}.shadowsInfo.y, sf_n, sf_plane);
}
`;

function patch(): void {
  const S = ShaderStore.IncludesShadersStore;
  const swap = (name: string, from: string | RegExp, to: string) => {
    const next = S[name].replace(from, () => to);
    if (next === S[name]) throw new Error(`Babylon's ${name} has changed, see sunShadow.ts`);
    S[name] = next;
  };
  if (S["shadowsFragmentFunctions"].includes("sunShadow")) return;
  S["shadowsFragmentFunctions"] += SUN_SHADOW_GLSL;
  swap("lightFragment", /#ifdef SHADOWCSM\{X\}\s[\s\S]*?(?=#elif defined\(SHADOWCLOSEESM\{X\}\))/, CASCADES);
  for (const n of ["lightFragmentDeclaration", "lightUboDeclaration"]) {
    swap(n, "#elif defined(SHADOWPCF{X})\nuniform highp sampler2DArrayShadow shadowTexture{X};", "#elif defined(SHADOWPCF{X})\nuniform highp sampler2DArray shadowTexture{X};");
  }
  // a mesh with vertex colours whose instances are all out of sight: the attribute isn't declared, but used
  swap("vertexColorMixing", "\n#ifdef INSTANCESCOLOR\n", "\n#if defined(INSTANCESCOLOR) && defined(INSTANCES)\n");
}
patch();

/**
 * Sets a shadow generator up for the above. `turns` = how often each map is drawn: 1 every frame, 2 every second one ... A map that isn't
 * drawn keeps its place, and the far ones move little.
 */
export function sunShadows(g: CascadedShadowGenerator, turns: number[]): { frame: () => void } {
  const map = g.getShadowMap()!;
  map.createDepthStencilTexture(0, false, false, 1, Constants.TEXTUREFORMAT_DEPTH32_FLOAT);   // no comparison, no smoothing
  g.bias = 0;
  g.normalBias = 0;

  let n = 0;
  const drawn = turns.map(() => false);
  const stale = turns.map(() => false);
  const skip = (layer: number) => drawn[layer] && turns[layer] > 1 && !stale[layer] && (n + layer) % turns[layer] !== 0;
  type Inside = {
    _computeMatrices(): void; _viewMatrices: { copyFrom(m: unknown): void; clone(): unknown }[]; _projectionMatrices: { copyFrom(m: unknown): void; clone(): unknown }[];
    _transformMatrices: { copyFrom(m: unknown): void; clone(): unknown }[]; _transformMatricesAsArray: Float32Array;
  };
  const G = g as unknown as Inside, compute = G._computeMatrices.bind(g);
  const kept: { v: unknown; p: unknown; t: unknown; a: Float32Array }[] = [];
  G._computeMatrices = () => {
    compute();
    for (let i = 0; i < turns.length; i++) {
      // Who runs or turns quickly leaves the old map: then it can't wait for its turn, or shadows go missing and come back.
      const T = (G._transformMatricesAsArray as Float32Array).subarray(i * 16, i * 16 + 16), K = kept[i]?.a;
      stale[i] = !!K && Math.hypot(T[12] - K[12], T[13] - K[13]) > (i === turns.length - 1 ? 0.06 : 0.12);
      if (skip(i) && kept[i]) {
        G._viewMatrices[i].copyFrom(kept[i].v);
        G._projectionMatrices[i].copyFrom(kept[i].p);
        G._transformMatrices[i].copyFrom(kept[i].t);
        G._transformMatricesAsArray.set(kept[i].a, i * 16);
      } else if (turns[i] > 1) kept[i] = { v: G._viewMatrices[i].clone(), p: G._projectionMatrices[i].clone(), t: G._transformMatrices[i].clone(), a: G._transformMatricesAsArray.slice(i * 16, i * 16 + 16) };
    }
  };
  const M = map as unknown as { _renderToTarget(face: number, post: boolean, dump: boolean, layer?: number, pass?: number): void };
  const render = M._renderToTarget.bind(map);
  M._renderToTarget = (face, post, dump, layer = 0, pass) => {
    if (skip(layer)) return;
    drawn[layer] = true;
    render(face, post, dump, layer, pass);
  };
  return {
    frame: () => {
      n++;
      g.frustumEdgeFalloff = n % 64;                              // Babylon has no other use for this number here; it reaches the shader as shadowsInfo.w
    },
  };
}
