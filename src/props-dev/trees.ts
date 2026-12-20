// Reference for drawing the trees of blender/props/trees.py (docs/PROPS.md, "Trees: how to draw them").
//
// Vertex colours are data, not colour: R = sway, G = flutter, B = phase, A = crown occlusion. Babylon would multiply them
// into the albedo, so useVertexColors goes off and this plugin reads the attribute itself.
// Forms of a tree: LOD0 (own file per look), LOD1, and from a distance that depends on the height the pictures of farTrees.ts. Round each
// limit both forms are drawn and dissolve into one another (setBand). Palms still have a LOD2 of crossed quads (material "impostor_*"): blue
// marks the quad (0, 1/4, 2/4, 3/4); the plugin keeps quad 0, turns it to the camera and picks one of the eight views of the atlas.
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";

/** wind.x/z = direction times strength in metres at the crown's edge, y = strength of the leaf flutter in metres */
export const wind = { x: 0, z: 0, flutter: 0, time: 0, motion: false };
/** motion = true: trees put their movement since the last frame into the picture's alpha, packed with the share of ambient light
 *  (TREE_MOTION_GLSL reads it back). Without it the averaging of frames smears every moving leaf. */
let now = 0, before = 0, frame = -1;

/** movement in pixels and share of ambient light in one 16-bit float. Trees write numbers below zero, everything else 0..1. */
export const TREE_MOTION_GLSL = /* glsl */ `
float packMotion(vec2 px, float amb, vec2 noise) {
  vec2 q = floor(sign(px) * sqrt(min(abs(px) / 7.0, 1.0)) * 30.0 + noise.x) + 30.0;
  uint n = uint(clamp(q.x, 0.0, 60.0)) + 61u * uint(clamp(q.y, 0.0, 60.0)) + 3721u * uint(clamp(amb, 0.0, 1.0) * 7.0 + noise.y);
  return unpackHalf2x16(0x8400u + min(n, 29767u)).x;
}
vec3 unpackMotion(float a) {                                   // (pixels x, pixels y, share of ambient light)
  if (a >= 0.0) return vec3(0.0, 0.0, clamp(a, 0.0, 1.0));
  uint n = (packHalf2x16(vec2(a, 0.0)) & 0xffffu) - 0x8400u;
  vec2 q = (vec2(float(n % 61u), float((n / 61u) % 61u)) - 30.0) / 30.0;
  return vec3(sign(q) * q * q * 7.0, float(n / 3721u) / 7.0);
}`;

/** Limits in metres: LOD0 gives way to LOD1, LOD1 to the pictures. `slack` = how far the camera may move before the lists are filled again. */
export const TREE_LODS = { near: [38, 48] as const, far: (height: number): readonly [number, number] => { const f = Math.max(115, height * 12); return [f, f * 1.14]; }, slack: 5 };

/** 0..15, each step far from the ones before it */
export const FRAME_ORDER = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
const bands = new WeakMap<AbstractMesh, Float32Array>();
const ALWAYS = new Float32Array([-2, -1, 1e8, 2e8]);
/** From which distance to which a form of a tree appears (in0 to in1) and goes away again (out0 to out1). */
export function setBand(m: AbstractMesh, in0: number, in1: number, out0: number, out1: number): void {
  const b = bands.get(m);
  if (b) { b[0] = in0; b[1] = in1; b[2] = out0; b[3] = out1; } else bands.set(m, new Float32Array([in0, in1, out0, out1]));
}

/** Shared by near and far trees. fadeNoise: every pixel goes through the same 16 thresholds, evenly spaced, one per frame, in step with the
 *  camera's 16 sub-pixel positions: the averaged picture holds still. Of two forms in one band, one keeps what the other drops. */
const TWIGS = /* glsl */ `
/** Twigs of a crown aren't all alike: some lighter, some yellower, a few dry. p = place in the tree, metres; the same rule near and far. */
vec3 twigTint(vec3 p, float seed) {
  p += seed * vec3(17.0, 5.0, 11.0);
  float a = sin(p.x * 4.3) * sin(p.y * 3.7 + 1.3) * sin(p.z * 4.1 + 2.1), b = sin(p.x * 9.7 + p.y * 3.1) * sin(p.y * 8.9 - p.z * 2.7) * sin(p.z * 10.3 + p.x * 1.9);
  float dry = smoothstep(0.52, 0.8, 0.5 * a - 0.6 * b);
  return (1.0 + 0.20 * a + 0.24 * b) * mix(mix(vec3(1.0), vec3(1.30, 1.10, 0.75), smoothstep(0.1, 0.7, b)), vec3(1.9, 1.0, 0.7), dry);
}
`;
export const TREE_GLSL = {
  vertex: /* glsl */ `${TWIGS}
uniform vec4 treeBand;
varying vec2 vTreeFade;
varying vec3 vTreeTint;
vec2 treeFade(mat4 m) {
  float d = distance(vEyePosition.xyz, m[3].xyz);
  return vec2(clamp((d - treeBand.x) / (treeBand.y - treeBand.x), 0.0, 1.0), clamp((d - treeBand.z) / (treeBand.w - treeBand.z), 0.0, 1.0));
}
vec3 treeTint(mat4 m) {                                       // no two neighbours have quite the same green
  vec3 h = fract(sin(vec3(dot(m[3].xz, vec2(12.9898, 78.233)), dot(m[3].xz, vec2(39.346, 11.135)), dot(m[3].xz, vec2(73.156, 52.235)))) * 43758.5453) - 0.5;
  return (1.0 + 0.22 * h.x) * vec3(1.0 + 0.16 * h.y, 1.0, 1.0 + 0.20 * h.z);
}`,
  fragment: /* glsl */ `${TWIGS}
varying vec2 vTreeFade;
varying vec3 vTreeTint;
float fadeNoise(vec2 p, float n) { return fract(52.9829189 * fract(dot(floor(p), vec2(0.06711056, 0.00583715))) + (n + 0.5) / 16.0); }
float crownShade(float open) { return open * mix(0.55, 1.0, open); }                                       // sky light inside a crown
vec3 crownTint(float open) { return mix(vec3(0.70, 0.80, 0.86), vec3(1.0), smoothstep(0.15, 0.75, open)); } // old, dark leaves inside, young ones outside
/** An edge cut out by alpha, one pixel wide and thrown by chance: the averaging of frames makes it smooth. */
float leafCut(float a, float cut, float wide, float frame) { return (a - cut) / wide + 0.5 > fadeNoise(gl_FragCoord.xy + 31.0, frame) ? 1.0 : 0.0; }
void treeDissolve() {
  if (vTreeFade.x >= 1.0 && vTreeFade.y <= 0.0) return;
  float n = fadeNoise(gl_FragCoord.xy, treeFrame);
  if (n >= vTreeFade.x || n < vTreeFade.y) discard;
}`,
};

export class TreePlugin extends MaterialPluginBase {
  constructor(material: PBRMaterial, private readonly impostor: boolean, private readonly tone: readonly number[] = [1, 1, 1]) {
    super(material, "Tree", 180, { TREE: false, TREE_IMPOSTOR: false });
    this.registerForExtraEvents = true;                        // or hardBindForSubMesh is never called
    this._enable(true);
  }
  override getClassName() { return "TreePlugin"; }
  override prepareDefines(d: MaterialDefines) { d.TREE = true; d.TREE_IMPOSTOR = this.impostor; }
  override getAttributes(a: string[]) { if (!a.includes("color")) a.push("color"); }
  override getUniforms() {
    return {
      ubo: [{ name: "treeWind", size: 4, type: "vec4" }, { name: "treePrev", size: 4, type: "vec4" }, { name: "treeTone", size: 4, type: "vec4" }, { name: "treeFrame", size: 1, type: "float" }],
      vertex: "#ifdef TREE\nuniform vec4 treeWind; uniform vec4 treePrev; uniform vec4 treeTone; uniform float treeFrame;\n#endif",
      fragment: "#ifdef TREE\nuniform vec4 treePrev; uniform vec4 treeTone; uniform float treeFrame;\n#endif",
      externalUniforms: ["treeBand"],
    };
  }
  override bindForSubMesh(u: UniformBuffer, scene: Scene, engine: AbstractEngine) {
    if (scene.getFrameId() !== frame) { frame = scene.getFrameId(); before = now || wind.time; now = wind.time; }
    u.updateFloat4("treeWind", wind.x, wind.z, wind.flutter, now);
    u.updateFloat4("treePrev", before, engine.getRenderWidth(true), engine.getRenderHeight(true), wind.motion ? 1 : 0);
    u.updateFloat4("treeTone", this.tone[0], this.tone[1], this.tone[2], 0);
    u.updateFloat("treeFrame", FRAME_ORDER[scene.getFrameId() % 16]);
  }
  override hardBindForSubMesh(_u: UniformBuffer, _s: Scene, _e: AbstractEngine, sub: SubMesh) {
    const b = bands.get(sub.getMesh()) ?? ALWAYS;
    sub.effect?.setFloat4("treeBand", b[0], b[1], b[2], b[3]); // materials are shared by both forms, so this goes with the mesh
  }
  override getCustomCode(shader: string): Record<string, string> | null {
    if (shader === "vertex") return {
      CUSTOM_VERTEX_DEFINITIONS: `
#ifndef VERTEXCOLOR
attribute vec4 color;
#endif
varying float vCrownOpen;
varying float vTreeCard;
varying vec2 vTreeMove;
${TREE_GLSL.vertex}
vec3 treeOffset(mat4 m, vec4 c, vec3 p, float t) {
  float ph = dot(m[3].xz, vec2(0.13, 0.17));
  float sway = c.r * (0.55 + 0.45 * sin(t * 1.1 + ph) + 0.25 * sin(t * 2.3 + ph * 1.7 + c.b * 6.28));
  vec3 w = vec3(treeWind.x, 0.0, treeWind.y) * sway;
  vec3 o = vec3(dot(w, normalize(m[0].xyz)), 0.0, dot(w, normalize(m[2].xyz)));
  #ifndef TREE_IMPOSTOR
  o += c.g * treeWind.z * vec3(sin(t * 5.1 + p.x * 3.0 + c.b * 40.0), 0.7 * sin(t * 6.7 + p.z * 3.0 + c.b * 25.0), cos(t * 5.7 + p.y * 3.0));
  #endif
  return o;
}`,
      CUSTOM_VERTEX_MAIN_END: `
{
  vec3 off = mat3(treeM) * (treeOffset(treeM, color, position, treePrev.x) - treeOffset(treeM, color, position, treeWind.w));
  vec4 old = gl_Position + viewProjection * vec4(off, 0.0);
  vTreeMove = min(gl_Position.w, old.w) > 0.05 ? (gl_Position.xy / gl_Position.w - old.xy / old.w) * 0.5 * treePrev.yz : vec2(0.0);
}`,
      CUSTOM_VERTEX_UPDATE_POSITION: `
#ifdef INSTANCES
mat4 treeM = mat4(world0, world1, world2, world3);
#else
mat4 treeM = world;
#endif
#ifdef TREE_IMPOSTOR
{
  vCrownOpen = 1.0;
  if (color.b > 0.1) positionUpdated = vec3(0.0);           // quads 1-3 are only for renderers without this plugin
  else {
    vec3 toEye = vEyePosition.xyz - treeM[3].xyz;
    vec2 d = normalize(vec2(dot(toEye, treeM[0].xyz), dot(toEye, treeM[2].xyz)));
    float a = atan(-d.x, d.y);                                // view k stands at (-sin a, cos a), a = k * 45 degrees
    float k = mod(floor(a / 0.78539816 + 0.5), 8.0);
    float h = -positionUpdated.x;
    positionUpdated = vec3(-cos(a) * h, positionUpdated.y, -sin(a) * h);
    #ifdef UV1
    uvUpdated.x += k / 8.0;
    #endif
  }
}
#else
vCrownOpen = color.a;
#endif
vTreeCard = step(0.02, color.g);                             // 0 = wood
vTreeFade = treeFade(treeM);
vTreeTint = mix(vec3(1.0), treeTint(treeM) * twigTint(position, fract(dot(treeM[3].xz, vec2(0.371, 0.713)))), vTreeCard);
positionUpdated += treeOffset(treeM, color, position, treeWind.w);
`,
      CUSTOM_VERTEX_UPDATE_NORMAL: `
#if defined(TREE_IMPOSTOR) && defined(NORMAL)
{
  vec3 e = vEyePosition.xyz - treeM[3].xyz;
  vec2 q = normalize(vec2(dot(e, treeM[0].xyz), dot(e, treeM[2].xyz)));
  normalUpdated = vec3(q.x, 0.0, q.y);
}
#endif`,
    };
    if (shader === "fragment") return {
      CUSTOM_FRAGMENT_DEFINITIONS: "vec3 treeThrough = vec3(1.0);\nvarying float vCrownOpen;\nvarying float vTreeCard;\nvarying vec2 vTreeMove;" + TREE_GLSL.fragment + TREE_MOTION_GLSL,
      CUSTOM_FRAGMENT_BEFORE_FRAGCOLOR: `
if (treePrev.w > 0.5) {
  // rounding: the same for all pixels of a frame (each one for itself would fray the edges), for the light share one by one
  vec2 r = vec2(fract(treePrev.x * 61.803), fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233)) + treePrev.x) * 43758.5453));
  finalColor.a = packMotion(vTreeMove, finalColor.a, r);
}`,
      // One mip finer for what is cut out by alpha: at 10 to 30 m the leaves of a whorl would melt into one blob. The averaged frames
      // (TAA) take care of the shimmer.
      "!vec4 albedoTexture=TEXRD\\(albedoSampler,vAlbedoUV\\+uvOffset\\);": `
#ifdef ALPHATEST
vec4 albedoTexture=texture2D(albedoSampler,vAlbedoUV+uvOffset,-1.0);
albedoTexture.a = leafCut(albedoTexture.a, ALPHATESTVALUE, max(fwidth(albedoTexture.a), 0.03), treeFrame);
#else
vec4 albedoTexture=TEXRD(albedoSampler,vAlbedoUV+uvOffset);
#endif`,
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: `
surfaceAlbedo *= mix(vec3(1.0), vTreeTint * crownTint(vCrownOpen), vTreeCard);
treeThrough = surfaceAlbedo;                                  // what comes through a leaf is brighter and yellower than what it throws back
surfaceAlbedo *= mix(vec3(1.0), treeTone.rgb, vTreeCard);`,
      "!float translucencyIntensity=vSubSurfaceIntensity\\.y;": "float translucencyIntensity=vSubSurfaceIntensity.y*vTreeCard;", // not through wood
      // Not earlier: textures need the neighbours of a pixel. Twig cards seen from the edge are streaks: fade them out with a dither.
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: `
treeDissolve();
#if defined(ALPHATEST) && !defined(TREE_IMPOSTOR)
if (vTreeCard > 0.02) {
  vec3 fn = normalize(cross(dFdx(vPositionW), dFdy(vPositionW)));
  float facing = abs(dot(fn, normalize(vEyePosition.xyz - vPositionW)));
  if (facing < 0.06 + 0.12 * fadeNoise(gl_FragCoord.xy + 19.0, treeFrame)) discard;
}
#endif`,
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: `
#ifdef SS_TRANSLUCENCY
finalDiffuse += diffuseTransmissionBase * (treeThrough - 1.0) * vLightingIntensity.x * ambientOcclusionForDirectDiffuse; // sun through the leaf takes the leaf's colour (Babylon adds it plain)
#endif
#ifndef TREE_IMPOSTOR
{
  float open = vCrownOpen, shade = crownShade(open);
  finalDiffuse *= mix(0.4, 1.0, open);
  #ifdef REFLECTION
  finalIrradiance *= shade;
  finalRadianceScaled *= shade * mix(1.0, 0.6, vTreeCard);    // leaves stand every way, a crown is no mirror of the sky
  #endif
  #ifdef SPECULARTERM
  finalSpecularScaled *= mix(0.4, 1.0, open);
  #ifdef ALPHATEST
  finalSpecularScaled *= 0.2;                                 // the normals are the crown's, not the leaves': no glare from whole crowns
  #endif
  #endif
}
#else
finalDiffuse *= 0.36;                                         // the shade that near trees throw on themselves (measured against LOD1)
#ifdef REFLECTION
finalIrradiance *= 0.8;
finalRadianceScaled *= 0.3;
#endif
#ifdef SPECULARTERM
finalSpecularScaled *= 0.2;
#endif
#endif`,
    };
    return null;
  }
}

/** Triangles of the light shadow form: leaf cards (at most) and wood. */
export const SHADE = { leaves: 1400, wood: 420 };
/**
 * The form of a tree that only throws its shadow: made from the one mesh of LOD1, one draw per look and shadow map. Of the leaf cards every k-th stays, larger by
 * the root of k and as much further in, so the shaded ground keeps its size; of the wood what is thick stays, a little thinner than it is, or trunks would lie
 * in their own shade. Position and uv only. It has to be kept out of the picture. Null for kinds whose LOD1 has more than one material.
 */
export function treeShadow(lod1: Mesh[]): Mesh | null {
  const src = lod1[0], from = src && VertexData.ExtractFromMesh(src);
  if (lod1.length !== 1 || !from?.positions || !from.uvs || !from.normals || !from.colors || !from.indices) return null;
  const P = from.positions, N = from.normals, U = from.uvs, C = from.colors, I = from.indices, n = P.length / 3;
  // what hangs together: a card, or a limb
  const up = new Uint32Array(n).map((_, i) => i);
  const root = (i: number) => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; };
  for (let t = 0; t < I.length; t += 3) { const a = root(I[t]); up[root(I[t + 1])] = a; up[root(I[t + 2])] = a; }
  const parts = new Map<number, { v: number[]; t: number[]; area: number }>();
  for (let t = 0; t < I.length; t += 3) {
    const r = root(I[t]), q = parts.get(r) ?? parts.set(r, { v: [], t: [], area: 0 }).get(r)!, [a, b, c] = [I[t] * 3, I[t + 1] * 3, I[t + 2] * 3];
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    q.t.push(t); q.area += 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
  }
  for (let i = 0; i < n; i++) parts.get(root(i))?.v.push(i);
  const all = [...parts.values()], cards = all.filter((q) => C[q.v[0] * 4 + 1] >= 0.02), wood = all.filter((q) => C[q.v[0] * 4 + 1] < 0.02).sort((a, b) => b.area - a.area);
  const total = cards.reduce((s, q) => s + q.t.length, 0), k = cards.every((q) => q.v.length <= 4) ? Math.max(1, Math.round(total / SHADE.leaves)) : 1; // the fronds of a palm are no cards
  const pos: number[] = [], uv: number[] = [], idx: number[] = [];
  const put = (q: { v: number[]; t: number[] }, place: (i: number) => [number, number, number]) => {
    const at = new Map(q.v.map((i, j) => [i, pos.length / 3 + j]));
    for (const i of q.v) { pos.push(...place(i)); uv.push(U[i * 2], U[i * 2 + 1]); }
    for (const t of q.t) idx.push(at.get(I[t])!, at.get(I[t + 1])!, at.get(I[t + 2])!);
  };
  let thick = 0;
  for (const q of wood) {
    if (thick && thick + q.t.length > SHADE.wood) continue;
    thick += q.t.length;
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (const i of q.v) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], P[i * 3 + a]); hi[a] = Math.max(hi[a], P[i * 3 + a]); }
    const r = q.area / (6.28 * Math.max(0.1, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))), thin = Math.min(0.045, 0.18 * r);
    put(q, (i) => [P[i * 3] - N[i * 3] * thin, P[i * 3 + 1] - N[i * 3 + 1] * thin, P[i * 3 + 2] - N[i * 3 + 2] * thin]);
  }
  const mid = (v: number[]) => [0, 1, 2].map((a) => v.reduce((s, i) => s + P[i * 3 + a], 0) / v.length);
  const kept = cards.filter((_, i) => i % k === (k >> 1)), centres = kept.map((q) => mid(q.v)), heart = [0, 1, 2].map((a) => centres.reduce((s, c) => s + c[a], 0) / Math.max(1, centres.length));
  const big = Math.sqrt(cards.length / Math.max(1, kept.length));
  kept.forEach((q, j) => {
    const c = centres[j], d = [c[0] - heart[0], c[1] - heart[1], c[2] - heart[2]], far = Math.max(0.3, Math.hypot(...d));
    let half = 0; for (const i of q.v) half = Math.max(half, Math.hypot(P[i * 3] - c[0], P[i * 3 + 1] - c[1], P[i * 3 + 2] - c[2]));
    const pull = Math.min(0.4, (half * 0.7 * (big - 1)) / far); // by as much as the card has grown
    put(q, (i) => [0, 1, 2].map((a) => c[a] - d[a] * pull + (P[i * 3 + a] - c[a]) * big) as [number, number, number]);
  });
  const out = new Mesh(`${src.name} shade`, src.getScene()), v = new VertexData();
  v.positions = pos; v.uvs = uv; v.indices = idx;
  v.applyToMesh(out, false);
  out.material = src.material; // the shadow maps take only its leaves' outline
  out.isPickable = false;
  out.doNotSyncBoundingInfo = true;
  out.setEnabled(false);
  return out;
}

/** call once per mesh that comes out of loadProps() for a tree_* or palm_* kind; `light` = `translucency` of its material in the manifest, `tone` = its
 *  `tone`: a factor on the colour of the leaves that brings their mean to what the species has in life */
export function setupTree(m: Mesh, plugin = true, light?: { k: number }, tone?: number[]) {
  const mat = m.material as PBRMaterial & { _tree?: boolean };
  m.useVertexColors = false;
  m.hasVertexAlpha = false;
  if (mat._tree) return;
  mat._tree = true;
  // The crown normals point out of the crown on both sides of a card: never flip them.
  mat.twoSidedLighting = false;
  // Leaves let light through. Same settings as Babylon's loader gives KHR_materials_diffuse_transmission; tint times the leaf's own colour.
  const s = mat.subSurface;
  if (/^(leaves|impostor)_/.test(mat.name) && !s.isTranslucencyEnabled) {
    s.useGltfStyleTextures = true;
    s.volumeIndexOfRefraction = 1;
    s.minimumThickness = s.maximumThickness = 0;
    s.useAlbedoToTintTranslucency = true;
    s.isTranslucencyEnabled = true;
    s.translucencyIntensity = light?.k ?? (mat.name.startsWith("leaves") ? 0.42 : 0.3);
    s.tintColor.set(1.5, 1.6, 0.6);
  }
  if (plugin) new TreePlugin(mat, mat.name.startsWith("impostor"), tone);
}
