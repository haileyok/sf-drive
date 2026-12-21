// Reference for drawing the trees of blender/props/trees.py (docs/PROPS.md, "Trees: how to draw them").
//
// Vertex colours are data, not colour: R = sway, G = flutter, B = phase, A = crown occlusion. Babylon would multiply them
// into the albedo, so useVertexColors goes off and this plugin reads the attribute itself.
// Forms of a tree: LOD0 (own file per look), LOD1, and from a distance that depends on the height the pictures of farTrees.ts. Round each
// limit both forms are drawn and dissolve into one another (setBand). Palms still have a LOD2 of crossed quads (material "impostor_*"): blue
// marks the quad (0, 1/4, 2/4, 3/4); the plugin keeps quad 0, turns it to the camera and picks one of the eight views of the atlas.
import { Constants } from "@babylonjs/core/Engines/constants";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import { treeForm } from "./shadeForms";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { Look, looks } from "./gang";
import type { Manifest } from "./loader";

/** The list of all trees and palms, in place of those in manifest.json. blender/props/trees_publish.py writes it, and every file it names, under a
 *  new name each time: a page always gets the files it was made for. */
const TREE_FILES = "trees.0a869a9f.json";
export async function withTrees(base: string, all: Promise<Manifest>): Promise<Manifest> {
  const list = fetch(base + TREE_FILES).then((r) => (r.ok ? (r.json() as Promise<Manifest>) : Promise.reject(new Error(`HTTP ${r.status}`))))
    .catch((e: Error) => { console.error(`${TREE_FILES}: ${e.message}. The trees of manifest.json stay.`); return null; });
  const [m, t] = await Promise.all([all, list]);
  if (!t) return m;
  const mine = new Set(Object.values(t.kinds).map((e) => e.family));
  const kinds = Object.fromEntries(Object.entries(m.kinds).filter(([, e]) => !mine.has(e.family)));
  return { ...m, kinds: { ...kinds, ...t.kinds }, looks: { ...m.looks, ...t.looks }, materials: { ...m.materials, ...t.materials } };
}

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

/** The outermost leaves of LOD0 go this many times further than the rest of it. */
const OUT = 2.3;
/** Limits in metres: LOD0 gives way to LOD1 (near), which wears the outermost leaves of LOD0 up to `mid`, LOD1 to the pictures. `slack` = how far the camera may move before the lists are filled again. */
export const TREE_LODS = { near: [19, 25] as readonly [number, number], mid: [19 * OUT, 25 * OUT] as readonly [number, number], far: (height: number): readonly [number, number] => { const f = Math.max(115, height * 12) * share; return [f, f * 1.14]; }, slack: 5 };
let share = 1;
/** Fewer pixels show less of a tree: all limits come nearer by this factor (the root of the scene's pixels to those of a strong card, main.ts). At 0.65 a tree looks as it did, at 0.45 its far picture is seen to be one. Call it before the first tree is there. */
export function treeDetail(k: number): void {
  share = Math.min(1, Math.max(0.6, k));
  TREE_LODS.near = [19 * share, 25 * share];
  TREE_LODS.mid = [19 * OUT * share, 25 * OUT * share];
}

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
/** Leaves hide the sky from each other: much of what reaches a leaf comes from its neighbours and the ground, not blue any more. */
vec3 leafSky(vec3 lit, vec3 albedo, float open) {
  const vec3 Y = vec3(0.2126, 0.7152, 0.0722);
  return mix(lit, dot(lit, Y) * albedo / max(dot(albedo, Y), 1e-4), mix(0.95, 0.72, open));
}
/** An edge cut out by alpha, one pixel wide and thrown by chance: the averaging of frames makes it smooth. */
float leafCut(float a, float cut, float wide, float frame) { return (a - cut) / wide + 0.5 > fadeNoise(gl_FragCoord.xy + 31.0, frame) ? 1.0 : 0.0; }
void treeDissolve() {
  if (vTreeFade.x >= 1.0 && vTreeFade.y <= 0.0) return;
  float n = fadeNoise(gl_FragCoord.xy, treeFrame);
  if (n >= vTreeFade.x || n < vTreeFade.y) discard;
}`,
};

/** The value that Babylon writes into the shader is the same for all, or each species would need programs of its own; the real one goes with the material. */
export const ONE_CUT = 0.42;
/** On all `tone` of leaves, near and far: the species' reflectances (trees_tone.py) are those of single leaves in a laboratory at the dark end; in the finished picture a front-lit crown lay at 40 of 255.
 *  `mid`, `cut`: LOD1's cards carry whole twigs that shade each other and close the gaps: its leaves are that much brighter, and near by cut out that much closer (further away alpha is the mean of many leaves, and crowns would vanish; measured against LOD0 at 16 m, tools/crowns.mjs). */
export const LEAVES = { gain: 1.3, mid: 1.35, cut: 0.2 };

export class TreePlugin extends MaterialPluginBase {
  private readonly cut: number;
  /** `part`: leaves are drawn twice, first (1) nothing but the depth of what alpha and fading leave of them, then (2) the light where that depth is the pixel's: whatever hides behind another leaf costs next to nothing. 0: all in one. */
  constructor(material: PBRMaterial, private readonly impostor: boolean, private readonly tone: readonly number[] = [1, 1, 1], private readonly thin = 0.42, private readonly part: 0 | 1 | 2 = 0) {
    super(material, "Tree", 180, { TREE: false, TREE_IMPOSTOR: false, TREE_DEPTH: false, TREE_SEEN: false });
    this.cut = material.alphaCutOff;
    material.alphaCutOff = ONE_CUT;
    this.registerForExtraEvents = true;                        // or hardBindForSubMesh is never called
    this._enable(true);
  }
  override getClassName() { return "TreePlugin"; }
  override prepareDefines(d: MaterialDefines) { d.TREE = true; d.TREE_IMPOSTOR = this.impostor; d.TREE_DEPTH = this.part === 1; d.TREE_SEEN = this.part === 2; }
  override getAttributes(a: string[]) { if (!a.includes("color")) a.push("color"); }
  override getUniforms() {
    return {
      ubo: [{ name: "treeWind", size: 4, type: "vec4" }, { name: "treePrev", size: 4, type: "vec4" }, { name: "treeFrame", size: 1, type: "float" }],
      vertex: "#ifdef TREE\nuniform vec4 treeWind; uniform vec4 treePrev; uniform float treeFrame;\n#endif",
      fragment: "#ifdef TREE\nuniform vec4 treePrev; uniform float treeFrame;\n#endif",
      externalUniforms: ["treeBand", "treeTone", "treeThin"],
    };
  }
  override bindForSubMesh(u: UniformBuffer, scene: Scene, engine: AbstractEngine) {
    if (scene.getFrameId() !== frame) { frame = scene.getFrameId(); before = now || wind.time; now = wind.time; }
    u.updateFloat4("treeWind", wind.x, wind.z, wind.flutter, now);
    u.updateFloat4("treePrev", before, engine.getRenderWidth(true), engine.getRenderHeight(true), wind.motion ? 1 : 0);
    u.updateFloat("treeFrame", FRAME_ORDER[scene.getFrameId() % 16]);
  }
  override hardBindForSubMesh(_u: UniformBuffer, _s: Scene, _e: AbstractEngine, sub: SubMesh) {
    const b = bands.get(sub.getMesh()) ?? ALWAYS;
    sub.effect?.setFloat4("treeBand", b[0], b[1], b[2], b[3]); // materials are shared by both forms, so this goes with the mesh
    if (sub.effect) this.numbers(sub.effect);
  }
  /** What one kind of tree has for itself, besides its pictures (TreeLook). */
  numbers(e: Effect): void {
    const g = LEAVES.gain;
    e.setFloat4("treeTone", this.tone[0] * g, this.tone[1] * g, this.tone[2] * g, this.cut);
    e.setFloat4("treeThin", this.thin, LEAVES.mid, LEAVES.cut, 0);
  }
  override getCustomCode(shader: string): Record<string, string> | null {
    if (shader === "vertex") return {
      CUSTOM_VERTEX_DEFINITIONS: `
#ifndef VERTEXCOLOR
attribute vec4 color;
#endif
#if defined(TREE_DEPTH) || defined(TREE_SEEN)
invariant gl_Position;                                        // two programs have to agree to the last bit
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
// While the outermost leaves of LOD0 lie on top of LOD1, those of its pads that would cover sky wait (blender/props/trees_outer.py marks them), and the
// others stand back behind the leaves, along the line of sight, so that no outline and no gap moves.
if (treeBand.x > 0.0 && vTreeCard > 0.5) {
  vec3 ray = (treeM * vec4(position, 1.0)).xyz - vEyePosition.xyz;
  float alone = clamp((distance(vEyePosition.xyz, treeM[3].xyz) / ${OUT.toFixed(2)} - treeBand.x) / (treeBand.y - treeBand.x), 0.0, 1.0);
  if (mod(floor(color.b * 255.0 + 0.5), 2.0) > 0.5) vTreeFade.x = alone;
  positionUpdated += (normalize(ray) * mat3(treeM)) * (0.35 * (1.0 - alone) / dot(treeM[0].xyz, treeM[0].xyz));
}
vTreeTint = mix(vec3(1.0), treeTint(treeM) * twigTint(position, fract(dot(treeM[3].xz, vec2(0.371, 0.713)))), vTreeCard);
positionUpdated += treeOffset(treeM, color, position, treeWind.w);
if (vTreeFade.x <= 0.0 || vTreeFade.y >= 1.0) positionUpdated = vec3(0.0); // nothing of it would be left: no pixels to look at in vain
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
      // Far away one texel of a shadow map holds many leaves, and each leaf a hand behind the next would lie in full shade: whole crowns turn black
      // with the sun in one's back. There the light fades with the way through the crown instead; near by the single leaf throws its shadow.
      "!float sunShadow\\(float layer": "varying float vTreeCard;\nfloat sunShadow(float layer",
      "!lit \\+= h > bias \\? 0\\.0 : 1\\.0;": "lit += h > bias ? (vTreeCard > 0.5 ? exp(-(h - bias) * mix(14.0, 1.1, smoothstep(0.015, 0.10, texel))) : 0.0) : 1.0;",
      CUSTOM_FRAGMENT_DEFINITIONS: "uniform vec4 treeTone; uniform vec4 treeThin; uniform vec4 treeBand;\n#define treeMid (treeBand.x > 0.0 || treeBand.x < -3.0 ? 1.0 : 0.0)\nvec3 treeThrough = vec3(1.0);\nvarying float vCrownOpen;\n#ifndef SHADOWS\nvarying float vTreeCard;\n#endif\nvarying vec2 vTreeMove;" + TREE_GLSL.fragment + TREE_MOTION_GLSL,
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
#ifdef TREE_SEEN
albedoTexture.a = 1.0;
#else
albedoTexture.a = leafCut(albedoTexture.a, treeTone.w + treeThin.z * treeMid * (1.0 - smoothstep(18.0, 45.0, distance(vEyePosition.xyz, vPositionW))), max(fwidth(albedoTexture.a), 0.03), treeFrame);
#endif
#else
vec4 albedoTexture=TEXRD(albedoSampler,vAlbedoUV+uvOffset);
#endif`,
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: `
surfaceAlbedo *= mix(vec3(1.0), vTreeTint * crownTint(vCrownOpen) * mix(1.0, treeThin.y, treeMid), vTreeCard);
treeThrough = surfaceAlbedo;                                  // what comes through a leaf is brighter and yellower than what it throws back
surfaceAlbedo *= mix(vec3(1.0), treeTone.rgb, vTreeCard);
#if !defined(ALPHATEST) && !defined(TREE_IMPOSTOR) && defined(ALBEDO)
{
  // Bark from an arm's length: a texel is wider than a pixel there. The same picture five times finer, as light and dark on top of itself; whole
  // numbers, so that it closes round the stem.
  vec2 bx = dFdx(vAlbedoUV), by = dFdy(vAlbedoUV);
  float near = 1.0 - smoothstep(0.35, 1.3, max(length(bx), length(by)) * float(textureSize(albedoSampler, 0).x));
  if (near > 0.0) {
    vec2 q = vAlbedoUV * 5.0 + vec2(0.0, 0.37);
    vec3 fine = textureGrad(albedoSampler, q, bx * 5.0, by * 5.0).rgb, wide = textureLod(albedoSampler, q, 5.0).rgb;
    float k = dot(fine, vec3(0.33)) / max(dot(wide, vec3(0.33)), 0.02);
    surfaceAlbedo *= mix(1.0, clamp(k, 0.45, 1.7), 0.75 * near);
  }
}
#endif`,
      "!float translucencyIntensity=vSubSurfaceIntensity\\.y;": "float translucencyIntensity=treeThin.x*vTreeCard;", // not through wood
      // Not earlier: textures need the neighbours of a pixel. Twig cards seen from the edge are streaks: fade them out with a dither.
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: `
#ifndef TREE_SEEN
treeDissolve();
#endif
#if defined(ALPHATEST) && !defined(TREE_IMPOSTOR) && !defined(TREE_SEEN)
if (vTreeCard > 0.02) {
  vec3 fn = normalize(cross(dFdx(vPositionW), dFdy(vPositionW)));
  float facing = abs(dot(fn, normalize(vEyePosition.xyz - vPositionW)));
  if (facing < 0.06 + 0.12 * fadeNoise(gl_FragCoord.xy + 19.0, treeFrame)) discard;
}
#endif
#ifdef TREE_DEPTH
gl_FragColor = vec4(0.0);
if (true) return;
#endif`,
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: `
#ifdef SS_TRANSLUCENCY
finalDiffuse += diffuseTransmissionBase * (treeThrough - 1.0) * vLightingIntensity.x * ambientOcclusionForDirectDiffuse; // sun through the leaf takes the leaf's colour (Babylon adds it plain)
#endif
#ifndef TREE_IMPOSTOR
{
  float open = vCrownOpen, shade = crownShade(open);
  finalDiffuse *= mix(0.55, 1.0, open);
  #ifdef REFLECTION
  finalIrradiance = mix(finalIrradiance, leafSky(finalIrradiance, surfaceAlbedo, open), vTreeCard) * shade;
  finalRadianceScaled *= shade * mix(1.0, 0.35 * open, vTreeCard); // leaves stand every way and mirror each other more than the sky
  #endif
  #ifdef SPECULARTERM
  finalSpecularScaled *= mix(0.4, 1.0, open);
  #ifdef ALPHATEST
  finalSpecularScaled *= 0.2;                                 // the normals are the crown's, not the leaves': no glare from whole crowns
  #endif
  #endif
  surfaceAlbedo *= shade;                                     // haze.ts adds the light of the street lamps with it: they don't shine through a crown either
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

/** The light shadow form of a tree (shadeForms.ts) for models that Babylon's own loader has read. Null for kinds whose LOD1 has more than one material. */
export function treeShadow(lod1: Mesh[]): Mesh | null {
  const src = lod1[0], from = src && VertexData.ExtractFromMesh(src);
  if (lod1.length !== 1 || !from?.positions || !from.uvs || !from.normals || !from.colors || !from.indices) return null;
  const f = treeForm(from.positions, from.normals, from.uvs, from.colors, from.indices), out = new Mesh(`${src.name} shade`, src.getScene()), v = new VertexData();
  v.positions = f.position; v.uvs = f.uv!; v.indices = f.index;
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
  m.useVertexColors = false;
  m.hasVertexAlpha = false;
  treeMaterial(m.material as PBRMaterial, plugin, light, tone);
}

/** The same for a material without a mesh; null if it had that before, or without a plugin. */
function treeMaterial(material: PBRMaterial, plugin = true, light?: { k: number }, tone?: number[], part: 0 | 1 | 2 = 0): TreePlugin | null {
  const mat = material as PBRMaterial & { _tree?: boolean };
  if (mat._tree) return null;
  mat._tree = true;
  // The crown normals point out of the crown on both sides of a card: never flip them.
  mat.twoSidedLighting = false;
  // Leaves let light through. Same settings as Babylon's loader gives KHR_materials_diffuse_transmission; tint times the leaf's own colour.
  const s = mat.subSurface, k = light?.k ?? (mat.name.startsWith("leaves") ? 0.42 : 0.3);
  if (/^(leaves|impostor)_/.test(mat.name) && !s.isTranslucencyEnabled) {
    s.useGltfStyleTextures = true;
    s.volumeIndexOfRefraction = 1;
    s.minimumThickness = s.maximumThickness = 0;
    s.useAlbedoToTintTranslucency = true;
    s.isTranslucencyEnabled = true;
    s.translucencyIntensity = k;
    s.tintColor.set(1.5, 1.6, 0.6);
  }
  return plugin ? new TreePlugin(mat, mat.name.startsWith("impostor"), tone, k, part) : null;
}

/** The leaves of one kind of tree, or its bark: the same material as all others', with other pictures and another tone. */
class TreeLook extends Look {
  constructor(lead: PBRMaterial, of: PBRMaterial, private readonly own: TreePlugin, fore: PBRMaterial | null) {
    super(lead, `tree_any ${lead.name}`, [["albedoSampler", of.albedoTexture!], ["bumpSampler", of.bumpTexture!], ["reflectivitySampler", of.metallicTexture!]], of.transparencyMode === 1 ? of.albedoTexture : null, false, fore);
  }
  protected numbers(e: Effect): void { this.own.numbers(e); }
}

/**
 * Has the leaves of every kind of tree drawn as one material, and its bark as another (Look in gang.ts). `make` gives the leader's: like the others, with pictures of one pixel.
 * Call it before the first mesh with `mat` joins a gang; those with other flags, or of Babylon's own loader, stay as they are.
 */
export function oneForAll(mat: PBRMaterial, make: (name: string, leaves: boolean) => PBRMaterial): void {
  const slot = /^(leaves|bark)_/.exec(mat.name)?.[1], own = mat.pluginManager?.getPlugin<TreePlugin>("Tree");
  if (!slot || !own || looks.has(mat) || !mat.albedoTexture || !mat.bumpTexture || !mat.metallicTexture || location.search.includes("nolooks")) return;
  const twice = slot === "leaves" && mat.transparencyMode === 1 && !location.search.includes("nofore"), lead = make(`${slot}_all`, slot === "leaves"), fore = twice ? make(`${slot}_fore`, true) : null;
  treeMaterial(lead, true, undefined, undefined, twice ? 2 : 0);
  for (const m of [lead, fore]) if (m) { m.maxSimultaneousLights = mat.maxSimultaneousLights; m.zOffset = mat.zOffset; }
  if (fore) {
    treeMaterial(fore, true, undefined, undefined, 1);
    fore.disableColorWrite = true;
    lead.depthFunction = Constants.EQUAL;
    lead.disableDepthWrite = true;
  }
  looks.set(mat, new TreeLook(lead, mat, own, fore));
}
