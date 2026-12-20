// Reference for drawing the trees of blender/props/trees.py (docs/PROPS.md, "Trees: how to draw them").
//
// Vertex colours are data, not colour: R = sway, G = flutter, B = phase, A = crown occlusion. Babylon would multiply them
// into the albedo, so useVertexColors goes off and this plugin reads the attribute itself.
// On impostors (LOD2, material "impostor_*") blue marks the quad (0, 1/4, 2/4, 3/4); the plugin keeps quad 0, turns it to
// the camera and picks one of the eight views of the atlas. Without the plugin the four fixed quads are a fair stand-in.
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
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

export class TreePlugin extends MaterialPluginBase {
  constructor(material: PBRMaterial, private readonly impostor: boolean) {
    super(material, "Tree", 180, { TREE: false, TREE_IMPOSTOR: false });
    this._enable(true);
  }
  override getClassName() { return "TreePlugin"; }
  override prepareDefines(d: MaterialDefines) { d.TREE = true; d.TREE_IMPOSTOR = this.impostor; }
  override getAttributes(a: string[]) { if (!a.includes("color")) a.push("color"); }
  override getUniforms() {
    return {
      ubo: [{ name: "treeWind", size: 4, type: "vec4" }, { name: "treePrev", size: 4, type: "vec4" }],
      vertex: "#ifdef TREE\nuniform vec4 treeWind; uniform vec4 treePrev;\n#endif",
      fragment: "#ifdef TREE\nuniform vec4 treePrev;\n#endif",
    };
  }
  override bindForSubMesh(u: UniformBuffer, scene: Scene, engine: AbstractEngine) {
    if (scene.getFrameId() !== frame) { frame = scene.getFrameId(); before = now || wind.time; now = wind.time; }
    u.updateFloat4("treeWind", wind.x, wind.z, wind.flutter, now);
    u.updateFloat4("treePrev", before, engine.getRenderWidth(true), engine.getRenderHeight(true), wind.motion ? 1 : 0);
  }
  override getCustomCode(shader: string): Record<string, string> | null {
    if (shader === "vertex") return {
      CUSTOM_VERTEX_DEFINITIONS: `
#ifndef VERTEXCOLOR
attribute vec4 color;
#endif
varying float vCrownOpen;
varying vec2 vTreeMove;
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
      CUSTOM_FRAGMENT_DEFINITIONS: "varying float vCrownOpen;\nvarying vec2 vTreeMove;" + TREE_MOTION_GLSL,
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
#else
vec4 albedoTexture=TEXRD(albedoSampler,vAlbedoUV+uvOffset);
#endif`,
      // Twig cards seen from the edge are streaks: fade them out with a dither.
      CUSTOM_FRAGMENT_MAIN_BEGIN: `
#if defined(ALPHATEST) && !defined(TREE_IMPOSTOR)
{
  vec3 fn = normalize(cross(dFdx(vPositionW), dFdy(vPositionW)));
  float facing = abs(dot(fn, normalize(vEyePosition.xyz - vPositionW)));
  float dither = fract(sin(dot(floor(gl_FragCoord.xy), vec2(12.9898, 78.233))) * 43758.5453);
  if (facing < 0.06 + 0.12 * dither) discard;
}
#endif`,
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: `
#ifdef SS_TRANSLUCENCY
finalDiffuse += diffuseTransmissionBase * (surfaceAlbedo - 1.0) * vLightingIntensity.x * ambientOcclusionForDirectDiffuse; // sun through the leaf takes the leaf's colour (Babylon adds it plain)
#endif
#ifndef TREE_IMPOSTOR
{
  float open = vCrownOpen;
  finalDiffuse *= mix(0.5, 1.0, open);
  #ifdef REFLECTION
  finalIrradiance *= open;
  finalRadianceScaled *= open;
  #endif
  #ifdef SPECULARTERM
  finalSpecularScaled *= mix(0.4, 1.0, open);
  #ifdef ALPHATEST
  finalSpecularScaled *= 0.35;                                // the normals are the crown's, not the leaves': no glare from whole crowns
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

/** call once per mesh that comes out of loadProps() for a tree_* or palm_* kind */
export function setupTree(m: Mesh, plugin = true) {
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
    s.translucencyIntensity = mat.name.startsWith("leaves") ? 0.42 : 0.3;
    s.tintColor.set(1.5, 1.6, 0.6);
  }
  if (plugin) new TreePlugin(mat, mat.name.startsWith("impostor"));
}
