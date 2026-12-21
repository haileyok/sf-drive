// Trees far away: one picture per tree, turned to the camera. Made by blender/props/trees_far.py, which says what the two textures hold.
//
// Eight views per look. Between two of them each clump of the crown shows one or the other, and while one goes round a tree the clumps change over one
// after the other: mixed by dither, half of the crown was half transparent. A pixel follows the depth in the picture to where its ray meets the crown,
// so that the views agree. The sun's way through the crown is worked out for every pixel
// from the crown's size, in place of the shadow that a near tree throws on itself. All looks of a kind are one draw, and all kinds one material (Look in gang.ts).
// Shadows of far trees come from one blob per tree, all kinds in one draw.
import "@babylonjs/core/Meshes/thinInstanceMesh";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { X0, Z0 } from "../core/extent";
import { sunName } from "../core/sunName";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { CreateIcoSphere } from "@babylonjs/core/Meshes/Builders/icoSphereBuilder";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import { Gangs, type Hand, Look, type Troop } from "./gang";
import { soft } from "./soft";
import { casterLayers } from "../core/shadowCull";
import { TONES } from "./farTones";
import type { Manifest } from "./loader";
import { FRAME_ORDER, LEAVES, ONE_CUT, TREE_GLSL, TREE_MOTION_GLSL, wind } from "./trees";

const LOOKS = 20;
const CLOSE = 320;
/** measured against LOD1: how fast the crown swallows sunlight (per metre), what always comes through, strength of sun and sky light; for tools/crowns.mjs: `loose` for all kinds, below 0 each its own */
export const farLight = [2.0, 0.2, 0.5, 0.5, -1];
/** how much single leaves differ in the sun they get, light that comes through them, how much they differ in colour, how readily leaves are missing where the crown is thin */
export const farLeaves = [2.0, 1.25, 1.0, 0.75];
/** The kind's reflectance for its far pictures, near the streets and in the woods. */
export function toneOf(manifest: Manifest, family: string): number[] {
  const t = (manifest.materials?.[`impostor_${family}`] as { tone?: number[] } | undefined)?.tone ?? [1, 1, 1], k = TONES[family]?.hue;
  return k ? t.map((v, i) => v * k[i]) : t;
}
/** ... times this for one of its looks. */
export function lightOf(look: string): number {
  const [family, n] = look.split(".v");
  return TONES[family]?.looks[Number(n)] ?? TONES[family]?.mean ?? 1;
}
/** How far the kind's leaves face all ways: 0 = its crown is lit like a closed ball, dark on the side away from the sun; from 1 on leaves catch the sun all over it. */
export const looseOf = (family: string): number => TONES[family]?.loose ?? 0;
/** what one look needs: row, half, hw, z0, z1, crown x, y, z, half axes across and up */
type Far = number[];

/** What a kind has for itself, besides its two pictures. The trees of the whole city (woods.ts) have it in a table instead, five texels per look: half, hw, z0, z1 |
 *  crown x, y, z, half axis across | half axis up, tone | left, top and height of the first view in the picture, height of a cell in metres | thin, loose. */
const OWN = `
#ifdef TREE_WOODS
uniform highp sampler2D farTable;
#else
uniform highp vec4 farData[${LOOKS * 3}]; uniform highp vec4 farCell; uniform highp vec4 farTone;
#endif`;
/** All far pictures are cut out at the same alpha (materials.impostor_* .cutoff). */
const CUT = 0.4;
/** Where the trees of the whole city take over from the pictures here: from x to y metres; how far from the viewer they have come by now. */
export const farEnd = { from: 1e8, to: 2e8, front: 0 };
class FarLook extends Look {
  constructor(lead: PBRMaterial, color: BaseTexture, map: BaseTexture, private readonly rows: Float32Array, private readonly cell: number[], private readonly tone: number[], private readonly thin: number, private readonly loose: number) {
    super(lead, "far trees", [["albedoSampler", color], ["farMap", map]], null, true);
  }
  protected numbers(e: Effect): void {
    const { cell: c, tone: t } = this;
    e.setFloatArray4("farData", this.rows);
    e.setFloat4("farCell", c[0], c[1], farLight[4] < 0 ? this.loose : farLight[4], c[3]);
    e.setFloat4("farTone", t[0] * LEAVES.gain, t[1] * LEAVES.gain, t[2] * LEAVES.gain, this.thin);
  }
}

class FarPlugin extends MaterialPluginBase {
  constructor(material: PBRMaterial, private map: BaseTexture, private readonly woods: Woods | null = null) {
    super(material, "TreeFar", 180, { TREE_FAR: false, TREE_WOODS: false });
    this.registerForExtraEvents = true;                        // or hardBindForSubMesh is never called
    this._enable(true);
  }
  override getClassName() { return "FarPlugin"; }
  override prepareDefines(d: MaterialDefines) { d.TREE_FAR = true; d.TREE_WOODS = !!this.woods; }
  override getAttributes(a: string[]) { if (this.woods) a.push("woodAt", "woodLook"); else a.push("farLook"); }
  override getSamplers(s: string[]) { s.push("farMap"); if (this.woods) s.push("farTable"); }
  override getActiveTextures(t: BaseTexture[]) { t.push(this.map); }
  override hasTexture(t: BaseTexture) { return t === this.map; }
  override isReadyForSubMesh() { return this.map.isReady(); }
  override getUniforms() {
    const u = "uniform vec4 farTime; uniform vec4 farLight; uniform vec4 farLeaves; uniform vec4 treeWind; uniform vec4 farEnd;";
    return {
      ubo: [{ name: "farTime", size: 4, type: "vec4" }, { name: "farLight", size: 4, type: "vec4" }, { name: "farLeaves", size: 4, type: "vec4" }, { name: "treeWind", size: 4, type: "vec4" }, { name: "farEnd", size: 4, type: "vec4" }],
      vertex: u, fragment: u, externalUniforms: ["treeBand", "farData", "farCell", "farTone"],
    };
  }
  override bindForSubMesh(u: UniformBuffer, scene: Scene, engine: AbstractEngine) {
    u.updateFloat4("farTime", FRAME_ORDER[scene.getFrameId() % 16], engine.getRenderWidth(true), engine.getRenderHeight(true), wind.motion ? 1 : 0);
    u.updateFloat4("farLight", farLight[0], farLight[1], farLight[2], farLight[3]);
    u.updateFloat4("farLeaves", farLeaves[0], farLeaves[1], farLeaves[2], farLeaves[3]);
    u.updateFloat4("treeWind", wind.x, wind.z, 0, wind.time);
    u.updateFloat4("farEnd", farEnd.from, farEnd.to, farEnd.front, (2 * Math.tan(scene.activeCamera!.fov / 2)) / engine.getRenderHeight(true));
    const w = this.woods;
    u.setTexture("farMap", w ? w.map : this.map);
    if (w) { u.setTexture("albedoSampler", w.color); u.setTexture("farTable", w.table); }
  }
  override hardBindForSubMesh(_u: UniformBuffer, _s: Scene, _e: AbstractEngine, sub: SubMesh) {
    sub.effect?.setFloat4("treeBand", -2, -1, 1e8, 2e8); // the vertex shader knows the limit from the height
  }
  override getCustomCode(shader: string): Record<string, string> | null {
    if (shader === "vertex") return {
      CUSTOM_VERTEX_DEFINITIONS: `
#ifdef TREE_WOODS
attribute vec4 woodAt; attribute vec4 woodLook;
varying float vWoodLod;
#else
attribute float farLook;
#endif
${OWN}
${TREE_GLSL.vertex}
varying vec2 vFarPos;                                         // metres in the look's own size: to the right, up
varying vec4 vFarTo;                                          // azimuth of the camera, slope up to it, row, scale
varying float vFarSeed;
varying vec2 vFarTurn;                                        // cosine and sine of the heading
mat4 farM;
float farShare(float d) { return clamp((d - farEnd.x) / (farEnd.y - farEnd.x), 0.0, 1.0) * clamp((farEnd.z - d) / 500.0, 0.0, 1.0); }`,
      CUSTOM_VERTEX_UPDATE_POSITION: `
#ifdef TREE_WOODS
{
  float turned = floor(woodAt.w / 256.0), s = (woodAt.w - turned * 256.0) * 0.01, c = cos(turned * 0.0245437) * s, i = sin(turned * 0.0245437) * s;
  farM = mat4(vec4(c, 0.0, -i, 0.0), vec4(0.0, s, 0.0, 0.0), vec4(i, 0.0, c, 0.0), vec4(woodAt.x * 0.125 + (${X0.toFixed(1)}), woodAt.z * 0.01 - 10.0, woodAt.y * 0.125 + (${Z0.toFixed(1)}), 1.0));
  int n = int(woodLook.x + 0.5);
  vec4 A = texelFetch(farTable, ivec2(0, n), 0);
  vec3 eye = vEyePosition.xyz - farM[3].xyz;
  vec2 d = vec2(dot(eye, farM[0].xyz), dot(eye, farM[2].xyz)) / s;
  float a = atan(-d.x, d.y), far = length(eye);
  vec2 h = vec2(positionUpdated.x * A.y, mix(A.z, A.w, positionUpdated.y));
  vTreeFade = vec2(farShare(far), 0.0);
  vWoodLod = clamp(log2(far * farEnd.w * 16.0 / (A.x * s)) - 0.3, 0.0, 3.0);
  vFarPos = h;
  vFarTo = vec4(mod(floor(a / 1.57079633 + 0.5), 4.0), 0.0, woodLook.x, s);
  vFarTurn = farM[0].xz / s * vec2(1.0, -1.0);
  vTreeTint = treeTint(farM);
  vFarSeed = 0.0;
  // those that the lists of the streets near by hold are drawn from there
  positionUpdated = vTreeFade.x <= 0.0 ? vec3(0.0, -9000.0, 0.0) : (farM * vec4(-cos(a) * h.x, h.y, -sin(a) * h.x, 1.0)).xyz;
}
#else
#ifdef INSTANCES
farM = mat4(world0, world1, world2, world3);
#else
farM = world;
#endif
{
  int n = int(farLook + 0.5) * 3;
  vec4 A = farData[n], B = farData[n + 1];                    // half, hw, z0, z1 | crown x y z, half axis across
  float s = length(farM[0].xyz);
  vec3 eye = vEyePosition.xyz - farM[3].xyz;
  vec2 d = vec2(dot(eye, farM[0].xyz), dot(eye, farM[2].xyz)) / s;
  float a = atan(-d.x, d.y), up = clamp(eye.y / max(length(d), 1.0), -0.8, 0.8);
  vec2 h = vec2(positionUpdated.x * A.y, mix(A.z - abs(up) * A.y, A.w + abs(up) * A.y, positionUpdated.y)); // seen from above or below, front and back reach further
  vFarPos = h;
  vFarTo = vec4(a, up, farLook, s);
  vFarTurn = farM[0].xz / s * vec2(1.0, -1.0);
  float sway = 0.55 + 0.45 * sin(treeWind.w * 1.1 + dot(farM[3].xz, vec2(0.13, 0.17)));
  float bend = clamp(h.y / A.w, 0.0, 1.0);                    // same breeze as near by
  positionUpdated = vec3(-cos(a) * h.x, h.y, -sin(a) * h.x);
  positionUpdated += vec3(dot(vec3(treeWind.x, 0.0, treeWind.y), farM[0].xyz), 0.0, dot(vec3(treeWind.x, 0.0, treeWind.y), farM[2].xyz)) / (s * s) * sway * bend * bend;
  float f0 = farData[n + 2].y, f1 = farData[n + 2].z;         // the limit of LOD1
  vTreeFade = vec2(clamp((length(eye) - f0) / (f1 - f0), 0.0, 1.0), farShare(length(eye)));
  vTreeTint = treeTint(farM);
  vFarSeed = fract(dot(farM[3].xz, vec2(0.371, 0.713)));
}
#endif`,
    };
    if (shader === "fragment") return {
      CUSTOM_FRAGMENT_DEFINITIONS: `
uniform sampler2D farMap;
${OWN}
varying vec2 vFarPos; varying vec4 vFarTo; varying vec2 vFarTurn; varying float vFarSeed;
#define treeFrame farTime.x
${TREE_GLSL.fragment}
#undef treeFrame
${TREE_MOTION_GLSL}
vec3 farN = vec3(0.0, 1.0, 0.0);                              // normal in the world
float farOpen = 1.0, farSun = 1.0, farSunWood = 1.0, farLeaf = 1.0, farGrain = 0.0, farSpread = 0.0;
/** The pictures are too small for single leaves: leaves and twigs of 11 and 24 cm by chance, -1 to 1, gone where a pixel is larger than they are. */
float leafGrain(vec2 p, float seed, float px, out float spread) {
  vec2 q = p + 0.035 * sin(p.yx * vec2(31.0, 27.0) + seed * 40.0);
  vec2 a = floor(q * 9.0), b = floor(vec2(q.x * 0.8 - q.y * 0.6, q.x * 0.6 + q.y * 0.8) * 4.2);
  float h = fract(sin(dot(a, vec2(12.9898, 78.233)) + seed * 91.0) * 43758.5453), g = fract(sin(dot(b, vec2(39.346, 11.135)) + seed * 57.0) * 24634.6345);
  vec2 w = vec2(0.65 * smoothstep(0.16, 0.06, px), 0.55 * smoothstep(0.40, 0.14, px));
  spread = dot(w, w) / 3.0;
  return (h * 2.0 - 1.0) * w.x + (g * 2.0 - 1.0) * w.y;
}
/** Clumps of a crown, 0 to 1, about four of them across it. */
float clumps(vec2 p) {
  vec2 i = floor(p), f = p - i; f *= f * (3.0 - 2.0 * f);
  vec4 h = fract(sin(vec4(dot(i, vec2(12.9898, 78.233)), dot(i + vec2(1.0, 0.0), vec2(12.9898, 78.233)), dot(i + vec2(0.0, 1.0), vec2(12.9898, 78.233)), dot(i + 1.0, vec2(12.9898, 78.233)))) * 43758.5453);
  return clamp((mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y) - 0.5) * 1.5 + 0.5, 0.0, 1.0);
}
vec3 farAt = vec3(0.0), farThrough = vec3(1.0), farOwn = vec3(1.0);
float farThin = 0.42, farRed = 0.0, farLoose = 0.0;           // how much light a leaf of this kind lets through, as near by, whether its leaves are red, how far they face all ways
/** Leaves are green, or red where the kind says so, and everything else is wood. */
float leafy(vec3 c, float full) { return max(smoothstep(0.0, full, 1.0 - max(c.r, c.b) / max(c.g, 1e-3)), farRed * smoothstep(1.0 + 2.0 * full, 1.0 + 4.0 * full, c.r / max(c.g, 1e-3))); }
float farTurned(float n) { float w = farLoose * farLeaf; return (n + w) / sqrt(1.0 + 2.0 * n * w + w * w + 1e-4); }
vec3 farMove = vec3(0.0);                                     // from the picture's plane to the leaf, and on towards the sun to where the crown ends
#ifdef TREE_WOODS
varying float vWoodLod;
#endif`,
      CUSTOM_FRAGMENT_MAIN_BEGIN: `
#ifdef TREE_WOODS
// a tree of a few pixels: one of four views as it is, without the way into its depth
int farI = int(vFarTo.z + 0.5);
vec4 farA = texelFetch(farTable, ivec2(0, farI), 0), farB = texelFetch(farTable, ivec2(1, farI), 0), farC = texelFetch(farTable, ivec2(2, farI), 0), farT = texelFetch(farTable, ivec2(3, farI), 0);
farOwn = farC.yzw; vec4 farE = texelFetch(farTable, ivec2(4, farI), 0); farThin = farE.x; farLoose = farE.y; farRed = step(farThin, 0.0); farThin = abs(farThin);
float farD, farK = vFarTo.x * 1.57079633;
vec2 farUV = vec2(farT.x + (vFarTo.x + 0.5 + 0.5 * vFarPos.x / farA.x) * 0.03125, farT.y + (farA.z + farT.w - vFarPos.y) / farT.w * farT.z);
{
  treeDissolve();
  vec2 q = vFarPos;
  farT = textureLod(farMap, farUV, vWoodLod);
#else
int farI = int(vFarTo.z + 0.5) * 3;
farOwn = farTone.rgb * farData[farI + 2].w; farThin = abs(farTone.w); farRed = step(farTone.w, 0.0); farLoose = farCell.z;
vec4 farA = farData[farI], farB = farData[farI + 1], farC = farData[farI + 2];
vec2 farUV, farDx, farDy; vec4 farT;
float farD, farK;
{
  float ca = -cos(vFarTo.x), sa = -sin(vFarTo.x), turn = vFarTo.x / 0.78539816 + 8.0, k = floor(turn), w = clamp((turn - k - 0.5) * 1.5 + 0.5, 0.0, 1.0);
  // each view knows the limb on its own side of the crown; what it shows of the other one is guessed
  if (w > 0.0) {
    w += 2.0 * min(w, 1.0 - w) * clamp((vFarPos.x - farB.x * ca - farB.z * sa) / farB.w, -1.0, 1.0);
    w = clamp((w * 1.12 - clumps((vFarPos + 9.0 * vFarSeed) * 2.2 / farA.x)) / 0.12, 0.0, 1.0);
  }
  if (fadeNoise(gl_FragCoord.xy + 47.0, farTime.x) < w) k += 1.0;
  farK = k * 0.78539816;
  float da = (turn - k) * 0.78539816, c = cos(da), s = sin(da), t = s / c;
  vec2 per = vec2(1.0 / (16.0 * farA.x), -farCell.x / (2.0 * farA.x * farCell.w));      // texture units per metre
  float top = farA.z + 2.0 * farA.x * farCell.y / farCell.x;                            // height of the cell's upper edge
  float col = (mod(k, 8.0) + 0.5) / 8.0, row = farI > 0 ? float(farI / 3) * farCell.y / farCell.w : 0.0;
  farDx = dFdx(vFarPos) * per; farDy = dFdy(vFarPos) * per;
  treeDissolve();
  farD = 0.0;
  vec2 q = vFarPos;
  for (int i = 0; i < 3; i++) {
    q = vec2(vFarPos.x * c + (farD + vFarPos.x * s) * t, vFarPos.y + (farD + vFarPos.x * s) / c * vFarTo.y);
    if (abs(q.x) >= farA.x * 0.99 || q.y >= top - 0.02 || q.y < farA.z) discard;
    farUV = vec2(col + q.x * per.x, row + (q.y - top) * per.y);
    if (i == 2) break;
    farD = (textureGrad(farMap, farUV, farDx, farDy).a * 2.0 - 1.0) * farA.x;
  }
  farT = textureGrad(farMap, farUV, farDx, farDy);
  farGrain = leafGrain(q, vFarSeed + farK, length(fwidth(vFarPos)) * vFarTo.w * 0.7, farSpread);
#endif
  farOpen = farT.b;
  farD = (farT.a * 2.0 - 1.0) * farA.x;
  float ck = cos(farK), sk = sin(farK);
  vec3 R = vec3(-ck, 0.0, -sk), T = vec3(-sk, 0.0, ck);
  vec2 n2 = farT.rg * 2.0 - 1.0;
  vec3 nl = R * n2.x + vec3(0.0, n2.y, 0.0) + T * sqrt(max(0.02, 1.0 - dot(n2, n2)));
  farN = normalize(vec3(nl.x * vFarTurn.x + nl.z * vFarTurn.y, nl.y, -nl.x * vFarTurn.y + nl.z * vFarTurn.x));
  farAt = R * q.x + vec3(0.0, q.y, 0.0) + T * farD;            // the place in the tree
  // how much crown the sun crosses on its way to this leaf
  #ifdef LIGHT0
  vec3 L = -normalize(${sunName(this._material)}.xyz);
  vec3 S = vec3(L.x * vFarTurn.x - L.z * vFarTurn.y, L.y, L.x * vFarTurn.y + L.z * vFarTurn.x);
  vec3 r = vec3(farB.w, farC.x, farB.w), P = (farAt - farB.xyz) / r;
  S /= r;
  // the trunk stands below the crown: the sun reaches it past the crown, or through all of it
  float a2 = dot(S, S), b = dot(P, S), e = b * b - a2 * (dot(P, P) - 1.0), way = e < 0.0 ? 0.0 : max(0.0, -b + sqrt(e) - max(0.0, -b - sqrt(e))) / a2 * vFarTo.w;
  farSunWood = mix(farLight.y, 1.0, exp(-way * farLight.x));
  P *= min(1.0, 0.97 / max(length(P), 1e-3));
  b = dot(P, S); way = (-b + sqrt(max(b * b - a2 * (dot(P, P) - 1.0), 0.0))) / a2 * vFarTo.w;
  float leave = way;
  #ifndef TREE_WOODS
  // the crown isn't an egg: along the way to the sun, how often is there crown in front of the light? The picture's depth says where its surface lies
  vec3 V = vec3(L.x * vFarTurn.x - L.z * vFarTurn.y, L.y, L.x * vFarTurn.y + L.z * vFarTurn.x);
  V = vec3(dot(V, R), V.y, dot(V, T));
  float out1 = way / vFarTo.w + 0.4, thick = 0.0;
  for (int i = 0; i < 5; i++) {
    float t = 0.22 * exp2(float(i)) * (0.8 + 0.4 * vFarSeed);
    vec2 e = q + V.xy * t;
    if (t > out1 || abs(e.x) >= farA.x * 0.99 || e.y >= top - 0.02 || e.y < farA.z) break;
    float d = (textureGrad(farMap, vec2(col + e.x * per.x, row + (e.y - top) * per.y), farDx, farDy).a * 2.0 - 1.0) * farA.x;
    thick += 0.22 * exp2(float(i)) * 0.75 * smoothstep(0.05, 0.45, d - farD - V.z * t);
  }
  way = thick * vFarTo.w;
  #endif
  // Seen from the side a real crown shows more of its own shadows than one picture with its depth can: measured with tools/crowns.mjs
  float facing = dot(vec3(L.x * vFarTurn.x - L.z * vFarTurn.y, 0.0, L.x * vFarTurn.y + L.z * vFarTurn.x), T) / max(length(L.xz), 1e-3);
  farSun = mix(farLight.y, 1.0, exp(-way * farLight.x)) * farLight.z * (0.87 + (0.26 * facing - 0.1) * facing);
  // Shadows of houses and of other trees reach far trees, but a tree must not stand in the shade of its own blob: the shadow maps are asked from where the sun
  // enters the crown (sunShadow.ts).
  vec3 o = farAt - R * vFarPos.x - vec3(0.0, vFarPos.y, 0.0);
  // the shadow is looked up over an area half a metre wide, hence the root: so much higher does a ball stand there
  farMove = vec3(o.x * vFarTurn.x + o.z * vFarTurn.y, o.y, -o.x * vFarTurn.y + o.z * vFarTurn.x) * vFarTo.w + L * (leave * 1.06 + sqrt(1.4 * max(r.x, r.y) * vFarTo.w));
  #endif
}`,
      "!lightMatrix0\\[index0\\], vPositionW, sf_normal": `lightMatrix0[index0], vPositionW + farMove, -normalize(${sunName(this._material)}.xyz)`,
      "!vec4 albedoTexture=TEXRD\\(albedoSampler,vAlbedoUV\\+uvOffset\\);": `
#ifdef TREE_WOODS
vec4 albedoTexture = textureLod(albedoSampler, farUV, vWoodLod);  // here alpha says how much of a texel is covered
albedoTexture.a = albedoTexture.a * 1.05 > fadeNoise(gl_FragCoord.xy + 31.0, farTime.x) ? 1.0 : 0.0;
#else
vec4 albedoTexture = textureGrad(albedoSampler, farUV, farDx * 0.6, farDy * 0.6);
// small gaps in the leaves show the sky: where the crown is thin, whole leaves are missing
albedoTexture.a = leafCut(albedoTexture.a + (farGrain < 0.0 ? farLeaves.w : 0.5) * farGrain * step(0.04, albedoTexture.a) * leafy(albedoTexture.rgb, 0.12), ${CUT.toFixed(2)}, clamp(1.4 * fwidth(albedoTexture.a), 0.06, 0.3), farTime.x);
#endif`,
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: `
farLeaf = leafy(surfaceAlbedo, 0.25);
#ifdef TREE_WOODS
vec3 farTwigs = vec3(1.055, 1.015, 0.958);                    // the mean of twigTint
#else
vec3 farTwigs = twigTint(farAt, vFarSeed) * (1.0 + farGrain * farLeaves.z);
#endif
surfaceAlbedo *= mix(vec3(1.0), vTreeTint * farTwigs * crownTint(farOpen), farLeaf);
farThrough = surfaceAlbedo;
surfaceAlbedo *= mix(vec3(1.0), farOwn, farLeaf);`,
      "!float translucencyIntensity=vSubSurfaceIntensity\\.y;": "float translucencyIntensity=farThin*farLeaf*farLeaves.y;",
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: "normalW = farN;",
      // The picture has one normal for a whole twig, but some leaves of it face the sun wherever it hangs. Not the normal itself: turned away from the eye it would shine like water at a flat angle.
      "!(preLightingInfo computeDirectionalPreLightingInfo\\([^)]*\\)\\s*\\{[^}]*?)dot\\(N,\\s*result\\.L\\);": "float farTurned(float n);\n$1farTurned(dot(N,result.L));",
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: `
#ifdef SS_TRANSLUCENCY
finalDiffuse += diffuseTransmissionBase * (farThrough - 1.0) * vLightingIntensity.x * ambientOcclusionForDirectDiffuse;
#endif
float shade = crownShade(farOpen);
// few leaves in the sun among many in the shade of others: skewed, the mean stays
farSun = mix(farSunWood, farSun * exp(farLeaves.x * (farGrain - 0.5 * farLeaves.x * farSpread)), farLeaf);
finalDiffuse *= farSun * mix(0.4, 1.0, farOpen);
#ifdef REFLECTION
finalIrradiance = mix(finalIrradiance, leafSky(finalIrradiance, surfaceAlbedo, farOpen), farLeaf) * shade * farLight.w;
finalRadianceScaled *= shade * mix(0.3, 0.6 * farOpen, farLeaf);
#endif
#ifdef SPECULARTERM
finalSpecularScaled *= 0.2 * farSun;
#endif
surfaceAlbedo *= shade;                                       // for the street lamps (haze.ts), as near by`,
      CUSTOM_FRAGMENT_BEFORE_FRAGCOLOR: `
if (farTime.w > 0.5) finalColor.a = packMotion(vec2(0.0), finalColor.a, vec2(0.5, fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233)) + farTime.x) * 43758.5453)));`,
    };
    return null;
  }
}

const pixel = (scene: Scene, srgb: boolean) => { const t = RawTexture.CreateRGBATexture(new Uint8Array(4).fill(255), 1, 1, scene, false, false, Texture.NEAREST_SAMPLINGMODE); t.gammaSpace = srgb; return t; };
/** Pictures and table of the trees of the whole city (woods.ts), one pixel each until they are there. */
export interface Woods { color: BaseTexture; map: BaseTexture; table: BaseTexture }
/** Leaves of far trees: the pictures are one pixel each, whoever draws puts others in their place. */
export function farMaterial(scene: Scene, name: string, woods: Woods | null = null): PBRMaterial {
  const m = new PBRMaterial(name, scene);
  m.albedoTexture = pixel(scene, true);
  m.albedoTexture.hasAlpha = true;
  m.transparencyMode = PBRMaterial.PBRMATERIAL_ALPHATEST;
  m.alphaCutOff = ONE_CUT;
  m.metallic = 0;
  m.roughness = 0.6;
  m.backFaceCulling = false;
  m.maxSimultaneousLights = 1; // the sun; street lamps are for what is near
  const s = m.subSurface;
  s.useGltfStyleTextures = true;
  s.volumeIndexOfRefraction = 1;
  s.minimumThickness = s.maximumThickness = 0;
  s.useAlbedoToTintTranslucency = true;
  s.isTranslucencyEnabled = true;
  s.translucencyIntensity = 0.42;
  s.tintColor.set(1.5, 1.6, 0.6);
  new FarPlugin(m, pixel(scene, false), woods);
  return m;
}
export const farPixel = pixel;
const RED = new Set(["tree_plum"]);
/** How much light the leaves of a family let through: what is said of its leaves near by. Below zero: its leaves are red, and the shader mustn't take them for bark. */
export const thinOf = (m: Manifest, family: string): number => ((m.materials?.[`leaves_${family}`] as { translucency?: { k: number } } | undefined)?.translucency?.k ?? 0.42) * (RED.has(family) ? -1 : 1);

/** `who` stands at which place: what is still there from the round before isn't written or sent again. */
interface List extends Troop { mesh: Mesh; hand: Hand | null; look: Float32Array | null; who: (FarThing | null)[]; n: number; held: number; from: number; to: number }

/** What doesn't change about a tree: where it stands, its row in the picture, and the blob that throws its shadow. */
export interface FarThing { key: string; m: Float32Array; row: number; blob: Float32Array; list: List | null | undefined }

function put(l: List, t: FarThing, blob: boolean): void {
  const n = l.n++;
  if (l.who[n] === t) return;
  if (n >= l.who.length) {
    const g = new Float32Array(l.matrix.length * 2);
    g.set(l.matrix);
    l.matrix = g;
    if (l.look) { const h = new Float32Array(l.look.length * 2); h.set(l.look); l.look = h; }
    for (let i = l.who.length; i > 0; i--) l.who.push(null);
  }
  l.who[n] = t;
  l.matrix.set(blob ? t.blob : t.m, n * 16);
  if (l.look) l.look[n] = t.row;
  if (n < l.from) l.from = n;
  l.to = n;
}

export class FarTrees {
  /** for tools that compare the forms of a tree */
  readonly light = farLight;
  readonly leaves = farLeaves;
  readonly gain = LEAVES;
  private readonly kinds = new Map<string, List | null>();
  /** shadows: within CLOSE for the two outer maps, beyond it coarser ones for the outermost, which has one texel for half a metre or more */
  private readonly blobs: List;
  private readonly specks: List;
  private lists: List[];
  private readonly gangs: Gangs;
  private ex = 0;
  private ez = 0;
  /** One kind is always drawn, if only as two triangles deep under the ground: the program that all of them share is then made while the loading
   *  screen is up, not in the middle of a drive. */
  private first: List | null = null;
  private static readonly BURIED: FarThing = { key: "", m: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -9000, 0, 1]), row: 0, blob: new Float32Array(16), list: null };

  constructor(private readonly scene: Scene, private readonly base: string, private readonly manifest: () => Manifest, private readonly shadows: CascadedShadowGenerator | null) {
    const mat = new StandardMaterial("far tree shadows", scene); // only for the shadow maps: draws nothing itself
    mat.disableColorWrite = true;
    mat.disableDepthWrite = true;
    mat.disableLighting = true;
    this.blobs = this.crowns(mat, 4, [false, false, true, true]); // far trees stand beyond 115 m; the finer maps end before that
    this.specks = this.crowns(mat, 2, [false, false, false, true]);
    this.lists = [this.blobs, this.specks];
    this.gangs = new Gangs(scene, null);
  }

  /** Lumpy like a crown, and a third of the light comes through: with whole balls each tree in a row stood black in the shadow of the next. */
  private crowns(mat: StandardMaterial, subdivisions: number, layers: boolean[]): List {
    const mesh = CreateIcoSphere(`far tree shadows ${subdivisions}`, { radius: 0.92, subdivisions, flat: false }, this.scene);
    const at = mesh.getVerticesData("position")!, all = mesh.getIndices()!, some: number[] = [];
    for (let i = 0; i < at.length; i += 3) {
      const [x, y, z] = [at[i], at[i + 1], at[i + 2]], f = 0.9 + 0.16 * Math.sin(5.1 * x + 3.7 * z + 1) * Math.sin(4.3 * y - 2.9 * x) + 0.09 * Math.sin(9.7 * z + 7.3 * y);
      for (let k = 0; k < 3; k++) at[i + k] *= f;
    }
    mesh.setVerticesData("position", at);
    for (let i = 0, s = 7; i < all.length; i += 3) { s = (s * 16807) % 2147483647; if (s / 2147483647 > 0.4) some.push(all[i], all[i + 1], all[i + 2]); }
    mesh.setIndices(some);
    mesh.material = mat;
    const l = this.list(mesh, false);
    mesh.alwaysSelectAsActiveMesh = false;
    mesh.isInFrustum = () => false; // not in the picture
    this.shadows?.addShadowCaster(mesh, false);
    casterLayers.set(mesh, layers);
    return l;
  }

  private list(mesh: Mesh, look: boolean): List {
    mesh.isPickable = false;
    mesh.alwaysSelectAsActiveMesh = true;
    mesh.doNotSyncBoundingInfo = true;
    mesh.setBoundingInfo(new BoundingInfo(new Vector3(-4000, -100, -4000), new Vector3(4000, 400, 4000)));
    mesh.setEnabled(false);
    return {
      mesh, hand: null, matrix: new Float32Array(16 * 64), look: look ? new Float32Array(64) : null, who: new Array<FarThing | null>(64).fill(null), n: 0, held: 0, from: 1e9, to: -1,
      l: 0, picture: 0, maps: [0, 0, 0, 0], mirror: 0, x0: -4000, y0: -100, z0: -4000, x1: 4000, y1: 400, z1: 4000,
    };
  }

  /** Does this look have far pictures? Then its LOD1 ends at TREE_LODS.far(height) (trees.ts). */
  has(key: string): boolean {
    return !!this.manifest().kinds[key]?.far;
  }

  private one: PBRMaterial | null = null;
  /** The material of all far trees: two pictures of one pixel, each kind puts its own in their place. */
  private lead(): PBRMaterial { return (this.one ??= farMaterial(this.scene, "impostor_all")); }

  private kind(key: string): List | null {
    const family = this.manifest().kinds[key].family;
    const have = this.kinds.get(family);
    if (have !== undefined) return have;
    const d = this.manifest().materials?.[`impostor_${family}`] as { color: string; normal: string; cell: number[] } | undefined;
    if (!d?.cell) { this.kinds.set(family, null); return null; }
    const tex = (url: string, srgb: boolean) => {
      const t = soft(this.base, url, this.scene);
      t.gammaSpace = srgb;
      t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
      t.anisotropicFilteringLevel = 4;
      return t;
    };
    const looks = new Array<number>(LOOKS * 12).fill(0);
    for (const [key, e] of Object.entries(this.manifest().kinds)) {
      const f = e.far as Far | undefined;
      if (e.family !== family || !f || f[0] >= LOOKS) continue;
      const [a, b] = this.limits.get(key) ?? [-2, -1];
      looks.splice(f[0] * 12, 12, f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], a, b, lightOf(key));
    }
    const all = new Float32Array(looks);
    this.looks.set(family as string, all);
    const mesh = new Mesh(`far ${family}`, this.scene);
    const v = new VertexData();
    v.positions = [-1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 1, 0];
    v.normals = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
    v.uvs = [0, 0, 1, 0, 1, 1, 0, 1];
    v.indices = [0, 1, 2, 0, 2, 3];
    v.applyToMesh(mesh);
    mesh.material = this.lead();
    mesh.receiveShadows = true;
    const l = this.list(mesh, true);
    l.mesh.thinInstanceSetBuffer("matrix", l.matrix, 16, false);
    l.mesh.thinInstanceSetBuffer("farLook", l.look, 1, false);
    l.held = l.matrix.length;
    l.hand = this.gangs.join(mesh, l, false, ["farLook"], null, new FarLook(this.lead(), tex(d.color, true), tex(d.normal, false), all, d.cell, toneOf(this.manifest(), family as string), thinOf(this.manifest(), family), looseOf(family as string)));
    this.kinds.set(family, l);
    this.lists.push(l);
    return l;
  }

  /** Looks whose own forms are here, and from where to where the far pictures take over from them. The others stand as their far pictures from the first metre on. */
  private readonly limits = new Map<string, readonly [number, number]>();
  /** what the shaders know about the looks of a family, twelve numbers each */
  private readonly looks = new Map<string, Float32Array>();
  from(key: string, a: number, b: number): void {
    this.limits.set(key, [a, b]);
    const e = this.manifest().kinds[key], f = e.far as Far | undefined, all = this.looks.get(e.family as string);
    if (all && f && f[0] < LOOKS) { all[f[0] * 12 + 9] = a; all[f[0] * 12 + 10] = b; }
  }
  /** The pictures of the families that stand somewhere in this round. */
  pictures(tell: (name: string) => void): void {
    for (const [family, l] of this.kinds) if (l?.n) {
      const d = this.manifest().materials![`impostor_${family}`] as unknown as { color: string; normal: string };
      tell(this.base + d.color);
      tell(this.base + d.normal);
    }
  }

  /** A tree for `put`, made once; null if this look has no far pictures. `m` = its matrix: upright, one scale. */
  thing(key: string, m: Float32Array): FarThing | null {
    const f = this.manifest().kinds[key]?.far as Far | undefined;
    if (!f) return null;
    const [row, , , , , cx, cy, cz, rx, ry] = f, b = new Float32Array(16);
    for (let i = 0; i < 3; i++) { b[i] = m[i] * rx; b[4 + i] = m[4 + i] * ry; b[8 + i] = m[8 + i] * rx; b[12 + i] = m[12 + i] + m[i] * cx + m[4 + i] * cy + m[8 + i] * cz; }
    b[15] = 1;
    return { key, m, row, blob: b, list: undefined };
  }

  begin(): void {
    for (const l of this.lists) { l.n = 0; l.from = 1e9; l.to = -1; }
    const at = this.scene.activeCamera!.globalPosition;
    this.ex = at.x;
    this.ez = at.z;
    if (this.first) return;
    for (const [key, e] of Object.entries(this.manifest().kinds)) if (e.far && (this.first = this.kind(key))) break;
  }

  put(t: FarThing): void {
    if (t.list === undefined) t.list = this.kind(t.key);
    if (!t.list) return;
    put(t.list, t, false);
    const x = t.m[12] - this.ex, z = t.m[14] - this.ez;
    put(x * x + z * z < CLOSE * CLOSE ? this.blobs : this.specks, t, true);
  }

  end(): void {
    if (this.first && !this.first.n) put(this.first, FarTrees.BURIED, false);
    this.gangs.clear();
    for (const l of this.lists) {
      if (!l.hand && l.mesh.isEnabled(false) !== l.n > 0) l.mesh.setEnabled(l.n > 0);
      l.picture = l.mirror = l.n;
      if (!l.n) continue;
      if (l.held !== l.matrix.length) {
        l.mesh.thinInstanceSetBuffer("matrix", l.matrix, 16, false);
        if (l.look) l.mesh.thinInstanceSetBuffer("farLook", l.look, 1, false);
        l.held = l.matrix.length;
        l.hand?.bound.clear();
      } else if (l.to >= l.from) {
        l.mesh.thinInstancePartialBufferUpdate("matrix", l.matrix.subarray(l.from * 16, (l.to + 1) * 16), l.from * 16);
        if (l.look) l.mesh.thinInstancePartialBufferUpdate("farLook", l.look.subarray(l.from, l.to + 1), l.from);
      }
      l.mesh.thinInstanceCount = l.n;
      l.hand?.gang.add(l.hand);
    }
    this.gangs.sort();
  }
}
