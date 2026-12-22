import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { Scene } from "@babylonjs/core/scene";
import { CROWD_GLSL } from "../../core/movers";
import { GAZE } from "./sim";

/** width of the textures that hold corners and triangles */
export const WIDE = 2048;
/** places in a look's row: three numbers for each of its four forms, the kind of cloth of top, jacket, legs, shoes, bag and skin (from place 4 on, 0: none), then six palettes of eight colours */
export const LOOK_WIDE = 64, CLOTHS = 4, PALETTES = 8;

/** the tile of threads (blender/people/weave.py) is 96 mm wide */
const THREADS = "10.417";

/**
 * A corner of a person, worked out from textures alone: which person by `gl_InstanceID`, which corner by `gl_VertexID`. Nothing about a person ever passes
 * through the page's own thread. `cwDraw`: first person, form, how far between the last step and this one (0..1), how much of a step
 * the last picture lies back. The form's fraction is the number of the picture / 256, for noise that the averaging of pictures takes away.
 */
export const CROWD_VERTEX = /* glsl */ `
uniform highp usampler2D cwCorners; uniform highp usampler2D cwTris; uniform highp sampler2D cwMoves; uniform highp sampler2D cwWho; uniform highp sampler2D cwLooks;
uniform highp vec4 cwDraw;
vec3 cwP = vec3(0.0); vec3 cwN = vec3(0.0, 1.0, 0.0); vec2 cwUV = vec2(0.0); float cwPart = 0.0; float cwLook = 0.0; float cwLayer = 0.0; vec3 cwWas = vec3(0.0); vec3 cwTint = vec3(0.5); vec3 cwAt = vec3(0.0); float cwCloth = 0.0; bool cwDead = true;
vec4 cwR0 = vec4(0.0); vec4 cwR1 = vec4(0.0); vec4 cwR2 = vec4(0.0);
void cwBones(float row, uint bones, vec3 w, float k) {
  for (int i = 0; i < 3; i++) {
    float q = w[i] * k;
    if (q < 0.004) continue;
    int x = int((bones >> (5u * uint(i))) & 31u) * 3, y = int(row);
    cwR0 += texelFetch(cwMoves, ivec2(x, y), 0) * q; cwR1 += texelFetch(cwMoves, ivec2(x + 1, y), 0) * q; cwR2 += texelFetch(cwMoves, ivec2(x + 2, y), 0) * q;
  }
}
/** code: first row of the clip * 256 + its moments */
void cwClip(float code, float moment, uint bones, vec3 w, float k, bool fine) {
  if (k < 0.01) return;
  float first = floor(code / 256.0), many = code - first * 256.0;
  if (!fine) { cwBones(first + mod(floor(moment + 0.5), many), bones, w, k); return; }
  float a = floor(moment), f = moment - a;
  cwBones(first + mod(a, many), bones, w, k * (1.0 - f)); cwBones(first + mod(a + 1.0, many), bones, w, k * f);
}
/** where a corner is at the time t between the last step (0) and this one (1), and before; m: its direction, turned along */
vec3 cwPose(float t, vec4 a, vec4 b, vec4 k, vec4 g, vec4 look4, uint bones, vec3 ws, bool fine, vec3 r, inout vec3 m) {
  vec4 p = mix(a, b, t);
  float walk = clamp(mix(g.x, g.y, t), 0.0, 1.0);
  cwR0 = cwR1 = cwR2 = vec4(0.0);
  cwClip(look4.x, mix(k.x, k.y, t), bones, ws, walk, fine); cwClip(look4.y, mix(k.z, k.w, t), bones, ws, 1.0 - walk, fine);
  if (fine) {                                                                    // the head turns on the neck to what they look at: before the clip moves it, round its own joint
    float turned = 0.0, e = fract(look4.z) * 65536.0, e0 = floor(e / 256.0), g1 = (mix(e0, e - 256.0 * e0, t) / 127.5 - 1.0) * ${GAZE.toFixed(2)}, sg = sin(g1), cg = 1.0 - cos(g1);
    for (int i = 0; i < 3; i++) { uint x = (bones >> (5u * uint(i))) & 31u; turned += ws[i] * (x == 4u || x == 22u ? 1.0 : x == 3u ? 0.4 : 0.0); }
    if (turned > 0.0) { vec2 h = vec2(r.x, r.z - 0.045); r.xz += turned * vec2(h.y * sg - h.x * cg, -h.x * sg - h.y * cg); m.xz += turned * vec2(m.z * sg - m.x * cg, -m.x * sg - m.z * cg); }
  }
  vec4 r4 = vec4(r, 1.0);
  vec3 s = vec3(dot(cwR0, r4), dot(cwR1, r4), dot(cwR2, r4));
  m = vec3(dot(cwR0.xyz, m), dot(cwR1.xyz, m), dot(cwR2.xyz, m));
  s.y += g.z * s.z * clamp(1.1 - s.y, 0.0, 1.0);                                 // uphill the foot in front stands higher
  s *= g.w / 1.72;
  float sn = sin(p.w), cs = cos(p.w);
  m = vec3(m.x * cs + m.z * sn, m.y, m.z * cs - m.x * sn);
  return p.xyz + vec3(s.x * cs + s.z * sn, s.y, s.z * cs - s.x * sn);
}
/** see: world -> picture; reach: how much of the picture's half width a metre takes at a distance of one (or anywhere, in a map of the sun); old: where it was in the last picture too */
void cwCorner(mat4 see, vec2 reach, bool old) {
  int who = int(cwDraw.x + 0.5) + gl_InstanceID, form = int(cwDraw.y + 0.5), v = gl_VertexID;
  vec4 look4 = texelFetch(cwWho, ivec2(4, who), 0);
  cwLook = look4.z;
  vec4 f = texelFetch(cwLooks, ivec2(form, int(cwLook)), 0);                     // first corner, first number of the triangle list, how many numbers, layer of its pictures
  cwLayer = f.w;
  if (float(v) >= f.z) return;
  float t = cwDraw.z;
  vec4 a = texelFetch(cwWho, ivec2(0, who), 0), b = texelFetch(cwWho, ivec2(1, who), 0), p = mix(a, b, t);
  vec4 mid = see * vec4(p.x, p.y + 0.9, p.z, 1.0);
  if (any(greaterThan(abs(mid.xy), vec2(mid.w) + reach * 1.5)) || mid.w < -1.5) return;                                   // not in the picture
  cwDead = false;
  int n = int(f.y) + v;
  int c = int(f.x) + int(texelFetch(cwTris, ivec2(n & ${WIDE - 1}, n >> 11), 0).x);
  uvec4 q = texelFetch(cwCorners, ivec2(c & ${WIDE - 1}, c >> 11), 0);
  vec3 r = vec3(q.x & 0xffffu, q.x >> 16u, q.y & 0xffffu) * (2.2 / 65535.0) - vec3(1.1, 0.1, 1.1);
  vec2 e = vec2((q.y >> 16u) & 0xffu, q.y >> 24u) * (2.0 / 255.0) - 1.0;
  vec3 m = vec3(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
  if (m.y < 0.0) m.xz = (1.0 - abs(m.zx)) * vec2(m.x < 0.0 ? -1.0 : 1.0, m.z < 0.0 ? -1.0 : 1.0);
  cwUV = vec2(q.z & 0xffffu, q.z >> 16u) / 65535.0;
  cwPart = float((q.w >> 15u) & 15u);
  vec2 w = vec2((q.w >> 19u) & 127u, q.w >> 26u) / 127.0;
  vec4 k = texelFetch(cwWho, ivec2(2, who), 0), g = texelFetch(cwWho, ivec2(3, who), 0);
  vec3 ws = vec3(1.0 - w.x - w.y, w), n0 = m;
  bool fine = form < 3;
  if (!fine) ws = vec3(1.0, 0.0, 0.0);
  cwP = cwPose(t, a, b, k, g, look4, q.w, ws, fine, r, m);
  cwN = normalize(m);
  cwWas = old ? cwPose(t - cwDraw.w, a, b, k, g, look4, q.w, ws, fine, r, n0) : cwP;
  int pal = int(cwPart);
  cwAt = r;
  if (pal != 1 && pal < 7) { bool own = pal > 1 && pal < 6; vec4 h = texelFetch(cwLooks, ivec2(own ? ${CLOTHS} : ${CLOTHS + 1}, int(cwLook)), 0); cwCloth = own ? h[pal - 2] : pal == 6 ? h.x : h.y; }
  if (pal < 6) { int pick = int(floor(look4.w / exp2(3.0 * float(pal)))) & 7; cwTint = texelFetch(cwLooks, ivec2(${PALETTES} + pal * 8 + pick, int(cwLook)), 0).rgb; }
}`;

const VERTEX = {
  CUSTOM_VERTEX_DEFINITIONS: `${CROWD_VERTEX}
varying vec2 vCwUv; varying vec2 vCwGo; varying vec3 vCwAt; flat varying vec4 vCwTint; flat varying vec3 vCwOf;`,
  CUSTOM_VERTEX_UPDATE_POSITION: "cwCorner(viewProjection, vec2(cwSun.w), true); positionUpdated = cwP;",
  CUSTOM_VERTEX_UPDATE_NORMAL: "normalUpdated = cwN;",
  // in the shadow maps they are coarser: a point asks for its shade a little outside, or the difference draws lines on it
  CUSTOM_VERTEX_UPDATE_WORLDPOS: "worldPos.xyz += cwN * 0.018 - cwSun.xyz * mix(0.26, 0.055, smoothstep(0.12, 0.40, -dot(cwN, cwSun.xyz)));",
  CUSTOM_VERTEX_MAIN_END: /* glsl */ `
    vec4 cw_a = viewProjection * vec4(cwP, 1.0), cw_b = viewProjection * vec4(cwWas, 1.0);
    vCwGo = min(cw_a.w, cw_b.w) > 0.1 ? (cw_a.xy / cw_a.w - cw_b.xy / cw_b.w) * vec2(960.0, 540.0) : vec2(0.0);
    vCwUv = cwUV; vCwTint = vec4(cwTint, cwPart); vCwOf = vec3(cwLayer, cwDraw.y, cwCloth); vCwAt = cwAt; gl_Position = cwDead ? vec4(2.0, 2.0, 2.0, 1.0) : cw_a;`,
};

export const CROWD_FRAGMENT = {
  CUSTOM_FRAGMENT_DEFINITIONS: /* glsl */ `
precision highp sampler2DArray;
uniform sampler2DArray cwColour; uniform sampler2DArray cwBump; uniform sampler2DArray cwWeave; uniform highp vec4 cwDraw;
varying vec2 vCwUv; varying vec2 vCwGo; varying vec3 vCwAt; flat varying vec4 vCwTint; flat varying vec3 vCwOf;
${CROWD_GLSL}
vec3 cwAlb; vec3 cwNor; float cwRough; float cwAo; float cwKind; bool cwWet = false; int cwLight = 0; float cwSunny = 0.0; float cwGrain = 0.0; vec3 cwOpen = vec3(1.0); vec3 cwSoft; float cwLock = 0.0;`,
  CUSTOM_FRAGMENT_MAIN_BEGIN: /* glsl */ `
    vec4 cw_c = texture(cwColour, vec3(vCwUv, vCwOf.x), -0.5), cw_b = texture(cwBump, vec3(vCwUv, vCwOf.x), -0.5);
    cwKind = vCwTint.a;
    cwGrain = fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238 * floor(fract(cwDraw.y) * 256.0 + 0.5), vec2(0.06711056, 0.00583715))));                       // another one in each picture, or it stays on them as dots
    cwAlb = pow(cw_c.rgb, vec3(2.2)) * mix(vec3(1.0), vCwTint.rgb * 2.0, cwKind > 0.5 && cwKind < 1.5 ? 1.0 : cw_c.a * step(cwKind, 5.5));
    cwRough = clamp(cw_b.b, 0.08, 1.0); cwAo = cw_b.a;
    if (!gl_FrontFacing) { if (abs(cwKind - 1.0) > 0.5 && abs(cwKind - 7.0) > 0.5) discard; cwAo *= 0.45; }          // the inside of hair is dark, and cloth that folds over itself shows no back
    cwNor = normalize(vNormalW); cwSoft = cwNor;
    if (vCwOf.y < 1.5) {
      if (cwKind > 0.5 && cwKind < 1.5) {                                         // a lock lighter than those round it shines a little higher up
        cwLock = clamp(dot(cw_c.rgb, vec3(1.0)) / max(dot(texture(cwColour, vec3(vCwUv, vCwOf.x), 2.5).rgb, vec3(1.0)), 0.02) - 1.0, -0.5, 0.5);
        // hair: its picture says how much of it is there (thin ends, the hairline, coils on cards), and it grows thin towards its outline: the pictures before this one make a soft edge of it
        float cw_r = abs(dot(cwNor, normalize(vEyePosition.xyz - vPositionW)));
        if (cwGrain >= smoothstep(0.22, 0.72, cw_c.a) * (0.3 + 0.7 * smoothstep(0.0, 0.36, cw_r))) discard;
      }
      vec3 cw_x = dFdx(vPositionW), cw_y = dFdy(vPositionW); vec2 cw_u = dFdx(vCwUv), cw_v = dFdy(vCwUv);
      float cw_d = cw_u.x * cw_v.y - cw_u.y * cw_v.x;
      vec3 cw_t = (cw_x * cw_v.y - cw_y * cw_u.y) * sign(cw_d), cw_s = (cw_y * cw_u.x - cw_x * cw_v.x) * sign(cw_d);
      vec2 cw_n = cw_b.xy * 2.0 - 1.0;
      cwNor = normalize(cwNor + cw_t / max(length(cw_t), 1e-9) * cw_n.x - cw_s / max(length(cw_s), 1e-9) * cw_n.y);
      if (cwKind > 0.5 && cwKind < 1.5) cwNor = normalize(mix(cwNor, cwSoft, 0.7));       // the bumps of its strands are finer than the picture: at full strength the light ran over a head of hair in worms
      if (vCwOf.z > 0.5) {                                                        // threads, laid on the body as it was made, from the side it looks to
        vec3 cw_f = dFdx(vCwAt) * ${THREADS}, cw_g = dFdy(vCwAt) * ${THREADS}, cw_a = abs(cross(cw_f, cw_g)), cw_p = vCwAt * ${THREADS};
        vec2 cw_q = cw_p.xy; cw_u = cw_f.xy; cw_v = cw_g.xy;
        if (cw_a.y > 1.4 * max(cw_a.x, cw_a.z)) { cw_q = cw_p.xz; cw_u = cw_f.xz; cw_v = cw_g.xz; } else if (cw_a.x > cw_a.z) { cw_q = cw_p.zy; cw_u = cw_f.zy; cw_v = cw_g.zy; }
        vec4 cw_w = textureGrad(cwWeave, vec3(cw_q, vCwOf.z - 1.0), cw_u, cw_v);
        cw_d = cw_u.x * cw_v.y - cw_u.y * cw_v.x;
        cw_t = (cw_x * cw_v.y - cw_y * cw_u.y) * sign(cw_d); cw_s = (cw_y * cw_u.x - cw_x * cw_v.x) * sign(cw_d);
        cw_n = (cw_w.xy * 2.0 - 1.0) * 0.8;
        cwNor = normalize(cwNor + cw_t / max(length(cw_t), 1e-9) * cw_n.x + cw_s / max(length(cw_s), 1e-9) * cw_n.y);
        cwAlb *= cw_w.b * 2.0; cwRough = clamp(cwRough + cw_w.a - 0.5, 0.08, 1.0);
      }
    }
    cwWet = cwKind > 6.5 && cwKind < 7.5;                                        // an eye mirrors the sky and the sun whatever shades the socket
    if (cwWet) cwRough = 0.09;
    if (cwKind > 0.5 && cwKind < 1.5) cwRough = max(cwRough, 0.5);
    if (cwKind < 0.5) { cwAlb /= 1.0 + 0.55 * cwAlb.g; cwRough = max(cwRough, 0.5); }                                 // the palest skin sends a third of the light back, with more of it a face in the sun is paper`,
  CUSTOM_FRAGMENT_UPDATE_ALBEDO: "surfaceAlbedo = cwAlb;",
  CUSTOM_FRAGMENT_UPDATE_METALLICROUGHNESS: "metallicRoughness = vec2(cwKind > 7.5 ? 0.6 : 0.0, cwRough);",
  CUSTOM_FRAGMENT_BEFORE_LIGHTS: "normalW = cwNor;",
  // the sun is always the first light. Below the skin it spreads, red the furthest; cloth has a fuzz that catches it at the edge
  "!diffuseBase\\+=info\\.diffuse\\*shadow;": /* glsl */ `
    if (cwLight == 0) {
      float bl = dot(normalW, preInfo.L);
      vec3 w = cwKind < 0.5 ? vec3(0.16, 0.07, 0.05) : cwKind < 1.5 ? vec3(0.25) : vec3(0.0), d = clamp((bl + w) / ((1.0 + w) * (1.0 + w)), 0.0, 1.0);
      if (cwKind > 1.5 && cwKind < 4.5) d += pow(1.0 - clamp(NdotV, 0.0, 1.0), 4.0) * 0.3 * clamp((bl + 0.3) / 1.3, 0.0, 1.0);
      cwSunny = clamp(bl * 1.4, 0.0, 1.0) * shadow;
      diffuseBase += d * shadow * mix(0.55, 1.0, cwAo) * (cwKind < 0.5 ? 0.42 : cwKind < 1.5 ? 0.6 : 1.0) * diffuse0.rgb * 0.3183;
    } else diffuseBase += info.diffuse * shadow * cwAo * cwAo;
    cwLight++;`,
  // hair shines in a narrow band across its strands, which hang down: white from its surface, in its own colour a little lower from within. Anything broader makes black hair grey. The band
  // follows the head more than the picture's bumps, and each lock shifts it a little: so it breaks along the strands and not into rings
  "!specularBase\\+=info\\.specular\\*shadow;": /* glsl */ `
    if (cwKind > 0.5 && cwKind < 1.5 && cwLight == 1) {
      vec3 cw_m = normalize(mix(normalW, cwSoft, 0.8)), cw_k = normalize(vec3(0.0, -1.0, 0.0) + cw_m * (cw_m.y + 0.0001) + vec3(0.0, 0.0, 0.0002)), cw_h1 = normalize(cw_k + cw_m * (0.13 + 0.9 * cwLock)), cw_h2 = normalize(cw_k - cw_m * (0.12 - 0.9 * cwLock));
      float cw_1 = dot(cw_h1, preInfo.H), cw_2 = dot(cw_h2, preInfo.H);
      specularBase += diffuse0.rgb * 0.3183 * shadow * mix(0.2, 1.0, cwAo) * clamp(dot(cw_m, preInfo.L) * 1.3 + 0.2, 0.0, 1.0) * (0.014 * pow(max(1.0 - cw_1 * cw_1, 0.0), 60.0) + 0.3 * surfaceAlbedo * pow(max(1.0 - cw_2 * cw_2, 0.0), 14.0));
    } else specularBase += info.specular * shadow * (cwWet ? 1.5 : mix(0.35, 1.0, cwAo) * (cwKind < 0.5 ? 0.45 : cwKind < 1.5 ? 0.2 : 1.0));`,
  // what a spot sees of the sky and the street: folds take more away than they hide, the light has to come in past their edges; skin passes some red on; the ground at one's own feet lies in one's own shade
  CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
    cwOpen = pow(vec3(cwAo), cwKind < 0.5 ? vec3(1.1, 1.4, 1.5) : vec3(1.5));
#ifdef REFLECTION
    finalIrradiance *= cwOpen * (cwKind < 0.5 ? mix(1.8, 0.9, cwSunny) : cwKind < 1.5 ? 1.0 : mix(1.42, 1.0, cwSunny)) * mix(0.5, 1.0, smoothstep(-1.0, 0.35, normalW.y)); finalRadianceScaled *= cwKind > 0.5 && cwKind < 1.5 ? 0.3 * cwAo * cwAo : cwWet ? 0.06 + 0.5 * smoothstep(0.1, 0.75, reflect(-viewDirectionW, normalW).y) : cwAo * cwAo * (cwKind < 0.5 ? mix(0.2, 1.0, smoothstep(0.02, 0.55, NdotV)) : 1.0);  // lids and brows stand before the street, only the sky from above gets in
#endif`,
  CUSTOM_FRAGMENT_BEFORE_FRAGCOLOR: "finalColor = packCrowd(vCwGo, finalColor, cwGrain);",
};

export type CrowdMaps = Record<"cwCorners" | "cwTris" | "cwMoves" | "cwWho" | "cwLooks", BaseTexture>;

export class CrowdPlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial, private readonly shape: CrowdMaps, private readonly look: { cwColour: BaseTexture; cwBump: BaseTexture; cwWeave: BaseTexture }) {
    super(m, "Crowd", 190, { SFCROWD: false }, false);
    this._pluginManager._addPlugin(this);
    this._enable(true);
  }
  override getClassName() { return "CrowdPlugin"; }
  override prepareDefines(d: MaterialDefines) { (d as unknown as { SFCROWD: boolean }).SFCROWD = true; }
  override isReadyForSubMesh() { return this.look.cwColour.isReady() && this.look.cwBump.isReady() && this.look.cwWeave.isReady(); }
  override getSamplers(s: string[]) { s.push(...Object.keys(this.shape), ...Object.keys(this.look)); }
  override getUniforms() { return { ubo: [{ name: "cwSun", size: 4, type: "vec4" }], vertex: "uniform highp vec4 cwSun;", externalUniforms: ["cwDraw"] }; }
  override bindForSubMesh(u: UniformBuffer, scene: Scene, _e: AbstractEngine) {
    const d = (scene.lights[0] as DirectionalLight).direction, n = Math.hypot(d.x, d.y, d.z) || 1, P = scene.getProjectionMatrix().m;
    u.updateFloat4("cwSun", d.x / n, d.y / n, d.z / n, Math.max(P[0], P[5]));
    for (const [k, t] of Object.entries(this.shape)) u.setTexture(k, t);
    for (const [k, t] of Object.entries(this.look)) u.setTexture(k, t);
  }
  override getCustomCode(type: string): Record<string, string> { return type === "vertex" ? VERTEX : CROWD_FRAGMENT; }
}

/** The same people in one of the sun's maps, in their coarse form and without anything that only shows by its colour. */
export const CROWD_SHADE = {
  vertexSource: `precision highp float; precision highp int;
${CROWD_VERTEX}
uniform mat4 see; uniform vec4 reach;
void main(void) {
  cwCorner(see, reach.xy, false);
  vec4 p = see * vec4(cwP, 1.0);
  gl_Position = cwDead ? vec4(2.0, 2.0, 0.5, 1.0) : vec4(p.xy, clamp(p.z, 0.0, 1.0), 1.0);
}`,
  fragmentSource: "precision highp float; void main(void) { gl_FragColor = vec4(1.0); }",
};
