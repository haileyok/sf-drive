import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import type { Scene } from "@babylonjs/core/scene";
import { SHOP_FLOATS } from "./shops";

/**
 * How a person takes the light: skin, eyes, the water at the lid, hair and cloth, each as an addition to Babylon's PBR material. What it reads is made by
 * blender/player/export.py. Nothing here needs a pass of its own.
 *
 * The attribute `fig` holds four numbers per corner: skin: light that gets past the clothes and the ears; eyes: light past the lids, left eye;
 * hair: light through the hair above, root 0 to tip 1, lighter or darker, how much of the roots is there; cloth: kind / 8, inside.
 */
export type Part = "skin" | "eyes" | "tear" | "hair" | "cloth";
export const PARTS: Part[] = ["skin", "eyes", "tear", "hair", "cloth"];

/** What all people share in a frame, and what one person looks like. */
export interface Looks { hair: readonly number[]; iris: readonly number[]; /** 0..1 */ blink: number; smile: number; wet: number; /** the nearest street lamp in the world and its share of the light where she is */ lamp: ArrayLike<number>; /** the shop windows that light her (Shops.at) */ shops: Float32Array }

/** each frame shows another of 16 thresholds, in an order in which any few frames in a row are spread well */
const FRAME_ORDER = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];

const MAPS: Record<Part, string[]> = { skin: ["figC", "figN", "figM"], eyes: ["figC", "figH"], tear: [], hair: ["figC"], cloth: ["figC", "figN", "figW"] };

const COMMON = /* glsl */ `
varying vec4 vFig; varying vec4 vFigT; varying vec2 vFigUv;
vec3 figAlb; float figRough; float figAo; float figMetal = 0.0; vec3 figGeo; int figLight = 0;
float figNoise(vec2 p, float n) { return fract(52.9829189 * fract(dot(floor(p), vec2(0.06711056, 0.00583715))) + (n + 0.5) / 16.0); }
vec3 figLin(vec3 c) { return c * (c * (c * 0.305306011 + 0.682171111) + 0.012522878); }
float figLobe(float nh, float nl, float nv, float r) {
  float a = r * r, a2 = a * a, d = nh * nh * (a2 - 1.0) + 1.0, k = a * 0.5;
  return a2 / (3.14159265 * d * d) * 0.25 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k));
}
vec3 figBump(vec3 g, vec2 xy, float amount) {
  vec3 T = normalize(vFigT.xyz - g * dot(vFigT.xyz, g)), B = cross(T, g) * (vFigT.w < 0.0 ? -1.0 : 1.0);
  vec2 q = (xy * 2.0 - 1.0) * amount;
  return normalize(T * q.x + B * q.y + g * sqrt(max(0.05, 1.0 - dot(q, q))));
}`;

/** read the maps, first thing in the shader: what isn't there is thrown away before any light is worked out */
const READ: Record<Part, string> = {
  skin: /* glsl */ `
    vec3 fig_n = texture2D(figN, vFigUv).rgb; vec3 fig_m = texture2D(figM, vFigUv).rgb;
    figAlb = figLin(texture2D(figC, vFigUv).rgb);
    figRough = clamp(fig_m.r, 0.2, 1.0); figAo = vFig.x * mix(0.55, 1.0, fig_n.b);
    float fig_mm = max(fig_m.g * 40.0, 3.2), fig_wet = fig_m.b;
    if (vFig.y > 0.01) { figRough = mix(figRough, 0.6, vFig.y); fig_mm = mix(fig_mm, 40.0, vFig.y); figAo *= mix(1.0, 0.85, vFig.y); }          // the scalp: its hairs are in the picture`,
  eyes: /* glsl */ `
    // the picture lies on a flat iris behind the clear dome: bend the look at the surface, go down to it
    vec2 fig_q = vFigUv - 0.5; float fig_r = length(fig_q);
    vec3 fig_g = normalize(vNormalW), fig_v = normalize(vEyePosition.xyz - vPositionW);
    vec3 fig_t = normalize(vFigT.xyz - fig_g * dot(vFigT.xyz, fig_g)), fig_b = cross(fig_t, fig_g) * (vFigT.w < 0.0 ? -1.0 : 1.0);
    vec3 fig_i = refract(-fig_v, fig_g, 0.748);
    float fig_deep = 2.7 * smoothstep(0.142, 0.03, fig_r);
    vec2 fig_uv = vFigUv + vec2(dot(fig_i, fig_t), dot(fig_i, fig_b)) / max(0.35, -dot(fig_i, fig_g)) * fig_deep * 0.0265;
    vec3 fig_c = figLin(texture2D(figC, fig_uv).rgb);
    float fig_iris = smoothstep(0.150, 0.128, fig_r);
    figAo = vFig.x;
    float fig_h = texture2D(figH, fig_uv).r;`,
  tear: /* glsl */ `figAlb = vec3(0.0); figRough = 0.12; figAo = 1.0;`,
  hair: /* glsl */ `
    vec3 fig_a = texture2D(figC, vFigUv, -1.0).rgb;
    float fig_cover = min(fig_a.b, smoothstep(-0.12, 0.04, fig_a.g - (1.0 - vFig.w))) * smoothstep(0.08, 0.34, vFig.w);
    if (vFig.z < 0.02) fig_cover = 1.0;                       // lashes are cut out as ribbons already
    float fig_w = max(fwidth(fig_cover), 0.08);
    if ((fig_cover - 0.38) / fig_w + 0.5 <= figNoise(gl_FragCoord.xy, figShare.x)) discard;
    float fig_shade = 0.20 + 1.55 * fig_a.r, fig_tint = (vFig.z - 0.5) * 5.0;
    figAo = vFig.x;
    // locks of their own: darker ones redder, lighter ones towards gold, tips paler; brows and lashes are marked by the lowest numbers
    float fig_dark = smoothstep(0.10, 0.0, vFig.z), fig_t0 = clamp(fig_tint, -1.8, 2.2) * (1.0 - step(vFig.z, 0.1));
    figAlb = figHair.rgb * fig_shade * (0.42 + 0.62 * fig_a.g) * mix(0.80, 1.0, smoothstep(0.0, 0.35, vFig.y));
    figAlb = mix(figAlb, vec3(dot(figAlb, vec3(0.35, 0.5, 0.15))) * vec3(1.55, 0.86, 0.42), 0.30 * fig_a.r);      // no two hairs of one colour
    figAlb *= fig_t0 < 0.0 ? mix(vec3(1.0), vec3(0.62, 0.52, 0.48), -fig_t0 / 1.8) : mix(vec3(1.0), vec3(1.38, 1.62, 1.85), fig_t0 / 2.2);
    figAlb *= mix(vec3(1.0), vec3(1.10, 1.20, 1.30), smoothstep(0.4, 1.0, vFig.y)) * mix(1.0, 0.13, fig_dark);
    figRough = 0.42;`,
  cloth: /* glsl */ `
    vec3 fig_n = texture2D(figN, vFigUv).rgb; vec3 fig_c = texture2D(figC, vFigUv).rgb;
    float fig_kind = floor(vFig.x * 8.0 + 0.5);
    figAlb = figLin(fig_c); figAo = fig_n.b; figRough = 0.86;
    vec4 fig_w = vec4(0.5, 0.5, 0.5, 0.5); 
    if (fig_kind < 2.5) {
      vec2 fig_p = vFigUv * figCloth.x * (fig_kind > 1.5 ? 40.0 : 24.0);
      fig_w = texture(figW, vec3(fig_p, fig_kind > 1.5 ? 1.0 : 0.0));
      figAlb *= mix(1.0, fig_w.b * 2.0, fig_kind > 1.5 ? 0.35 : 0.75);
    } else if (fig_kind > 3.5) { figMetal = 1.0; figRough = 0.42; }
    else if (fig_kind > 2.5) { figRough = 0.62; figAo = max(figAo, 0.4); }
    if (vFig.y > 0.5) { figAlb *= 0.72; figAo *= 0.62; }`,
};

/** the direction the surface looks, before the lights */
const TURN: Record<Part, string> = {
  skin: /* glsl */ `figGeo = normalize(vNormalW); normalW = figBump(figGeo, fig_n.rg, 1.0);`,
  eyes: /* glsl */ `figGeo = normalize(vNormalW); normalW = figGeo;`,
  tear: /* glsl */ `figGeo = normalize(vNormalW); normalW = figGeo;`,
  hair: /* glsl */ `
    figGeo = normalize(vNormalW);
    vec3 fig_t = normalize(vFigT.xyz), fig_v = normalize(vEyePosition.xyz - vPositionW);
    normalW = normalize(mix(figGeo, normalize(fig_v - fig_t * dot(fig_v, fig_t) + figGeo * 0.02), 0.30) + fig_t * ((fig_a.r - 0.5) * 0.7 + clamp(fig_tint, -2.0, 2.0) * 0.07));`,
  cloth: /* glsl */ `
    figGeo = normalize(vNormalW); if (dot(figGeo, vEyePosition.xyz - vPositionW) < -0.02 && !gl_FrontFacing) figGeo = -figGeo;
    normalW = figBump(figGeo, fig_n.rg + (fig_w.rg - 0.5) * 0.8, 1.0);`,
};

/** the sun, which is always the first light; the street lamps after it are left as Babylon has them. In: preInfo, diffuse0, shadow. Out: diffuseBase, specularBase */
const SUN: Record<Part, [string, string]> = {
  skin: [/* glsl */ `
      vec3 L = preInfo.L; float bl = dot(normalW, L), gl = dot(figGeo, L);
      float fig_own = shadow;
      #ifdef SHADOWCSM0
      // where the sun only grazes, the coarse shape in its maps would draw edges on the face: there only what stands further off counts
      float fig_near = smoothstep(0.06, 0.42, gl);
      if (fig_near < 1.0 && index0 >= 0) shadow = mix(sunShadow(float(index0), lightMatrix0[index0], vPositionW + L * 0.32, L, shadowTexture0, float(textureSize(shadowTexture0, 0).x), figNoise(gl_FragCoord.xy, figShare.x)), shadow, fig_near);
      #endif
      // light spreads below the skin, red the furthest: it softens small bumps and goes round past the edge of the shade
      vec3 soft = mix(vec3(gl), vec3(bl), vec3(0.45, 0.80, 0.95)), w = vec3(0.13, 0.055, 0.035) * mix(0.75, 1.5, exp(-fig_mm / 12.0));
      vec3 d = clamp((soft + w) / (1.0 + w), 0.0, 1.0); d *= mix(vec3(1.0), d, w * 1.4) / (1.0 + w * 0.6);
      vec3 sh = mix(vec3(shadow), sqrt(vec3(shadow)), vec3(0.30, 0.08, 0.03));
      vec3 lit = d * sh * mix(0.45, 1.0, smoothstep(-0.05, 0.32, gl));          // where the sun only grazes, small bumps shade each other
      // through the ears, the nostrils, between the fingers
      vec3 thru = exp(-fig_mm * vec3(0.24, 1.05, 1.7)) * clamp(0.35 - gl, 0.0, 1.0) * (0.4 + 0.6 * pow(clamp(dot(-viewDirectionW, L) * 0.5 + 0.5, 0.0, 1.0), 2.0));
      lit += thru * fig_own * vec3(1.05, 0.55, 0.38);
      diffuseBase += lit * diffuse0.rgb * 0.3183;`, /* glsl */ `
      float nl = clamp(dot(normalW, preInfo.L), 0.0, 1.0), nh = clamp(dot(normalW, preInfo.H), 0.0, 1.0), nv = max(NdotV, 0.02);
      float F = 0.028 + 0.972 * pow(1.0 - clamp(dot(viewDirectionW, preInfo.H), 0.0, 1.0), 5.0), wetR = mix(figRough * 0.55, 0.16, fig_wet);
      specularBase += diffuse0.rgb * F * nl * shadow * mix(figLobe(nh, nl, nv, figRough), figLobe(nh, nl, nv, wetR), mix(0.18, 0.7, fig_wet)) * mix(0.4, 1.0, fig_n.b);`],
  eyes: [/* glsl */ `
      vec3 L = preInfo.L; float gl = dot(figGeo, L), w = 0.25;
      // the dome gathers light on the side of the iris away from the sun
      vec3 inL = refract(-L, figGeo, 0.748); float bowl = clamp(0.62 - 1.1 * dot(vec2(dot(inL, fig_ti), dot(inL, fig_bi)), fig_q / 0.138) * -1.0, 0.25, 1.7);
      float d = mix(clamp((gl + w) / ((1.0 + w) * (1.0 + w)), 0.0, 1.0), clamp(gl * 1.1 + 0.1, 0.0, 1.0) * bowl, fig_iris);
      diffuseBase += d * shadow * mix(0.35, 1.0, figAo) * diffuse0.rgb * 0.3183;`, /* glsl */ `
      float nl = clamp(dot(figGeo, preInfo.L), 0.0, 1.0), nh = clamp(dot(figGeo, preInfo.H), 0.0, 1.0);
      specularBase += min(diffuse0.rgb * 0.03 * nl * shadow * figLobe(nh, nl, max(NdotV, 0.02), 0.13), vec3(30.0));`],
  tear: ["", /* glsl */ `
      float nl = clamp(dot(figGeo, preInfo.L), 0.0, 1.0), nh = clamp(dot(figGeo, preInfo.H), 0.0, 1.0);
      specularBase += min(diffuse0.rgb * 0.03 * nl * shadow * figLobe(nh, nl, max(NdotV, 0.02), 0.2), vec3(12.0));`],
  hair: [/* glsl */ `
      vec3 L = preInfo.L; float gl = dot(figGeo, L);
      float tl = dot(fig_t, L), fiber = sqrt(max(0.0, 1.0 - tl * tl));
      float around = clamp((gl + 0.45) / 1.45, 0.0, 1.0);
      diffuseBase += (0.75 * around * around + 0.25 * around * fiber) * shadow * mix(0.55, 1.0, figAo) * diffuse0.rgb * 0.3183;`, /* glsl */ `
      vec3 L = preInfo.L, H = preInfo.H; float gl = dot(figGeo, L);
      float open = shadow * mix(0.35, 1.0, figAo) * smoothstep(-0.25, 0.35, gl), jit = (fig_a.r - 0.5) * 0.22 + clamp(fig_tint, -2.0, 2.0) * 0.045;
      // two shines on every hair: a white one from its skin, shifted to the root, a coloured one from inside, shifted to the tip and wider
      float a = dot(normalize(fig_t + figGeo * (-0.10 + jit)), H), b = dot(normalize(fig_t + figGeo * (0.14 + jit)), H);
      float s1 = pow(max(0.0, 1.0 - a * a), 90.0), s2 = pow(max(0.0, 1.0 - b * b), 18.0);
      vec3 tone = sqrt(max(figAlb, vec3(0.0)));
      specularBase += diffuse0.rgb * open * (0.35 + 1.1 * fig_a.r) * (0.5 + 0.5 * fig_a.g) * (vec3(0.026, 0.024, 0.021) * s1 + tone * 0.085 * s2);
      // against the light the hair glows
      float back = pow(clamp(dot(-viewDirectionW, L), 0.0, 1.0), 5.0);
      specularBase += diffuse0.rgb * shadow * back * tone * figAlb * 0.8 * (0.3 + 0.7 * figAo);`],
  cloth: [/* glsl */ `
      float bl = dot(normalW, preInfo.L), nl = clamp(bl, 0.0, 1.0);
      float fuzz = pow(1.0 - clamp(NdotV, 0.0, 1.0), 4.0) * 0.35;
      diffuseBase += (nl + fuzz * clamp((bl + 0.3) / 1.3, 0.0, 1.0)) * shadow * mix(0.55, 1.0, figAo) * (1.0 - figMetal) * diffuse0.rgb * 0.3183;`, /* glsl */ `
      float nl = clamp(dot(normalW, preInfo.L), 0.0, 1.0), nh = clamp(dot(normalW, preInfo.H), 0.0, 1.0);
      float F = 0.03 + 0.97 * pow(1.0 - clamp(dot(viewDirectionW, preInfo.H), 0.0, 1.0), 5.0);
      specularBase += diffuse0.rgb * mix(vec3(F), figAlb, figMetal) * nl * shadow * figLobe(nh, nl, max(NdotV, 0.02), figRough) * mix(0.3, 1.0, figAo);`],
};

/** light of the sky, held back where hair, lids and folds cover it */
const SKY: Record<Part, string> = {
  skin: `finalIrradiance *= pow(vec3(clamp(figAo, 0.0, 1.0)), vec3(1.0, 1.0, 1.02)) * vec3(1.0, 1.0, 0.89); finalRadianceScaled *= figAo * figAo;`,
  eyes: `finalIrradiance *= mix(0.22, 1.12, figAo) * vec3(1.0, 0.97, 0.94); finalRadianceScaled *= smoothstep(0.05, 0.75, figAo);`,
  tear: ``,
  hair: `finalIrradiance *= mix(0.30, 1.0, figAo) * 1.15; finalRadianceScaled *= figAo * figAo * (0.35 + 0.65 * fig_a.r) * mix(vec3(1.0), sqrt(max(figHair.rgb, 0.0)) * 1.6, 0.6);`,
  cloth: `finalIrradiance *= figAo * (1.0 + 0.30 * pow(1.0 - clamp(NdotV, 0.0, 1.0), 3.0)); finalRadianceScaled *= figAo * figAo * mix(0.55, 1.0, figMetal);`,
};

export class FigurePlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial, readonly part: Part, private readonly maps: Record<string, BaseTexture>, private readonly looks: Looks) {
    super(m, "Figure", 190, Object.fromEntries(PARTS.map((p) => [`SFFIG${p.toUpperCase()}`, false])), false);
    this._pluginManager._addPlugin(this);                     // not in the line above: it already asks for the code of this part
    this._enable(true);
  }
  override getClassName() { return "FigurePlugin"; }
  override prepareDefines(d: MaterialDefines) { (d as unknown as Record<string, boolean>)[`SFFIG${this.part.toUpperCase()}`] = true; }
  override isReadyForSubMesh() { return MAPS[this.part].every((n) => this.maps[n].isReady()); }
  override getAttributes(a: string[]) { a.push("fig", "figT", "figUv"); if (this.part === "skin" || this.part === "hair" || this.part === "tear") a.push("figBlink"); if (this.part === "skin") a.push("figSmile"); }
  override getSamplers(s: string[]) { s.push(...MAPS[this.part]); }
  override getUniforms() {
    const all = ["figShare", "figHair", "figCloth", "figLamp", "figSun", ...SHOPS], glsl = all.map((n) => `uniform vec4 ${n};`).join(" ");
    return { ubo: all.map((name) => ({ name, size: 4, type: "vec4" })), vertex: glsl, fragment: glsl };
  }
  override bindForSubMesh(u: UniformBuffer, scene: Scene, _e: AbstractEngine) {
    const L = this.looks;
    u.updateFloat4("figShare", FRAME_ORDER[scene.getFrameId() % 16], L.blink, L.smile, L.wet);
    u.updateFloat4("figHair", L.hair[0], L.hair[1], L.hair[2], 0);
    u.updateFloat4("figCloth", CLOTH_SIDE, 0, 0, 0);
    u.updateFloat4("figLamp", L.lamp[0], L.lamp[1], L.lamp[2], L.lamp[3]);
    // Babylon's own light is a block in one browser and loose values in another (`noubo`), and the vertex code doesn't always know it: the sun comes from here
    const d = (scene.lights[0] as DirectionalLight).direction, n = Math.hypot(d.x, d.y, d.z) || 1;
    u.updateFloat4("figSun", d.x / n, d.y / n, d.z / n, 0);
    for (let i = 0, S = L.shops; i < SHOPS.length; i++) u.updateFloat4(SHOPS[i], S[i * 4], S[i * 4 + 1], S[i * 4 + 2], S[i * 4 + 3]);
    for (const n of MAPS[this.part]) u.setTexture(n, this.maps[n]);
  }
  override getCustomCode(type: string): Record<string, string> {
    const p = this.part;
    if (type === "vertex") {
      const blink = p === "skin" || p === "hair" || p === "tear";
      return {
        CUSTOM_VERTEX_DEFINITIONS: `attribute vec4 fig; attribute vec4 figT; attribute vec2 figUv; ${blink ? "attribute vec3 figBlink;" : ""} ${p === "skin" ? "attribute vec3 figSmile;" : ""} varying vec4 vFig; varying vec4 vFigT; varying vec2 vFigUv;`,
        CUSTOM_VERTEX_UPDATE_POSITION: `${blink ? "positionUpdated += figBlink * figShare.y;" : ""} ${p === "skin" ? "positionUpdated += figSmile * figShare.z;" : ""}`,
        CUSTOM_VERTEX_MAIN_END: `vFig = fig; vFigUv = figUv; vFigT = vec4(normalize(mat3(finalWorld) * figT.xyz), figT.w);`,
      };
    }
    const samplers = MAPS[p].map((n) => (n === "figW" ? `uniform highp sampler2DArray ${n};` : `uniform sampler2D ${n};`)).join(" ");
    return {
      CUSTOM_FRAGMENT_DEFINITIONS: samplers + COMMON + shop(p),
      CUSTOM_FRAGMENT_MAIN_BEGIN: READ[p],
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: "surfaceAlbedo = figAlb;",
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: TURN[p] + (p === "eyes" ? EYE_COLOUR : ""),
      CUSTOM_FRAGMENT_UPDATE_METALLICROUGHNESS: "metallicRoughness = vec2(figMetal, figRough);",
      // looked up a little outside the skin on the sunny side, scattered as wide as light spreads in it
      ...(p === "skin" ? { "!lightMatrix0\\[index0\\], vPositionW, sf_normal": "lightMatrix0[index0], vPositionW + figGeo * 0.008 - figSun.xyz * 0.022 + (vec3(figNoise(gl_FragCoord.xy, figShare.x + 1.0), figNoise(gl_FragCoord.yx + 17.0, figShare.x), figNoise(gl_FragCoord.xy + 41.0, figShare.x + 3.0)) - 0.5) * 0.009, -figSun.xyz" } : {}),
      "!diffuseBase\\+=info\\.diffuse\\*shadow;": `if (figLight == 0) {${SUN[p][0]}\n} else diffuseBase += info.diffuse * shadow * ${p === "tear" ? "0.0" : "(figAo * figAo)"};`,
      "!specularBase\\+=info\\.specular\\*shadow;": `if (figLight++ == 0) {${SUN[p][1]}\n} else specularBase += info.specular * shadow${p === "hair" ? " * sqrt(max(figAlb, 0.0)) * 0.9 * figAo" : " * figAo"};`,
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: `#ifdef REFLECTION\n${SKY[p]}\n#endif` + (p === "tear" ? "" : night(p)),
    };
  }
}

/**
 * Night. The baked light of the street lamps knows no direction (haze.ts adds it): the nearest lamp's share of it is made to come from that lamp, and folds, lids and hair
 * hold it back. The glass of the three shops that light her the most is a bright rectangle each: it lights her from its side and is seen in what shines.
 */
const night = (p: Part): string => /* glsl */ `
    if (cityLamp.x > 0.001) {
      vec3 fl_l = normalize(figLamp.xyz - vPositionW); float fl_n = dot(normalW, fl_l), fl_face = mix(0.75, 1.0, clamp(normalW.y, 0.0, 1.0)) * (0.35 + 0.65 * clamp(1.0 + normalW.y, 0.0, 1.0));
      float fl_way = min(clamp((fl_n + 0.12) / 1.12, 0.0, 1.0) / max(fl_l.y, 0.4), 2.0) / max(fl_face, 0.1), fl_ao = mix(0.3, 1.0, figAo);
      finalDiffuse += surfaceAlbedo * lampLight(vPositionW, normalW) * (mix(1.0, fl_way, figLamp.w * 0.85) * fl_ao - 1.0);
      ${[0, 1, 2].map((k) => `figShop(figShop${k * 2}, figShop${k * 2 + 1}, figShop6.${"xyz"[k]}, ${p === "hair" ? "fig_t" : "vec3(0.0)"}, normalW, fl_ao, viewDirectionW, surfaceAlbedo, finalDiffuse);`).join("\n      ")}
    }`;

/** a: ends of the glass (x0, z0, x1, z1); b: its light, its lower edge; top: its upper edge */
const shop = (p: Part): string => /* glsl */ `
void figShop(vec4 a, vec4 b, float top, vec3 fiber, vec3 N, float open, vec3 V, vec3 colour, inout vec3 result) {
  if (b.g < 1e-4) return;
  vec2 e = a.zw - a.xy, q = vPositionW.xz - a.xy; float len = length(e); e /= len;
  vec2 n = vec2(-e.y, e.x); float d = dot(q, n), s = dot(q, e); if (d < 0.0) { n = -n; d = -d; }
  d = max(d, 0.1);
  // how much of the rectangle a surface sees: the exact sums for an endless strip up and down, and for one along the wall
  float hi = top - vPositionW.y, lo = b.a - vPositionW.y, d2 = d * d, rh = inversesqrt(d2 + hi * hi), rl = inversesqrt(d2 + lo * lo), a2 = d2 + 0.3, u1 = len - s, u0 = -s, r1 = inversesqrt(u1 * u1 + a2), r0 = inversesqrt(u0 * u0 + a2);
  float across = 0.5 * (hi * rh - lo * rl), above = 0.5 * d * (rl - rh), wide = 0.5 * (u1 * r1 - u0 * r0), along = 0.5 * sqrt(a2) * (r0 - r1);
  vec3 way = vec3(-n.x * across, above, -n.y * across) * wide + vec3(e.x, 0.0, e.y) * along * across; float m = length(way); way /= max(m, 1e-5);
  vec3 glow = b.rgb * m; float f = dot(N, way);
  ${p === "hair" ? `float th = dot(fiber, normalize(way + V)), sh = pow(max(0.0, 1.0 - th * th), 24.0) * smoothstep(-0.3, 0.4, dot(figGeo, way));
  result += colour * glow * pow(clamp((dot(figGeo, way) + 0.45) / 1.45, 0.0, 1.0), 1.5) * open + glow * sh * (sqrt(max(figAlb, 0.0)) * 0.16 + 0.02) * figAo;`
    : `result += colour * glow * ${p === "skin" ? "pow(clamp((vec3(mix(dot(figGeo, way), f, 0.6), f, f) + vec3(0.42, 0.32, 0.29)) / vec3(1.42, 1.32, 1.29), 0.0, 1.0), vec3(1.25))" : "pow(clamp((f + 0.2) / 1.2, 0.0, 1.0), 1.2)"} * open;
  vec3 R = reflect(-V, N); float to = -dot(R.xz, n); if (to < 0.01) return;
  float far = d / to, blur = 0.05 + figRough * figRough * far * 1.5, x = s + dot(R.xz, e) * far, y = vPositionW.y + R.y * far;
  vec4 in_ = clamp((vec4(x, len - x, y - b.a, top - y) + blur) / (2.0 * blur), 0.0, 1.0);
  float seen = in_.x * in_.y * in_.z * in_.w * min(1.0, (top - b.a) / (2.0 * blur));
  result += b.rgb * seen * mix(vec3(${p === "skin" ? "0.028" : p === "eyes" ? "0.036" : "0.03"} + 0.6 * pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 5.0) * (1.0 - figRough * 0.8)), figAlb, figMetal) * figAo;`}
}`;
const SHOPS = Array.from({ length: SHOP_FLOATS / 4 }, (_, i) => `figShop${i}`);

/** metres of cloth across the whole picture of the clothes (outfit.py) */
export const CLOTH_SIDE = 4096 * 0.00046;

const EYE_COLOUR = /* glsl */ `
    vec3 fig_ti = fig_t, fig_bi = fig_b;
    surfaceAlbedo = fig_c * mix(mix(0.55, 1.0, smoothstep(0.08, 0.7, figAo)), 1.0, fig_iris) * mix(1.0, 0.75 + 0.5 * fig_h, fig_iris);`;
