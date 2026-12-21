import { Buffer, VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Constants } from "@babylonjs/core/Engines/constants";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Geometry } from "@babylonjs/core/Meshes/geometry";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import { GROUND_GLSL } from "../core/movers";
import type { MeshData } from "../core/sfm";
import { SHOP_DAY } from "../buildings/shopLight";
import { FRAME_ORDER, ONE_CUT } from "../props-dev/trees";
import { casterLayers } from "../core/shadowCull";
import { cost, refine } from "../core/finer";
import { loadArray } from "../core/textures";
import { whenIdle } from "../core/turns";
import { enlist } from "../core/crew";
import { byChoice, Pieces, view, type News } from "../core/view";
import { type Form, type Library, REACH, STRIDE } from "./itemBuild";
import { fromPack, openPack } from "./itemFile";
import { TilePool } from "./tilePool";
import { NIGHT } from "../core/accents";
import { inside } from "../core/extent";

/**
 * Items: the thousands of small things of docs/ITEMS.md. A worker (itemBuild.ts) copies all that lie in a square of the map into a few meshes, so a square costs a
 * few draw calls however many kinds there are. There are seven forms, each with squares of its own, which come and go by themselves and are never built again:
 * large things in their far form (128 m, to 330 m away), small things in theirs (64 m, to 95 m), everything coarse (64 m, to 45 m), everything fine (16 m, to 14 m).
 * What stands above the roofs or lies on the bay (cranes, frames of houses, ships) has a list of its own: coarse in squares of 256 m to 600 m away, beyond that far.
 * What is drawn is a matter of lists: where the coarse form is there, the far ones are left out, and where a fine part is there, that part of the coarse form.
 * While the loading screen is there only `first` comes: what stands within RING and is large enough to be seen in the first picture, with small pictures. The coarse form, which takes its place, all
 * the others and the large pictures (core/finer.ts) follow when the screen is gone.
 */
interface Layer { name: string; metres: number; under: number[]; underMetal: number; underRough: number; dirt: number[]; trans: number }

const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : String(v));
const vec = (n: number, a: number[]) => `vec${n}(${a.map(f).join(",")})`;

/** src/buildings/shopLight.ts for the graphics card: what a white surface in the shop sends back of its lamps, and 1 + how bright the lamps themselves are */
const SHOP = /* glsl */ `
        vec4 i_shop(float b) {
          float k = min(10.0, floor(b / 23.0)), t = iHour.x < 12.0 ? iHour.x + 24.0 : iHour.x;
          float X = fract(b * 0.618034), Y = fract(b * 0.754878), Z = fract(b * 0.56984), W = fract(b * 0.819173);
          bool bar = k == 8.0, dim = bar || k == 3.0, cool = k == 0.0 || k == 4.0 || k == 7.0;
          float close = bar ? 25.6 + 0.5 * X : k == 3.0 || k == 4.0 || k == 7.0 ? 21.8 + 1.8 * X : k == 2.0 ? 18.5 + 3.0 * X : 18.6 + 2.6 * X * X;
          float open = k == 10.0 ? (Z >= 0.7 ? 0.02 : 0.0) : t < close || t > (bar ? 39.0 : 31.5) + 2.0 * Y ? 1.0 : Z >= 0.4 ? 0.05 : 0.0;
          vec3 c = cool ? mix(vec3(1.0, 0.9, 0.74), vec3(0.94, 0.98, 1.0), W) : dim ? mix(vec3(1.0, 0.56, 0.24), vec3(1.0, 0.7, 0.42), W) : mix(vec3(1.0, 0.7, 0.42), vec3(1.0, 0.86, 0.68), W);
          float on = open * (0.3 + 0.7 * iHour.y);
          return vec4(c * 0.8 * (dim ? 0.1 : cool ? 0.3 : 0.22) * exp2(-fract(Z * 7.0)) * iHour.z * on, 1.0 + on);
        }`;

/** Smooth outlines and light through leaves as TREES has them (TREE_GLSL and setupTree in props-dev/trees.ts), for the twigs of the bushes. */
const LEAF_LIGHT = /* glsl */ `
        float leafCut(float a, float cut, float wide, float n) {                        // one pixel wide and thrown by chance: the averaging of frames makes it smooth
          return (a - cut) / wide + 0.5 > fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy + 31.0), vec2(0.06711056, 0.00583715))) + (n + 0.5) / 16.0) ? 1.0 : 0.0;
        }
        vec3 leafSky(vec3 lit, vec3 albedo, float open) {                                // much of what reaches a leaf comes from its neighbours, not blue any more
          const vec3 Y = vec3(0.2126, 0.7152, 0.0722);
          return mix(lit, dot(lit, Y) * albedo / max(dot(albedo, Y), 1e-4), mix(0.95, 0.72, open));
        }`;

function letThrough(m: PBRMaterial, k: number): void {
  const s = m.subSurface;
  s.useGltfStyleTextures = true;
  s.volumeIndexOfRefraction = 1;
  s.minimumThickness = s.maximumThickness = 0;
  s.useAlbedoToTintTranslucency = true;
  s.isTranslucencyEnabled = true;
  s.translucencyIntensity = k;
  s.tintColor.set(1.5, 1.6, 0.6);
}

/** Damp evenings and rain: what lies outside and looks up gets darker the more it soaks up, and slick; iron only slick. Not for what is cut out: leaves would turn into mirrors. */
const WET = /* glsl */ `if (cityWet.x > 0.0 && vIshop.a < 0.5) {
            i_wet = min(1.0, cityWet.x * 1.5) * smoothstep(0.25, 0.9, N.y);
            i_albedo *= 1.0 - 0.45 * i_wet * i_rough * (1.0 - 0.7 * i_metal);
            i_rough = mix(i_rough, min(i_rough, 0.22 + 0.20 * h), 0.85 * i_wet);
            i_normal = normalize(mix(i_normal, N, 0.4 * i_wet)); i_wet *= step(0.95, N.y);
          }`;

function shader(layers: Layer[], grime: number, cut: boolean, glow: boolean): Record<"vertex" | "fragment", Record<string, string>> {
  const N = layers.length, list = (n: number, get: (l: Layer) => number[]) => `vec${n}[${N}](${layers.map((l) => vec(n, get(l))).join(",")})`;
  const all = (n: number, get: (l: Layer) => number) => `float[${n}](${layers.map((l) => f(get(l))).join(",")})`;
  return {
    vertex: {
      CUSTOM_VERTEX_DEFINITIONS: /* glsl */ `
        attribute vec4 itint; attribute vec4 isurf; attribute vec4 ilayer; attribute vec2 iuv;                    // packed, see itemBuild.ts
        varying vec4 vItint; varying vec4 vIsurf; varying vec4 vIuv; varying vec4 vIunder; varying vec4 vIdirt; varying vec4 vIshop;
        ${SHOP}
        const float I_METRES[${N}] = ${all(N, (l) => l.metres)};
        const vec4 I_UNDER[${N}] = ${list(4, (l) => [...l.under, l.underMetal])};
        const vec4 I_DIRT[${N}] = ${list(4, (l) => [...l.dirt, l.underRough])};`,
      CUSTOM_VERTEX_MAIN_END: /* glsl */ `
        int i_a = int(isurf.z * 255.0 + 0.5), i_b = int(isurf.w * 255.0 + 0.5), i_c = int(ilayer.w * 255.0 + 0.5), i_l = i_c >> 2;
        vItint = vec4(pow(itint.rgb, vec3(2.2)), itint.a);                        // a quarter above its number: a surface that shines at night
        vIsurf = vec4(float(i_l) + 0.25 * float(i_a & 1), float(((i_b & 3) << 2) | (i_c & 3)) / 15.0, float(i_a >> 1) / 127.0, float(i_b & 252) / 255.0);
        vIshop = vec4(0.0);
        if ((int(iuv.x * 65535.0 + 0.5) & 1) == 1) {                                  // in a shop: its own lamps, and what the pane lets through of the sky
          vIshop = i_shop(float((i_b & 252) | ((int(iuv.y * 65535.0 + 0.5) & 1) << 1) | (int(itint.a * 255.0 + 0.5) & 1)));
          vItint.a *= ${f(SHOP_DAY * 1.6)}; vIsurf.w = 0.502;
        }
        vec2 i_uv = i_l < 32 ? iuv * ${f(REACH)} : iuv;                                // v is up in the models and down in the pictures
        if (i_l < ${N}) { vIuv = vec4(i_uv.x / I_METRES[i_l], -i_uv.y / I_METRES[i_l], i_uv / 0.65); vIunder = I_UNDER[i_l]; vIdirt = I_DIRT[i_l]; }
        else { vIuv = vec4(i_uv.x, 1.0 - i_uv.y, i_uv * 0.9); vIunder = vec4(0.6, 0.57, 0.52, 0.0); vIdirt = vec4(0.09, 0.078, 0.062, 0.95); }${cut ? "" : `
        vec3 i_ray = vPositionW - vEyePosition.xyz;                                  // what turns its back lies a little deeper, or the back of a thin sign would come through its front
        if (dot(vNormalW, i_ray) > 0.0) gl_Position = viewProjection * vec4(vEyePosition.xyz + i_ray * (1.00004 + 0.003 / max(length(i_ray), 0.1)), 1.0);`}`,
    },
    fragment: {
      CUSTOM_FRAGMENT_DEFINITIONS: /* glsl */ `
        precision highp sampler2DArray;
        ${GROUND_GLSL}
        uniform sampler2DArray iColor; uniform sampler2DArray iDetail; uniform sampler2DArray iLabel;
        varying vec4 vItint; varying vec4 vIuv; varying vec4 vIunder; varying vec4 vIdirt; varying vec4 vIshop;
        ${cut ? "\n#ifndef SHADOWS\nvarying vec4 vIsurf;\n#endif\n" : "varying vec4 vIsurf;"}
        vec3 i_albedo; vec3 i_normal; float i_rough; float i_metal; float i_wet = 0.0; float i_leaf = 0.0; float i_let = 0.0; vec3 i_through = vec3(1.0);
        ${cut ? LEAF_LIGHT : ""}
        void itemSurf(vec3 P, vec3 N, vec3 eye) {
          float l = floor(vIsurf.x + 0.5);
          bool label = l > 31.5;
          vec2 uv = vIuv.xy; vec3 c; vec3 d = vec3(0.5); float h = 0.5;
          vec4 lab = texture2D(iLabel, vec3(uv, l - 32.0), -0.5), sur = texture2D(iColor, vec3(uv, l), -0.5);
          vec3 det = texture2D(iDetail, vec3(uv, l), -0.4).rgb;
          if (label) {
            c = pow(lab.rgb, vec3(2.2));
            ${cut ? `i_leaf = vIsurf.y > 0.03 && vIsurf.y < 0.16 ? 1.0 : 0.0;                 // a twig on a round bush, see itemkit.py, and a sheet with the picture of a whole bush lets next to none through
            float i_far = length(eye - P);                                               // the shadow that a bush throws on its own far side ends some way off, and its light through the leaves with it
            i_let = i_leaf * (vIsurf.y > 0.11 ? 0.04 : mix(1.0, 0.04, smoothstep(12.0, 45.0, i_far)));
            float i_a = lab.a, i_w = max(fwidth(lab.a), 0.03);
            if (vIsurf.y > 0.11 && i_leaf > 0.5) {                                       // eight sheets stand for the bush, an eighth of a turn apart: one that is seen from its side would be drawn out into stripes
              vec3 S = cross(dFdx(P), dFdy(P));
              i_a *= smoothstep(0.40, 0.62, abs(dot(S, eye - P)) / max(length(S) * length(eye - P), 1e-9));
            }
            if (leafCut(i_a, ${f(ONE_CUT)}, i_w, iHour.w) < 0.5) discard;` : ""}
          }
          else { c = pow(sur.rgb, vec3(2.2)) / 0.3; d = det; h = sur.a; }
          float g = texture2D(iColor, vec3(vIuv.zw, ${f(grime)}), -0.3).a;
          float s = vIsurf.w * 255.0, dirt = max(0.0, s - 128.0) / 127.0, wear = max(0.0, 128.0 - s) / 128.0;
          vec3 col = c * vItint.rgb; float rough = vIsurf.z + d.b - 0.5, metal = vIsurf.y * (1.0 - i_leaf);
          float W = smoothstep(0.0, 0.15, wear * 1.15 - 0.45 * (1.0 - h) - 0.55 * (1.0 - g));
          col = mix(col, vIunder.rgb, W); metal = mix(metal, vIunder.a, W); rough = mix(rough, vIdirt.a, W);
          float D = smoothstep(0.0, 0.60, dirt * 1.60 - 0.40 * h - 0.60 * g) * 0.85;
          col = mix(col, vIdirt.rgb * (0.6 + 0.8 * g), D);
          i_albedo = col; i_rough = clamp(mix(rough, 0.95, D), 0.04, 1.0); i_metal = metal * (1.0 - D);
          // parts are turned and mirrored freely, so the tangents come from the picture itself
          vec3 dx = dFdx(P), dy = dFdy(P); vec2 ux = dFdx(uv), uy = dFdy(uv);
          ${cut ? `
          vec3 F = cross(dx, dy); if (dot(F, eye - P) < 0.0) F = -F;
          if (dot(F, N) < 0.0 && i_leaf < 0.5) N = -N;                                 // the normals of a round bush point out of it on both sides of a twig
          i_through = col;
          if (i_leaf > 0.5 && vIsurf.y > 0.11) {                                         // the corners' normals lie in the sheet: between them they say how far from the bush's middle this is, and it is round towards the eye
            vec3 V = normalize(eye - P), L = vNormalW * 1.3; L -= V * dot(L, V);
            N = L + V * sqrt(1.0 - min(dot(L, L), 0.95));
            float st = max(1.0, 0.11 / max(length(dx), length(dy)));                     // and what is lighter in the picture stands out
            vec2 e = vec2(dot(texture2D(iLabel, vec3(uv + ux * st, l - 32.0), -0.5).rgb, vec3(0.33)), dot(texture2D(iLabel, vec3(uv + uy * st, l - 32.0), -0.5).rgb, vec3(0.33))) - dot(lab.rgb, vec3(0.33));
            N = normalize(N - ${f(RELIEF)} * (dx / max(length(dx), 1e-9) * e.x + dy / max(length(dy), 1e-9) * e.y));
            i_albedo *= ${f(FAR_TINT)};
          }
          if (i_leaf > 0.5) N = normalize(N + vec3(0.0, (vIsurf.y > 0.11 ? ${f(FAR_LEAN)} : 0.45) * smoothstep(25.0, 110.0, length(eye - P)), 0.0));   // bushes that stand close become one cover from afar, not a heap of balls` : ""}
          ${cut ? "" : "if (dot(cross(dx, dy), eye - P) * dot(cross(dx, dy), N) < 0.0) N = -N;             // the inside of a bin, the back of a cloth: whatever has one side only shows it from both"}
          i_normal = N;
          if (!label) {
            float det_ = ux.x * uy.y - ux.y * uy.x;
            vec3 T = (dx * uy.y - dy * ux.y) * sign(det_), B = (dy * ux.x - dx * uy.x) * sign(det_);
            T /= max(length(T), 1e-9); B /= max(length(B), 1e-9);
            vec2 n = d.xy * 2.0 - 1.0;
            i_normal = normalize(N + T * n.x - B * n.y);
          }
          ${cut ? "" : WET}
        }`,
      CUSTOM_FRAGMENT_MAIN_BEGIN: "itemSurf(vPositionW, normalize(vNormalW), vEyePosition.xyz);",
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: "surfaceAlbedo = i_albedo;",
      CUSTOM_FRAGMENT_UPDATE_METALLICROUGHNESS: "metallicRoughness = vec2(i_metal, i_rough);",
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: "normalW = i_normal;",
      ...(cut ? {
        // the same light through leaves as in the crowns of the trees (props-dev/trees.ts)
        "!float sunShadow\\(float layer": "varying vec4 vIsurf;\nfloat sunShadow(float layer",
        "!lit \\+= h > bias \\? 0\\.0 : 1\\.0;": `lit += h > bias ? (vIsurf.x > 31.5 && vIsurf.y > 0.03 && vIsurf.y < 0.16 ? exp(-(h - bias) * (vIsurf.y > 0.11 ? ${f(FAR_DEEP)} : mix(16.0, 2.0, smoothstep(0.015, 0.10, texel)))) : 0.0) : 1.0;`,
        "!float translucencyIntensity=vSubSurfaceIntensity\\.y;": "float translucencyIntensity=vSubSurfaceIntensity.y*i_let;",
      } : {}),
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
        ${cut ? `
        #ifdef SS_TRANSLUCENCY
        finalDiffuse += diffuseTransmissionBase * (i_through - 1.0) * vLightingIntensity.x * ambientOcclusionForDirectDiffuse;
        #endif
        if (i_leaf > 0.5) {
          float open = vItint.a;
          finalDiffuse *= mix(0.55, 1.0, open);
          #ifdef REFLECTION
          finalIrradiance = leafSky(finalIrradiance, surfaceAlbedo, open) * mix(0.55, 1.0, open); finalRadianceScaled *= 0.2 * open;
          #endif
          #ifdef SPECULARTERM
          finalSpecularScaled *= 0.08 * mix(0.4, 1.0, open);                  // the normals are those of the whole bush: seen flat they would all shine at once
          #endif
        }` : ""}
        #ifdef REFLECTION
        finalIrradiance *= vItint.a; finalRadianceScaled *= vItint.a;
        #endif
        finalEmissive += i_albedo * vIshop.rgb;
        ${glow ? `finalEmissive += vItint.rgb * (vIshop.a > 0.5 ? (vIshop.a - 1.0) * mix(1.0, ${f(GLOW_IN)}, iHour.y) : iHour.y * ${f(GLOW * 1.2)}) * (0.45 + 0.55 * abs(dot(normalW, viewDirectionW))) * step(0.12, vIsurf.x - floor(vIsurf.x + 0.5));` : ""}`,
      // a wet lid lies in the wet road: it mirrors the same lamps (postShaders.ts)
      CUSTOM_FRAGMENT_BEFORE_FRAGCOLOR: cut ? "" : "if (i_wet > 0.2) finalColor.a = packGround(finalColor.a, i_rough, fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453));",
    },
  };
}

/** One flag per version of the shader: Babylon keeps programs by their flags, and versions with equal flags would share the first one's. */
class Defines {
  SFITEM = false;
  SFITEMCUT = false;
  SFITEMGLOW = false;
}

class ItemPlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial, private readonly tex: Record<"iColor" | "iDetail" | "iLabel", BaseTexture>, private readonly code: ReturnType<typeof shader>, private readonly env: Env, private readonly cut: boolean) {
    super(m, "SfItem", 200, new Defines() as unknown as Record<string, boolean>, false); // it asks for the code at once, so not before the fields are set
    this._pluginManager._addPlugin(this);
    this._enable(true);
  }
  override getClassName() {
    return "SfItemPlugin";
  }
  override prepareDefines(d: MaterialDefines): void {
    const q = d as unknown as Defines;
    q.SFITEM = true; q.SFITEMCUT = this.cut; q.SFITEMGLOW = !this.cut;
  }
  override isReadyForSubMesh() {
    return Object.values(this.tex).every((t) => t.isReady());
  }
  override getSamplers(s: string[]) {
    s.push("iColor", "iDetail", "iLabel");
  }
  override getAttributes(a: string[]) {
    a.push("itint", "isurf", "ilayer", "iuv");
  }
  override getUniforms() {
    return { ubo: [{ name: "iHour", size: 4, type: "vec4" }], vertex: "uniform vec4 iHour;", fragment: "uniform vec4 iHour;" };
  }
  override bindForSubMesh(u: UniformBuffer, scene: Scene) {
    for (const [k, t] of Object.entries(this.tex)) u.setTexture(k, t);
    u.updateFloat4("iHour", this.env.hours, this.env.night, 1, FRAME_ORDER[scene.getFrameId() % 16]);
  }
  override getCustomCode(type: string): Record<string, string> {
    return this.code[type as "vertex" | "fragment"] ?? {};
  }
}

const TILE = 256;
/** Metres around the camera in which nothing may appear after the loading screen has gone. */
const RING = 60;
/** Metres of a square's side, and how near it must be to be asked for and to be kept. */
const FORMS: Record<Form, { size: number; reach: number; keep: number }> = {
  fine: { size: 16, reach: 14, keep: 20 }, coarse: { size: 64, reach: 45, keep: 60 }, small: { size: 64, reach: 95, keep: 120 }, large: { size: 128, reach: 330, keep: 360 },
  first: { size: 64, reach: RING, keep: RING }, tall: { size: 256, reach: 600, keep: 700 }, sky: { size: 256, reach: Infinity, keep: Infinity },
};
/** Whoever is faster than this, in metres per second, gets no new fine parts. */
const CALM = 12;
/** Pictures with `hud=0` are taken when everything is there: they have no first moment. */
const PICTURE = typeof location !== "undefined" && /[?&]hud=0/.test(location.search);
/** Bytes for the graphics card in one frame. */
const PER_FRAME = 1e6;
/** How far what is lighter in the picture of a bush stands out of it. */
const RELIEF = 6;
/** What brings the picture of a bush from afar to the colour that its twigs have from nearer by. */
const FAR_TINT = 1;
/** Seen against the sun a bush has light ends all over: how far its normals lean up from afar, and how much of the sun is lost in a metre of it. */
const FAR_LEAN = 1.1, FAR_DEEP = 0.8;
/** Radiance of a lit porch lamp at night. */
const GLOW = NIGHT.item;
/** And of a lamp in a shop: about 3.5 times the mean brightness of the room, so that it keeps its tone. Both are darker towards their rim, or a globe would look like a disc. */
const GLOW_IN = 2.4;

/** All of one form in one square of the map. */
interface Square { form: Form; i: number; j: number; d: number; far: number; meshes: Mesh[]; state: "asked" | "coming" | "there"; left: number; gone: boolean;
  /** the sky form: whether it shows */
  shows: boolean }
/** 64 m of the map: which forms show, and the parts of 16 m, one bit each, that show fine */
interface Cell { d: number; shows: "large" | "small" | "coarse" | "first"; fine: number }

const key = (i: number, j: number): number => (i + 4096) * 8192 + j + 4096;

export class Items {
  private readonly pool = new TilePool(1);
  private readonly squares: Record<Form, Map<number, Square>> = { first: new Map(), fine: new Map(), coarse: new Map(), small: new Map(), large: new Map(), tall: new Map(), sky: new Map() };
  /** squares of 256 m with something that stands above the roofs or lies on the bay, and how far away it is still worth drawing */
  private high: [i: number, j: number, far: number][] = [];
  private readonly cells = new Map<number, Cell>();
  /** counts whenever another form shows somewhere */
  private readonly news: News = { n: 0 };
  /** built, but not on the graphics card yet */
  private readonly queue: { q: Square; data: MeshData }[] = [];
  private solid: PBRMaterial | null = null;
  private cut: PBRMaterial | null = null;
  private x = 1e9;
  private y = 0;
  private z = 1e9;
  private fast = false;
  /** everything is new, at the start and after a jump across town: no limit to what a frame may bring */
  private rush = true;
  /** something has arrived, or something may have to be asked for once more */
  private stir = false;
  /** the loading screen is there still */
  private early = !PICTURE;
  /** what the large pictures cost */
  readonly finer = cost;
  /** packs that hold what is needed where a visit starts */
  private starts: NonNullable<Library["first"]>["starts"] = [];

  /** what stands on the ground and doesn't give way, by tile: five numbers each, see pipeline/items_solid.py */
  private readonly boxes = new Map<number, Int16Array | null>();

  constructor(private readonly scene: Scene, private readonly env: Env, private readonly shadows: CascadedShadowGenerator | null) {}

  /** Adds to `out` what stands within r of a place and doesn't give way, as boxes that a car or somebody on foot runs into; the heading goes along their length. */
  solids(x: number, z: number, r: number, out: { x: number; z: number; heading: number; length: number; width: number; v: number }[]): void {
    for (let j = Math.floor((z - r) / TILE); j <= Math.floor((z + r) / TILE); j++) for (let i = Math.floor((x - r) / TILE); i <= Math.floor((x + r) / TILE); i++) {
      const b = this.boxes.get(key(i, j));
      if (!b) continue;
      const ox = i * TILE, oz = j * TILE;
      for (let k = 0; k < b.length; k += 5) {
        const bx = ox + b[k] / 100, bz = oz + b[k + 1] / 100;
        if (Math.abs(bx - x) < r && Math.abs(bz - z) < r) out.push({ x: bx, z: bz, heading: b[k + 2] / 1e4, length: b[k + 3] / 100, width: b[k + 4] / 100, v: 0 });
      }
    }
  }

  /** The boxes of the tiles within 90 m, a few kilobytes each. */
  private fence(x: number, z: number): void {
    for (let j = Math.floor((z - 90) / TILE); j <= Math.floor((z + 90) / TILE); j++) for (let i = Math.floor((x - 90) / TILE); i <= Math.floor((x + 90) / TILE); i++) {
      const k = key(i, j);
      if (this.boxes.has(k) || !inside(i, j)) continue;
      this.boxes.set(k, null);
      void fetch(`data/items/solid/${i}_${j}.bin`).then((r) => (r.ok && !r.headers.get("content-type")?.includes("html") ? r.arrayBuffer() : null), () => null).then((b) => { if (b) this.boxes.set(k, new Int16Array(b, 0, Math.floor(b.byteLength / 10) * 5)); });
      if (this.boxes.size > 40) this.boxes.delete(this.boxes.keys().next().value!);
    }
  }

  async init(texels: number): Promise<void> {
    const dir = "assets/items/", json = async (u: string) => { const r = await fetch(u); return r.ok && r.headers.get("content-type")?.includes("json") ? r.json() : null; };
    const packs = json(`${dir}packs.json`) as Promise<Library | null>;
    const [surf, lib, tall, pics] = await Promise.all([json(`${dir}surf/layers.json`) as Promise<{ grime: number; layers: Layer[] } | null>, packs, json("data/items/tall.json") as Promise<{ squares: [number, number, number][] } | null>,
      PICTURE ? null : packs.then((l) => (l?.first ? openPack(dir + l.first.pictures) : null)).catch(() => null)]);
    const sheets = lib?.sheets ?? ((await json(`${dir}labels.json`)) as { sheets: number } | null)?.sheets;
    if (!surf || !sheets) return;
    this.high = tall?.squares ?? [];
    this.starts = lib?.first?.starts ?? [];
    const n = surf.layers.map((_, i) => i), size = Math.min(1024, texels / 2), c = n.map((i) => `${dir}surf/${i}_c.webp`), d = n.map((i) => `${dir}surf/${i}_d.webp`), h = n.map((i) => `${dir}surf/${i}_h.webp`);
    const labels = Array.from({ length: sheets }, (_, i) => `${dir}labels${i ? `_${i}` : ""}.webp`), light = !PICTURE && !!lib, small = light ? 256 : size, print = light ? 1024 : texels * 2;
    // the small pictures lie in one file; without it they come one by one
    const all = light && [...c, ...d, ...h, ...labels].every((u) => fromPack(pics, u.slice(dir.length))), made: string[] = [], one = light && !all;
    const at = (l: string[]) => (all ? l.map((u) => { const b = URL.createObjectURL(new Blob([fromPack(pics, u.slice(dir.length))!], { type: "image/webp" })); made.push(b); return b; }) : l);
    const [iColor, iDetail, iLabel] = await Promise.all([
      loadArray(this.scene, "item colour", small, at(c), at(h), one), loadArray(this.scene, "item detail", small, at(d), undefined, one), loadArray(this.scene, "item labels", print, at(labels), undefined, one),
    ]);
    for (const b of made) URL.revokeObjectURL(b);
    void this.later(async (turn) => {
      if (print < texels * 2) await refine(iLabel, texels * 2, labels, undefined, turn);
      if (small < size) { await refine(iColor, size, c, h, turn); await refine(iDetail, size, d, undefined, turn); }
    });
    iLabel.wrapU = iLabel.wrapV = 0;
    const make = (name: "item" | "item_cut") => {
      const cut = name === "item_cut", m = new PBRMaterial(name, this.scene);
      m.metallic = 0; m.roughness = 1; m.maxSimultaneousLights = 4; m.backFaceCulling = false;
      if (cut) letThrough(m, 0.42);
      new ItemPlugin(m, { iColor, iDetail, iLabel }, shader(surf.layers, surf.grime, cut, !cut), this.env, cut);
      return m;
    };
    this.solid = make("item");
    this.cut = make("item_cut");
  }

  get settled(): boolean {
    return this.pool.pending === 0 && !this.queue.length;
  }

  /** All that stands near enough to be seen appearing is there: the loading screen may go. */
  get around(): boolean {
    return this.solid !== null && this.x < 1e9 && !this.stir && this.settled;
  }

  /** What can wait until the first picture is there. */
  private async later(work: (turn: () => Promise<void>) => Promise<void>): Promise<void> {
    while (this.early) await new Promise((go) => setTimeout(go, 500));
    await work(whenIdle()).catch((e: Error) => console.warn("the large pictures of the items didn't come:", e));
  }

  /** The coarse and fine forms around the camera are there. */
  private get near(): boolean {
    for (const form of ["first", "coarse", "fine"] as const) for (const q of this.squares[form].values()) if (q.state !== "there") return false;
    return true;
  }

  update(x: number, y: number, z: number, ground: number): void {
    if (!this.solid) return;
    const moved = Math.hypot(x - this.x, z - this.z), fast = view.speed > CALM;
    if (this.early && window.__street !== undefined) { this.early = false; this.stir = true; this.rush = false; }
    if (moved > 60) this.rush = true;
    this.upload();
    // what comes last lies far away: whoever drives off already gets it in small pieces
    if (this.rush && !this.stir && moved < 3 && (this.settled || (view.speed > 1 && this.near))) this.rush = false;
    if (moved < 3 && !this.stir && fast === this.fast && (y - ground < 40 || Math.abs(y - this.y) < 3)) return;
    this.x = x; this.y = y; this.z = z; this.fast = fast; this.stir = false;
    const up = Math.max(0, y - ground - 10);
    for (const form of ["first", "coarse", "fine", "small", "large", "tall", "sky"] as const) this.look(form, x, z, up);
    this.show(x, z, up);
    if (!this.early) this.fence(x, z);
  }

  private away(size: number, i: number, j: number, x: number, z: number, up: number): number {
    return Math.hypot(Math.max(0, i * size - x, x - (i + 1) * size), Math.max(0, j * size - z, z - (j + 1) * size), up);
  }

  /** Asks for the squares of a form that have come into reach, and lets go of those that have left it. */
  private look(form: Form, x: number, z: number, up: number): void {
    const { size, reach: most, keep } = FORMS[form], all = this.squares[form], high = form === "tall" || form === "sky",
      reach = !this.early ? (form === "first" ? -1 : most) : form === "first" || high ? RING : -1, per = TILE / size, r = Math.ceil(reach / size), i0 = Math.floor(x / size), j0 = Math.floor(z / size);
    for (const [k, q] of all) if ((q.d = this.away(size, q.i, q.j, x, z, up)) > keep) { this.drop(q); all.delete(k); }
    if (form === "fine" && this.fast) return;
    const first = form === "first" ? this.starts.find((s) => Math.hypot(s.x - x, s.z - z) < 8)?.pack : undefined;
    const ask = (i: number, j: number, far = Infinity): void => {
      const d = this.away(size, i, j, x, z, up), k = key(i, j);
      // whatever shows in the first form also gets its coarse one, or it would lose something in the next moment
      if (d > Math.min(form === "coarse" && !this.early && this.squares.first.has(k) ? RING : reach, far) || all.has(k)) return;
      const q: Square = { form, i, j, d, far, meshes: [], state: "asked", left: 0, gone: false, shows: false }, ti = high ? 0 : Math.floor(i / per), tj = high ? 0 : Math.floor(j / per);
      all.set(k, q);
      void this.pool.request({ type: "items", url: `data/items/${high ? "tall" : `${ti}_${tj}`}.json`, lib: new URL("assets/items/", document.baseURI).href, form, cell: [i - ti * per, j - tj * per, size], ...(form === "first" ? { eye: [x - ti * TILE, z - tj * TILE], first } : {}) }, () => (q.gone ? Infinity : q.d)).then((got) => {
        if (q.gone) return;
        q.left = got?.length ?? 0;
        q.state = q.left ? "coming" : "there";
        for (const data of got ?? []) this.queue.push({ q, data });
        this.stir ||= !q.left;
      });
    };
    if (high) for (const [i, j, far] of this.high) ask(i, j, far);
    else for (let j = j0 - r; j <= j0 + r; j++) for (let i = i0 - r; i <= i0 + r; i++) ask(i, j);
  }

  private drop(q: Square): void {
    q.gone = true;
    if (q.state === "coming") for (let i = this.queue.length - 1; i >= 0; i--) if (this.queue[i].q === q) this.queue.splice(i, 1);
    for (const m of q.meshes) m.dispose(false, false);
    q.meshes = [];
  }

  private there(form: Form, i: number, j: number): boolean {
    return this.squares[form].get(key(i, j))?.state === "there";
  }

  /** Which form shows in each cell. A finer one takes over in the frame in which all of it is there. */
  private show(x: number, z: number, up: number): void {
    const size = 64, { reach, keep } = FORMS.large, r = Math.ceil(reach / size), i0 = Math.floor(x / size), j0 = Math.floor(z / size);
    for (let j = j0 - r; j <= j0 + r; j++) for (let i = i0 - r; i <= i0 + r; i++) if (!this.cells.has(key(i, j)) && this.away(size, i, j, x, z, up) <= reach) { this.cells.set(key(i, j), { d: 0, shows: "large", fine: 0 }); this.news.n++; }
    for (const [k, q] of this.squares.first) if (this.there("coarse", q.i, q.j)) { this.drop(q); this.squares.first.delete(k); }
    for (const [k, c] of this.cells) {
      const i = Math.floor(k / 8192) - 4096, j = (k % 8192) - 4096;
      c.d = this.away(size, i, j, x, z, up);
      if (c.d > keep) { this.cells.delete(k); this.news.n++; continue; }
      const { shows, fine } = c;
      c.shows = this.there("coarse", i, j) ? "coarse" : this.there("first", i, j) ? "first" : this.there("small", i, j) ? "small" : "large";
      c.fine = 0;
      if (c.shows === "coarse" && c.d <= FORMS.fine.keep) for (let b = 0; b < 16; b++) if (this.there("fine", i * 4 + (b & 3), j * 4 + (b >> 2))) c.fine |= 1 << b;
      if (c.shows !== shows || c.fine !== fine) this.news.n++;
    }
    for (const q of this.squares.sky.values()) {
      const shows = q.d < q.far + 100 && !this.there("tall", q.i, q.j);
      if (shows !== q.shows) { q.shows = shows; this.news.n++; }
    }
  }

  /** Hands what the worker has built to the graphics card, the nearest first, not more than a megabyte in a frame. */
  private upload(): void {
    if (!this.queue.length) return;
    const most = this.rush ? 64e6 : PER_FRAME, size = (d: MeshData) => d.packed!.bytes.byteLength + d.index.byteLength;
    if (this.queue.length > 1) this.queue.sort((a, b) => a.q.d - b.q.d);
    let sent = 0;
    while (this.queue.length && (!sent || sent + size(this.queue[0].data) <= most)) {
      const { q, data } = this.queue.shift()!;
      sent += size(data);
      q.meshes.push(this.mesh(q, data));
      if (--q.left) continue;
      q.state = "there";
      this.stir = true;
    }
  }

  private mesh(q: Square, d: MeshData): Mesh {
    const { bytes, box } = d.packed!, m = new Mesh(`items ${q.form} ${q.i} ${q.j}`, this.scene), engine = this.scene.getEngine(), scale = box[9], side = FORMS[q.form].size, per = TILE / side;
    const high = q.form === "tall" || q.form === "sky", x = high ? 0 : Math.floor(q.i / per) * TILE, z = high ? 0 : Math.floor(q.j / per) * TILE, at = (o: number) => new Vector3((box[o] - box[6]) / scale, (box[o + 1] - box[7]) / scale, (box[o + 2] - box[8]) / scale);
    const bounds = new BoundingInfo(at(0), at(3)), g = Geometry.CreateGeometryForMesh(m);
    // known beforehand, or Babylon reads all positions once more
    g.useBoundingInfoFromGeometry = true;
    (g as unknown as { _boundingInfo: BoundingInfo })._boundingInfo = bounds;
    const buf = new Buffer(engine, bytes, false, 0, false, false, true), { SHORT, BYTE, UNSIGNED_BYTE, UNSIGNED_SHORT } = Constants;
    const put = (name: string, type: number, offset: number, size: number, first = false) => m.setVerticesBuffer(new VertexBuffer(engine, buf, name, false, false, STRIDE, false, offset, size, type, true, true, 1, first), true, d.vertexCount);
    put("position", SHORT, 0, 3, true); put("isurf", UNSIGNED_BYTE, 4, 4); put("normal", BYTE, 8, 3); put("ilayer", UNSIGNED_BYTE, 8, 4); put("iuv", UNSIGNED_SHORT, 12, 2); put("itint", UNSIGNED_BYTE, 16, 4);
    (buf as unknown as { _data: null })._data = null;                    // the graphics card has it now
    m.setIndices(d.index, d.vertexCount);
    m.setBoundingInfo(bounds);
    m.isPickable = false;
    m.doNotSyncBoundingInfo = false;
    m.position.set(x + box[6], box[7], z + box[8]);
    m.scaling.setAll(scale);
    m.freezeWorldMatrix();
    m.material = d.material === "item" ? this.solid : this.cut;
    m.receiveShadows = true;
    const near = q.form === "fine" || q.form === "coarse" || q.form === "first";
    if (this.shadows && q.form !== "sky") { casterLayers.set(m, high ? [true, true, true, true] : [true, near, false, false]); }
    // the cells of this mesh; they come and go, so they are looked up
    const cells = this.cells, part = q.form === "fine" ? 1 << ((((q.i % 4) + 4) % 4) + 4 * (((q.j % 4) + 4) % 4)) : 0, own = q.form === "fine" ? key(q.i >> 2, q.j >> 2) : key(q.i, q.j);
    const shows: Record<Form, (tag: number) => boolean> = {
      sky: () => q.shows,
      tall: () => true,
      fine: () => { const c = cells.get(own); return c !== undefined && (c.fine & part) !== 0; },
      coarse: (tag) => { const c = cells.get(own); return c?.shows === "coarse" && !((c.fine >> tag) & 1) && (view.pass !== "shadow" || view.map === 0 || c.fine !== 0); },
      first: () => cells.get(own)?.shows === "first" && (view.pass !== "shadow" || view.map === 0),
      small: () => cells.get(own)?.shows === "small",
      // beyond the reach of small things there is nothing that casts a shadow either
      large: (tag) => { const c = cells.get(key(q.i * 2 + (tag & 1), q.j * 2 + (tag >> 1))); return c !== undefined && (c.shows === "small" || (c.shows === "large" && view.pass !== "shadow")); },
    };
    byChoice(m, new Pieces(d.pieces!, x, 0, z, shows[q.form], this.news));
    enlist("items", m, { shadows: q.form === "sky" ? null : this.shadows, news: this.news });
    return m;
  }
}
