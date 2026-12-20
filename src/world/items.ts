import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { toMesh } from "../core/meshes";
import type { Env } from "../core/env";
import { casterLayers } from "../core/shadowCull";
import { loadArray } from "../core/textures";
import { inPieces, view } from "../core/view";
import { TilePool } from "./tilePool";

/**
 * Items: the thousands of small things of docs/ITEMS.md. A worker copies all that lie in a 64 m cell into one mesh per material, so
 * a cell costs two or three draw calls however many kinds there are. Near cells are fine, further ones coarse, and in far ones only what is
 * large (tanks, fans, sheds, bins) is left.
 */
interface Layer { name: string; metres: number; under: number[]; underMetal: number; underRough: number; dirt: number[]; trans: number }

const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : String(v));
const vec = (n: number, a: number[]) => `vec${n}(${a.map(f).join(",")})`;

function shader(layers: Layer[], grime: number, cut: boolean, glow: boolean): Record<"vertex" | "fragment", Record<string, string>> {
  const N = layers.length, list = (n: number, get: (l: Layer) => number[]) => `vec${n}[${N}](${layers.map((l) => vec(n, get(l))).join(",")})`;
  const all = (n: number, get: (l: Layer) => number) => `float[${n}](${layers.map((l) => f(get(l))).join(",")})`;
  return {
    vertex: {
      CUSTOM_VERTEX_DEFINITIONS: /* glsl */ `
        attribute vec4 itint; attribute vec4 isurf; attribute vec2 iuv;
        varying vec4 vItint; varying vec4 vIsurf; varying vec4 vIuv; varying vec4 vIunder; varying vec4 vIdirt;
        const float I_METRES[${N}] = ${all(N, (l) => l.metres)};
        const vec4 I_UNDER[${N}] = ${list(4, (l) => [...l.under, l.underMetal])};
        const vec4 I_DIRT[${N}] = ${list(4, (l) => [...l.dirt, l.underRough])};`,
      CUSTOM_VERTEX_MAIN_END: /* glsl */ `
        int i_l = int(isurf.x * 255.0 + 0.5);                                 // v is up in the models and down in the pictures
        vItint = vec4(pow(itint.rgb, vec3(2.2)), itint.a); vIsurf = vec4(float(i_l), isurf.yzw);
        if (i_l < ${N}) { vIuv = vec4(iuv.x / I_METRES[i_l], -iuv.y / I_METRES[i_l], iuv / 0.65); vIunder = I_UNDER[i_l]; vIdirt = I_DIRT[i_l]; }
        else { vIuv = vec4(iuv.x, 1.0 - iuv.y, iuv * 0.9); vIunder = vec4(0.6, 0.57, 0.52, 0.0); vIdirt = vec4(0.09, 0.078, 0.062, 0.95); }`,
    },
    fragment: {
      CUSTOM_FRAGMENT_DEFINITIONS: /* glsl */ `
        precision highp sampler2DArray;
        uniform sampler2DArray iColor; uniform sampler2DArray iDetail; uniform sampler2DArray iLabel;
        varying vec4 vItint; varying vec4 vIsurf; varying vec4 vIuv; varying vec4 vIunder; varying vec4 vIdirt;
        vec3 i_albedo; vec3 i_normal; float i_rough; float i_metal;
        void itemSurf(vec3 P, vec3 N, vec3 eye) {
          float l = floor(vIsurf.x + 0.5);
          bool label = l > ${f(N - 0.5)};
          vec2 uv = vIuv.xy; vec3 c; vec3 d = vec3(0.5); float h = 0.5;
          vec4 lab = texture2D(iLabel, vec3(uv, 255.0 - l), -0.5), sur = texture2D(iColor, vec3(uv, l), -0.5);
          vec3 det = texture2D(iDetail, vec3(uv, l), -0.4).rgb;
          if (label) { c = pow(lab.rgb, vec3(2.2)); if (lab.a < 0.5 && ${cut}) discard; }
          else { c = pow(sur.rgb, vec3(2.2)) / 0.3; d = det; h = sur.a; }
          float g = texture2D(iColor, vec3(vIuv.zw, ${f(grime)}), -0.3).a;
          float s = vIsurf.w * 255.0, dirt = max(0.0, s - 128.0) / 127.0, wear = max(0.0, 128.0 - s) / 128.0;
          vec3 col = c * vItint.rgb; float rough = vIsurf.z + d.b - 0.5, metal = vIsurf.y;
          float W = smoothstep(0.0, 0.15, wear * 1.15 - 0.45 * (1.0 - h) - 0.55 * (1.0 - g));
          col = mix(col, vIunder.rgb, W); metal = mix(metal, vIunder.a, W); rough = mix(rough, vIdirt.a, W);
          float D = smoothstep(0.0, 0.60, dirt * 1.60 - 0.40 * h - 0.60 * g) * 0.85;
          col = mix(col, vIdirt.rgb * (0.6 + 0.8 * g), D);
          i_albedo = col; i_rough = clamp(mix(rough, 0.95, D), 0.04, 1.0); i_metal = metal * (1.0 - D);
          // parts are turned and mirrored freely, so the tangents come from the picture itself
          vec3 dx = dFdx(P), dy = dFdy(P); vec2 ux = dFdx(uv), uy = dFdy(uv);
          ${cut ? "vec3 F = cross(dx, dy); if (dot(F, eye - P) < 0.0) F = -F; if (dot(F, N) < 0.0) N = -N;" : ""}
          i_normal = N;
          if (!label) {
            float det_ = ux.x * uy.y - ux.y * uy.x;
            vec3 T = (dx * uy.y - dy * ux.y) * sign(det_), B = (dy * ux.x - dx * uy.x) * sign(det_);
            T /= max(length(T), 1e-9); B /= max(length(B), 1e-9);
            vec2 n = d.xy * 2.0 - 1.0;
            i_normal = normalize(N + T * n.x - B * n.y);
          }
        }`,
      CUSTOM_FRAGMENT_MAIN_BEGIN: "itemSurf(vPositionW, normalize(vNormalW), vEyePosition.xyz);",
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: "surfaceAlbedo = i_albedo;",
      CUSTOM_FRAGMENT_UPDATE_METALLICROUGHNESS: "metallicRoughness = vec2(i_metal, i_rough);",
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: "normalW = i_normal;",
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
        #ifdef REFLECTION
        finalIrradiance *= vItint.a; finalRadianceScaled *= vItint.a;
        #endif
        ${glow ? "finalEmissive += vItint.rgb * iGlow;" : ""}`,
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
  constructor(m: PBRMaterial, private readonly tex: Record<"iColor" | "iDetail" | "iLabel", BaseTexture>, private readonly code: ReturnType<typeof shader>, private readonly env: Env | null, private readonly cut: boolean) {
    super(m, "SfItem", 200, new Defines() as unknown as Record<string, boolean>, false); // it asks for the code at once, so not before the fields are set
    this._pluginManager._addPlugin(this);
    this._enable(true);
  }
  override getClassName() {
    return "SfItemPlugin";
  }
  override prepareDefines(d: MaterialDefines): void {
    const q = d as unknown as Defines;
    q.SFITEM = true; q.SFITEMCUT = this.cut; q.SFITEMGLOW = !!this.env;
  }
  override isReadyForSubMesh() {
    return Object.values(this.tex).every((t) => t.isReady());
  }
  override getSamplers(s: string[]) {
    s.push("iColor", "iDetail", "iLabel");
  }
  override getAttributes(a: string[]) {
    a.push("itint", "isurf", "iuv");
  }
  override getUniforms() {
    return this.env ? { ubo: [{ name: "iGlow", size: 1, type: "float" }], fragment: "uniform float iGlow;" } : {};
  }
  override bindForSubMesh(u: UniformBuffer) {
    for (const [k, t] of Object.entries(this.tex)) u.setTexture(k, t);
    if (this.env) u.updateFloat("iGlow", GLOW * this.env.night);
  }
  override getCustomCode(type: string): Record<string, string> {
    return this.code[type as "vertex" | "fragment"] ?? {};
  }
}

const TILE = 256, CELL = 64, PER = TILE / CELL;
/** Distances to a cell's edge within which it is fine, coarse, holds only its large things, and beyond which it is dropped. */
const FINE = 14, COARSE = 45, FAR = 95, LARGE = 330;
/** Radiance of a lit porch lamp at night, against 0.003 of the road under a street lamp. */
const GLOW = 1.1;

/** `lod`: 1 or 2, plus 4 for each of the 16 parts that is fine, one bit each */
interface Cell { tile: string; ci: number; cj: number; x: number; z: number; lod: number; want: number; d: number; busy: boolean; meshes: Mesh[] }

export class Items {
  private readonly pool = new TilePool(1);
  private readonly cells = new Map<number, Cell>();
  private solid: PBRMaterial | null = null;
  private cut: PBRMaterial | null = null;
  private glow: PBRMaterial | null = null;
  private lx = 1e9;
  private lz = 1e9;

  constructor(private readonly scene: Scene, private readonly env: Env, private readonly shadows: CascadedShadowGenerator | null) {}

  async init(texels: number): Promise<void> {
    const dir = "assets/items/", json = async (u: string) => { const r = await fetch(u); return r.ok && r.headers.get("content-type")?.includes("json") ? r.json() : null; };
    const surf = (await json(`${dir}surf/layers.json`)) as { grime: number; layers: Layer[] } | null, sheets = await json(`${dir}labels.json`);
    if (!surf || !sheets) return;
    const n = surf.layers.map((_, i) => i), size = Math.min(1024, texels / 2);
    const names = ["labels", "labels_1", "labels_2", "labels_3"], there: string[] = [];
    for (const s of names) if ((await fetch(`${dir}${s}.webp`, { method: "HEAD" }).then((r) => r.headers.get("content-type")?.startsWith("image/")).catch(() => false))) there.push(`${dir}${s}.webp`);
    const [iColor, iDetail, iLabel] = await Promise.all([
      loadArray(this.scene, "item colour", size, n.map((i) => `${dir}surf/${i}_c.webp`), n.map((i) => `${dir}surf/${i}_h.webp`)),
      loadArray(this.scene, "item detail", size, n.map((i) => `${dir}surf/${i}_d.webp`)),
      loadArray(this.scene, "item labels", texels * 2, there),
    ]);
    iLabel.wrapU = iLabel.wrapV = 0;
    const make = (name: "item" | "item_cut" | "glow") => {
      const cut = name === "item_cut", m = new PBRMaterial(name, this.scene);
      m.metallic = 0; m.roughness = 1; m.maxSimultaneousLights = 4; m.backFaceCulling = !cut;
      new ItemPlugin(m, { iColor, iDetail, iLabel }, shader(surf.layers, surf.grime, cut, name === "glow"), name === "glow" ? this.env : null, cut);
      return m;
    };
    this.solid = make("item");
    this.cut = make("item_cut");
    this.glow = make("glow");
  }

  get settled(): boolean {
    return this.pool.pending === 0;
  }

  update(x: number, y: number, z: number, ground: number): void {
    if (!this.solid || (Math.hypot(x - this.lx, z - this.lz) < 3 && y - ground < 40)) return;
    this.lx = x; this.lz = z;
    const seen = new Set<number>(), r = Math.ceil(LARGE / CELL) + 1, i0 = Math.floor(x / CELL), j0 = Math.floor(z / CELL), up = Math.max(0, y - ground - 10);
    for (let j = j0 - r; j <= j0 + r; j++)
      for (let i = i0 - r; i <= i0 + r; i++) {
        const dx = Math.max(0, i * CELL - x, x - (i + 1) * CELL), dz = Math.max(0, j * CELL - z, z - (j + 1) * CELL), d = Math.hypot(dx, dz, up);
        if (d > LARGE + 30) continue;
        const key = (i + 4096) * 8192 + j + 4096, ti = Math.floor(i / PER), tj = Math.floor(j / PER);
        let c = this.cells.get(key);
        if (!c) { if (d > LARGE) continue; this.cells.set(key, (c = { tile: `${ti}_${tj}`, ci: i - ti * PER, cj: j - tj * PER, x: ti * TILE, z: tj * TILE, lod: -1, want: 2, d, busy: false, meshes: [] })); }
        seen.add(key);
        // a cell keeps its level a little longer than it takes to get it, so that nothing flips back and forth
        const have = c.lod < 0 ? 0 : c.lod >> 2;
        let fine = view.speed > 16 ? have : 0;
        if (d < FINE + 6 && view.speed <= 16)
          for (let b = 0; b < 16; b++) {
            const s = CELL / 4, px = i * CELL + (b % 4) * s, pz = j * CELL + (b >> 2) * s;
            if (Math.hypot(Math.max(0, px - x, x - px - s), Math.max(0, pz - z, z - pz - s), up) < FINE + ((have >> b) & 1 ? 6 : 0)) fine |= 1 << b;
          }
        c.d = d;
        c.want = (d < COARSE || ((c.lod & 3) === 1 && d < COARSE + 15) ? 1 : d < FAR || ((c.lod & 3) === 3 && d < FAR + 25) ? 3 : 2) + fine * 4;
        if (c.want !== c.lod && !c.busy) void this.load(c);
      }
    for (const [k, c] of this.cells) if (!seen.has(k) && !c.busy) { this.drop(c); this.cells.delete(k); }
  }

  private drop(c: Cell): void {
    for (const m of c.meshes) { this.shadows?.removeShadowCaster(m); m.dispose(false, false); }
    c.meshes = [];
  }

  private async load(c: Cell): Promise<void> {
    c.busy = true;
    const lod = c.want;
    const got = await this.pool.request({ type: "items", url: `data/items/${c.tile}.json`, lib: new URL("assets/items/", document.baseURI).href, cell: [c.ci, c.cj, CELL], lod: (lod & 3) as 1 | 2 | 3, fine: lod >> 2 }, () => c.d);
    c.busy = false;
    this.drop(c);
    c.lod = lod;
    for (const g of got ?? []) {
      const m = toMesh(`${g.material} ${c.tile} ${c.ci} ${c.cj}`, g, this.scene);
      m.position.set(c.x, 0, c.z);
      m.freezeWorldMatrix();
      inPieces(m, g.pieces);
      m.material = g.material === "item" ? this.solid : g.material === "glow" ? this.glow : this.cut;
      m.receiveShadows = true;
      if (this.shadows) { this.shadows.addShadowCaster(m, false); casterLayers.set(m, [(lod & 3) !== 2, lod > 3, false, false]); }
      c.meshes.push(m);
    }
    if (c.want !== c.lod) void this.load(c); // moved on in the meantime
  }
}
