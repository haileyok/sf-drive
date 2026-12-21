import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import { Constants } from "@babylonjs/core/Engines/constants";
import type { Engine } from "@babylonjs/core/Engines/engine";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import type { Sky } from "../core/sky";
import { quality } from "../core/quality";
import { refine } from "../core/finer";
import { type Bundle, fillArray, LayerTexture, openBundle } from "../core/textures";
import { CITY_LIGHT_GLSL, bindCityLight, CITY_LIGHT_SAMPLERS, CITY_LIGHT_UNIFORMS } from "../world/cityLight";
import { FarArray } from "./far";
import { FURNITURE_GLSL } from "./furniture";
import { DEEP_ROOMS, FURNITURE, LAYERS, ROOMS, USE } from "./layers";
import { PLACE_GLSL, PLACE_UV_GLSL } from "./pack";
import { FACADE_GLSL } from "./shader";
import { loadSkyline } from "./skyline";

const DIR = "assets/facades/";

/**
 * In which order the walls' pictures get their full size once the first look at the street is there: what most fronts are made of, what one stands before, the rest; the roofs last.
 */
const SHARP = ["trim", "stucco", "drop", "lap", "ornament", "doors", "garage", "fish", "brickdark", "ashlar", "concrete", "names0", "names1", "names2", "brickred", "brickbuff", "brickpaint", "granite", "slat", "shake", "boardform", "corr", "clay", "asphshingle", "tar", "membrane"].map((n) => LAYERS.findIndex((l) => l.name === n));

/** Meshes that are coming or going (houses.ts): 0 to 1 is the share of the pixels a new one gets already, -1 to 0 the same less one for the old one. */
export const nearFade = new WeakMap<AbstractMesh, number>();

/** Meshes with the panes of shops that show the room behind them, at the depth where it is. */
export const roomSeen = new WeakSet<AbstractMesh>();

/** The facades' texture arrays (core/textures.ts); `left`: how many layers are still to come. */
class LayerArray extends LayerTexture {
  left: number;
  constructor(scene: Scene, name: string, readonly size: number, readonly urls: string[], aniso: number, later = false, private readonly bundle?: Bundle) {
    super(scene, name);
    this.wrapU = this.wrapV = Texture.WRAP_ADDRESSMODE;
    this.anisotropicFilteringLevel = aniso;
    this.left = urls.length + 1;
    if (!later) void this.fill();
  }
  fill(turn?: () => Promise<void>): Promise<void> {
    return fillArray(this, this.size, this.urls, { had: () => this.left--, lenient: true, many: 16, bundle: this.bundle }, turn).finally(() => this.left--);
  }
}

class Defines {
  SFFACADE = false;
  FAC_GLASS = false;
  FAC_FADE = false;
  FAC_ROOM = false;
  FAC_PANE = false;
}

export class FacadePlugin extends MaterialPluginBase {
  readonly albedo!: LayerArray;
  readonly detail!: LayerArray;
  readonly rooms!: LayerArray;
  /** the bare rooms of the shops, larger and with depth, for the panes of `roomSeen`; until `later` has been called and they are there, those take `rooms`, too */
  readonly shops!: LayerTexture;
  readonly far!: FarArray;
  /** Roofs and tree crowns for the reflections; null while it loads or when there is none. */
  skyline: BaseTexture | null = null;
  /** Brightness of lit windows. */
  glow = 1;
  private readonly t0 = performance.now();
  /** begins with small pictures (?sharp: with the large ones, to compare) */
  private readonly small = !new URLSearchParams(location.search).has("sharp");

  constructor(m: PBRMaterial, scene: Scene, private readonly env: Env, private readonly sky: Sky, private readonly walls: FacadePlugin | null = null) {
    super(m, "SfFacade", 200, new Defines() as unknown as Record<string, boolean>);
    if (walls) { this._enable(true); return; }
    // all of them small, in one file: nearest to where a visit begins stands a wall 48 m away
    const small = this.small ? openBundle(`${DIR}first.bin`) : Promise.resolve(null);
    this.albedo = new LayerArray(scene, "facade albedo", 1024, LAYERS.map((l) => `${DIR}a_${l.name}.webp`), 12, false, small);
    this.detail = new LayerArray(scene, "facade detail", 1024, LAYERS.map((l) => `${DIR}n_${l.name}.webp`), 8, false, small);
    this.rooms = new LayerArray(scene, "facade rooms", 512, Array.from({ length: ROOMS }, (_, i) => `${DIR}w_${i}.webp`), 1, false, small.then((s) => s ?? openBundle(`${DIR}rooms.bin`)));
    this.shops = new LayerTexture(scene, "facade shops");
    this.shops.wrapU = this.shops.wrapV = Texture.CLAMP_ADDRESSMODE;
    this.shops.anisotropicFilteringLevel = 2;
    this.far = new FarArray(scene, "facade far", Array.from({ length: DEEP_ROOMS }, (_, i) => `${DIR}e_${i}.webp`));
    this._enable(true);
  }
  /**
   * Has the pictures come that the first look at a street can do without: the walls and rooms in full size, then the shops from close by; `idle`: when the next small step may be.
   */
  async later(idle: () => Promise<void>): Promise<void> {
    const scene = this._material.getScene(), of = (c: string) => Array.from({ length: DEEP_ROOMS }, (_, i) => `${DIR}${c}_${i}.webp`), size = quality(scene.getEngine() as Engine, new URLSearchParams(location.search)).tex < 2048 ? 1024 : 2048;
    if (this.small) {
      const { albedo, detail, rooms } = this;
      for (const t of [albedo, detail]) await refine(t, t.size, t.urls, undefined, idle, { order: SHARP });
      await refine(rooms, rooms.size, rooms.urls, undefined, idle, { order: [...rooms.urls.keys()], bundle: openBundle(`${DIR}rooms.bin`) });
    }
    await refine(this.shops, size, of("s"), of("t"), idle);
    await this.far.fill(idle);
  }
  /** False while textures are still coming in. */
  get loaded(): boolean {
    if (this.walls) return this.walls.loaded;
    return this.albedo.left + this.detail.left + this.rooms.left === 0;
  }
  /** What stands opposite, for the panes to mirror: four megabytes, asked for once the first street is there. Until then they mirror the bare sky. */
  async mirrors(scene: Scene): Promise<void> {
    this.skyline = await loadSkyline(scene);
  }
  override getClassName() {
    return "SfFacadePlugin";
  }
  override prepareDefines(d: MaterialDefines, _scene: Scene, mesh: AbstractMesh): void {
    const f = d as unknown as Defines;
    f.SFFACADE = true;
    f.FAC_GLASS = mesh.isVerticesDataPresent("fwin");
    f.FAC_FADE = nearFade.has(mesh) && !this.walls;
    f.FAC_ROOM = roomSeen.has(mesh);
    f.FAC_PANE = !!this.walls;
  }
  override isReadyForSubMesh() {
    return this.loaded && this.sky.noise.isReady();
  }
  override getSamplers(s: string[]) {
    s.push("fAlb", "fNrm", "fRooms", "fFar", "fNoise", "fSky", ...CITY_LIGHT_SAMPLERS);
  }
  override getAttributes(a: string[], _scene: Scene, mesh: AbstractMesh) {
    a.push("fuv", "ftint", "fdat");
    if (mesh.isVerticesDataPresent("fwin")) a.push("ftrim", "fwin", "fwin2");
  }
  override getUniforms() {
    return {
      ubo: [
        ...CITY_LIGHT_UNIFORMS.ubo,
        { name: "fClock", size: 4, type: "vec4" },
        { name: "fSunDir", size: 4, type: "vec4" },
        { name: "fSunCol", size: 4, type: "vec4" },
        { name: "fFade", size: 1, type: "float" },
        { name: "fDeep", size: 1, type: "float" },
      ],
      vertex: "uniform vec4 fClock;",
      fragment: `${CITY_LIGHT_UNIFORMS.fragment} uniform vec4 fClock; uniform vec4 fSunDir; uniform vec4 fSunCol; uniform float fFade; uniform float fDeep;`,
    };
  }
  override bindForSubMesh(u: UniformBuffer, _scene: Scene, _engine: AbstractEngine, sub: SubMesh) {
    const { env, sky } = this, d = sky.lightDir, c = sky.lightColor, own = this.walls ?? this, fade = nearFade.get(sub.getMesh()) ?? 1;
    u.updateFloat4("fClock", env.hours, env.night, own.glow, (performance.now() - own.t0) / 1000);
    u.updateFloat4("fSunDir", d.x, d.y, d.z, sky.ambientLuminance);
    u.updateFloat4("fSunCol", c.r / Math.PI, c.g / Math.PI, c.b / Math.PI, own.skyline ? 1 : 0);
    u.updateFloat("fFade", this.walls && fade < 0 ? -fade : fade);
    u.setTexture("fAlb", own.albedo);
    u.setTexture("fNrm", own.detail);
    const deep = own.shops.full && own.far.full && roomSeen.has(sub.getMesh());
    u.updateFloat("fDeep", deep ? 1 : 0);
    u.setTexture("fRooms", deep ? own.shops : own.rooms);
    if (roomSeen.has(sub.getMesh())) u.setTexture("fFar", own.far);
    u.setTexture("fNoise", sky.noise);
    if (sub.getMesh().isVerticesDataPresent("fwin")) u.setTexture("fSky", own.skyline ?? env.blackTexture);
    bindCityLight(u, env);
  }
  override dispose() {
    if (this.walls) return;
    this.albedo.dispose();
    this.detail.dispose();
    this.rooms.dispose();
    this.shops.dispose();
    this.far.dispose();
    this.skyline?.dispose();
  }
  override getCustomCode(type: string): Record<string, string> {
    if (type === "vertex")
      return {
        "!attribute vec3 position;": "attribute vec4 position;",
        "!attribute vec3 normal;": "attribute vec4 normal;",
        "!vec3 positionUpdated=position;": "vec3 positionUpdated=housePlace(position,normal.w),f_at=positionUpdated;",
        "!vec3 normalUpdated=normal;": "vec3 normalUpdated=normal.xyz;",
        CUSTOM_VERTEX_DEFINITIONS: /* glsl */ `
          ${PLACE_GLSL}
          ${PLACE_UV_GLSL}
          attribute vec2 fuv; attribute vec4 ftint; attribute vec4 fdat;
          varying vec2 vFuv; varying vec4 vFtint; varying vec2 vFdat; flat varying vec3 vFid;
          #ifdef FAC_GLASS
          attribute vec4 ftrim; attribute vec4 fwin; attribute vec4 fwin2;
          #ifdef FAC_ROOM
          const bool F_HIDE = true;
          #else
          const bool F_HIDE = false;
          #endif
          flat varying vec4 vFtrim; flat varying vec4 vFwin; flat varying vec4 vFwin2; flat varying vec2 vFhome;
          #else
          ${FURNITURE_GLSL}
          #endif`,
        CUSTOM_VERTEX_MAIN_END: /* glsl */ `
          vFtint = ftint; vFdat = fdat.zw; vFid = floor(fdat.xyw * 255.0 + 0.5); vFuv = houseUv(fuv, position.w, int(vFid.x));
          #ifdef FAC_GLASS
          vFtrim = vec4(ftrim.rgb, floor(ftrim.a * 255.0 + 0.5)); vFwin = floor(fwin * 255.0 + 0.5); vFwin2 = floor(fwin2 * 255.0 + 0.5);
          // paint makes the house, the level of the floor the household
          vFhome = vec2(fract(dot(ftint.rgb, vec3(12.9898, 78.233, 37.719)) * 7.13 + dot(ftrim.rgba, vec4(3.71, 9.17, 5.33, 41.7))), floor((f_at.y - vFuv.y) * 2.0 + 0.63));
          #if defined(FAC_ROOM) || defined(FAC_PANE)
          // light on the pavement is no room, and by day there is none
          if (vFwin2.w > ${USE.spill - 0.5} && (F_HIDE || fClock.y <= 0.0)) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
          #endif
          #else
          if (int(vFid.x) == ${FURNITURE}) { vPositionW = furnitureAt(fuv, vPositionW, vEyePosition.xyz); gl_Position = vPositionW.y < -1e5 ? vec4(2.0, 2.0, 2.0, 1.0) : viewProjection * vec4(vPositionW, 1.0); }
          #endif`,
      };
    return {
      // without uniform buffers (Chrome on a Mac) Babylon gives this matrix to the vertices alone
      CUSTOM_FRAGMENT_DEFINITIONS: `${this._material.getScene().getEngine().supportsUniformBuffers ? "" : "#ifdef FAC_ROOM\nuniform mat4 viewProjection;\n#endif"}\n${CITY_LIGHT_GLSL}\n${FACADE_GLSL}`,
      CUSTOM_FRAGMENT_MAIN_BEGIN: /* glsl */ `
        #ifdef FAC_FADE
        // another pattern in every frame: the averaging of frames makes a dissolve of it
        float f_n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + fClock.w * 37.0);
        if (fFade >= 0.0 ? f_n >= fFade : f_n < 1.0 + fFade) discard;
        #endif
        #ifdef FAC_PANE
        if (vFwin2.w > ${USE.spill - 0.5}) { gl_FragColor = vec4(spilled() * fFade, 0.0); return; }
        #endif
        facadeSurface(vPositionW, normalize(vNormalW), normalize(vEyePosition.xyz - vPositionW), distance(vEyePosition.xyz, vPositionW));`,
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: "surfaceAlbedo = f_alb;",
      CUSTOM_FRAGMENT_UPDATE_METALLICROUGHNESS: "metallicRoughness = vec2(f_metal, f_rough);",
      // glass reflects more than plain dielectrics, coated office glass much more
      "!float dielectricF0=reflectivityColor\\.a\\*outParams\\.specularWeight;": "float dielectricF0=reflectivityColor.a*outParams.specularWeight*f_f0;",
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: "normalW = f_nrm;",
      "!vec3 ambientOcclusionForDirectDiffuse=aoOut\\.ambientOcclusionColor;": "vec3 ambientOcclusionForDirectDiffuse=vec3(f_sun);",
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
        float f_vis; vec3 f_sky, f_lamp; vec4 f_soft;
        // sky, walls and lamps around this spot, looked up once for all that they are asked for
        #ifdef REFLECTION
        cityAround(vPositionW, normalW, reflect(-viewDirectionW, normalW), reflectionOut.environmentIrradiance, f_vis, f_sky, f_soft, f_lamp);
        #else
        cityAround(vPositionW, normalW, normalW, vec3(1.0), f_vis, f_sky, f_soft, f_lamp);
        #endif
        f_lamp = max(f_lamp, lampBeside(vPositionW, normalize(vNormalW)));
        f_vis *= f_ao;
        #ifdef REFLECTION
        finalIrradiance *= f_sky * f_ao;
        finalRadianceScaled *= mix(f_vis, 1.0, f_glass);
        finalRadianceScaled = mix(finalRadianceScaled, f_soft.rgb * colorSpecularEnvironmentReflectance * vLightingIntensity.z * f_ao, f_soft.a * (1.0 - f_glass) * smoothstep(0.2, 0.55, roughness));
        #if defined(FAC_GLASS) && !defined(FAC_ROOM)
        if (f_glass > 0.02) {
          vec4 f_cy = mirrorCity(vPositionW, normalize(vNormalW), reflect(-viewDirectionW, normalW), reflectionOut.environmentIrradiance, distance(vEyePosition.xyz, vPositionW));
          finalRadianceScaled = mix(finalRadianceScaled, finalRadianceScaled * f_cy.a + f_cy.rgb * colorSpecularEnvironmentReflectance, f_glass);
        }
        #endif
        #ifdef FAC_GLASS
        // sun that falls into the room, where no tree or house keeps it from the window
        f_emit += f_sunIn * clamp(aggShadow * numLights - (numLights - 1.0), 0.0, 1.0);
        f_emit *= 1.0 - clamp(colorSpecularEnvironmentReflectance.g, 0.0, 0.95) * f_glass;
        #endif
        #endif
        #ifdef SPECULARTERM
        // the sun in a far window is a spark, not a searchlight
        finalSpecularScaled = min(finalSpecularScaled, vec3(0.12 + 14.0 * fSunDir.w));
        #endif
        finalDiffuse += surfaceAlbedo * f_lamp * mix(1.0, f_ao, 0.6);
        finalEmissive += f_emit;`,
      CUSTOM_FRAGMENT_BEFORE_FRAGCOLOR: /* glsl */ `
        #ifdef FAC_PANE
        // over the room: what the glass mirrors and its dirt are added, their share of the room behind is taken away
        finalColor = vec4(finalColor.rgb, clamp(colorSpecularEnvironmentReflectance.g + f_alb.g * 4.0, 0.0, 1.0)) * fFade;
        #endif
        #ifdef FAC_ROOM
        finalColor.a = 0.7;
        #endif`,
      CUSTOM_FRAGMENT_MAIN_END: /* glsl */ `
        #ifdef FAC_ROOM
        // things in the shop stand between the glass and this
        vec4 f_clip = viewProjection * vec4(f_hit, 1.0);
        gl_FragDepth = ${this._material.getScene().getEngine().isNDCHalfZRange ? "f_clip.z / f_clip.w" : "f_clip.z / f_clip.w * 0.5 + 0.5"};
        #endif`,
    };
  }
}

export type FacadeMaterial = PBRMaterial & { facade: FacadePlugin; panes: PBRMaterial };

/** `panes` is glass alone, to lay over what is behind it. One material for every building mesh; meshes with a \`fwin\` attribute get the window shader. */
export function createFacadeMaterial(scene: Scene, env: Env, sky: Sky): FacadeMaterial {
  const make = (name: string) => { const m = new PBRMaterial(name, scene); m.metallic = 0; m.roughness = 1; m.maxSimultaneousLights = 4; return m; };
  const m = make("facade") as FacadeMaterial, p = (m.panes = make("facade panes"));
  m.facade = new FacadePlugin(m, scene, env, sky);
  p.transparencyMode = PBRMaterial.PBRMATERIAL_ALPHABLEND;
  p.alphaMode = Constants.ALPHA_PREMULTIPLIED_PORTERDUFF;
  p.useRadianceOverAlpha = p.useSpecularOverAlpha = false;
  new FacadePlugin(p, scene, env, sky, m.facade);
  return m;
}
