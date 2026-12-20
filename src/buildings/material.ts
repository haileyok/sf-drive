import "@babylonjs/core/Engines/Extensions/engine.rawTexture";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import { Constants } from "@babylonjs/core/Engines/constants";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { RawTexture2DArray } from "@babylonjs/core/Materials/Textures/rawTexture2DArray";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import type { Sky } from "../core/sky";
import { CITY_LIGHT_GLSL, bindCityLight, CITY_LIGHT_SAMPLERS, CITY_LIGHT_UNIFORMS } from "../world/cityLight";
import { LAYERS, ROOMS } from "./layers";
import { FACADE_GLSL } from "./shader";
import { loadSkyline } from "./skyline";

const DIR = "assets/facades/";

/** Meshes that are coming or going (houses.ts): 0 to 1 is the share of the pixels a new one gets already, -1 to 0 the same less one for the old one. */
export const nearFade = new WeakMap<AbstractMesh, number>();

/** A texture array whose layers stream in one by one; until then they are neutral grey. */
class LayerArray extends RawTexture2DArray {
  left: number;
  constructor(scene: Scene, name: string, size: number, urls: string[], neutral: [number, number, number], aniso: number) {
    super(null, size, size, urls.length, Constants.TEXTUREFORMAT_RGBA, scene, false, false, Texture.TRILINEAR_SAMPLINGMODE);
    this.name = name;
    this.wrapU = this.wrapV = Texture.WRAP_ADDRESSMODE;
    this.anisotropicFilteringLevel = aniso;
    this.left = urls.length;
    void this.load(scene.getEngine(), size, urls, neutral);
  }

  private async load(engine: AbstractEngine, size: number, urls: string[], neutral: [number, number, number]): Promise<void> {
    const gl = (engine as unknown as { _gl: WebGL2RenderingContext })._gl, T = gl.TEXTURE_2D_ARRAY;
    const it = this._texture!, hw = (it._hardwareTexture as unknown as { underlyingResource: WebGLTexture }).underlyingResource;
    const upload = (f: () => void) => {
      const e = engine as unknown as { _bindTextureDirectly(t: number, x: unknown, a?: boolean, f?: boolean): boolean; _unpackFlipY(v: boolean): void };
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(T, hw);
      e._unpackFlipY(false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
      f();
      gl.bindTexture(T, null);
      engine.wipeCaches(true);
    };
    const levels = Math.log2(size) + 1;
    // storage for all mips, filled with the neutral colour
    upload(() => {
      for (let l = 0; l < levels; l++) {
        const s = Math.max(1, size >> l);
        gl.texImage3D(T, l, gl.RGBA8, s, s, urls.length, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      }
      const s = size >> 4, px = new Uint8Array(s * s * 4 * urls.length);
      for (let i = 0; i < px.length; i += 4) { px[i] = neutral[0]; px[i + 1] = neutral[1]; px[i + 2] = neutral[2]; px[i + 3] = 255; }
      gl.texSubImage3D(T, 4, 0, 0, 0, s, s, urls.length, gl.RGBA, gl.UNSIGNED_BYTE, px);
    });
    it.generateMipMaps = true;
    it.samplingMode = Texture.TRILINEAR_SAMPLINGMODE;
    await Promise.all(
      urls.map(async (url, i) => {
        const r = await fetch(url);
        if (!r.ok) { console.warn("facade texture missing:", url); this.left--; return; }
        const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
        upload(() => gl.texSubImage3D(T, 0, 0, 0, i, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, bmp));
        bmp.close();
        this.left--;
      }),
    );
    upload(() => {
      gl.generateMipmap(T);
      gl.texParameteri(T, gl.TEXTURE_MAX_LEVEL, levels - 1);
      gl.texParameteri(T, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(T, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    });
  }
}

class Defines {
  SFFACADE = false;
  FAC_GLASS = false;
  FAC_FADE = false;
}

export class FacadePlugin extends MaterialPluginBase {
  readonly albedo: LayerArray;
  readonly detail: LayerArray;
  readonly rooms: LayerArray;
  /** Roofs and tree crowns for the reflections; null while it loads or when there is none. */
  skyline: BaseTexture | null = null;
  private skylineLeft = true;
  /** Brightness of lit windows. */
  glow = 1;
  private readonly t0 = performance.now();

  constructor(m: PBRMaterial, scene: Scene, private readonly env: Env, private readonly sky: Sky) {
    super(m, "SfFacade", 200, new Defines() as unknown as Record<string, boolean>);
    this.albedo = new LayerArray(scene, "facade albedo", 1024, LAYERS.map((l) => `${DIR}a_${l.name}.webp`), [188, 188, 188], 12);
    this.detail = new LayerArray(scene, "facade detail", 1024, LAYERS.map((l) => `${DIR}n_${l.name}.webp`), [128, 128, 178], 8);
    this.rooms = new LayerArray(scene, "facade rooms", 512, Array.from({ length: ROOMS }, (_, i) => `${DIR}w_${i}.webp`), [70, 66, 60], 1);
    void loadSkyline(scene).then((t) => (this.skyline = t), (e) => console.warn("no skyline map", e)).finally(() => (this.skylineLeft = false));
    this._enable(true);
  }
  /** False while textures are still coming in. */
  get loaded(): boolean {
    return this.albedo.left + this.detail.left + this.rooms.left === 0 && !this.skylineLeft;
  }
  override getClassName() {
    return "SfFacadePlugin";
  }
  override prepareDefines(d: MaterialDefines, _scene: Scene, mesh: AbstractMesh): void {
    const f = d as unknown as Defines;
    f.SFFACADE = true;
    f.FAC_GLASS = mesh.isVerticesDataPresent("fwin");
    f.FAC_FADE = nearFade.has(mesh);
  }
  override isReadyForSubMesh() {
    return this.loaded && this.sky.noise.isReady();
  }
  override getSamplers(s: string[]) {
    s.push("fAlb", "fNrm", "fRooms", "fNoise", "fSky", ...CITY_LIGHT_SAMPLERS);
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
      ],
      fragment: `${CITY_LIGHT_UNIFORMS.fragment} uniform vec4 fClock; uniform vec4 fSunDir; uniform vec4 fSunCol; uniform float fFade;`,
    };
  }
  override bindForSubMesh(u: UniformBuffer, _scene: Scene, _engine: AbstractEngine, sub: SubMesh) {
    const { env, sky } = this, d = sky.lightDir, c = sky.lightColor;
    u.updateFloat4("fClock", env.hours, env.night, this.glow, (performance.now() - this.t0) / 1000);
    u.updateFloat4("fSunDir", d.x, d.y, d.z, sky.ambientLuminance);
    u.updateFloat4("fSunCol", c.r / Math.PI, c.g / Math.PI, c.b / Math.PI, this.skyline ? 1 : 0);
    u.updateFloat("fFade", nearFade.get(sub.getMesh()) ?? 1);
    u.setTexture("fAlb", this.albedo);
    u.setTexture("fNrm", this.detail);
    u.setTexture("fRooms", this.rooms);
    u.setTexture("fNoise", sky.noise);
    if (sub.getMesh().isVerticesDataPresent("fwin")) u.setTexture("fSky", this.skyline ?? env.blackTexture);
    bindCityLight(u, env);
  }
  override dispose() {
    this.albedo.dispose();
    this.detail.dispose();
    this.rooms.dispose();
    this.skyline?.dispose();
  }
  override getCustomCode(type: string): Record<string, string> {
    if (type === "vertex")
      return {
        CUSTOM_VERTEX_DEFINITIONS: /* glsl */ `
          attribute vec2 fuv; attribute vec4 ftint; attribute vec4 fdat;
          varying vec2 vFuv; varying vec4 vFtint; varying vec2 vFdat; flat varying vec3 vFid;
          #ifdef FAC_GLASS
          attribute vec4 ftrim; attribute vec4 fwin; attribute vec4 fwin2;
          flat varying vec4 vFtrim; flat varying vec4 vFwin; flat varying vec4 vFwin2; flat varying vec2 vFhome;
          #endif`,
        CUSTOM_VERTEX_MAIN_END: /* glsl */ `
          vFuv = fuv; vFtint = ftint; vFdat = fdat.zw; vFid = floor(fdat.xyw * 255.0 + 0.5);
          #ifdef FAC_GLASS
          vFtrim = vec4(ftrim.rgb, floor(ftrim.a * 255.0 + 0.5)); vFwin = floor(fwin * 255.0 + 0.5); vFwin2 = floor(fwin2 * 255.0 + 0.5);
          // paint makes the house, the level of the floor the household
          vFhome = vec2(fract(dot(ftint.rgb, vec3(12.9898, 78.233, 37.719)) * 7.13 + dot(ftrim.rgba, vec4(3.71, 9.17, 5.33, 41.7))), floor((position.y - fuv.y) * 2.0 + 0.63));
          #endif`,
      };
    return {
      CUSTOM_FRAGMENT_DEFINITIONS: `${CITY_LIGHT_GLSL}\n${FACADE_GLSL}`,
      CUSTOM_FRAGMENT_MAIN_BEGIN: /* glsl */ `
        #ifdef FAC_FADE
        // another pattern in every frame: the averaging of frames makes a dissolve of it
        float f_n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + fClock.w * 37.0);
        if (fFade >= 0.0 ? f_n >= fFade : f_n < 1.0 + fFade) discard;
        #endif
        facadeSurface(vPositionW, normalize(vNormalW), normalize(vEyePosition.xyz - vPositionW), distance(vEyePosition.xyz, vPositionW));`,
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: "surfaceAlbedo = f_alb;",
      CUSTOM_FRAGMENT_UPDATE_METALLICROUGHNESS: "metallicRoughness = vec2(f_metal, f_rough);",
      // glass reflects more than plain dielectrics, coated office glass much more
      "!float dielectricF0=reflectivityColor\\.a\\*outParams\\.specularWeight;": "float dielectricF0=reflectivityColor.a*outParams.specularWeight*f_f0;",
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: "normalW = f_nrm;",
      "!vec3 ambientOcclusionForDirectDiffuse=aoOut\\.ambientOcclusionColor;": "vec3 ambientOcclusionForDirectDiffuse=vec3(f_sun);",
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
        float f_vis = skyVisibility(vPositionW, normalW) * f_ao;
        #ifdef REFLECTION
        finalIrradiance *= f_vis;
        finalRadianceScaled *= mix(f_vis, 1.0, f_glass);
        #ifdef FAC_GLASS
        if (f_glass > 0.02) {
          vec4 f_cy = mirrorCity(vPositionW, normalize(vNormalW), reflect(-viewDirectionW, normalW), reflectionOut.environmentIrradiance, distance(vEyePosition.xyz, vPositionW));
          finalRadianceScaled = mix(finalRadianceScaled, finalRadianceScaled * f_cy.a + f_cy.rgb * colorSpecularEnvironmentReflectance, f_glass);
        }
        // sun that falls into the room, where no tree or house keeps it from the window
        f_emit += f_sunIn * clamp(aggShadow * numLights - (numLights - 1.0), 0.0, 1.0);
        f_emit *= 1.0 - clamp(colorSpecularEnvironmentReflectance.g, 0.0, 0.95) * f_glass;
        #endif
        #endif
        #ifdef SPECULARTERM
        // the sun in a far window is a spark, not a searchlight
        finalSpecularScaled = min(finalSpecularScaled, vec3(0.12 + 14.0 * fSunDir.w));
        #endif
        finalDiffuse += surfaceAlbedo * lampLight(vPositionW, normalW) * mix(1.0, f_ao, 0.6);
        finalEmissive += f_emit;`,
    };
  }
}

/** One material for every building mesh; meshes with a \`fwin\` attribute get the window shader. */
export function createFacadeMaterial(scene: Scene, env: Env, sky: Sky): PBRMaterial & { facade: FacadePlugin } {
  const m = new PBRMaterial("facade", scene) as PBRMaterial & { facade: FacadePlugin };
  m.metallic = 0;
  m.roughness = 1;
  m.maxSimultaneousLights = 4;
  m.facade = new FacadePlugin(m, scene, env, sky);
  return m;
}
