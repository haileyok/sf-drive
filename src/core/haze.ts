import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { Material } from "@babylonjs/core/Materials/material";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { RegisterMaterialPlugin } from "@babylonjs/core/Materials/materialPluginManager";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "./env";
import { SKY_LOOKUP_GLSL, type Sky } from "./sky";
import { CITY_LIGHT_GLSL, CITY_LIGHT_SAMPLERS, CITY_LIGHT_UNIFORMS, bindCityLight } from "../world/cityLight";

/** Materials that call lampLight() and skyVisibility() themselves; all others get them here. */
const OWN_LIGHT = /^(ground|facade)/;

/** Air between the camera and a point: blue-ish distance haze plus the marine layer, coloured by the sky behind it. */
export const HAZE_GLSL = /* glsl */ `
${SKY_LOOKUP_GLSL}
vec3 applyHaze(vec3 col, vec3 cam, vec3 p, sampler2D lut, vec4 light, vec4 air, vec3 glow) {
  vec3 v = p - cam; float dist = length(v); vec3 d = v / max(dist, 1e-3);
  // exponential height layers, integrated along the ray
  float dy = abs(v.y) < 0.01 ? 0.01 : v.y;
  float lo = exp(-max(cam.y, 0.0) / 900.0) * (1.0 - exp(-dy / 900.0)) * 900.0 / dy * dist;
  float ma = exp(-max(cam.y - 20.0, -20.0) / air.z) * (1.0 - exp(clamp(-dy / air.z, -40.0, 40.0))) * air.z / dy * dist;
  vec3 tau = vec3(0.55, 0.8, 1.35) * air.x * lo + air.y * ma;
  vec3 T = exp(-tau);
  vec3 sky = skyLookup(lut, normalize(vec3(d.x, max(d.y, 0.035), d.z)), light.xy);
  vec3 inscatter = sky + glow * 1.1;
  return col * T + inscatter * (1.0 - T);
}`;

class HazeDefines {
  HAZE = false;
  HAZE_LAMPS = false;
}

export class HazePlugin extends MaterialPluginBase {
  private readonly lamps: boolean;

  constructor(material: Material, private readonly env: Env, private readonly sky: Sky) {
    super(material, "Haze", 500, new HazeDefines() as unknown as Record<string, boolean>, false);
    this.lamps = !OWN_LIGHT.test(material.name);
    this._pluginManager._addPlugin(this);
    this._enable(true);
  }
  override prepareDefines(d: MaterialDefines): void {
    (d as unknown as HazeDefines).HAZE = true;
    (d as unknown as HazeDefines).HAZE_LAMPS = this.lamps;
  }
  override getClassName(): string {
    return "HazePlugin";
  }
  override isReadyForSubMesh(): boolean {
    return this.sky.lut.isReady();
  }
  override getSamplers(s: string[]): void {
    s.push("hazeLut");
    if (this.lamps) s.push(...CITY_LIGHT_SAMPLERS);
  }
  override getUniforms() {
    return {
      ubo: [{ name: "hazeLight", size: 4, type: "vec4" }, { name: "hazeAir", size: 4, type: "vec4" }, { name: "hazeGlow", size: 3, type: "vec3" }, ...(this.lamps ? CITY_LIGHT_UNIFORMS.ubo : [])],
      fragment: `uniform vec4 hazeLight; uniform vec4 hazeAir; uniform vec3 hazeGlow; ${this.lamps ? CITY_LIGHT_UNIFORMS.fragment : ""}`,
    };
  }
  override bindForSubMesh(u: UniformBuffer, scene: Scene): void {
    const L = this.sky.lightDir, n = Math.hypot(L.x, L.z) || 1, a = hazeAir(this.env);
    const own = (this._material as unknown as { reflectionTexture?: unknown }).reflectionTexture;
    u.updateFloat4("hazeLight", L.x / n, L.z / n, own && own !== scene.environmentTexture ? 0 : 1, (this._material.metadata as { ownLight?: boolean } | null)?.ownLight ? 1 : 0);
    u.updateFloat4("hazeAir", a[0], a[1], a[2], 0);
    u.updateFloat3("hazeGlow", this.sky.glow.r, this.sky.glow.g, this.sky.glow.b);
    u.setTexture("hazeLut", this.sky.lut);
    if (this.lamps) bindCityLight(u, this.env);
  }
  override getCustomCode(type: string) {
    if (type !== "fragment") return null;
    const lamps: Record<string, string> = this.lamps
      ? {
          CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
            float hz_vis = skyVisibility(vPositionW, normalW);
            #ifdef REFLECTION
            finalIrradiance *= skyFactor(vPositionW, normalW, reflectionOut.environmentIrradiance); finalRadianceScaled *= mix(hz_vis, 1.0, 0.35);
            // polished things mirror the picture of the sky, rough ones the light that really comes from there
            vec4 hz_soft = fieldMirror(vPositionW, normalW, reflect(-viewDirectionW, normalW));
            finalRadianceScaled = mix(finalRadianceScaled, hz_soft.rgb * colorSpecularEnvironmentReflectance * vLightingIntensity.z, hz_soft.a * smoothstep(0.2, 0.55, roughness));
            #ifdef CLEARCOAT
            clearcoatOut.finalClearCoatRadianceScaled *= mix(hz_vis, 1.0, 0.35);
            #endif
            #endif
            // the cube of the sky knows nothing of the lit street: what polished things see of it after dark is as bright as the spot they stand on
            #ifdef REFLECTION
            if (cityLamp.x > 0.001 && hazeLight.z > 0.5) {
              float hz_up = reflect(-viewDirectionW, normalW).y;
              vec3 hz_street = lampLight(vPositionW, vec3(0.0, 1.0, 0.0)) * mix(0.1, 0.3, smoothstep(-0.2, 0.1, hz_up)) * (1.0 - smoothstep(0.1, 0.8, hz_up)) * cityLamp.x * 10.0;
              finalRadianceScaled += hz_street * colorSpecularEnvironmentReflectance;
              #ifdef CLEARCOAT
              clearcoatOut.finalClearCoatRadianceScaled += hz_street * (0.04 + 0.96 * pow(1.0 - clamp(dot(normalW, viewDirectionW), 0.0, 1.0), 5.0));
              #endif
            }
            #endif
            #ifdef SFCROWD
            finalDiffuse += surfaceAlbedo * lampShape(vPositionW, normalW, 0.45) * cwOpen;
            #else
            vec3 hz_lamp = hazeLight.z > 0.5 ? lampLight(vPositionW, normalW) : lampShape(vPositionW, normalW, 0.27); // what has a mirror of its own is a car
            // a landmark has the light of its own lamps in its walls already: from the map it takes only that of the street
            if (hazeLight.w > 0.5 && cityLamp.x > 0.001) hz_lamp *= 1.0 - lampHouses(texture2D(cityLampMap, cityUv(vPositionW.xz + normalW.xz * 2.2)).a).x;
            finalDiffuse += surfaceAlbedo * hz_lamp;
            #endif`,
        }
      : {};
    return {
      ...lamps,
      CUSTOM_FRAGMENT_DEFINITIONS: `uniform sampler2D hazeLut;\n${this.lamps ? CITY_LIGHT_GLSL : ""}\n${HAZE_GLSL}`,
      // Alpha carries the share of light that isn't straight from the sun, for the occlusion pass (post.ts).
      CUSTOM_FRAGMENT_BEFORE_FOG: /* glsl */ `
        vec3 hz_before = finalColor.rgb;
        finalColor.rgb = applyHaze(finalColor.rgb, vEyePosition.xyz, vPositionW, hazeLut, hazeLight, hazeAir, hazeGlow);
        #ifndef ALPHABLEND
        {
          const vec3 L = vec3(0.2126, 0.7152, 0.0722);
          float all = max(dot(hz_before, L), 1e-5), own = dot(finalEmissive, L);
          #ifdef SPECULARTERM
          own += dot(finalSpecularScaled, L);
          #ifdef CLEARCOAT
          own += dot(finalClearCoatScaled, L);
          #endif
          #endif
          own += dot(diffuseBase * surfaceAlbedo, L);
          float through = clamp(all / max(dot(finalColor.rgb, L), 1e-5), 0.0, 1.0);
          finalColor.a = clamp(1.0 - own / all, 0.0, 1.0) * through;
        }
        #endif`,
    };
  }
}

/** Haze density per metre, marine layer density per metre, and its thickness in metres. */
export function hazeAir(env: Env): [number, number, number] {
  return [3.6e-5, 9e-5 * env.fog * env.fog * 40 * env.fog + 1.2e-5 * env.fog, 70 + 90 * env.fog];
}

/** Every PBR material created afterwards in this scene gets the haze. Call before creating any. */
export function installHaze(scene: Scene, env: Env, sky: Sky): void {
  RegisterMaterialPlugin("Haze", (m) => (m.getClassName() === "PBRMaterial" && m.getScene() === scene ? new HazePlugin(m, env, sky) : null));
}
