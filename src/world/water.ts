import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Scene } from "@babylonjs/core/scene";
import type { Sky } from "../core/sky";

class Defines {
  SFWATER = false;
}

class WaterPlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial, private readonly sky: Sky) {
    // after the haze (500), which brings the maps of the lamps and of the open sky into every material
    super(m, "SfWater", 510, new Defines() as unknown as Record<string, boolean>);
    this._enable(true);
  }
  override getClassName() {
    return "SfWaterPlugin";
  }
  override prepareDefines(d: MaterialDefines): void {
    (d as unknown as Defines).SFWATER = true;
  }
  override isReadyForSubMesh() {
    return this.sky.noise.isReady();
  }
  override getSamplers(s: string[]) {
    s.push("wNoise");
  }
  override getUniforms() {
    return { ubo: [{ name: "wTime", size: 1, type: "float" }], fragment: "uniform float wTime;" };
  }
  override bindForSubMesh(u: UniformBuffer) {
    u.updateFloat("wTime", (performance.now() / 1000) % 100000);
    u.setTexture("wNoise", this.sky.noise);
  }
  override getCustomCode(type: string): Record<string, string> {
    if (type === "vertex") return {};
    return {
      CUSTOM_FRAGMENT_DEFINITIONS: /* glsl */ `
        uniform sampler2D wNoise;
        float wH(vec2 p) {
          float t = wTime;
          return texture2D(wNoise, p * 0.021 + vec2(t * 0.011, t * 0.006)).r * 0.9
               + texture2D(wNoise, p * 0.067 - vec2(t * 0.017, -t * 0.012)).r * 0.42
               + texture2D(wNoise, p * 0.23 + vec2(-t * 0.031, t * 0.04)).b * 0.13;
        }
        /** What stands on the shore, seen in the water from P along R; sky: light of the open sky; sun: where it stands. a: how much of the sky it hides there; the lamps come on top of the sky. */
        vec4 wShore(vec3 P, vec3 R, vec3 sky, vec2 sun) {
          float flat_ = max(length(R.xz), 0.05), rise = R.y / flat_, hid = 0.0; vec2 to = R.xz / flat_;
          // near the viewer the field of light knows how bright it is over there; else a wall is lit by half the sky, and a little by the sun if that stands on this side
          vec4 near = fieldMirror(P, vec3(0.0, 1.0, 0.0), vec3(to.x, 0.0, to.y));
          vec3 c = vec3(0.0), wall = mix(0.12 * sky + (0.10 * max(-dot(to, sun), 0.0)) * cityBounce.rgb, 0.34 * near.rgb, near.a);
          vec2 e = cityUv(P.xz + to * 45.0), f = cityUv(P.xz);
          if (cityLamp.w < 0.5 || min(min(e.x, e.y), min(f.x, f.y)) < 0.0 || max(max(e.x, e.y), max(f.x, f.y)) > 1.0) return vec4(0.0);
          for (float d = 2.5; d < 45.0; d *= 1.9) {
            vec4 s = texture2D(citySkyMap, cityUv(P.xz + to * d));
            float up = (s.b > 1.2 ? s.b + 0.7 * s.g : 0.0) - P.y - rise * d, k = (1.0 - hid) * clamp(up / (0.6 + 0.08 * d), 0.0, 1.0);
            if (k > 0.0) { vec3 q = texture2D(cityLampMap, cityUv(P.xz + to * d)).rgb; c += k * (wall + 0.07 * cityLamp.x * q * q); hid += k; }
          }
          // a lamp hangs nine metres over the water; the middle of the pool it throws on the quay says where
          vec2 g = P.xz + to * min(8.0 / max(rise, 0.02), 160.0), u = cityUv(g);
          if (cityLamp.x > 0.001 && min(u.x, u.y) > 0.0 && max(u.x, u.y) < 1.0) { vec3 q = texture2D(cityLampMap, u).rgb; q *= q; float w = dot(q, vec3(0.3333)); c += (1.0 - 0.7 * hid) * mix(q, vec3(w), 0.4) * w * w * 12.0 * cityLamp.x; }
          return vec4(c, hid);
        }`,
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: /* glsl */ `
        float wd = distance(vEyePosition.xyz, vPositionW);
        float e = 0.35 + wd * 0.0025;
        float h0 = wH(vPositionW.xz);
        vec2 wg = vec2(wH(vPositionW.xz + vec2(e, 0.0)) - h0, wH(vPositionW.xz + vec2(0.0, e)) - h0) / e;
        // ripples of a hand's breadth, which break up what the water mirrors; gone at 60 m, or one would see that the picture repeats every two metres
        wg += (1.0 - smoothstep(12.0, 60.0, wd)) * (texture2D(wNoise, vPositionW.xz * 0.53 + vec2(wTime * 0.037, -wTime * 0.029)).rb + texture2D(wNoise, vec2(0.62 * vPositionW.x - 0.47 * vPositionW.z, 0.47 * vPositionW.x + 0.62 * vPositionW.z) - vec2(wTime * 0.044, wTime * 0.021)).gr - 1.0) * 0.30;
        normalW = normalize(vec3(-wg.x, 1.0 / mix(0.75, 0.22, smoothstep(300.0, 6000.0, wd)), -wg.y));
        // The back of a wave would mirror what is under the horizon, a flat brown. In truth one sees the next wave there, and in that the sky again.
        vec3 wv = normalize(vEyePosition.xyz - vPositionW), wr = reflect(-wv, normalW);
        wr.y = abs(wr.y) + 0.05;                       // the sky picture runs into the ground over the last degrees
        normalW = normalize(wv + normalize(wr));`,
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
        #ifdef REFLECTION
        vec4 wShown = wShore(vPositionW, reflect(-viewDirectionW, normalW), reflectionOut.environmentIrradiance, hazeLight.xy);
        // from the sky alone, without the share of the lit street that the haze plugin gives to all that is polished: wShore knows where the lamps are
        finalRadianceScaled = finalRadiance * vLightingIntensity.z * (1.0 - wShown.a) + wShown.rgb * colorSpecularEnvironmentReflectance * vLightingIntensity.z;
        #endif`,
      CUSTOM_FRAGMENT_UPDATE_METALLICROUGHNESS: "metallicRoughness = vec2(0.0, 0.07 + 0.22 * smoothstep(50.0, 5000.0, distance(vEyePosition.xyz, vPositionW)));",
    };
  }
}

export function createWater(scene: Scene, sky: Sky): PBRMaterial {
  const m = new PBRMaterial("water", scene);
  m.albedoColor = new Color3(0.0066, 0.0102, 0.0082);
  m.metallic = 0;
  m.roughness = 0.1;
  m.indexOfRefraction = 1.33;
  new WaterPlugin(m, sky);
  return m;
}
