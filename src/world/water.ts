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
            if (k > 0.0) { vec3 q = texture2D(cityLampMap, cityUv(P.xz + to * d)).rgb; c += k * (wall + 0.07 * cityLamp.x * min(lampLux(q), vec3(1.0))); hid += k; }
          }
          // A lamp hangs nine metres over the water. The waves tilt far more along the line of sight than one sees across it, so it is drawn out into one column
          // towards the eye: the sum over all places on that line, each as bright as the share of waves that are tilted just right for it. The ripples only
          // push the line aside and make it a little lighter and darker, there is no threshold that could cut it into flakes.
          if (cityLamp.x > 0.001) {
            vec3 v = P - vEyePosition.xyz; float vl = max(length(v.xz), 0.05), vr = max(-v.y, 0.0) / vl; vec2 vt = v.xz / vl, va = vec2(-vt.y, vt.x);
            vec2 fr = texture2D(wNoise, vec2(dot(P.xz, va) * 0.33, dot(P.xz, vt) * 1.5) + vec2(wTime * 0.05, -wTime * 0.07)).rb - 0.5;
            float side = (dot(R.xz / flat_, va) * 0.10 + fr.y * 0.10) * (1.0 - smoothstep(40.0, 160.0, vl)); vec3 sum = vec3(0.0);
            // the card reads between two points of the map in 256 steps, and the tenth power below makes stripes of them: another few centimetres aside for every pixel and place
            float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
            for (float d = 4.0 * (1.0 + 0.12 * fr.x); d < 90.0; d *= 1.17) {
              float t = (8.0 / d - vr) * 0.5 / 0.17;                                   // the tilt it takes, in units of the waves' usual one
              jit = fract(jit + 0.618034); vec2 u = cityUv(P.xz + (vt + va * side) * d + (jit - 0.5) * 0.12 * (va + vt));
              if (min(u.x, u.y) > 0.0 && max(u.x, u.y) < 1.0) { vec3 q = min(lampLux(texture2D(cityLampMap, u).rgb), vec3(1.0)); float w = dot(q, vec3(0.3333)); w *= w; sum += q * w * w * exp(-t * t) / d; }   // the map holds the pool on the ground, eight metres wide: only its middle is the lamp
            }
            c += (1.0 - 0.5 * hid) * sum * (1.0 + 0.7 * fr.x) * 150.0 * cityLamp.x;
          }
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
