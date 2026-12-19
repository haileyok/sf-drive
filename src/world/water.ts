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
    super(m, "SfWater", 200, new Defines() as unknown as Record<string, boolean>);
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
        }`,
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: /* glsl */ `
        float wd = distance(vEyePosition.xyz, vPositionW);
        float e = 0.35 + wd * 0.0025;
        float h0 = wH(vPositionW.xz);
        vec2 wg = vec2(wH(vPositionW.xz + vec2(e, 0.0)) - h0, wH(vPositionW.xz + vec2(0.0, e)) - h0) / e;
        normalW = normalize(vec3(-wg.x, 1.0 / mix(0.75, 0.22, smoothstep(300.0, 6000.0, wd)), -wg.y));`,
      CUSTOM_FRAGMENT_UPDATE_METALLICROUGHNESS: "metallicRoughness = vec2(0.0, 0.07 + 0.22 * smoothstep(50.0, 5000.0, distance(vEyePosition.xyz, vPositionW)));",
    };
  }
}

export function createWater(scene: Scene, sky: Sky): PBRMaterial {
  const m = new PBRMaterial("water", scene);
  m.albedoColor = new Color3(0.012, 0.03, 0.032);
  m.metallic = 0;
  m.roughness = 0.1;
  m.indexOfRefraction = 1.33;
  new WaterPlugin(m, sky);
  return m;
}
