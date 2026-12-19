import "@babylonjs/core/PostProcesses/RenderPipeline/postProcessRenderPipelineManagerSceneComponent";
import type { Camera } from "@babylonjs/core/Cameras/camera";
import { ImageProcessingConfiguration } from "@babylonjs/core/Materials/imageProcessingConfiguration";
import { DefaultRenderingPipeline } from "@babylonjs/core/PostProcesses/RenderPipeline/Pipelines/defaultRenderingPipeline";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "./env";
import { LightMeter } from "./meter";
import type { Sky } from "./sky";

/** HDR image chain: exposure that follows the light like an eye, bloom, filmic tone curve. */
export class Post {
  readonly pipeline: DefaultRenderingPipeline;
  exposure = 1;
  /** Extra stops chosen by the player. */
  bias = 0;
  readonly meter: LightMeter;

  constructor(scene: Scene, camera: Camera, private readonly env: Env, private readonly sky: Sky) {
    const p = (this.pipeline = new DefaultRenderingPipeline("post", true, scene, [camera]));
    p.samples = 4;
    p.fxaaEnabled = false;
    p.bloomEnabled = true;
    p.bloomThreshold = 1.1;
    p.bloomWeight = 0.22;
    p.bloomKernel = 72;
    p.bloomScale = 0.5;
    p.imageProcessingEnabled = true;
    const ip = p.imageProcessing;
    ip.exposure = 1.01; // anything but 1, or the shader is built without exposure (see update)
    ip.toneMappingEnabled = true;
    ip.toneMappingType = ImageProcessingConfiguration.TONEMAPPING_ACES;
    ip.contrast = 1.0;
    ip.vignetteEnabled = true;
    ip.vignetteWeight = 1.1;
    ip.vignetteStretch = 0.4;
    ip.vignetteBlendMode = ImageProcessingConfiguration.VIGNETTEMODE_MULTIPLY;
    p.sharpenEnabled = true;
    p.sharpen.edgeAmount = 0.12;
    this.meter = new LightMeter(scene, camera);
    this.update(0);
  }

  update(dt: number): void {
    // light on a level grey surface: sun plus sky, plus what street lights add at night
    const L = this.sky.lightColor, s = Math.max(0, this.sky.lightDir.y) / Math.PI;
    const lum = (0.25 * L.r + 0.6 * L.g + 0.15 * L.b) * s + this.sky.ambientLuminance + 0.011 * this.env.night;
    // eyes adapt, but only partly: evenings stay dimmer than noon
    let target = (1.4 / Math.pow(Math.max(lum, 1e-4), 0.44)) * (1 + 0.6 * this.env.night) * Math.pow(2, this.bias);
    // ... and to what's in front of them: open up in a shaded street, close down facing a sunlit wall
    if (this.meter.value !== null) {
      const local = Math.pow((lum * 0.17) / Math.max(this.meter.value, 1e-5), 0.55);
      target *= Math.min(1.35 + 0.6 * (1 - this.env.night), Math.max(0.72, local));
    }
    this.exposure += (target - this.exposure) * (dt > 0 ? 1 - Math.exp(-dt * 1.2) : 1);
    // The setter tells every material in the scene to rebuild its shader defines (20+ ms a frame here). Only the
    // final pass uses this value and reads it when it draws, so write the field itself.
    (this.pipeline.imageProcessing.imageProcessingConfiguration as unknown as { _exposure: number })._exposure = this.exposure;
  }
}
