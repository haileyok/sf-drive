import "@babylonjs/core/PostProcesses/RenderPipeline/postProcessRenderPipelineManagerSceneComponent";
import type { Camera } from "@babylonjs/core/Cameras/camera";
import { ImageProcessingConfiguration } from "@babylonjs/core/Materials/imageProcessingConfiguration";
import { DefaultRenderingPipeline } from "@babylonjs/core/PostProcesses/RenderPipeline/Pipelines/defaultRenderingPipeline";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "./env";
import type { Sky } from "./sky";

/** HDR image chain: exposure that follows the light like an eye, bloom, filmic tone curve. */
export class Post {
  readonly pipeline: DefaultRenderingPipeline;
  exposure = 1;
  /** Extra stops chosen by the player. */
  bias = 0;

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
    ip.toneMappingEnabled = true;
    ip.toneMappingType = ImageProcessingConfiguration.TONEMAPPING_ACES;
    ip.contrast = 1.08;
    ip.vignetteEnabled = true;
    ip.vignetteWeight = 1.1;
    ip.vignetteStretch = 0.4;
    ip.vignetteBlendMode = ImageProcessingConfiguration.VIGNETTEMODE_MULTIPLY;
    p.sharpenEnabled = true;
    p.sharpen.edgeAmount = 0.12;
    this.update(0);
  }

  update(dt: number): void {
    // light on a level grey surface: sun plus sky, plus what street lights add at night
    const L = this.sky.lightColor, s = Math.max(0, this.sky.lightDir.y) / Math.PI;
    const lum = (0.25 * L.r + 0.6 * L.g + 0.15 * L.b) * s + this.sky.ambientLuminance + 0.011 * this.env.night;
    // eyes adapt, but only partly: evenings stay dimmer than noon
    const target = (1.4 / Math.pow(Math.max(lum, 1e-4), 0.44)) * (1 + 0.6 * this.env.night) * Math.pow(2, this.bias);
    this.exposure += (target - this.exposure) * (dt > 0 ? 1 - Math.exp(-dt * 1.2) : 1);
    this.pipeline.imageProcessing.exposure = this.exposure;
  }
}
