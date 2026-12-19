import { Constants } from "@babylonjs/core/Engines/constants";
import type { Engine } from "@babylonjs/core/Engines/engine";
import type { RenderTargetWrapper } from "@babylonjs/core/Engines/renderTargetWrapper";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { EffectRenderer, EffectWrapper } from "@babylonjs/core/Materials/effectRenderer";
import type { InternalTexture } from "@babylonjs/core/Materials/Textures/internalTexture";
import { RenderTargetTexture } from "@babylonjs/core/Materials/Textures/renderTargetTexture";
import { Matrix, Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Camera } from "@babylonjs/core/Cameras/camera";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "./env";
import { LightMeter } from "./meter";
import type { Sky } from "./sky";
import * as glsl from "./postShaders";

const HALF = Constants.TEXTURETYPE_HALF_FLOAT, RGBA = Constants.TEXTUREFORMAT_RGBA;
const LINEAR = Constants.TEXTURE_BILINEAR_SAMPLINGMODE, NEAREST = Constants.TEXTURE_NEAREST_SAMPLINGMODE;
const BLOOM_LEVELS = 6;

/** Low-discrepancy points: the camera moves by a fraction of a pixel each frame and the frames are averaged. */
function halton(i: number, b: number): number {
  let f = 1, r = 0;
  for (; i > 0; i = Math.floor(i / b)) { f /= b; r += f * (i % b); }
  return r;
}

/**
 * From the lit scene to the picture, all in linear light until the last pass:
 *   ambient occlusion and contact shadows from the depth buffer -> temporal anti-aliasing -> glare -> exposure and film curve.
 * Opaque materials leave the share of ambient light in alpha (haze.ts), so occlusion darkens only what it should.
 */
export class Post {
  exposure = 1;
  /** Extra stops chosen by the player. */
  bias = 0;
  /** Switches for comparing. */
  readonly on = { ao: true, taa: true, bloom: true, contact: true };
  readonly meter: LightMeter;
  readonly target: RenderTargetTexture;
  private readonly engine: Engine;
  private readonly quad: EffectRenderer;
  private readonly fx: Record<"ao" | "blur" | "light" | "taa" | "down" | "up" | "final", EffectWrapper>;
  private rt!: { ao: RenderTargetWrapper; ao2: RenderTargetWrapper; lit: RenderTargetWrapper; hist: [RenderTargetWrapper, RenderTargetWrapper]; bloom: RenderTargetWrapper[] };
  private w = 0;
  private h = 0;
  private frame = 0;
  private flip = 0;
  private history = false;
  private jx = 0;
  private jy = 0;
  private readonly rotProj = new Matrix();
  private readonly invRotProj = new Matrix();
  private readonly prevRotProj = new Matrix();
  private readonly eye = new Vector3();
  private readonly prevEye = new Vector3();
  private readonly sunView = new Vector3();
  private readonly clean = new Matrix();

  constructor(private readonly scene: Scene, private readonly camera: Camera, private readonly env: Env, private readonly sky: Sky) {
    const engine = (this.engine = scene.getEngine() as Engine);
    scene.imageProcessingConfiguration.applyByPostProcess = true; // materials write linear light, unclipped
    this.quad = new EffectRenderer(engine);
    this.target = new RenderTargetTexture("scene", { width: engine.getRenderWidth(true), height: engine.getRenderHeight(true) }, scene, {
      generateMipMaps: false, type: HALF, format: RGBA, samplingMode: LINEAR, generateDepthBuffer: false, samples: 1,
    });
    this.resize();
    camera.outputRenderTarget = this.target;
    const make = (name: string, fragmentShader: string, uniformNames: string[], samplerNames: string[]) => new EffectWrapper({ engine, name, fragmentShader, uniformNames, samplerNames });
    const view = ["proj", "size", "jitter"];
    this.fx = {
      ao: make("ao", glsl.AO, [...view, "sun", "noise", "use"], ["depthMap"]),
      blur: make("aoBlur", glsl.AO_BLUR, [...view], ["aoMap", "depthMap"]),
      light: make("aoApply", glsl.APPLY, [], ["sceneMap", "aoMap"]),
      taa: make("taa", glsl.TAA, [...view, "invRotProj", "prevRotProj", "moved", "blend"], ["sceneMap", "depthMap", "historyMap"]),
      down: make("glareDown", glsl.DOWN, ["texel", "first"], ["src"]),
      up: make("glareUp", glsl.UP, ["texel", "amount"], ["src", "base"]),
      final: make("film", glsl.FINAL, ["size", "exposure", "glare", "seed", "night"], ["sceneMap", "bloomMap"]),
    };
    this.meter = new LightMeter(scene, () => this.target.getInternalTexture());
    engine.onResizeObservable.add(() => this.resize());
    // not earlier: the cascaded shadows recompute the camera's projection, which would undo the shift
    scene.onBeforeDrawPhaseObservable.add(() => { if (scene.activeCamera === camera) this.jitter(); });
    scene.onAfterRenderObservable.add(() => this.render());
    this.update(0);
  }

  /** Forget the previous frames after a jump. */
  reset(): void {
    this.history = false;
  }

  get ready(): boolean {
    return Object.values(this.fx).every((f) => f.effect.isReady()) && this.frame > 24;
  }

  private resize(): void {
    const e = this.engine, w = e.getRenderWidth(true), h = e.getRenderHeight(true);
    if (w === this.w && h === this.h) return;
    this.w = w;
    this.h = h;
    this.target.resize({ width: w, height: h });
    this.target.renderTarget!.createDepthStencilTexture(0, false, false, 1, Constants.TEXTUREFORMAT_DEPTH32_FLOAT);
    if (this.rt) for (const r of [this.rt.ao, this.rt.ao2, this.rt.lit, ...this.rt.hist, ...this.rt.bloom]) r.dispose();
    const make = (width: number, height: number, type = HALF, samplingMode = LINEAR) =>
      e.createRenderTargetTexture({ width: Math.max(1, Math.floor(width)), height: Math.max(1, Math.floor(height)) }, { type, format: RGBA, samplingMode, generateDepthBuffer: false, generateMipMaps: false });
    this.rt = {
      ao: make(w, h, HALF, NEAREST), ao2: make(w, h, HALF, NEAREST), lit: make(w, h), hist: [make(w, h), make(w, h)],
      bloom: Array.from({ length: BLOOM_LEVELS }, (_, i) => make(w / 2 ** (i + 1), h / 2 ** (i + 1))),
    };
    this.history = false;
  }

  /** Shift the picture by less than a pixel; every frame samples the scene at different spots. */
  private jitter(): void {
    const P = this.camera.getProjectionMatrix(true);
    this.clean.copyFrom(P);
    const i = (this.frame % 16) + 1;
    this.jx = this.on.taa ? (2 * (halton(i, 2) - 0.5)) / this.w : 0;
    this.jy = this.on.taa ? (2 * (halton(i, 3) - 0.5)) / this.h : 0;
    P.setRowFromFloats(2, this.jx, this.jy, P.m[10], P.m[11]);
    this.scene.setTransformMatrix(this.camera.getViewMatrix(), P);
  }

  private pass(fx: EffectWrapper, out: RenderTargetWrapper | null, bind: (e: Effect) => void): void {
    fx.onApplyObservable.clear();
    fx.onApplyObservable.addOnce(() => {
      fx.effect.setFloat2("scale", 1, 1);
      bind(fx.effect);
    });
    this.quad.render(fx, out);
  }

  private render(): void {
    const { fx, rt, engine } = this;
    const color = this.target.getInternalTexture(), depth = this.target.renderTarget?.depthStencilTexture as InternalTexture | undefined;
    if (!color || !depth || !Object.values(fx).every((f) => f.effect.isReady())) return;
    const P = this.clean.m;
    // camera without its position: distances stay small and exact far from the origin
    const V = this.camera.getViewMatrix().clone();
    V.setTranslationFromFloats(0, 0, 0);
    V.multiplyToRef(this.clean, this.rotProj);
    this.rotProj.invertToRef(this.invRotProj);
    this.eye.copyFrom(this.camera.globalPosition);
    Vector3.TransformNormalToRef(this.sky.lightDir, V, this.sunView);
    const view = (e: Effect) => {
      e.setFloat4("proj", P[0], P[5], P[10], P[14]);
      e.setFloat4("size", this.w, this.h, 1 / this.w, 1 / this.h);
      e.setFloat2("jitter", this.jx, this.jy);
    };
    this.pass(fx.ao, rt.ao, (e) => {
      view(e);
      e._bindTexture("depthMap", depth);
      e.setFloat4("sun", this.sunView.x, this.sunView.y, this.sunView.z, this.sky.lightDir.y > 0 ? 1 : 0);
      e.setFloat2("noise", this.on.taa ? this.frame % 64 : 0, 0);
      e.setFloat2("use", this.on.ao ? 1 : 0, this.on.contact ? 1 : 0);
    });
    this.pass(fx.blur, rt.ao2, (e) => {
      view(e);
      e._bindTexture("aoMap", rt.ao.texture);
      e._bindTexture("depthMap", depth);
    });
    this.pass(fx.light, rt.lit, (e) => {
      e._bindTexture("sceneMap", color);
      e._bindTexture("aoMap", rt.ao2.texture);
    });
    let picture = rt.lit;
    if (this.on.taa) {
      const out = rt.hist[this.flip], old = rt.hist[1 - this.flip];
      this.pass(fx.taa, out, (e) => {
        view(e);
        e._bindTexture("sceneMap", rt.lit.texture);
        e._bindTexture("depthMap", depth);
        e._bindTexture("historyMap", old.texture);
        e.setMatrix("invRotProj", this.invRotProj);
        e.setMatrix("prevRotProj", this.prevRotProj);
        e.setFloat3("moved", this.eye.x - this.prevEye.x, this.eye.y - this.prevEye.y, this.eye.z - this.prevEye.z);
        e.setFloat("blend", this.history ? 0.06 : 1);
      });
      picture = out;
      this.flip = 1 - this.flip;
      this.history = true;
    }
    this.prevRotProj.copyFrom(this.rotProj);
    this.prevEye.copyFrom(this.eye);
    if (this.on.bloom) {
      let src = picture;
      rt.bloom.forEach((out, i) => {
        this.pass(fx.down, out, (e) => {
          e._bindTexture("src", src.texture);
          e.setFloat2("texel", 1 / src.width, 1 / src.height);
          e.setFloat("first", i === 0 ? 1 : 0);
        });
        src = out;
      });
      // add each blurred level to the next finer one, in place through blending
      for (let i = BLOOM_LEVELS - 1; i > 0; i--) {
        const from = rt.bloom[i], to = rt.bloom[i - 1];
        engine.setAlphaMode(Constants.ALPHA_ADD);
        this.pass(fx.up, to, (e) => {
          e._bindTexture("src", from.texture);
          e.setFloat2("texel", 1 / from.width, 1 / from.height);
          e.setFloat("amount", 0.85);
        });
        engine.setAlphaMode(Constants.ALPHA_DISABLE);
      }
    }
    engine.restoreDefaultFramebuffer();
    this.pass(fx.final, null, (e) => {
      e._bindTexture("sceneMap", picture.texture);
      e._bindTexture("bloomMap", rt.bloom[0].texture);
      e.setFloat4("size", this.w, this.h, 1 / this.w, 1 / this.h);
      e.setFloat("exposure", this.exposure);
      e.setFloat("glare", this.on.bloom ? 0.035 + 0.03 * this.env.night : 0);
      e.setFloat("seed", (this.frame % 61) * 0.618);
      e.setFloat("night", this.env.night);
    });
    this.frame++;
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
      target *= Math.min(1.35 + 0.6 * (1 - this.env.night), Math.max(0.55, local));
    }
    this.exposure += (target - this.exposure) * (dt > 0 ? 1 - Math.exp(-dt * 1.2) : 1);
  }
}
