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
import { BINS, EXPOSE, METER, METER_H, METER_W, SORT } from "./meter";
import type { Sky } from "./sky";
import { view as sight } from "./view";
import { keepAlphaUnderGlass, Movers } from "./movers";
import * as glsl from "./postShaders";
import { Fog } from "./fog";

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
  /** what the hour asks for; the light meter on the graphics card adds what is in front of the camera */
  exposure = 1;
  /** frames the light meter has seen */
  readings = 0;
  private grey = 1;
  private ease = 1;
  private jump = true;
  /** Extra stops chosen by the player. */
  bias = 0;
  /** Switches for comparing. */
  /** How much wider than in the evening the eye opens in the shade at noon. A street between towers at one o'clock is 5.3 stops darker than a grey street in the sun: it asks for 13.6 times, a corner that sees more sky for 9. */
  wide = 11;
  readonly on = { ao: true, taa: true, bloom: true, contact: true, sheen: true, fog: true };
  readonly fog: Fog;
  readonly movers: Movers;
  readonly target: RenderTargetTexture;
  private readonly engine: Engine;
  private readonly quad: EffectRenderer;
  private readonly fx: Record<"ao" | "blur" | "sheen" | "light" | "taa" | "down" | "up" | "meter" | "sort" | "expose" | "final", EffectWrapper>;
  /** the scene in 48 x 27 cells, those sorted by brightness, and the exposure of this frame and the last as one pixel each */
  private readonly cells: RenderTargetWrapper;
  private readonly bins: RenderTargetWrapper;
  private readonly exposed: [RenderTargetWrapper, RenderTargetWrapper];
  private rt!: { ao: RenderTargetWrapper; ao2: RenderTargetWrapper; sheen: RenderTargetWrapper; lit: RenderTargetWrapper; hist: [RenderTargetWrapper, RenderTargetWrapper]; bloom: RenderTargetWrapper[] };
  /** the scene as it is drawn, and the picture that is made of it */
  private w = 0;
  private h = 0;
  private W = 0;
  private H = 0;
  private frame = 0;
  /** frames until the average of them is good enough to be shown */
  warm = 24;
  private flip = 0;
  private history = false;
  /** the averaged picture from before a change of resolution, for the first frame after it */
  private carried: RenderTargetWrapper | null = null;
  /** the least share of a new frame while the camera moves */
  private fresh = 0.06;
  private jx = 0;
  private jy = 0;
  private readonly rotProj = new Matrix();
  private readonly invRotProj = new Matrix();
  private readonly prevRotProj = new Matrix();
  private readonly eye = new Vector3();
  private readonly prevEye = new Vector3();
  private readonly sunView = new Vector3();
  private readonly upView = new Vector3();
  private readonly clean = new Matrix();
  private readonly axes = { right: new Vector3(), up: new Vector3(), ahead: new Vector3(), at: this.eye };

  constructor(private readonly scene: Scene, private readonly camera: Camera, private readonly env: Env, private readonly sky: Sky) {
    const engine = (this.engine = scene.getEngine() as Engine);
    scene.imageProcessingConfiguration.applyByPostProcess = true; // materials write linear light, unclipped
    this.quad = new EffectRenderer(engine);
    this.movers = new Movers(scene);
    this.fog = new Fog(engine, env, sky);
    keepAlphaUnderGlass(engine);
    this.target = new RenderTargetTexture("scene", { width: engine.getRenderWidth(true), height: engine.getRenderHeight(true) }, scene, {
      generateMipMaps: false, type: HALF, format: RGBA, samplingMode: LINEAR, generateDepthBuffer: false, samples: 1,
    });
    this.resize();
    camera.outputRenderTarget = this.target;
    const make = (name: string, fragmentShader: string, uniformNames: string[], samplerNames: string[]) => new EffectWrapper({ engine, name, fragmentShader, uniformNames, samplerNames });
    const view = ["proj", "size", "jitter"];
    this.fx = {
      ao: make("ao", glsl.AO, [...view, "sun", "noise", "use"], ["depthMap"]),
      blur: make("aoBlur", glsl.AO_BLUR, [...view, "black"], ["aoMap", "depthMap"]),
      sheen: make("sheen", glsl.SHEEN, [...view, "sheen", "up"], ["sceneMap", "depthMap"]),
      light: make("aoApply", glsl.APPLY, [...view, "sheen", "fogUse", "fogArea", "fogSun", "right", "up", "ahead", "eye"], ["sceneMap", "aoMap", "sheenMap", "fogMap", "shadeMap"]),
      taa: make("taa", glsl.TAA, [...view, "invRotProj", "prevRotProj", "moved", "blend", "settle", "bright", "full"], ["sceneMap", "depthMap", "historyMap", "moverMap", "rawMap"]),
      down: make("glareDown", glsl.DOWN, ["texel", "first"], ["src"]),
      up: make("glareUp", glsl.UP, ["texel", "amount"], ["src", "base"]),
      meter: make("meter", METER, ["cell"], ["sceneMap"]),
      sort: make("sort", SORT, ["cool"], ["cells"]),
      expose: make("expose", EXPOSE, ["rule", "ease", "cool"], ["bins", "last"]),
      final: make("film", glsl.FINAL, ["size", "glare", "seed", "night", "even"], ["sceneMap", "bloomMap", "exposureMap", "cells"]),
    };
    this.cells = engine.createRenderTargetTexture({ width: METER_W, height: METER_H }, { type: HALF, format: RGBA, samplingMode: NEAREST, generateDepthBuffer: false, generateMipMaps: false });
    this.bins = engine.createRenderTargetTexture({ width: BINS, height: 2 }, { type: HALF, format: RGBA, samplingMode: NEAREST, generateDepthBuffer: false, generateMipMaps: false });
    this.exposed = [0, 1].map(() => engine.createRenderTargetTexture({ width: 1, height: 1 }, { type: HALF, format: RGBA, samplingMode: NEAREST, generateDepthBuffer: false, generateMipMaps: false })) as [RenderTargetWrapper, RenderTargetWrapper];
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
    return Object.values(this.fx).every((f) => f.effect.isReady()) && this.fog.ready && this.frame > this.warm;
  }

  /** How much of the picture's width and height the scene is drawn with; the averaging of frames makes up for the rest. */
  set share(s: number) {
    sight.share = s;
    this.resize();
  }

  private resize(): void {
    const e = this.engine, W = e.getRenderWidth(true), H = e.getRenderHeight(true), w = Math.max(1, Math.round(W * sight.share)), h = Math.max(1, Math.round(H * sight.share));
    if (w === this.w && h === this.h && W === this.W && H === this.H) return;
    const grown = !this.rt || W !== this.W || H !== this.H;             // a page that starts out of sight has a canvas of no size
    this.w = w; this.h = h;
    this.W = W; this.H = H;
    this.target.resize({ width: w, height: h });
    this.target.renderTarget!.createDepthStencilTexture(0, false, false, 1, Constants.TEXTUREFORMAT_DEPTH32_FLOAT);
    if (this.rt && !grown) for (const r of [this.rt.ao, this.rt.ao2, this.rt.sheen, this.rt.lit]) r.dispose();
    else if (this.rt) {
      const last = this.rt.hist[1 - this.flip];
      if (this.history && !this.carried) this.carried = last;
      for (const r of [this.rt.ao, this.rt.ao2, this.rt.sheen, this.rt.lit, ...this.rt.hist, ...this.rt.bloom]) if (r !== this.carried) r.dispose();
    }
    const make = (width: number, height: number, type = HALF, samplingMode = LINEAR) =>
      e.createRenderTargetTexture({ width: Math.max(1, Math.floor(width)), height: Math.max(1, Math.floor(height)) }, { type, format: RGBA, samplingMode, generateDepthBuffer: false, generateMipMaps: false });
    this.fog.resize(w, h);
    this.rt = {
      ao: make(Math.ceil(w / 2), h, HALF, NEAREST), ao2: make(w, h, HALF, NEAREST), sheen: make(w, h, HALF, NEAREST), lit: make(w, h), hist: grown ? [make(W, H), make(W, H)] : this.rt.hist,
      bloom: grown ? Array.from({ length: BLOOM_LEVELS }, (_, i) => make(W / 2 ** (i + 1), H / 2 ** (i + 1))) : this.rt.bloom,
    };
  }

  /** Shift the picture by less than a pixel; every frame samples the scene at different spots. */
  private jitter(): void {
    const P = this.camera.getProjectionMatrix(true);
    this.clean.copyFrom(P);
    const i = (this.frame % (this.W * this.H > this.w * this.h * 1.2 ? 32 : 16)) + 1; // a larger picture needs more different spots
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
    if (!color || !depth || !Object.values(fx).every((f) => f.effect.isReady()) || !this.fog.ready) return;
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
      e.setFloat2("noise", this.on.taa ? this.frame % 64 : 0, this.frame & 1);
      e.setFloat2("use", this.on.ao ? 1 : 0, this.on.contact ? 1 : 0);
    });
    this.pass(fx.blur, rt.ao2, (e) => {
      view(e);
      e._bindTexture("aoMap", rt.ao.texture);
      e._bindTexture("depthMap", depth);
      e.setFloat("black", this.frame & 1);
    });
    const { night, wetness: wet } = this.env, shine = this.on.sheen ? Math.max(night, Math.min(1, wet * 3)) : 0, seed = this.on.taa ? this.frame % 64 : 0;
    if (shine > 0) this.pass(fx.sheen, rt.sheen, (e) => {
      view(e);
      const U = this.upView.copyFromFloats(0, 1, 0);
      Vector3.TransformNormalToRef(U, V, U);
      e._bindTexture("sceneMap", color);
      e._bindTexture("depthMap", depth);
      e.setFloat4("sheen", shine, seed, this.exposure, 0);
      e.setFloat3("up", U.x, U.y, U.z);
    });
    // the camera's axes in the world: the rows of its turning
    const m = V.m, axes = this.axes;
    axes.right.copyFromFloats(m[0], m[4], m[8]); axes.up.copyFromFloats(m[1], m[5], m[9]); axes.ahead.copyFromFloats(m[2], m[6], m[10]);
    const foggy = this.on.fog && this.fog.on;
    if (foggy) this.fog.render((f, out, bind) => this.pass(f, out, bind), view, axes, rt.ao2.texture!, seed);
    this.pass(fx.light, rt.lit, (e) => {
      view(e);
      this.fog.bind(e, axes);
      if (!foggy) e.setFloat4("fogUse", 0, 0, 0, 1);
      e._bindTexture("sceneMap", color);
      e._bindTexture("aoMap", rt.ao2.texture);
      e._bindTexture("sheenMap", rt.sheen.texture);
      e.setFloat4("sheen", shine, seed, this.exposure, 0);
    });
    let picture = rt.lit;
    if (this.on.taa) {
      const out = rt.hist[this.flip], old = this.carried ?? rt.hist[1 - this.flip];
      this.movers.upload(this.eye, this.prevEye);
      this.pass(fx.taa, out, (e) => {
        view(e);
        e._bindTexture("sceneMap", rt.lit.texture);
        e._bindTexture("depthMap", depth);
        e._bindTexture("historyMap", old.texture);
        e._bindTexture("rawMap", color);
        e.setTexture("moverMap", this.movers.texture);
        e.setMatrix("invRotProj", this.invRotProj);
        e.setMatrix("prevRotProj", this.prevRotProj);
        e.setFloat3("moved", this.eye.x - this.prevEye.x, this.eye.y - this.prevEye.y, this.eye.z - this.prevEye.z);
        e.setFloat("blend", this.history ? 0.06 : 1);
        e.setFloat("settle", this.fresh);
        e.setFloat("bright", Math.max(1, this.exposure));
        e.setFloat4("full", this.W, this.H, 1 / this.W, 1 / this.H);
      });
      this.carried?.dispose();
      this.carried = null;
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
          e.setFloat("first", i === 0 ? 0.25 - 0.235 * this.env.night : 0);  // by day a glint counts for little, or it flickers; at night lamps may shine
        });
        src = out;
      });
      this.look(rt.bloom[3].texture);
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
    if (!this.on.bloom) this.look(foggy ? rt.lit.texture : color);
    const now = this.exposed[this.frame & 1], last = this.exposed[(this.frame + 1) & 1];
    // the eye takes its time: what lies in the picture is sorted anew every fourth frame
    if (this.jump || !this.readings || (this.frame & 3) === 3) this.pass(fx.sort, this.bins, (e) => {
      e._bindTexture("cells", this.cells.texture);
      e.setFloat("cool", 0.6 * (1 - this.env.night));
    });
    this.pass(fx.expose, now, (e) => {
      e._bindTexture("bins", this.bins.texture);
      e._bindTexture("last", last.texture);
      e.setFloat4("rule", this.exposure, this.grey, 1.9 + (1 - this.env.night) * (1.7 + this.wide * Math.min(1, Math.max(0, (2.4 - this.exposure) / 1.4))), 0.55); // at noon the eye opens wide in the shade, evenings stay evenings
      e.setFloat("cool", 0.6 * (1 - this.env.night));
      e.setFloat("ease", this.jump ? 1 : this.ease);
    });
    this.jump = false;
    this.readings++;
    engine.restoreDefaultFramebuffer();
    this.pass(fx.final, null, (e) => {
      e._bindTexture("sceneMap", picture.texture);
      e._bindTexture("bloomMap", rt.bloom[0].texture);
      e.setFloat4("size", picture.width, picture.height, 1 / picture.width, 1 / picture.height);
      e._bindTexture("exposureMap", now.texture);
      e._bindTexture("cells", this.cells.texture);
      e.setFloat("even", 0.24 - 0.09 * this.env.night);
      e.setFloat("glare", this.on.bloom ? 0.035 + 0.03 * this.env.night : 0);
      e.setFloat("seed", (this.frame % 61) * 0.618);
      e.setFloat("night", this.env.night);
    });
    this.frame++;
  }

  /** The light meter looks at the finished picture, already averaged over 16 pixels: single glints would make it flicker. */
  private look(picture: InternalTexture | null): void {
    this.pass(this.fx.meter, this.cells, (e) => {
      e._bindTexture("sceneMap", picture);
      e.setFloat2("cell", 1 / METER_W, 1 / METER_H);
    });
  }

  update(dt: number): void {
    this.fog.update(dt);
    // light on a level grey surface: sun plus sky, plus what street lights add at night
    const L = this.sky.lightColor, s = Math.max(0, this.sky.lightDir.y) / Math.PI;
    const lum = (0.25 * L.r + 0.6 * L.g + 0.15 * L.b) * s + this.sky.ambientLuminance + 0.011 * this.env.night;
    // eyes adapt, but only partly: evenings stay dimmer than noon
    this.exposure = (1.56 / Math.pow(Math.max(lum, 1e-4), 0.44)) * (1 + 2 * this.env.night) * Math.pow(2, this.bias);
    // ... and to what's in front of them (meter.ts): open up in a shaded street, close down facing a sunlit wall
    this.grey = lum * 0.17;
    this.ease = 1 - Math.exp(-dt * 1.2);
    this.fresh = Math.min(0.4, Math.max(0.08, 1 - Math.exp(-dt * 7)));
    if (dt === 0) this.jump = true;
  }
}
