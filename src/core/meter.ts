import { EffectRenderer, EffectWrapper } from "@babylonjs/core/Materials/effectRenderer";
import { Constants } from "@babylonjs/core/Engines/constants";
import type { Engine } from "@babylonjs/core/Engines/engine";
import type { RenderTargetWrapper } from "@babylonjs/core/Engines/renderTargetWrapper";
import type { InternalTexture } from "@babylonjs/core/Materials/Textures/internalTexture";
import type { Scene } from "@babylonjs/core/scene";

const W = 48, H = 27;

/** Measures how bright the picture is, like a camera's light meter. Reads back without stalling the GPU. */
export class LightMeter {
  /** Mean luminance of the frame before exposure, weighted to the lower middle; null until the first reading. */
  value: number | null = null;
  readings = 0;
  private readonly rt: RenderTargetWrapper;
  private readonly fx: EffectWrapper;
  private readonly renderer: EffectRenderer;
  private readonly buf = new Float32Array(W * H * 4);
  private readonly sorted: { l: number; w: number }[] = [];
  private busy = false;
  private frame = 0;

  constructor(scene: Scene, private readonly source: () => InternalTexture | null) {
    const engine = scene.getEngine() as Engine;
    this.renderer = new EffectRenderer(engine);
    this.rt = engine.createRenderTargetTexture({ width: W, height: H }, {
      type: Constants.TEXTURETYPE_FLOAT, format: Constants.TEXTUREFORMAT_RGBA, samplingMode: Constants.TEXTURE_NEAREST_SAMPLINGMODE,
      generateDepthBuffer: false, generateMipMaps: false,
    });
    this.fx = new EffectWrapper({
      engine, name: "lightMeter", samplerNames: ["scene"], uniformNames: ["cell"],
      fragmentShader: /* glsl */ `
        varying vec2 vUV; uniform sampler2D scene; uniform vec2 cell;
        void main() {
          float s = 0.0;
          for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
            vec3 c = texture2D(scene, vUV + (vec2(float(i), float(j)) - 1.5) * 0.25 * cell).rgb;
            s += log2(clamp(dot(c, vec3(0.2126, 0.7152, 0.0722)), 1e-5, 64.0));
          }
          gl_FragColor = vec4(s / 16.0);
        }`,
    });
    scene.onAfterRenderObservable.add(() => this.measure(engine));
    for (let i = 0; i < W * H; i++) this.sorted.push({ l: 0, w: 0 });
  }

  private measure(engine: Engine): void {
    if (this.busy || ++this.frame % 4) return;
    const src = this.source();
    if (!src || !this.fx.effect.isReady()) return;
    this.fx.onApplyObservable.clear();
    this.fx.onApplyObservable.addOnce(() => {
      this.fx.effect._bindTexture("scene", src);
      this.fx.effect.setFloat2("cell", 1 / W, 1 / H);
    });
    this.renderer.render(this.fx, this.rt);
    engine.bindFramebuffer(this.rt);
    const gl = engine._gl as WebGL2RenderingContext;
    const read = engine._readPixelsAsync(0, 0, W, H, gl.RGBA, gl.FLOAT, this.buf);
    engine.unBindFramebuffer(this.rt);
    if (!read) return;
    this.busy = true;
    read.then(() => this.reduce(), () => undefined).finally(() => (this.busy = false));
  }

  private reduce(): void {
    let total = 0;
    for (let j = 0, i = 0; j < H; j++)
      for (let k = 0; k < W; k++, i++) {
        const x = (k + 0.5) / W - 0.5, y = (j + 0.5) / H - 0.4; // rows run bottom to top
        const w = Math.exp(-(x * x * 5 + y * y * 9));
        this.sorted[i].l = this.buf[i * 4];
        this.sorted[i].w = w;
        total += w;
      }
    this.sorted.sort((a, b) => a.l - b.l);
    // neither the blackest corners nor lamps, sky and glints should set the exposure
    let at = 0, sum = 0, used = 0;
    for (const { l, w } of this.sorted) {
      const q = at / total;
      at += w;
      if (q < 0.1 || q > 0.85) continue;
      sum += l * w;
      used += w;
    }
    if (!used || !Number.isFinite(sum)) return;
    this.value = 2 ** (sum / used);
    this.readings++;
  }
}
