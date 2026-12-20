import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { Scene } from "@babylonjs/core/scene";

/**
 * Street names. San Francisco's signs are white with black capitals, the block's first number small at the end. About 35 different ones
 * are in sight at a time, so they're drawn when needed into a picture with 64 places; the place not used for longest is given away.
 */
const W = 512, H = 128, COLS = 4, ROWS = 16;

export class BladeText {
  readonly texture: RawTexture;
  /** one sign, drawn by the processor: only new signs go to the graphics card, not all 64 */
  private readonly pen = new OffscreenCanvas(W, H).getContext("2d", { willReadFrequently: true })!;
  private readonly places = new Map<string, { at: number; used: number }>();
  private readonly ready: Promise<unknown>;
  private font = "sans-serif";
  private clock = 0;
  /** places whose sign has yet to be drawn */
  private readonly fresh = new Map<number, string>();

  constructor(scene: Scene) {
    this.texture = RawTexture.CreateRGBATexture(new Uint8Array(W * COLS * H * ROWS * 4), W * COLS, H * ROWS, scene, true, false, Texture.TRILINEAR_SAMPLINGMODE);
    this.texture.name = "street names";
    this.texture.wrapU = this.texture.wrapV = Texture.CLAMP_ADDRESSMODE;
    this.texture.anisotropicFilteringLevel = 16;
    const f = new FontFace("Street", "url(assets/fonts/overpass-700.woff2)");
    this.ready = f.load().then(
      (x) => {
        document.fonts.add(x);
        this.font = "Street";
        for (const [k, p] of this.places) this.fresh.set(p.at, k);
        this.flush();
      },
      (e) => console.error("street sign font:", e),
    );
  }

  get settled(): Promise<unknown> {
    return this.ready;
  }

  /** Length of a blade in metres: the city uses 24 to 36 inches on posts, longer ones on signal poles. */
  static length(text: string, big: boolean): number {
    const n = text.length + 2.5;
    return big ? Math.min(1.83, Math.max(1.07, n * 0.118)) : Math.min(0.92, Math.max(0.61, n * 0.075));
  }

  /** Rectangle of a sign's face in the picture: corner and size. */
  rect(text: string, block: number, big: boolean, out: Float32Array, o: number): void {
    const key = `${text}|${block}|${big ? 1 : 0}`;
    let p = this.places.get(key);
    if (!p) {
      let at = this.places.size;
      if (at >= COLS * ROWS) {
        const [old, q] = [...this.places].reduce((a, b) => (b[1].used < a[1].used ? b : a));
        this.places.delete(old);
        at = q.at;
      }
      this.places.set(key, (p = { at, used: 0 }));
      this.fresh.set(at, key);
    }
    p.used = ++this.clock;
    // half a pixel in, so that neighbours don't show at the rim
    out[o] = ((p.at % COLS) * W + 1) / (W * COLS); out[o + 1] = (Math.floor(p.at / COLS) * H + 1) / (H * ROWS);   // the models have v = 0 at the top
    out[o + 2] = (W - 2) / (W * COLS); out[o + 3] = (H - 2) / (H * ROWS);
  }

  /** Sends new signs to the GPU, at most so many. */
  flush(most = 64): void {
    let left = Math.min(most, this.fresh.size);
    const t = this.texture.getInternalTexture(), engine = this.texture.getScene()!.getEngine() as unknown as { updateTextureData(...a: unknown[]): void };
    if (!left || !t) return;
    for (const [at, key] of this.fresh) {
      this.fresh.delete(at);
      this.draw(key);
      engine.updateTextureData(t, new Uint8Array(this.pen.getImageData(0, 0, W, H).data.buffer), (at % COLS) * W, Math.floor(at / COLS) * H, W, H, 0, 0, --left === 0);
      if (!left) break;
    }
  }

  private draw(key: string): void {
    const [text, block, big] = key.split("|"), g = this.pen;
    const metres = BladeText.length(text, big === "1"), tall = big === "1" ? 0.3 : 0.2, sx = (W / metres) * (tall / H); // letters keep their shape on a stretched face
    g.save();
    g.fillStyle = "#e9e9e4"; g.fillRect(0, 0, W, H);
    g.strokeStyle = "#16181a"; g.lineWidth = 3; g.strokeRect(6, 6, W - 12, H - 12);
    g.scale(sx, 1);
    const room = W / sx, num = block !== "0" ? block : "";
    g.fillStyle = "#101214"; g.textBaseline = "alphabetic";
    g.font = `700 34px ${this.font}`;
    const nw = num ? g.measureText(num).width * 0.86 + 14 : 0;
    g.font = `700 92px ${this.font}`;
    const free = room - 36 - nw, w = g.measureText(text).width, k = Math.min(0.84, free / w);
    g.save(); g.translate(18 + (free - w * k) / 2, 97); g.scale(k, 1); g.fillText(text, 0, 0); g.restore();
    if (num) { g.font = `700 34px ${this.font}`; g.save(); g.translate(room - 18 - nw + 14, 97); g.scale(0.86, 1); g.fillText(num, 0, 0); g.restore(); }
    g.restore();
  }
}

class Defines {
  SFBLADE = false;
}

/** Puts the names on the faces: instance attribute `sign` = rectangle in the picture. */
export class BladePlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial, private readonly text: BladeText) {
    super(m, "SfBlade", 205, new Defines() as unknown as Record<string, boolean>, false);
    this._pluginManager._addPlugin(this);
    this._enable(true);
  }
  override getClassName() {
    return "SfBladePlugin";
  }
  override prepareDefines(d: MaterialDefines): void {
    (d as unknown as Defines).SFBLADE = true;
  }
  override isReadyForSubMesh() {
    return this.text.texture.isReady();
  }
  override getSamplers(s: string[]) {
    s.push("signMap");
  }
  override getAttributes(a: string[]) {
    a.push("sign", "uv");
  }
  override bindForSubMesh(u: UniformBuffer) {
    u.setTexture("signMap", this.text.texture);
  }
  override getCustomCode(type: string): Record<string, string> {
    return type === "vertex"
      ? { CUSTOM_VERTEX_DEFINITIONS: "attribute vec4 sign; varying vec2 vSign;\n#ifndef UV1\nattribute vec2 uv;\n#endif", CUSTOM_VERTEX_MAIN_END: "vSign = sign.xy + uv * sign.zw;" }
      : { CUSTOM_FRAGMENT_DEFINITIONS: "uniform sampler2D signMap; varying vec2 vSign;", CUSTOM_FRAGMENT_UPDATE_ALBEDO: "surfaceAlbedo *= pow(texture2D(signMap, vSign, -0.6).rgb, vec3(2.2)) * 0.95;" };
  }
}
