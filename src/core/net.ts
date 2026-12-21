import { FileToolsOptions } from "@babylonjs/core/Misc/fileTools";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { InternalTexture } from "@babylonjs/core/Materials/Textures/internalTexture";
import type { ITextureCreationOptions } from "@babylonjs/core/Materials/Textures/texture";
import type { Scene } from "@babylonjs/core/scene";
import { steady, waitFor } from "./steady";
import { receive, troubles } from "./progress";
import type { Strips } from "./city.worker";
import type { FirstMaps } from "./firstMaps";
import { Packer } from "./bc7";
import { inTurns, turning, whenIdle } from "./turns";

/** Downloads of the page itself. The workers have their own share (tile.worker.ts). */
export function steadyPage(): void {
  steady(32, (what) => { console.error(what); if (!troubles.includes(what)) troubles.push(what); });
  // what Babylon fetches by itself
  FileToolsOptions.DefaultRetryStrategy = (_url, request, tries) => (tries < 8 && (request.status === 0 || request.status === 429 || request.status >= 500) ? waitFor(tries) : -1);
}

/** Pictures that have come, by address: materials that share one share its copy on the graphics card too, which Babylon finds by the local address. */
const pictures = new Map<string, Promise<string>>();
const LARGE = 4e6;
/** The same pictures, unpacked beside the page's own work: an `<img>` is unpacked at the moment it goes to the graphics card, and stops the frame for that. Each is used once. */
const unpacked = new Map<string, ImageBitmap>();

/** Pictures on the card that wait to be packed (bc7.ts), which leaves a quarter of their size: one after the other, in small steps. */
const waiting: Texture[] = [];
async function pack(t: Texture): Promise<void> {
  if (location.search.includes("nopack") || t.name.includes("lampmap") || waiting.push(t) > 1) return;
  for (const idle = whenIdle(); waiting.length; waiting.shift()) await packed(waiting[0], idle).catch((e) => console.warn("stays unpacked:", e));
}
async function packed(t: Texture, idle: () => Promise<void>): Promise<void> {
  const it = t.getInternalTexture() as (InternalTexture & { packed?: boolean }) | null, engine = t.getScene()?.getEngine() as unknown as Inner | undefined;
  if (!it || !engine || it.packed || !it.isReady || !it.generateMipMaps || it._useSRGBBuffer || it.width % 4 || it.height % 4 || it.width * it.height < 65536) return;
  const p = Packer.get(engine._gl), hold = it._hardwareTexture as unknown as Hold, old = hold.underlyingResource;
  if (!p) return;
  const steps = p.flat(old, it.width, it.height);
  for (;;) {
    await idle();
    if (hold.underlyingResource !== old) return void steps.return(old);     // thrown away; or the picture itself came in place of the small copy, then it is asked for once more
    const { done, value } = steps.next();
    engine.wipeCaches(true);
    if (!done) continue;
    hold.set(value);
    engine._gl.deleteTexture(old);
    it.packed = true;
    it._cachedAnisotropicFilteringLevel = it._cachedWrapU = it._cachedWrapV = null;
    return engine.updateTextureSamplingMode(it.samplingMode, it);
  }
}

async function picture(urls: string[]): Promise<Blob> {
  let why = "";
  for (const url of urls) {
    const r = await fetch(url), type = r.headers.get("content-type") ?? "";
    if (r.ok && !type.startsWith("text/")) return r.blob();        // a page in its place means that there is no such file
    why = `${url}: HTTP ${r.status} ${type}`;
  }
  throw new Error(why);
}

/** So many texels go to the card at once: four megabytes hold up the page for 5 to 14 ms, too long in the middle of a drive. */
const STRIP = 2 ** 17;
function* rowsTo(engine: Pick<Inner, "_gl" | "_bindTextureDirectly">, to: InternalTexture, bits: ImageBitmap): Generator<void, void> {
  const gl = engine._gl, T = gl.TEXTURE_2D, { width: w, height: h } = bits, rows = Math.max(1, Math.floor(STRIP / w));
  for (let y = 0; y < h; y += rows) {
    engine._bindTextureDirectly(T, to, true);
    gl.pixelStorei(gl.UNPACK_SKIP_ROWS, y);
    gl.texSubImage2D(T, 0, 0, y, w, Math.min(rows, h - y), gl.RGBA, gl.UNSIGNED_BYTE, bits);
    gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
    engine._bindTextureDirectly(T, null);
    yield;
  }
}
/** The picture goes to the card strip by strip; then Babylon finds it there under its address. */
function* strips(t: Texture, at: string, bits: ImageBitmap, put: (b: null) => void): Generator<void, void> {
  const engine = t.getScene()!.getEngine() as unknown as { _gl: WebGL2RenderingContext; _bindTextureDirectly(target: number, t: InternalTexture | null, force?: boolean): void }, gl = engine._gl, T = gl.TEXTURE_2D;
  const { width: w, height: h } = bits, it = RawTexture.CreateRGBATexture(null, w, h, t.getScene(), false, t.invertY, t.samplingMode), raw = it.getInternalTexture()!;
  yield;
  yield* rowsTo(engine, raw, bits);
  if (!t.noMipmap) {
    engine._bindTextureDirectly(T, raw, true);
    gl.generateMipmap(T);
    engine._bindTextureDirectly(T, null);
    raw.generateMipMaps = true;
    t.getScene()!.getEngine().updateTextureSamplingMode(t.samplingMode, raw);
  }
  raw.url = at;
  put(null);
  it.dispose(); // t holds it now
}

/**
 * A texture from a picture file. More than one address: the first that is there (a smaller copy, tools/squeeze.py). An `<img>`, which Babylon would use, is asked for once: if the answer is "too many requests", the texture never
 * comes, and whatever needs it is never drawn. Not ready until the picture is there.
 * `small`: a small copy to begin with; `sharper` puts the picture itself in its place.
 */
export function texture(from: string | string[], scene: Scene, options: ITextureCreationOptions = {}, small?: Promise<Blob>): Texture {
  const urls = typeof from === "string" ? [from] : from, url = small ? `small ${urls[0]}` : urls[0], { onLoad, onError, ...rest } = options;
  const t = new Texture(null, scene, rest);
  t.name = urls[0];
  let large = false;
  const local = pictures.get(url) ?? (async () => {
    const b = await (small ?? picture(urls));
    large = b.size > LARGE;
    const at = URL.createObjectURL(b);
    // WebGL doesn't turn a bitmap upside down on its way to the card as it does with an `<img>`, so that is done here. The largest (maps of the whole city) stay as they are.
    const bits = large ? null : await createImageBitmap(b, { premultiplyAlpha: "none", colorSpaceConversion: "none", imageOrientation: rest.invertY === false ? "none" : "flipY" }).catch(() => null);
    if (bits) unpacked.set(at, bits);
    return at;
  })();
  pictures.set(url, local);
  local.then((at) => {
    const bits = unpacked.get(at) ?? null;
    unpacked.delete(at);
    const put = (b: ImageBitmap | null) => t.updateURL(at, b, () => {
      bits?.close();
      if (large) { pictures.delete(url); URL.revokeObjectURL(at); } // the large ones are used once
      if (!small) void pack(t);
      onLoad?.();
    });
    if (turning()) return inTurns(bits && bits.width * bits.height > 2 * STRIP ? strips(t, at, bits, put) : (function* () { put(bits); })(), true);
    put(bits);
  }).catch((e: Error) => { pictures.delete(url); console.error(e.message); onError?.(e.message, e); });
  return t;
}

/**
 * A map of the whole city: 5120 pixels a side and more. The browser unpacks a picture of an `<img>` when it goes to the card, on the page's own thread: one second for
 * the street lights' map, in which nothing moved. So another thread unpacks it, and it goes to the card strip by strip. `had` gets the pixel at 0, 0 of the texture.
 * `first`: a small copy to begin with (tools/squeeze.py; without one the picture itself), and when the picture itself may come: megabytes that the first street need not wait for.
 */
export function cityPicture(urls: string[], scene: Scene, options: ITextureCreationOptions = {}, had?: (corner: Uint8ClampedArray) => void, first?: { small: string; then: Promise<unknown> }): Texture {
  const t = first ? texture(urls[0], scene, options, picture([first.small, ...urls])) : new Texture(null, scene, options);
  t.name = urls[0];
  if (first) void first.then.then(() => fetchCity(t, urls, had, true));
  else fetchCity(t, urls, had, false);
  return t;
}
/** One that a visit begins with out of the file of firstMaps.ts, if it has it: just as large, coarse beyond the box. Once `then` has come, the picture itself takes its place. */
export function beginningCity(urls: string[], first: Promise<FirstMaps | null>, then: Promise<unknown>, scene: Scene, options: ITextureCreationOptions): Texture {
  const t = new Texture(null, scene, options);
  t.name = urls[0];
  void first.then((m) => {
    fetchCity(t, urls, undefined, false, m);
    if (m) void then.then(() => fetchCity(t, urls, undefined, true));
  });
  return t;
}
function fetchCity(t: Texture, urls: string[], had: ((corner: Uint8ClampedArray) => void) | undefined, instead: boolean, first: FirstMaps | null = null): void {
  const scene = t.getScene()!, worker = new Worker(new URL("./city.worker.ts", import.meta.url), { type: "module" });
  const fail = (why: string) => { worker.terminate(); const what = `${urls[0]} didn't come: ${why}`; console.error(what); if (!troubles.includes(what)) troubles.push(what); };
  worker.onerror = (e) => fail(e.message);
  worker.onmessage = (e: MessageEvent<Strips | { error: string }>) => {
    if ("error" in e.data) return fail(e.data.error);
    worker.terminate();
    const { w, h, rows, strips, corner, bytes } = e.data;
    receive(bytes);
    const steps = function* (): Generator<void, void> {
      while (instead && !t.isReady()) yield;                     // the small one is still on its way to the card
      const engine = scene.getEngine() as unknown as Inner, gl = engine._gl, T = gl.TEXTURE_2D, it = RawTexture.CreateRGBATexture(null, w, h, scene, false, t.invertY, t.samplingMode), raw = it.getInternalTexture()!;
      yield;
      for (const [i, s] of strips.entries()) {
        engine._bindTextureDirectly(T, raw, true);
        gl.texSubImage2D(T, 0, 0, i * rows, s.width, s.height, gl.RGBA, gl.UNSIGNED_BYTE, s);
        engine._bindTextureDirectly(T, null);
        s.close();
        yield;
      }
      if (!t.noMipmap) {
        engine._bindTextureDirectly(T, raw, true);
        gl.generateMipmap(T);
        engine._bindTextureDirectly(T, null);
        raw.generateMipMaps = true;
        engine.updateTextureSamplingMode(t.samplingMode, raw);
      }
      if (instead) {
        exchange(engine, t.getInternalTexture()!, raw, w, h);
        it.dispose();                                             // with the small copy
        had?.(corner);
        return void pack(t);
      }
      raw.url = `city ${urls[0]}`;                               // Babylon finds it under this name
      t.updateURL(raw.url, null, () => had?.(corner));
      it.dispose();                                               // t holds it now
    };
    void inTurns(steps(), true);
  };
  worker.postMessage({ urls: urls.map((u) => new URL(u, document.baseURI).href), texels: STRIP, flip: t.invertY, first });
}

/**
 * The picture itself takes the place of the small copy that a texture began with. All textures with this picture share one on the card, and that is what is
 * exchanged: no material learns of it, or Babylon would ask every material of the scene which program it needs.
 */
export async function sharper(t: Texture, from = t.name): Promise<void> {
  const b = await picture([from]);
  while (t.getScene() && !t.isReady()) await new Promise((r) => setTimeout(r, 50)); // the small one is still on its way to the card
  const it = t.getInternalTexture();
  if (!it || !t.getScene()) return;
  const bits = await createImageBitmap(b, { premultiplyAlpha: "none", colorSpaceConversion: "none", imageOrientation: it.invertY ? "flipY" : "none" });
  const steps = larger(t, it, bits);
  if (turning()) await inTurns(steps, true);
  else while (!steps.next().done);
  bits.close();
  void pack(t);
}
type Inner = { _gl: WebGL2RenderingContext; _bindTextureDirectly(target: number, t: InternalTexture | null, forUse?: boolean, force?: boolean): void; wipeCaches(all?: boolean): void; updateTextureSamplingMode(mode: number, t: InternalTexture): void };
type Hold = { underlyingResource: WebGLTexture; set(t: WebGLTexture): void };
function* larger(t: Texture, it: InternalTexture, bits: ImageBitmap): Generator<void, void> {
  const engine = t.getScene()!.getEngine() as unknown as Inner, gl = engine._gl, T = gl.TEXTURE_2D, { width: w, height: h } = bits;
  const fresh = RawTexture.CreateRGBATexture(null, w, h, t.getScene(), false, it.invertY, t.samplingMode), raw = fresh.getInternalTexture()!;
  yield;
  yield* rowsTo(engine, raw, bits);
  if (it.generateMipMaps) {
    engine._bindTextureDirectly(T, raw, true);
    gl.generateMipmap(T);
    engine._bindTextureDirectly(T, null);
  }
  exchange(engine, it, raw, w, h);
  fresh.dispose();                                       // with the small copy
}
/** Other numbers for a texture that is on the card, a megabyte a turn: they are so much like the old ones that nobody sees where the new ones begin. */
export function renew(scene: Scene, it: InternalTexture, level: number, w: number, h: number, format: number, type: number, texel: number, data: Uint16Array): Promise<void> {
  const engine = scene.getEngine() as unknown as Inner & { _unpackFlipY(on: boolean): void }, gl = engine._gl, T = gl.TEXTURE_2D, rows = Math.max(1, Math.floor(2 ** 20 / (w * texel * 2)));
  return inTurns((function* () {
    for (let y = 0; y < h; y += rows) {
      const n = Math.min(rows, h - y);
      engine._unpackFlipY(false);
      engine._bindTextureDirectly(T, it, true, true);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texSubImage2D(T, level, 0, y, w, n, format, type, data.subarray(y * w * texel, (y + n) * w * texel));
      engine._bindTextureDirectly(T, null);
      yield;
    }
  })(), true);
}
/** What `raw` has on the card goes to `it`, of which all the materials know, and the other way round. */
function exchange(engine: Inner, it: InternalTexture, raw: InternalTexture, w: number, h: number): void {
  const a = it._hardwareTexture as unknown as Hold, c = raw._hardwareTexture as unknown as Hold, old = a.underlyingResource;
  a.set(c.underlyingResource);
  c.set(old);
  it.width = it.baseWidth = w;
  it.height = it.baseHeight = h;
  (it as InternalTexture & { packed?: boolean }).packed = false;       // the small copy may have been
  it._cachedAnisotropicFilteringLevel = it._cachedWrapU = it._cachedWrapV = null;
  engine.wipeCaches(true);
  engine.updateTextureSamplingMode(it.samplingMode, it);
}
