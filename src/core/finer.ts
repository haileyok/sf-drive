import { Packer } from "./bc7";
import { type Bundle, fillArray, type LayerTexture, take } from "./textures";

/** Pixels of a side of what goes to the card in one step, and the last of the smaller copies that such a square still fills in blocks of four. */
const SIDE = 256, LAST = Math.log2(SIDE) - 2;

/** What the steps cost on this thread, in milliseconds. */
export const cost = { steps: 0, sum: 0, most: 0 };

/** `order`: the texture has its full size already, with small pictures drawn large; these layers get their own ones in place, in this order. `bundle`: where they lie together. */
export interface Finer { order?: number[]; bundle?: Bundle }

/**
 * The large pictures of a texture that is full of small ones already, while somebody plays: another thread unpacks them, and each `turn` brings one square of 256 x 256 to the
 * card, some tenths of a millisecond. The small ones stay until all the large ones are there, unless there is an `order`.
 */
export async function refine(t: LayerTexture, size: number, rgb: string[], alpha: string[] | undefined, turn: () => Promise<void>, { order, bundle }: Finer = {}): Promise<void> {
  const engine = t.getScene()!.getEngine() as unknown as { _gl: WebGL2RenderingContext; wipeCaches(all?: boolean): void }, gl = engine._gl, packer = location.search.includes("nopack") ? null : Packer.get(gl);
  if (!packer || size <= SIDE) return fillArray(t, size, rgb, { alpha, bundle, lenient: !!order }, turn);
  const worker = new Worker(new URL("./finer.worker.ts", import.meta.url), { type: "module" });
  const open = (urls: string[]) => new Promise<ImageBitmap[][]>((done, fail) => {
    worker.onerror = (e) => fail(new Error(e.message));
    worker.onmessage = (e: MessageEvent<{ parts?: ImageBitmap[][]; error?: string }>) => (e.data.parts ? done(e.data.parts) : fail(new Error(e.data.error)));
    worker.postMessage({ urls: urls.map((u) => new URL(u, document.baseURI).href), size, side: SIDE });
  });
  const from = await bundle, own = (u: string) => { const b = from?.(u); return b ? URL.createObjectURL(b) : u; };
  const held = () => (t.getInternalTexture()!._hardwareTexture as unknown as { underlyingResource: WebGLTexture }).underlyingResource;
  const store = order ? held() : packer.room(size, rgb.length), per = size / SIDE, up = Math.log2(per);
  engine.wipeCaches(true);
  packer.begin();
  try {
    const list = order ?? [...rgb.keys()];
    const get = async (i: number) => {
      const urls = (alpha ? [rgb[i], alpha[i]] : [rgb[i]]).map(own), parts = await open(urls);
      for (const u of urls) if (u.startsWith("blob:")) URL.revokeObjectURL(u);
      return parts;
    };
    // while one goes to the card the next one is on its way: over a long line each takes a fifth of a second
    let coming = get(list[0]);
    for (const [k, i] of list.entries()) {
      // where the small one stays in place of one that doesn't come, the others go on
      const parts = await (order ? coming.catch((e) => { console.warn("stays small:", e); return []; }) : coming);
      if (k + 1 < list.length) { coming = get(list[k + 1]); coming.catch(() => {}); }
      for (const [n, [c, a]] of parts.entries()) {
        await turn();
        if (order && held() !== store) return;                              // thrown away, or another one by now
        const t0 = performance.now();
        if (n < per * per) packer.piece(store, i, (n % per) * SIDE, Math.floor(n / per) * SIDE, SIDE, 0, 0, LAST, c, a ?? null);
        else packer.piece(store, i, 0, 0, SIDE, up, LAST + 1, Math.log2(size), c, a ?? null);
        engine.wipeCaches(true);
        c.close(); a?.close();
        const ms = performance.now() - t0;
        cost.steps++; cost.sum += ms; cost.most = Math.max(cost.most, ms);
      }
    }
  } catch (e) { if (!order) gl.deleteTexture(store); throw e; } finally { packer.end(); worker.terminate(); }
  if (!order) take(t, store, size, rgb.length);
}
