import { Packer } from "./bc7";
import { fillArray, type LayerTexture, take } from "./textures";

/** Pixels of a side of what goes to the card in one step, and the last of the smaller copies that such a square still fills in blocks of four. */
const SIDE = 256, LAST = Math.log2(SIDE) - 2;

/** What the steps cost on this thread, in milliseconds. */
export const cost = { steps: 0, sum: 0, most: 0 };

/**
 * The large pictures of a texture that is full of small ones already, while somebody plays: another thread unpacks them, and each `turn` brings one square of 256 x 256 to the
 * card, some tenths of a millisecond. The small ones stay until all the large ones are there.
 */
export async function refine(t: LayerTexture, size: number, rgb: string[], alpha: string[] | undefined, turn: () => Promise<void>): Promise<void> {
  const engine = t.getScene()!.getEngine() as unknown as { _gl: WebGL2RenderingContext; wipeCaches(all?: boolean): void }, gl = engine._gl, packer = location.search.includes("nopack") ? null : Packer.get(gl);
  if (!packer || size <= SIDE) return fillArray(t, size, rgb, { alpha }, turn);
  const worker = new Worker(new URL("./finer.worker.ts", import.meta.url), { type: "module" });
  const open = (urls: string[]) => new Promise<ImageBitmap[][]>((done, fail) => {
    worker.onerror = (e) => fail(new Error(e.message));
    worker.onmessage = (e: MessageEvent<{ parts?: ImageBitmap[][]; error?: string }>) => (e.data.parts ? done(e.data.parts) : fail(new Error(e.data.error)));
    worker.postMessage({ urls: urls.map((u) => new URL(u, document.baseURI).href), size, side: SIDE });
  });
  const store = packer.room(size, rgb.length), per = size / SIDE, up = Math.log2(per);
  engine.wipeCaches(true);
  packer.begin();
  try {
    for (let i = 0; i < rgb.length; i++) {
      const parts = await open(alpha ? [rgb[i], alpha[i]] : [rgb[i]]);
      for (const [n, [c, a]] of parts.entries()) {
        await turn();
        const t0 = performance.now();
        if (n < per * per) packer.piece(store, i, (n % per) * SIDE, Math.floor(n / per) * SIDE, SIDE, 0, 0, LAST, c, a ?? null);
        else packer.piece(store, i, 0, 0, SIDE, up, LAST + 1, Math.log2(size), c, a ?? null);
        engine.wipeCaches(true);
        c.close(); a?.close();
        const ms = performance.now() - t0;
        cost.steps++; cost.sum += ms; cost.most = Math.max(cost.most, ms);
      }
    }
  } catch (e) { gl.deleteTexture(store); throw e; } finally { packer.end(); worker.terminate(); }
  take(t, store, size, rgb.length);
}
