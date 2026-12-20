import { receive, type Stage, track } from "../core/progress";
import type { MeshData } from "../core/sfm";
import type { TileRequest } from "./tile.worker";

type NewRequest = TileRequest extends infer R ? (R extends { id: number } ? Omit<R, "id"> : never) : never;

const STAGE: Record<TileRequest["type"], Stage> = { ground: "streets", sfm: "streets", buildings: "houses", items: "items", grass: "items" };

/** A few workers with a queue; the job with the lowest `priority()` goes first. */
export class TilePool {
  private readonly idle: Worker[] = [];
  private readonly queue: { q: NewRequest; priority: () => number; done: (m: MeshData[] | null) => void }[] = [];
  private readonly waiting = new Map<number, (m: MeshData[] | null) => void>();
  private next = 1;
  /** back from the workers, not handed out yet */
  private readonly back: { done: (m: MeshData[] | null) => void; meshes: MeshData[] | null }[] = [];
  private static readonly all: TilePool[] = [];

  /** Once per frame: hands out what has arrived, but not more than `mb` megabytes, or `ms` milliseconds of work, so that no frame stands out. */
  static hand(mb: number, ms: number): void {
    const t0 = performance.now();
    let bytes = 0;
    for (const p of TilePool.all)
      while (p.back.length && bytes < mb * 1e6 && performance.now() - t0 < ms) {
        const { done, meshes } = p.back.shift()!;
        for (const m of meshes ?? []) bytes += m.index.byteLength + (m.packed?.bytes.byteLength ?? 0);
        done(meshes);
      }
  }
  readonly errors: string[] = [];

  constructor(n = Math.max(2, Math.min(6, (navigator.hardwareConcurrency || 4) - 2))) {
    TilePool.all.push(this);
    for (let i = 0; i < n; i++) {
      const w = new Worker(new URL("./tile.worker.ts", import.meta.url), { type: "module" });
      w.onmessage = (e: MessageEvent<{ id: number; meshes?: MeshData[]; error?: string; bytes?: number }>) => {
        const { id, meshes, error, bytes } = e.data;
        if (bytes) receive(bytes);
        if (error) {
          this.errors.push(error);
          console.error(error);
        }
        const done = this.waiting.get(id);
        this.waiting.delete(id);
        this.idle.push(w);
        this.pump();
        if (done) this.back.push({ done, meshes: meshes ?? null });
      };
      w.onerror = (e) => console.error("tile worker:", e.message);
      this.idle.push(w);
    }
  }

  get pending(): number {
    return this.queue.length + this.waiting.size + this.back.length;
  }

  request(q: NewRequest, priority: () => number): Promise<MeshData[] | null> {
    return track(STAGE[q.type], new Promise((done) => {
      this.queue.push({ q, priority, done });
      this.pump();
    }));
  }

  private pump(): void {
    while (this.idle.length && this.queue.length) {
      let best = 0, low = Infinity;
      for (let i = 0; i < this.queue.length; i++) {
        const p = this.queue[i].priority();
        if (p < low) { low = p; best = i; }
      }
      const job = this.queue.splice(best, 1)[0];
      if (low === Infinity) { job.done(null); continue; } // no longer wanted
      const id = this.next++;
      this.waiting.set(id, job.done);
      // a worker resolves relative addresses against its own script, not the page
      this.idle.pop()!.postMessage({ ...job.q, url: new URL(job.q.url, document.baseURI).href, id } as TileRequest);
    }
  }
}
