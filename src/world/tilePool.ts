import { receive, type Stage, track, troubles } from "../core/progress";
import type { MeshData } from "../core/sfm";
import { waitFor } from "../core/steady";
import { takePictures, takeTurns } from "../core/turns";
import type { TileRequest } from "./tile.worker";

/** A worker and the number of what it is doing. */
interface Hand { worker: Worker; job: number }
interface Job { q: NewRequest; priority: () => number; done: (m: MeshData[] | null) => void; tries: number }
type NewRequest = TileRequest extends infer R ? (R extends { id: number } ? Omit<R, "id"> : never) : never;

/** Props count their files themselves. */
const STAGE: Record<TileRequest["type"], Stage | null> = { props: null, ground: "streets", sfm: "streets", buildings: "houses", items: "items", grass: "items" };

/** A few workers with a queue; the job with the lowest `priority()` goes first. */
export class TilePool {
  private readonly idle: Hand[] = [];
  /** jobs that are tried again in a moment */
  private later = 0;
  private readonly queue: Job[] = [];
  private readonly waiting = new Map<number, Job>();
  private next = 1;
  /** back from the workers, not handed out yet */
  private readonly back: { done: (m: MeshData[] | null) => void; meshes: MeshData[] | null }[] = [];
  private static readonly all: TilePool[] = [];

  /** Megabytes per frame, as `hand` was last told: many while the loading screen is there. */
  static room = 400;

  /**
   * Once per frame: hands out what has arrived, but not more than `mb` megabytes, or `ms` milliseconds of work, so that no frame stands out. What was
   * handed out before and goes to the card in steps (`inTurns`) comes first.
   */
  static hand(mb: number, ms: number): void {
    TilePool.room = mb;
    const t0 = performance.now();
    let bytes = 0;
    if (!takeTurns(ms, mb > 100 ? mb : undefined)) for (const p of TilePool.all)
      while (p.back.length && bytes < mb * 1e6 && performance.now() - t0 < ms) {
        const { done, meshes } = p.back.shift()!;
        for (const m of meshes ?? []) bytes += m.index.byteLength + (m.packed?.bytes.byteLength ?? 0);
        done(meshes);
      }
    takePictures();
  }
  readonly errors: string[] = [];

  /** `atOnce`: what is done isn't kept for `hand`, for things that are waited for before there are frames; the caller sees to it that no frame gets too much */
  constructor(n = Math.max(2, Math.min(6, (navigator.hardwareConcurrency || 4) - 2)), private readonly atOnce = false) {
    TilePool.all.push(this);
    for (let i = 0; i < n; i++) this.hire(0);
  }

  /** Its workers go; for a pool that was only needed once. */
  close(): void {
    for (const h of this.idle) h.worker.terminate();
    TilePool.all.splice(TilePool.all.indexOf(this), 1);
  }

  /** `tries`: how many workers in a row have failed to start. Their program comes over the network too. */
  private hire(tries: number): void {
    const w: Hand = { worker: new Worker(new URL("./tile.worker.ts", import.meta.url), { type: "module" }), job: 0 };
    let works = false;
    w.worker.onmessage = (e: MessageEvent<{ id: number; meshes?: MeshData[]; error?: string; bytes?: number }>) => {
      works = true;
      const { id, meshes, error, bytes } = e.data, job = this.waiting.get(id);
      if (bytes) receive(bytes);
      this.waiting.delete(id);
      w.job = 0;
      this.idle.push(w);
      if (error && job && job.tries < 1) {                             // the download itself has already tried nine times (steady.ts)
        // the downloads have been tried again already; this is for everything else
        job.tries++;
        console.warn(`once more: ${error}`);
        this.later++;
        setTimeout(() => { this.later--; this.queue.push(job); this.pump(); }, 1500 * job.tries);
      } else {
        if (error) {
          this.errors.push(error);
          troubles.push(error.split("\n")[0]);
          console.error(error);
        }
        if (job && this.atOnce) job.done(meshes ?? null);
        else if (job) this.back.push({ done: job.done, meshes: meshes ?? null });
      }
      this.pump();
    };
    w.worker.onerror = (e) => {
      console.error("tile worker:", e.message ?? "didn't start");
      if (works) return;
      w.worker.terminate();
      const at = this.idle.indexOf(w), job = this.waiting.get(w.job);
      if (at >= 0) this.idle.splice(at, 1);
      if (job) { this.waiting.delete(w.job); this.queue.push(job); }
      if (tries < 8) setTimeout(() => { this.hire(tries + 1); this.pump(); }, waitFor(tries));
      else troubles.push("A part of the program didn't come. Please load the page again.");
    };
    this.idle.push(w);
  }

  get pending(): number {
    return this.queue.length + this.waiting.size + this.back.length + this.later;
  }

  request(q: NewRequest, priority: () => number): Promise<MeshData[] | null> {
    const stage = STAGE[q.type], job = new Promise<MeshData[] | null>((done) => {
      this.queue.push({ q, priority, done, tries: 0 });
      this.pump();
    });
    return stage ? track(stage, job) : job;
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
      this.waiting.set(id, job);
      // a worker resolves relative addresses against its own script, not the page
      const w = this.idle.pop()!;
      w.job = id;
      w.worker.postMessage({ ...job.q, url: new URL(job.q.url, document.baseURI).href, id } as TileRequest);
    }
  }
}
