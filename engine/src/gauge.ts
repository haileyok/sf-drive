/**
 * What work beside the picture costs this card, so that it can be dealt out in pieces for which no picture comes late: a card may be ten times slower at one thing than at another, so it is
 * measured and not assumed. A kind of work begins small and grows as its price gets known.
 */
interface Slot { set: GPUQuerySet; solve: GPUBuffer; read: GPUBuffer; kind: string; units: number; busy: boolean }
export class Gauge {
  private slots: Slot[] = []; private used: Slot[] = []; private sum = new Map<string, { ms: number; units: number; n: number; most: number; mean: number }>();
  constructor(private readonly d: GPUDevice) {
    if (d.features.has("timestamp-query")) for (let i = 0; i < 14; i++) this.slots.push({ set: d.createQuerySet({ type: "timestamp", count: 2 }), solve: d.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }), read: d.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), kind: "", units: 0, busy: false });
  }
  /** For the pass that does so many units of a kind of work. */
  watch(kind: string, units: number): GPUComputePassDescriptor { const s = this.slots.find((q) => !q.busy); if (!s) return {}; s.busy = true; s.kind = kind; s.units = units; this.used.push(s); return { timestampWrites: { querySet: s.set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } }; }
  /** Closes the commands and sends them. */
  send(e: GPUCommandEncoder) {
    const mine = this.used.splice(0); for (const s of mine) { e.resolveQuerySet(s.set, 0, 2, s.solve, 0); e.copyBufferToBuffer(s.solve, 0, s.read, 0, 16); } this.d.queue.submit([e.finish()]);
    for (const s of mine) void s.read.mapAsync(GPUMapMode.READ).then(() => { const t = new BigInt64Array(s.read.getMappedRange()), ms = Number(t[1] - t[0]) / 1e6; s.read.unmap(); s.busy = false; if (ms < 0 || ms > 60000) return; const a = this.sum.get(s.kind) ?? { ms: 0, units: 0, n: 0, most: 0, mean: 0 }; a.ms = a.ms * 0.85 + ms; a.units = a.units * 0.85 + s.units; a.n++; a.most = Math.max(a.most, ms); a.mean += (ms - a.mean) * Math.max(0.05, 1 / a.n); this.sum.set(s.kind, a); }).catch(() => undefined);
  }
  /** How many units of a kind fit into so many milliseconds; `first` while nothing is known yet. */
  room(kind: string, ms: number, first: number): number { const a = this.sum.get(kind); return a ? Math.min(first * 4 ** Math.min(6, a.n), (ms * a.units) / Math.max(a.ms, a.units * 1e-9, 0.02)) : first; }
  /** units a millisecond, the longest piece so far and what one takes on average, for the reports */
  get rates(): Record<string, [number, number, number]> { return Object.fromEntries([...this.sum].map(([k, a]) => [k, [Math.round(a.units / Math.max(a.ms, 1e-3)), Math.round(a.most * 10) / 10, Math.round(a.mean * 100) / 100]])); }
}

/** What the page itself did in this frame, in milliseconds. */
export const spent: Record<string, number> = {};
export function timed<T>(name: string, f: () => T): T { const t = performance.now(), r = f(); spent[name] = (spent[name] ?? 0) + performance.now() - t; return r; }
