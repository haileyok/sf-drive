/**
 * Finished sounds, from one file each occasion (made by pipeline/sound/pack.py): a list, then Ogg Opus pieces, which the browser unpacks beside the page's own work.
 * Unpacked they take thirty times the room. So what is long and only heard here and there stays packed until somebody asks for it, and is forgotten once nobody does.
 */

interface Entry { name: string; at: number; size: number; n: number; pre?: number; /** samples a second it is unpacked to, where that isn't the usual rate */ hz?: number; fc?: number; rpm?: number; v?: number; gain?: number; raw?: 1; cuts?: [number, number][]; [more: string]: unknown }

export interface Sample {
  readonly buffer: AudioBuffer;
  /** a loop's two marks in seconds; both 0 if it is none */
  readonly from: number; readonly to: number;
  /** engines: cycles a second as recorded, revs a minute; tyres and wind: the speed they were made for */
  readonly fc: number; readonly rpm: number; readonly v: number;
  /** by how much it was made softer to fit */
  readonly gain: number;
  /** strips of steps: start and length of each piece */
  readonly cuts: [number, number][];
}

const RATE = 48000, KEEP = 12;

export class Bank {
  private readonly all = new Map<string, Sample>();
  /** pieces that are no sounds */
  private readonly bytesOf = new Map<string, ArrayBuffer>();
  /** pieces that sleep: where they lie, when somebody last asked for them, and those on their way */
  private readonly packed = new Map<string, { e: Entry; body: ArrayBuffer; at: number; ctx: BaseAudioContext; used: number }>();
  private readonly coming = new Map<string, Promise<void>>();
  private readonly rates = new Map<number, BaseAudioContext>();
  private line: Promise<void> = Promise.resolve(); private clock = 0; private swept = 0;
  bytes = 0;

  /** `sleeps`: which pieces are only unpacked when they are asked for */
  async load(ctx: BaseAudioContext, url: string, sleeps?: RegExp): Promise<void> {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const body = await r.arrayBuffer(), long = new DataView(body).getUint32(0, true), list = JSON.parse(new TextDecoder().decode(new Uint8Array(body, 4, long))) as Entry[];
    this.bytes += body.byteLength;
    let next = 0;
    const work = async () => {
      while (next < list.length) {
        const e = list[next++], at = 4 + long + e.at;
        if (e.raw) { this.bytesOf.set(e.name, await new Response(new Blob([new Uint8Array(body, at, e.size)]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer()); continue; }
        if (sleeps?.test(e.name)) this.packed.set(e.name, { e, body, at, ctx, used: 0 }); else await this.unpack(ctx, e, body, at);
      }
    };
    await Promise.all([work(), work(), work()]);
  }

  private async unpack(ctx: BaseAudioContext, e: Entry, body: ArrayBuffer, at: number): Promise<void> {
    let by = ctx;
    if (e.hz) this.rates.set(e.hz, (by = this.rates.get(e.hz) ?? new OfflineAudioContext(1, 1, e.hz)));
    const buffer = await by.decodeAudioData(body.slice(at, at + e.size)), pre = (e.pre ?? 0) / RATE;
    this.all.set(e.name, { buffer, from: pre, to: e.pre ? pre + e.n / RATE : 0, fc: e.fc ?? 0, rpm: e.rpm ?? 0, v: e.v ?? 0, gain: e.gain ?? 1, cuts: e.cuts ?? [] });
  }

  /** unpacks a piece that sleeps; null if there is nothing of that name yet */
  wake(name: string): Promise<void> | null {
    const p = this.packed.get(name);
    if (!p) return null;
    p.used = this.clock;
    let c = this.coming.get(name);
    // one after another: ten at once would cost the page a frame
    if (!c) this.coming.set(name, (c = this.line = this.line.then(() => this.unpack(p.ctx, p.e, p.body, p.at)).catch((e) => { this.packed.delete(name); console.warn("no sound:", name, e); }).finally(() => { this.coming.delete(name); })));
    return c;
  }

  /** now and then: what nobody has asked for lately goes back to sleep; whoever still plays it keeps it until they stop */
  sweep(dt: number): void {
    this.clock += dt;
    if (this.clock < this.swept) return;
    this.swept = this.clock + 5;
    for (const [name, p] of this.packed) if (this.clock - p.used > KEEP) this.all.delete(name);
  }

  /** for tests: everything that is on its way has come; megabytes unpacked now */
  async quiet(): Promise<void> { while (this.coming.size) await Promise.all(this.coming.values()); }
  get unpacked(): number { let n = 0; for (const s of this.all.values()) n += s.buffer.length * s.buffer.numberOfChannels * 4; return n / 1e6; }

  raw(name: string): ArrayBuffer { const b = this.bytesOf.get(name); if (!b) throw new Error(`nothing called ${name}`); return b; }
  /** Is it there to be played? If it sleeps it wakes, and is there a moment later. Asking keeps it awake. */
  has(name: string): boolean {
    const p = this.packed.get(name);
    if (p) p.used = this.clock;
    if (this.all.has(name)) return true;
    if (p && !this.coming.has(name)) void this.wake(name);
    return false;
  }
  get(name: string): Sample { const s = this.all.get(name); if (!s) throw new Error(`no sound called ${name}`); return s; }
  /** all whose name begins so, in order of their names */
  row(start: string): Sample[] { return [...this.all.keys()].filter((k) => k.startsWith(start)).sort((a, b) => a.localeCompare(b, "en", { numeric: true })).map((k) => this.all.get(k)!); }
}

/** A loop that isn't started yet. */
export function loop(ctx: BaseAudioContext, s: Sample, to: AudioNode): AudioBufferSourceNode {
  const n = ctx.createBufferSource();
  n.buffer = s.buffer; n.loop = true; n.loopStart = s.from; n.loopEnd = s.to;
  n.connect(to);
  return n;
}
