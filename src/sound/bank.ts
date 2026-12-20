/** Finished sounds, from one file each occasion (made by pipeline/sound/pack.py): a list, then Ogg Opus pieces, which the browser unpacks beside the page's own work. */

interface Entry { name: string; at: number; size: number; n: number; pre?: number; fc?: number; rpm?: number; v?: number; gain?: number; raw?: 1; cuts?: [number, number][]; [more: string]: unknown }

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

const RATE = 48000;

export class Bank {
  private readonly all = new Map<string, Sample>();
  /** pieces that are no sounds */
  private readonly bytesOf = new Map<string, ArrayBuffer>();
  bytes = 0;

  async load(ctx: BaseAudioContext, url: string): Promise<void> {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const body = await r.arrayBuffer(), long = new DataView(body).getUint32(0, true), list = JSON.parse(new TextDecoder().decode(new Uint8Array(body, 4, long))) as Entry[];
    this.bytes += body.byteLength;
    let next = 0;
    const work = async () => {
      while (next < list.length) {
        const e = list[next++], at = 4 + long + e.at;
        if (e.raw) { this.bytesOf.set(e.name, await new Response(new Blob([new Uint8Array(body, at, e.size)]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer()); continue; }
        const buffer = await ctx.decodeAudioData(body.slice(at, at + e.size)), pre = (e.pre ?? 0) / RATE;
        this.all.set(e.name, { buffer, from: pre, to: e.pre ? pre + e.n / RATE : 0, fc: e.fc ?? 0, rpm: e.rpm ?? 0, v: e.v ?? 0, gain: e.gain ?? 1, cuts: e.cuts ?? [] });
      }
    };
    await Promise.all([work(), work(), work()]);
  }

  raw(name: string): ArrayBuffer { const b = this.bytesOf.get(name); if (!b) throw new Error(`nothing called ${name}`); return b; }
  has(name: string): boolean { return this.all.has(name); }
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
