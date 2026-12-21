/**
 * What stands beside the lines people walk on, from data/walks/{tile}.bin (pipeline/walk_things.py): poles, bins, tables, trunks. Nobody walks through them, and nobody stops in one.
 * No Babylon here: it runs in the worker and in Node.
 */
const TILE = 256;
/** Half a body with a little air, across the way and along it; and how near a shoulder really comes. */
const BODY = 0.27, SHOULDER = 0.21;

export class Things {
  /** for each edge: from, to along it, from, to across it, in metres, by where they begin; and the longest of them */
  private readonly at = new Map<number, number[]>();
  private readonly long = new Map<number, number>();
  private readonly tiles = new Map<number, Promise<void>>();

  /** `points` says to which walks.bin a file has to belong; `get` fetches the file of a tile. */
  constructor(private readonly points: number, private readonly get: (tile: string) => Promise<ArrayBuffer | null>) {}

  /** Sees to it that the tiles around a place are there. */
  around(x: number, z: number, r: number): Promise<unknown> {
    const all: Promise<void>[] = [];
    for (let j = Math.floor((z - r) / TILE); j <= Math.floor((z + r) / TILE); j++) for (let i = Math.floor((x - r) / TILE); i <= Math.floor((x + r) / TILE); i++) {
      const k = (i + 512) * 1024 + j + 512;
      let t = this.tiles.get(k);
      if (!t) this.tiles.set(k, (t = this.get(`${i}_${j}`).then((b) => { if (b) this.add(b); }, () => {})));
      all.push(t);
    }
    return Promise.all(all);
  }

  private add(b: ArrayBuffer): void {
    const v = new DataView(b), n = b.byteLength >= 8 ? v.getUint32(4, true) : 0;
    if (!n || v.getUint32(0, true) !== this.points) return;             // it belongs to other lines
    for (let i = 0, o = 8; i < n; i++, o += 16) {
      const e = v.getUint32(o, true), s0 = v.getFloat32(o + 4, true), s1 = v.getFloat32(o + 8, true), l = this.at.get(e) ?? this.at.set(e, []).get(e)!;
      let k = l.length;
      while (k > 0 && l[k - 4] > s0) k -= 4;
      l.splice(k, 0, s0, s1, v.getInt16(o + 12, true) / 100, v.getInt16(o + 14, true) / 100);
      this.long.set(e, Math.max(this.long.get(e) ?? 0, s1 - s0));
    }
  }

  /** what is in the way between two places along an edge: from, to across it; how far the first of them is */
  private readonly way: number[] = [];
  private first = 0;
  private find(e: number, s: number, dir: number, back: number, ahead: number, wide: number): number[] {
    const w = this.way, l = this.at.get(e);
    w.length = 0; this.first = 1e9;
    if (!l) return w;
    const a = (dir > 0 ? s - back : s - ahead) - BODY, b = (dir > 0 ? s + ahead : s + back) + BODY, from = a - this.long.get(e)!;
    let k = 0, h = l.length / 4;
    while (k < h) { const m = (k + h) >> 1; if (l[m * 4] < from) k = m + 1; else h = m; }
    for (let i = k * 4; i < l.length && l[i] < b; i += 4) if (l[i + 1] > a) { w.push(l[i + 2] - wide, l[i + 3] + wide); this.first = Math.min(this.first, dir > 0 ? l[i] - s : s - l[i + 1]); }
    return w;
  }

  /** Does something stand here? `air`: so much more room */
  taken(e: number, s: number, dir: number, back: number, ahead: number, off: number, air = 0): boolean {
    const w = this.find(e, s, dir, back, ahead, BODY + air);
    for (let i = 0; i < w.length; i += 2) if (off > w[i] && off < w[i + 1]) return true;
    return false;
  }

  /** The place across the way nearest to `off` where nothing stands, between -lo and hi; `off` itself where there is none. */
  free(e: number, s: number, dir: number, back: number, ahead: number, off: number, lo: number, hi: number): number {
    const w = this.find(e, s, dir, back, ahead, BODY);
    return this.gap(w, off, lo, hi) ?? off;
  }
  private gap(w: number[], off: number, lo: number, hi: number): number | null {
    let best = 1e9, at: number | null = null;
    const ok = (y: number) => { if (y < -lo - 1e-6 || y > hi + 1e-6 || Math.abs(y - off) >= best) return; for (let i = 0; i < w.length; i += 2) if (y > w[i] + 1e-6 && y < w[i + 1] - 1e-6) return; best = Math.abs(y - off); at = y; };
    ok(off);
    if (at === null) for (let i = 0; i < w.length; i++) ok(w[i]);
    return at;
  }

  /**
   * One step of 0.16 m on: from `off` towards `like`, but on the same side of everything that stands within the next two metres or beside whoever walks a metre behind this place; in time, when something is ahead.
   * NaN: there is no way through.
   */
  steer(e: number, s: number, dir: number, off: number, like: number, lo: number, hi: number): number {
    let w = this.find(e, s, dir, 1.15, 2.3, BODY), to = this.gap(w, off, lo, hi);
    if (to === null) { w = this.find(e, s, dir, 0.9, 0.5, BODY); to = this.gap(w, off, lo + 0.35, hi + 0.35); }                 // one after the other then, and close to the wall
    if (to === null) { w = this.find(e, s, dir, 0.7, 0.4, SHOULDER); to = this.gap(w, off, lo + 0.35, hi + 0.35); }           // sideways through the gap
    if (to === null) return NaN;
    if (to === off) {
      let a = -lo, b = hi;
      for (let i = 0; i < w.length; i += 2) { if (w[i + 1] <= off + 1e-6) a = Math.max(a, w[i + 1]); else if (w[i] >= off - 1e-6) b = Math.min(b, w[i]); }
      const g = Math.min(b, Math.max(a, like)) - off;
      return off + Math.min(0.05, Math.max(-0.05, g));
    }
    const g = to - off, most = Math.min(0.17, Math.max(0.05, Math.abs(g) / Math.max(1, (this.first - BODY) / 0.16)));
    return off + Math.min(most, Math.max(-most, g));
  }

  /** How far a body at this place has to go sideways to be out of what stands there; towards `off` if that is a way out. */
  out(e: number, s: number, lat: number, off: number): number {
    const l = this.at.get(e);
    if (!l) return 0;
    const from = s - SHOULDER - this.long.get(e)!;
    let k = 0, h = l.length / 4, go = 0;
    while (k < h) { const m = (k + h) >> 1; if (l[m * 4] < from) k = m + 1; else h = m; }
    for (let i = k * 4; i < l.length && l[i] < s + SHOULDER; i += 4) {
      if (l[i + 1] < s - SHOULDER) continue;
      const a = l[i + 2] - SHOULDER, b = l[i + 3] + SHOULDER;
      if (lat <= a || lat >= b) continue;
      const to = off <= a ? a : off >= b ? b : lat - a < b - lat ? a : b;
      if (Math.abs(to - lat) > Math.abs(go)) go = to - lat;
    }
    return go;
  }
}
