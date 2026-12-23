/**
 * What stands beside the lines the crowd walks on (net.ts; pipeline/walk_things.py): poles, bins, tables, trunks, as spans along an edge and across it. Nobody walks through
 * them, and nobody stops in one. The game's src/world/people/things.ts on the net's own arrays, without allocating.
 */
import type { Net } from "./net.ts";

/** Half a body with a little air, across the way and along it; and how near a shoulder really comes. */
const BODY = 0.27, SHOULDER = 0.21;
/** at most so many things are looked at at once */
const MOST = 48;

export class Things {
  /** what is in the way between two places along an edge: from, to across it (`ways` of them); how far the first of them is */
  private readonly way = new Float64Array(MOST * 2);
  private ways = 0;
  private first = 0;
  /** gap(): the best place found and how far it is from the wish */
  private best = 0; private at = 0; private found = false;

  constructor(private readonly net: Net) {}

  private find(e: number, s: number, dir: number, back: number, ahead: number, wide: number): void {
    const n = this.net, w = this.way, T = n.thing, end = n.thingFrom[e + 1];
    this.ways = 0; this.first = 1e9;
    if (n.thingFrom[e] === end) return;
    const a = (dir > 0 ? s - back : s - ahead) - BODY, b = (dir > 0 ? s + ahead : s + back) + BODY, from = a - n.thingLong[e];
    let k = n.thingFrom[e], h = end;
    while (k < h) { const m = (k + h) >> 1; if (T[m * 4] < from) k = m + 1; else h = m; }
    for (let i = k; i < end && T[i * 4] < b && this.ways < MOST; i++) if (T[i * 4 + 1] > a) {
      w[this.ways * 2] = T[i * 4 + 2] - wide; w[this.ways * 2 + 1] = T[i * 4 + 3] + wide; this.ways++;
      this.first = Math.min(this.first, dir > 0 ? T[i * 4] - s : s - T[i * 4 + 1]);
    }
  }

  /** Does something stand here? `air`: so much more room */
  taken(e: number, s: number, dir: number, back: number, ahead: number, off: number, air = 0): boolean {
    this.find(e, s, dir, back, ahead, BODY + air);
    const w = this.way;
    for (let i = 0; i < this.ways * 2; i += 2) if (off > w[i] && off < w[i + 1]) return true;
    return false;
  }

  /** The place across the way nearest to `off` where nothing stands, between -lo and hi; `off` itself where there is none. */
  free(e: number, s: number, dir: number, back: number, ahead: number, off: number, lo: number, hi: number): number {
    this.find(e, s, dir, back, ahead, BODY);
    return this.gap(off, lo, hi) ? this.at : off;
  }
  private ok(y: number, off: number, lo: number, hi: number): void {
    if (y < -lo - 1e-6 || y > hi + 1e-6 || Math.abs(y - off) >= this.best) return;
    const w = this.way;
    for (let i = 0; i < this.ways * 2; i += 2) if (y > w[i] + 1e-6 && y < w[i + 1] - 1e-6) return;
    this.best = Math.abs(y - off); this.at = y; this.found = true;
  }
  /** in what find() left: the free place nearest to `off` (into `at`); false if there is none */
  private gap(off: number, lo: number, hi: number): boolean {
    this.best = 1e9; this.found = false;
    this.ok(off, off, lo, hi);
    if (!this.found) for (let i = 0; i < this.ways * 2; i++) this.ok(this.way[i], off, lo, hi);
    return this.found;
  }

  /**
   * One step of 0.16 m on: from `off` towards `like`, but on the same side of everything that stands within the next two metres or beside whoever walks a metre behind this
   * place; in time, when something is ahead. NaN: there is no way through.
   */
  steer(e: number, s: number, dir: number, off: number, like: number, lo: number, hi: number): number {
    this.find(e, s, dir, 1.15, 2.3, BODY);
    let ok = this.gap(off, lo, hi);
    if (!ok) { this.find(e, s, dir, 0.9, 0.5, BODY); ok = this.gap(off, lo + 0.35, hi + 0.35); }                 // one after the other then, and close to the wall
    if (!ok) { this.find(e, s, dir, 0.7, 0.4, SHOULDER); ok = this.gap(off, lo + 0.35, hi + 0.35); }           // sideways through the gap
    if (!ok) return NaN;
    const to = this.at, w = this.way;
    if (to === off) {
      let a = -lo, b = hi;
      for (let i = 0; i < this.ways * 2; i += 2) { if (w[i + 1] <= off + 1e-6) a = Math.max(a, w[i + 1]); else if (w[i] >= off - 1e-6) b = Math.min(b, w[i]); }
      const g = Math.min(b, Math.max(a, like)) - off;
      return off + Math.min(0.05, Math.max(-0.05, g));
    }
    const g = to - off, most = Math.min(0.17, Math.max(0.05, Math.abs(g) / Math.max(1, (this.first - BODY) / 0.16)));
    return off + Math.min(most, Math.max(-most, g));
  }

  /** How far a body at this place has to go sideways to be out of what stands there; towards `off` if that is a way out. */
  out(e: number, s: number, lat: number, off: number): number {
    const n = this.net, T = n.thing, end = n.thingFrom[e + 1];
    if (n.thingFrom[e] === end) return 0;
    const from = s - SHOULDER - n.thingLong[e];
    let k = n.thingFrom[e], h = end, go = 0;
    while (k < h) { const m = (k + h) >> 1; if (T[m * 4] < from) k = m + 1; else h = m; }
    for (let i = k; i < end && T[i * 4] < s + SHOULDER; i++) {
      if (T[i * 4 + 1] < s - SHOULDER) continue;
      const a = T[i * 4 + 2] - SHOULDER, b = T[i * 4 + 3] + SHOULDER;
      if (lat <= a || lat >= b) continue;
      const to = off <= a ? a : off >= b ? b : lat - a < b - lat ? a : b;
      if (Math.abs(to - lat) > Math.abs(go)) go = to - lat;
    }
    return go;
  }
}
