/** The map for the ear (pipeline/sound/town_map.py): what the city is like in squares of 32 m, and where crossings with signals, bars, mouths of tunnels and the mast are. */
export const Is = { close: 0, towers: 1, near: 2, roar: 3, green: 4, high: 5, wires: 6, cable: 7, bars: 8, bay: 9, peak: 10 } as const;
export const LAYERS = 11;

interface Head { n: number; cell: number; x0: number; z0: number; layers: string[]; groups: string[]; posts: number; bars: number; mouths: number; bridge: [number, number]; mast: [number, number] }
/** places: x, z in eighths of a metre from the map's corner, and a number; first: where each square's begin */
interface Places { at: Uint16Array; first: Uint16Array }

export class EarMap {
  readonly groups: string[];
  private readonly h: Head; private readonly px: Uint8Array;
  readonly posts: Places; readonly bars: Places; /** what goes in: 1 cars, 2 trains */ readonly mouths: Places;
  /** the foghorns at the bridge, and Sutro Tower: x, z */
  readonly bridge: readonly [number, number]; readonly mast: readonly [number, number];

  constructor(body: ArrayBuffer) {
    const long = new DataView(body).getUint32(0, true), h = (this.h = JSON.parse(new TextDecoder().decode(new Uint8Array(body, 4, long))) as Head), squares = h.n * h.n;
    let at = 4 + long;
    this.groups = h.groups; this.bridge = h.bridge; this.mast = h.mast;
    this.px = new Uint8Array(body, at, squares * h.layers.length); at += this.px.length;
    const places = (n: number): Places => { const p = { at: new Uint16Array(body, at, n * 3), first: new Uint16Array(body, at + n * 6, squares + 1) }; at += n * 6 + (squares + 1) * 2; return p; };
    this.posts = places(h.posts); this.bars = places(h.bars); this.mouths = places(h.mouths);
  }

  /** all layers at a place, 0 to 1 */
  read(x: number, z: number, out: Float32Array): void {
    const { n, cell, x0, z0 } = this.h, u = Math.min(n - 1.001, Math.max(0, (x - x0) / cell - 0.5)), v = Math.min(n - 1.001, Math.max(0, (z - z0) / cell - 0.5)), i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j, w0 = (1 - a) * (1 - b) / 255, w1 = a * (1 - b) / 255, w2 = (1 - a) * b / 255, w3 = a * b / 255, p = this.px;
    for (let k = 0, o = j * n + i; k < LAYERS; k++, o += n * n) out[k] = p[o] * w0 + p[o + 1] * w1 + p[o + n] * w2 + p[o + n + 1] * w3;
  }

  /** calls `see` for the places within the squares that `reach` metres around touch: number, metres away, where */
  around(list: Places, x: number, z: number, reach: number, see: (index: number, far: number, px: number, pz: number, what: number) => void): void {
    const { n, cell, x0, z0 } = this.h, i0 = Math.max(0, Math.floor((x - reach - x0) / cell)), i1 = Math.min(n - 1, Math.floor((x + reach - x0) / cell)), j0 = Math.max(0, Math.floor((z - reach - z0) / cell)), j1 = Math.min(n - 1, Math.floor((z + reach - z0) / cell));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) for (let q = list.first[j * n + i]; q < list.first[j * n + i + 1]; q++) {
      const px = x0 + list.at[q * 3] / 8, pz = z0 + list.at[q * 3 + 1] / 8, far = Math.hypot(px - x, pz - z);
      if (far < reach) see(q, far, px, pz, list.at[q * 3 + 2]);
    }
  }
}
