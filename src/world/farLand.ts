import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { Material } from "@babylonjs/core/Materials/material";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { I0, I1, J0, TILE } from "../core/extent";
import { toMesh } from "../core/meshes";
import type { MeshData } from "../core/sfm";
import { byChoice, drawPieces, inPieces, type News, phase, view } from "../core/view";

const at = (i: number, j: number): number => (j - J0) * (I1 - I0) + i - I0;

/**
 * The coarse ground of the whole map in one mesh (core/land.ts), a piece per tile. A piece shows until the detailed ground of its tile is there.
 * Nothing is written to the graphics card for that: every picture only lists the pieces it wants.
 */
export class FarLand {
  private readonly off = new Uint8Array(4096);
  private readonly news: News = { n: 0 };
  /** it's there, or won't come */
  settled = false;

  constructor(private readonly scene: Scene, private readonly material: Material) {}

  show(i: number, j: number, on: boolean): void {
    const k = at(i, j), off = on ? 0 : 1;
    if (this.off[k] === off) return;
    this.off[k] = off;
    this.news.n++;
  }

  put(d: MeshData): void {
    const m = toMesh("far ground", d, this.scene), T = d.pieces!, n = T.length / 8, off = this.off;
    const tile = Int32Array.from({ length: n }, (_, k) => at(Math.round(T[k * 8 + 2] / TILE), Math.round(T[k * 8 + 4] / TILE)));
    const lists = [0, 1, 2, 3, 4, 5].map((k) => ({ start: new Int32Array(k % 5 ? 0 : n), count: new Int32Array(k % 5 ? 0 : n), n: 0, room: 0, news: -1 })), mine = phase(), { news } = this;
    const list = () => lists[view.slot];
    this.settled = true;
    m.material = this.material;
    m.receiveShadows = true;
    m.freezeWorldMatrix();
    byChoice(m, {
      pick() {
        const l = list(), room = view.enter(mine);
        if (room && l.room === room && l.news === news.n) { view.leave(); return l.n > 0; }
        l.room = room;
        l.news = news.n;
        let end = -1, k = 0;
        for (let i = 0, o = 0; i < n; i++, o += 8) {
          if (off[tile[i]] || !view.sees(T[o + 2], T[o + 3], T[o + 4], T[o + 5], T[o + 6], T[o + 7])) continue;
          if (T[o] === end) l.count[k - 1] += T[o + 1]; else { l.start[k] = T[o]; l.count[k++] = T[o + 1]; }
          end = T[o] + T[o + 1];
        }
        l.n = k;
        view.leave();
        return k > 0;
      },
      draw: (e: AbstractEngine) => { const l = list(); drawPieces(e, l.start, l.count, l.n); },
      get drawn() { const l = lists[0]; let s = 0; for (let i = 0; i < l.n; i++) s += l.count[i]; return s / 3; },
    });
  }

  /** The same for the sun's maps alone, in the frame of the whole map; `cast` takes it from here. */
  static hills(d: MeshData, scene: Scene, material: Material, cast: (m: Mesh) => void): void {
    const m = toMesh("hills", d, scene);
    m.material = material;
    m.freezeWorldMatrix();
    inPieces(m, d.pieces);
    cast(m);
  }
}
