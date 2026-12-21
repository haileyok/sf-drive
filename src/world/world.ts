import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Material } from "@babylonjs/core/Materials/material";
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { I0, I1, J0, J1, TILE } from "../core/extent";
import type { Heights } from "../core/heights";
import { enlist } from "../core/crew";
import { mapTable } from "../core/maps";
import { toMeshInSteps } from "../core/meshes";
import { inTurns, turnsLeft } from "../core/turns";
import { byChoice, drawPieces, inPieces, view } from "../core/view";
import type { MeshData } from "../core/sfm";
import { GROUND } from "../props-dev/streetMirror";
import { FarLand } from "./farLand";
import { TilePool } from "./tilePool";

interface Level {
  meshes: Mesh[];
  state: "none" | "loading" | "ready";
}
interface Tile {
  i: number; j: number; id: string;
  cx: number; cz: number;
  /** after how many steps of the way it is looked at next */
  look: number;
  near: Level;
  /** the same streets with a tenth of the triangles (`{id}_far.sfm`) */
  mid: Level;
  marks: Level;
  /** cracks, patches, lane tracks and tree beds */
  wear: Level;
  wires: Level;
  /** what `refresh` last saw, as one number */
  seen: number;
}

export interface WorldMaterials {
  ground: Material;
  water: Material;
  wear: Material;
  wires: Material | null;
  rail: Material;
}

/** metres of a step, and how many steps ahead a look can be put off */
const STEP = 8, AHEAD = 128;

/** Streets and ground: keeps the tiles around the camera at the right level of detail. The houses have their own class (buildings/houses.ts). */
export class World {
  readonly tiles: Tile[] = [];
  readonly pool = new TilePool();
  nearRadius = 280;
  midRadius = 1500;
  /** paint and wires */
  groundRadius = 620;
  wearRadius = 340;
  /** false: until the first picture is there (`widen`) */
  private wide = true;
  private readonly hillMaterial: StandardMaterial;
  /** the ground with the aerial photo, all tiles in one mesh */
  private readonly farGround: FarLand;
  private camX = 0;
  private camZ = 0;
  /** metres above the roofs, which count as distance as well */
  private up = 0;
  /** metres that the eye has come so far, and the steps that have been seen to */
  private way = 0;
  private upto = -1;
  /** which tiles to look at after which step: a tile 100 m away from where anything about it changes needs no look for 100 m */
  private readonly due: Tile[][] = Array.from({ length: AHEAD }, () => []);

  /**
   * `soon`: until the first picture is there the streets come only as far as one can tell the difference, for each megabyte costs a third of a second; `widen` asks for the
   * rest. Beyond them the coarse ground of the whole map shows, as it does for every tile that is on its way.
   */
  constructor(private readonly scene: Scene, private readonly heights: Heights, private readonly mats: WorldMaterials, private readonly shadows: CascadedShadowGenerator | null, soon = false) {
    if (soon) { this.wide = false; this.nearRadius = 140; this.midRadius = 700; this.groundRadius = 160; this.wearRadius = 110; }
    this.hillMaterial = new StandardMaterial("hill casters", scene);
    this.hillMaterial.backFaceCulling = false;
    this.farGround = new FarLand(scene, mats.ground);
    const none = (): Level => ({ meshes: [], state: "none" });
    for (let j = J0; j < J1; j++)
      for (let i = I0; i < I1; i++) {
        const t: Tile = {
          i, j, id: `${i}_${j}`, cx: (i + 0.5) * TILE, cz: (j + 0.5) * TILE, look: 0,
          near: none(), mid: none(), marks: none(), wear: none(), wires: none(), seen: -1,
        };
        this.tiles.push(t);
        this.due[0].push(t);
      }
    void mapTable("land").then((l) => {
      this.farGround.put(l.land);
      if (shadows) FarLand.hills(l.hills, scene, this.hillMaterial, (m) => this.onlyCast(m));
    }).catch((e) => { this.farGround.settled = true; console.error("no coarse ground:", e); });
  }

  /** A mesh of this tile at its place. */
  private stand(m: Mesh, t: Tile, d: MeshData, material: Material | null, shaded: boolean): Mesh {
    m.position.set(t.i * TILE, 0, t.j * TILE);
    m.freezeWorldMatrix();
    m.material = material;
    m.receiveShadows = shaded;
    m.setEnabled(false);
    inPieces(m, d.pieces);
    return m;
  }

  /** The meshes of a tile one after the other, large ones in parts: a whole tile at once would hold up a picture. */
  private *build(t: Tile, all: MeshData[], shaded: boolean, of: (d: MeshData) => Material | null): Generator<void, Mesh[]> {
    const out: Mesh[] = [];
    for (const d of all) {
      if (d.material === "shadow" && !this.shadows) continue;
      const m = yield* toMeshInSteps(`${d.name} ${t.id}`, d, this.scene);
      out.push(d.material === "shadow" ? this.cast(m, t, d) : this.place(m, t, d, of(d), shaded));
      yield;
    }
    return out;
  }

  private place(m: Mesh, t: Tile, d: MeshData, material: Material | null, shaded: boolean): Mesh {
    // ponds without shadows, as the bay: another program for them would be made on the way
    this.stand(m, t, d, material, shaded && material !== this.mats.water);
    if (material && material !== this.mats.water) enlist(material === this.mats.ground ? "ground" : material.name, m, { mirror: material === this.mats.ground ? GROUND : 0 });
    return m;
  }

  /** Freeways, walls and kerbs once more, for the sun's maps alone. `pieces`: the freeways, freeways and walls, then the kerbs in squares; the first map covers some 20 m. */
  private cast(m: Mesh, t: Tile, d: MeshData): Mesh {
    const T = d.pieces!, rows = T.length / 8, x = t.i * TILE, z = t.j * TILE;
    this.stand(m, t, { ...d, pieces: undefined }, this.hillMaterial, false);
    // a list for each map, for its crew keeps what it has chosen while the map hardly moves: 2 m for the first one
    const lists = [0, 1, 2, 3].map((k) => ({ start: new Int32Array(k ? 1 : rows), count: new Int32Array(k ? 1 : rows), n: 0 })), NEAR = 32;
    const seen = (o: number) => T[o + 1] > 0 && view.sees(T[o + 2] + x, T[o + 3], T[o + 4] + z, T[o + 5] + x, T[o + 6], T[o + 7] + z);
    byChoice(m, {
      pick: () => {
        if (view.pass !== "shadow") return false;
        const l = lists[view.map], { start, count } = l, first = view.map < 2 ? 8 : 0;
        let n = 0;
        if (seen(first)) { start[n] = T[first]; count[n++] = T[first + 1]; }
        if (view.map === 0 && this.away(t) < NEAR) {
          const ex = this.camX - x, ez = this.camZ - z;
          for (let o = 16; o < T.length; o += 8) if (T[o + 2] - ex < NEAR && ex - T[o + 5] < NEAR && T[o + 4] - ez < NEAR && ez - T[o + 7] < NEAR && seen(o)) { start[n] = T[o]; count[n++] = T[o + 1]; }
        }
        return (l.n = n) > 0;
      },
      draw: (e) => { const l = lists[view.map]; if (l) drawPieces(e, l.start, l.count, l.n); },
      drawn: 0,
    });
    enlist("tile casters", m, { shadows: this.shadows });
    return m;
  }

  /** For the sun's maps alone: taken out of the scene's own list, where every mesh costs time in every frame. */
  private onlyCast(m: Mesh): void {
    this.shadows!.addShadowCaster(m);
    this.scene.removeMesh(m);
  }

  private drop(l: Level): void {
    for (const m of l.meshes) m.dispose(false, false);
    l.meshes = [];
    l.state = "none";
  }

  /** Metres from the eye to the edge of a tile. */
  private away(t: Tile): number {
    const dx = Math.max(0, Math.abs(this.camX - t.cx) - TILE / 2), dz = Math.max(0, Math.abs(this.camZ - t.cz) - TILE / 2);
    return Math.sqrt(dx * dx + dz * dz + this.up * this.up);
  }

  /** `r`: metres from which on nobody wants it any more, `late`: how much later than the streets it may come. */
  private async load(t: Tile, l: Level, type: "ground" | "sfm", url: string, r: number, late: number, shaded: boolean, of: (d: MeshData) => Material | null): Promise<void> {
    let wanted = true;
    l.state = "loading";
    const d = await this.pool.request({ type, url }, () => { const far = this.away(t); wanted = far < r; return wanted ? far + late : Infinity; });
    // empty is an answer too: some tiles have none of this
    l.meshes = d ? await inTurns(this.build(t, d, shaded, of)) : [];
    l.state = wanted ? "ready" : "none";
    this.check(t);
  }

  update(x: number, y: number, z: number): void {
    const up = Math.max(0, y - this.heights.at(x, z) - 60);
    this.way += Math.hypot(x - this.camX, z - this.camZ, up - this.up);
    this.camX = x;
    this.camZ = z;
    this.up = up;
    const now = Math.floor(this.way / STEP);
    if (now === this.upto) return;
    const list: Tile[] = [];
    for (let s = Math.max(this.upto + 1, now - AHEAD + 1); s <= now; s++) {
      const at = this.due[s % AHEAD];
      // one that has been looked at in the meantime stands in a later list as well
      for (const t of at) if (t.look <= now && t.look % AHEAD === s % AHEAD) list.push(t);
      at.length = 0;
    }
    this.upto = now;
    for (const t of list) if (t.look <= now) this.check(t);
  }

  /** The first picture is there: now all the rest. */
  widen(): void {
    if (this.wide) return;
    this.wide = true;
    this.nearRadius = 280; this.midRadius = 1500; this.groundRadius = 620; this.wearRadius = 340;
    for (const t of this.tiles) this.check(t);
  }

  /** What of this tile has to come and what may go, and how far the eye can move until that has to be asked again. */
  private check(t: Tile): void {
    const { ground, water, wear, wires, rail } = this.mats, { groundRadius, midRadius, wearRadius } = this, d = this.away(t);
    const street = (m: MeshData) => (m.material === "water" ? water : ground);
    const full = t.mid.state === "ready" && !t.mid.meshes.length ? groundRadius : this.nearRadius; // no coarse file yet: the fine one further out
    if (d < full && t.near.state === "none") void this.load(t, t.near, "ground", `data/ground/${t.id}.sfm`, full, 0, true, street);
    if (d > full + 120 && t.near.state === "ready") this.drop(t.near);
    if (d < midRadius && t.mid.state === "none") void this.load(t, t.mid, "ground", `data/ground/${t.id}_far.sfm`, midRadius, 0, true, street);
    if (d > midRadius + 300 && t.mid.state === "ready") this.drop(t.mid);
    if (d < groundRadius) {
      if (t.marks.state === "none") void this.load(t, t.marks, "ground", `data/markings/${t.id}.sfm`, groundRadius, 40, true, (m) => (m.material === "ground" ? ground : rail));
      if (wires && t.wires.state === "none") void this.load(t, t.wires, "sfm", `data/wires/${t.id}.sfm`, groundRadius, 60, false, () => wires);
    } else if (d > groundRadius + 200) {
      if (t.marks.state === "ready") this.drop(t.marks);
      if (t.wires.state === "ready") this.drop(t.wires);
    }
    if (d < wearRadius && t.wear.state === "none") void this.load(t, t.wear, "ground", `data/wear/${t.id}.sfm`, wearRadius, 20, true, (m) => (m.material === "wear" ? wear : ground));
    if (d > wearRadius + 120 && t.wear.state === "ready") this.drop(t.wear);
    this.refresh(t);
    // nothing changes before the eye has come as far as the nearest of these edges
    const edge = (r: number) => Math.abs(d - r);
    const free = Math.min(edge(full), edge(full + 120), edge(midRadius), edge(midRadius + 300), edge(groundRadius), edge(groundRadius + 200), edge(wearRadius), edge(wearRadius + 120));
    t.look = Math.max(0, this.upto) + Math.min(AHEAD - 1, Math.max(1, Math.floor(free / STEP)));
    this.due[t.look % AHEAD].push(t);
  }

  private refresh(t: Tile): void {
    let seen = 0;
    for (const l of [t.near, t.mid, t.marks, t.wear, t.wires]) seen = seen * 3 + (l.state === "ready" ? (l.meshes.length ? 2 : 1) : 0);
    if (seen === t.seen) return;
    t.seen = seen;
    const near = t.near.state === "ready" && t.near.meshes.length > 0, mid = t.mid.state === "ready" && t.mid.meshes.length > 0, any = near || mid;
    for (const m of t.near.meshes) m.setEnabled(near);
    for (const m of t.mid.meshes) m.setEnabled(mid && !near);
    for (const m of t.marks.meshes) m.setEnabled(any);
    for (const m of t.wear.meshes) m.setEnabled(near);
    for (const m of t.wires.meshes) m.setEnabled(any);
    this.farGround.show(t.i, t.j, !any);
  }

  /** True when the streets next to the camera are there. */
  get around(): boolean {
    return this.tiles.every((t) => this.away(t) >= 110 || t.near.state === "ready");
  }

  /** True when everything wanted around the camera is on screen. What lies on the very edge is only asked for after a step or two (update). */
  get settled(): boolean {
    return this.wide && this.pool.pending === 0 && turnsLeft() === 0 && this.farGround.settled && this.tiles.every((t) => this.away(t) >= this.nearRadius - 2 * STEP || t.near.state === "ready")
      && this.tiles.every((t) => this.away(t) >= this.wearRadius - 2 * STEP || t.wear.state === "ready");
  }

  get position(): [number, number] {
    return [this.camX, this.camZ];
  }
}
