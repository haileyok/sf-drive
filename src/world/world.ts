import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Material } from "@babylonjs/core/Materials/material";
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { I0, I1, inside, J0, J1, TILE } from "../core/extent";
import type { Heights } from "../core/heights";
import { toMesh } from "../core/meshes";
import { inPieces } from "../core/view";
import type { MeshData } from "../core/sfm";
import { casterLayers, casterLevel } from "../core/shadowCull";
import { Blocks } from "./blocks";
import { TilePool } from "./tilePool";


interface Level {
  meshes: Mesh[];
  state: "none" | "loading" | "ready";
}
interface Tile {
  i: number; j: number; id: string;
  cx: number; cz: number;
  dist: number;
  near: Level;
  /** the same streets with a tenth of the triangles (`{id}_far.sfm`) */
  mid: Level;
  marks: Level;
  /** cracks, patches, lane tracks and tree beds */
  wear: Level;
  wires: Level;
  lod: [Level, Level, Level];
  /** which facade levels are there and which one the camera sees */
  shown: string;
  /** what `refresh` last saw, as one number */
  seen: number;
}

export interface WorldMaterials {
  ground: Material;
  water: Material;
  wear: Material;
  wires: Material | null;
  facade: Material | null;
  rail: Material;
}

/** Keeps the tiles around the camera at the right level of detail. */
export class World {
  readonly tiles: Tile[] = [];
  readonly pool = new TilePool();
  nearRadius = 280;
  midRadius = 1500;
  /** paint and wires */
  groundRadius = 620;
  wearRadius = 340;
  lod0Radius = 230;
  lod1Radius = 1100;
  private readonly hillMaterial: StandardMaterial;
  /** the coarsest house fronts and the ground with the aerial photo, many tiles in one mesh */
  private readonly farHouses: Blocks | null;
  private readonly farGround: Blocks;
  private camX = 0;
  private camZ = 0;

  constructor(private readonly scene: Scene, private readonly heights: Heights, private readonly mats: WorldMaterials, private readonly shadows: CascadedShadowGenerator | null) {
    this.hillMaterial = new StandardMaterial("hill casters", scene);
    this.hillMaterial.backFaceCulling = false;
    const within = (bi: number, bj: number) => {
      let n = 0;
      for (let j = bj * 4; j < bj * 4 + 4; j++) for (let i = bi * 4; i < bi * 4 + 4; i++) if (inside(i, j)) n++;
      return n;
    };
    this.farGround = new Blocks(scene, "far", mats.ground, TILE, within, null);
    this.farHouses = mats.facade ? new Blocks(scene, "houses", mats.facade, TILE, within, shadows ? (m) => {
      shadows.addShadowCaster(m);
      casterLayers.set(m, [false, false, true, true]);
    } : null) : null;
    const none = (): Level => ({ meshes: [], state: "none" });
    for (let j = J0; j < J1; j++)
      for (let i = I0; i < I1; i++) {
        const t: Tile = {
          i, j, id: `${i}_${j}`, cx: (i + 0.5) * TILE, cz: (j + 0.5) * TILE, dist: 0,
          near: none(), mid: none(), marks: none(), wear: none(), wires: none(), lod: [none(), none(), none()], shown: "", seen: -1,
        };
        this.farGround.add(i, j, "ground", this.makeFar(t), true);
        this.tiles.push(t);
      }
    if (shadows) this.makeHillCasters(shadows);
  }

  /** Hills shade the city through a coarse copy of the terrain that only the shadow maps see. */
  private makeHillCasters(shadows: CascadedShadowGenerator): void {
    const n = 33, s = 16, size = (n - 1) * s;
    for (let z0 = J0 * TILE; z0 < J1 * TILE; z0 += size)
      for (let x0 = I0 * TILE; x0 < I1 * TILE; x0 += size) {
        const position = new Float32Array(n * n * 3), index = new Uint32Array((n - 1) * (n - 1) * 6);
        for (let k = 0, v = 0; k < n; k++)
          for (let i = 0; i < n; i++, v++) {
            // the lowest ground around, so that the coarse surface never rises above the real one
            let y = 1e9;
            for (let a = -2; a <= 2; a++) for (let b = -2; b <= 2; b++) y = Math.min(y, this.heights.at(x0 + i * s + a * 6, z0 + k * s + b * 6));
            position.set([i * s, y - 0.5, k * s], v * 3);
          }
        for (let k = 0, o = 0; k < n - 1; k++)
          for (let i = 0; i < n - 1; i++, o += 6) {
            const a = k * n + i;
            index.set([a, a + 1, a + n + 1, a, a + n + 1, a + n], o);
          }
        const m = toMesh(`hill ${x0} ${z0}`, { name: "hill", material: "shadow", vertexCount: n * n, index, attributes: { position: { data: position, size: 3, normalized: false } } }, this.scene);
        m.position.set(x0, 0, z0);
        m.freezeWorldMatrix();
        m.layerMask = 0; // no camera sees it
        m.material = this.hillMaterial;
        m.isPickable = false;
        shadows.addShadowCaster(m);
      }
  }

  /** Coarse terrain with the aerial photo on it, for where the detailed ground isn't loaded. */
  private makeFar(t: Tile): MeshData {
    const n = 17, s = TILE / (n - 1);
    const position = new Float32Array(n * n * 3), normal = new Int8Array(n * n * 4), kind = new Float32Array(n * n).fill(10), guv = new Float32Array(n * n * 2);
    const index = new Uint32Array((n - 1) * (n - 1) * 6);
    const N = { x: 0, y: 1, z: 0 };
    for (let k = 0, v = 0; k < n; k++)
      for (let i = 0; i < n; i++, v++) {
        const x = i * s, z = k * s, wx = t.i * TILE + x, wz = t.j * TILE + z;
        position.set([x, this.heights.at(wx, wz) - 0.35, z], v * 3);
        this.heights.normalTo(wx, wz, N, 8);
        normal.set([N.x * 127, N.y * 127, N.z * 127, 0], v * 4);
      }
    for (let k = 0, o = 0; k < n - 1; k++)
      for (let i = 0; i < n - 1; i++) {
        const a = k * n + i;
        index.set([a, a + 1, a + n + 1, a, a + n + 1, a + n], o);
        o += 6;
      }
    return {
      name: "far", material: "ground", vertexCount: n * n, index,
      attributes: {
        position: { data: position, size: 3, normalized: false }, normal: { data: normal, size: 4, normalized: true },
        kind: { data: kind, size: 1, normalized: false }, guv: { data: guv, size: 2, normalized: false },
      },
    };
  }

  private place(t: Tile, d: MeshData, material: Material | null, casts: boolean): Mesh {
    const m = toMesh(`${d.name} ${t.id}`, d, this.scene);
    m.position.set(t.i * TILE, 0, t.j * TILE);
    m.freezeWorldMatrix();
    m.material = material;
    m.receiveShadows = true;
    m.setEnabled(false);
    inPieces(m, d.pieces);
    if (casts) this.shadows?.addShadowCaster(m);
    return m;
  }

  private drop(l: Level): void {
    for (const m of l.meshes) {
      this.shadows?.removeShadowCaster(m);
      m.dispose(false, false);
    }
    l.meshes = [];
    l.state = "none";
  }

  private async load(t: Tile, l: Level, make: () => Promise<Mesh[]>): Promise<void> {
    l.state = "loading";
    const meshes = await make();
    if (l.state !== "loading") return;
    l.meshes = meshes;
    l.state = "ready";
    this.refresh(t);
  }

  private wantLod(t: Tile): 0 | 1 | 2 {
    return t.dist < this.lod0Radius ? 0 : t.dist < this.lod1Radius ? 1 : 2;
  }

  update(x: number, y: number, z: number): void {
    this.camX = x;
    this.camZ = z;
    const up = Math.max(0, y - this.heights.at(x, z) - 60);
    for (const t of this.tiles) {
      const dx = Math.max(0, Math.abs(x - t.cx) - TILE / 2), dz = Math.max(0, Math.abs(z - t.cz) - TILE / 2);
      t.dist = Math.hypot(dx, dz, up);
      const ground = (l: Level, name: string, r: number) =>
        this.load(t, l, async () => {
          const d = await this.pool.request({ type: "ground", url: `data/ground/${name}.sfm` }, () => (t.dist < r ? t.dist : Infinity));
          return (d ?? []).map((m) => this.place(t, m, m.material === "water" ? this.mats.water : this.mats.ground, false));
        });
      const full = t.mid.state === "ready" && !t.mid.meshes.length ? this.groundRadius : this.nearRadius; // no coarse file yet: the fine one further out
      if (t.dist < full && t.near.state === "none") void ground(t.near, t.id, full);
      if (t.dist > full + 120 && t.near.state === "ready") this.drop(t.near);
      if (t.dist < this.midRadius && t.mid.state === "none") void ground(t.mid, `${t.id}_far`, this.midRadius);
      if (t.dist > this.midRadius + 300 && t.mid.state === "ready") this.drop(t.mid);
      if (t.dist < this.groundRadius) {
        if (t.marks.state === "none")
          void this.load(t, t.marks, async () => {
            const d = await this.pool.request({ type: "ground", url: `data/markings/${t.id}.sfm` }, () => (t.dist < this.groundRadius ? t.dist + 40 : Infinity));
            return (d ?? []).map((m) => this.place(t, m, m.material === "ground" ? this.mats.ground : this.mats.rail, false));
          });
        if (this.mats.wires && t.wires.state === "none")
          void this.load(t, t.wires, async () => {
            const d = await this.pool.request({ type: "sfm", url: `data/wires/${t.id}.sfm` }, () => (t.dist < this.groundRadius ? t.dist + 60 : Infinity));
            return (d ?? []).map((m) => {
              const mesh = this.place(t, m, this.mats.wires, false);
              mesh.receiveShadows = false;
              return mesh;
            });
          });
        if (t.wear.state === "none" && t.dist < this.wearRadius)
          void this.load(t, t.wear, async () => {
            const d = await this.pool.request({ type: "ground", url: `data/wear/${t.id}.sfm` }, () => (t.dist < this.wearRadius ? t.dist + 20 : Infinity));
            return (d ?? []).map((m) => this.place(t, m, m.material === "wear" ? this.mats.wear : this.mats.ground, false));
          });
        if (t.wear.state === "ready" && t.dist > this.wearRadius + 120) this.drop(t.wear);
      } else if (t.dist > this.groundRadius + 200) {
        if (t.marks.state === "ready") this.drop(t.marks);
        if (t.wear.state === "ready") this.drop(t.wear);
        if (t.wires.state === "ready") this.drop(t.wires);
      }
      if (this.mats.facade) {
        const want = this.wantLod(t);
        // the coarse level always stays, as the fallback while a finer one is being built
        for (const l of want === 2 ? [2] : [2, want]) {
          const lv = t.lod[l];
          if (lv.state === "none")
            void this.load(t, lv, async () => {
              const pr = l === 2 ? () => t.dist + 300 : () => (this.wantLod(t) === l ? t.dist + 60 * (1 - l) : Infinity);
              const d = await this.pool.request({ type: "buildings", url: `data/buildings/${t.id}.json`, lod: l as 0 | 1 | 2 }, pr);
              if (l === 2) {
                for (const n of ["facade", "facade_glass"]) this.farHouses!.add(t.i, t.j, n, d?.find((m) => m.name === n) ?? null, true);
                return [];
              }
              return (d ?? []).map((m) => this.place(t, m, this.mats.facade, true));
            });
        }
        if (t.dist > this.lod0Radius + 120 && t.lod[0].state === "ready") this.drop(t.lod[0]);
        if (t.dist > this.lod1Radius + 250 && t.lod[1].state === "ready") this.drop(t.lod[1]);
      }
      this.refresh(t);
    }
    this.farGround.update();
    this.farHouses?.update();
  }

  private refresh(t: Tile): void {
    // every tile asks in every frame: only a change is worth the rest
    let seen = this.wantLod(t);
    for (const l of [t.near, t.mid, t.marks, t.wear, t.wires, t.lod[0], t.lod[1], t.lod[2]]) seen = seen * 3 + (l.state === "ready" ? (l.meshes.length ? 2 : 1) : 0);
    if (seen === t.seen) return;
    t.seen = seen;
    const near = t.near.state === "ready" && t.near.meshes.length > 0, mid = t.mid.state === "ready" && t.mid.meshes.length > 0, any = near || mid;
    for (const m of t.near.meshes) m.setEnabled(near);
    for (const m of t.mid.meshes) m.setEnabled(mid && !near);
    for (const m of t.marks.meshes) m.setEnabled(any);
    for (const m of t.wear.meshes) m.setEnabled(near);
    for (const m of t.wires.meshes) m.setEnabled(any);
    this.farGround.show(t.i, t.j, "ground", !any);
    const want = this.wantLod(t);
    const show = ([want, 1, 2, 0] as const).find((l) => t.lod[l].state === "ready") ?? -1;
    const state = `${show} ${t.lod.map((q) => (q.state === "ready" ? q.meshes.length : -1))}`;
    if (state === t.shown) return;
    t.shown = state;
    // the camera sees one level; the shadow maps choose their own (shadowCull.ts), so the others stay alive but unseen
    for (const n of ["facade", "facade_glass"]) this.farHouses?.show(t.i, t.j, n, show === 2);
    const has = t.lod.map((q) => q.state === "ready");
    t.lod.forEach((lv, level) => {
      for (const m of lv.meshes) {
        m.setEnabled(show !== -1);
        m.layerMask = level === show ? 0x0fffffff : 0;
        casterLevel.set(m, { level, has });
      }
    });
  }

  /** True when the streets and houses next to the camera are there. */
  get around(): boolean {
    return this.tiles.every((t) => t.dist >= 110 || (t.near.state === "ready" && (!this.mats.facade || t.lod[this.wantLod(t)].state === "ready")));
  }

  /** True when everything wanted around the camera is on screen. */
  get settled(): boolean {
    return this.pool.pending === 0 && this.farGround.settled && (this.farHouses?.settled ?? true) && this.tiles.every((t) => t.dist >= this.nearRadius || t.near.state === "ready")
      && this.tiles.every((t) => t.dist >= this.wearRadius || t.wear.state === "ready");
  }

  get position(): [number, number] {
    return [this.camX, this.camZ];
  }
}
