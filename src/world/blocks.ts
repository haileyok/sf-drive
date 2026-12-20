import type { Material } from "@babylonjs/core/Materials/material";
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { toMesh } from "../core/meshes";
import type { MeshData } from "../core/sfm";
import { inPieces } from "../core/view";

const SIDE = 4;

interface Part {
  /** null once it's on the graphics card */
  data: MeshData | null;
  index: Uint32Array;
  /** its pieces (view.ts), in the frame of the block */
  pieces: Float32Array;
  /** first vertex in the block */
  at: number;
  count: number;
  on: boolean;
}
interface Block {
  key: string;
  name: string;
  x: number; z: number;
  parts: Map<string, Part>;
  /** parts the block will have when all is loaded */
  whole: number;
  mesh: Mesh | null;
  caster: Mesh | null;
  /** new parts since the last build */
  stale: boolean;
  /** parts were switched on or off */
  moved: boolean;
  /** nothing new will come, the vertices were given away */
  done: boolean;
  since: number;
}

/**
 * Far tiles drawn together, 4 x 4 of them in one mesh: a thousand meshes cost the processor more than their triangles cost the card. Which
 * tiles of a block show is a matter of its index list, so one of them can give way to its finer form at any time. A second mesh with the
 * positions of all of them casts the shadows.
 */
export class Blocks {
  private readonly blocks = new Map<string, Block>();
  private frame = 0;
  /** The casters have positions only, too little for the material of the others. */
  private readonly dark: StandardMaterial;

  /** `tiles`: how many tiles a block at (bi, bj) has. */
  constructor(private readonly scene: Scene, private readonly label: string, private readonly material: Material, private readonly tile: number, private readonly tiles: (bi: number, bj: number) => number,
    private readonly onCaster: ((m: Mesh) => void) | null, private readonly onMesh: (m: Mesh) => void = () => {}) {
    this.dark = new StandardMaterial(`${label} casters`, scene);
    this.dark.backFaceCulling = material.backFaceCulling;
  }

  private block(i: number, j: number, name: string): Block {
    const bi = Math.floor(i / SIDE), bj = Math.floor(j / SIDE), key = `${name} ${bi} ${bj}`;
    let b = this.blocks.get(key);
    if (!b) this.blocks.set(key, (b = { key, name, x: bi * SIDE * this.tile, z: bj * SIDE * this.tile, parts: new Map(), whole: this.tiles(bi, bj), mesh: null, caster: null, stale: false, moved: false, done: false, since: 0 }));
    return b;
  }

  /** The form of tile (i, j); null: there's nothing to draw. `on`: the camera sees it. */
  add(i: number, j: number, name: string, d: MeshData | null, on: boolean): void {
    const b = this.block(i, j, name), id = `${i} ${j}`;
    if (b.done || b.parts.has(id)) return;
    let pieces = new Float32Array(0);
    if (d) {
      const p = d.attributes.position, q = new Float32Array(p.data as Float32Array), dx = i * this.tile - b.x, dz = j * this.tile - b.z;
      for (let k = 0; k < q.length; k += 3) { q[k] += dx; q[k + 2] += dz; }
      d = { ...d, attributes: { ...d.attributes, position: { ...p, data: q } } };
      const box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
      for (let k = 0; k < q.length; k++) { box[k % 3] = Math.min(box[k % 3], q[k]); box[(k % 3) + 3] = Math.max(box[(k % 3) + 3], q[k]); }
      pieces = d.pieces ? d.pieces.map((v, k) => (k % 8 === 2 || k % 8 === 5 ? v + dx : k % 8 === 4 || k % 8 === 7 ? v + dz : v)) : new Float32Array([0, d.index.length, ...box]);
    }
    b.parts.set(id, { data: d, pieces, index: d ? d.index : new Uint32Array(0), at: 0, count: d?.vertexCount ?? 0, on });
    b.stale = true;
  }

  show(i: number, j: number, name: string, on: boolean): void {
    const b = this.blocks.get(`${name} ${Math.floor(i / SIDE)} ${Math.floor(j / SIDE)}`), p = b?.parts.get(`${i} ${j}`);
    if (!p || p.on === on) return;
    p.on = on;
    b!.moved = true;
  }

  get settled(): boolean {
    for (const b of this.blocks.values()) if (b.stale || b.moved) return false;
    return true;
  }

  /** Once per frame: builds at most one block, and only when all its tiles are there or some have waited for a while. */
  update(): void {
    this.frame++;
    for (const b of this.blocks.values()) if (b.stale && (b.parts.size >= b.whole || this.frame - b.since > 45)) return this.build(b);
    for (const b of this.blocks.values()) if (b.moved) return this.select(b);
  }

  private build(b: Block): void {
    b.stale = false;
    b.since = this.frame;
    const parts = [...b.parts.values()], some = parts.find((p) => p.data)?.data;
    b.done = b.parts.size >= b.whole;
    if (!some) return;
    let n = 0, m = 0;
    for (const p of parts) { p.at = n; n += p.count; m += p.index.length; }
    const attributes: MeshData["attributes"] = {};
    for (const [k, a] of Object.entries(some.attributes)) {
      const all = new (a.data.constructor as new (n: number) => Float32Array)(n * a.size);
      for (const p of parts) if (p.data) all.set(p.data.attributes[k].data as Float32Array, p.at * a.size);
      attributes[k] = { ...a, data: all };
    }
    const index = new Uint32Array(m);
    let o = 0;
    for (const p of parts) for (let i = 0; i < p.index.length; i++) index[o++] = p.index[i] + p.at;
    const place = (mesh: Mesh) => {
      mesh.position.set(b.x, 0, b.z);
      mesh.freezeWorldMatrix();
      mesh.material = this.material;
      return mesh;
    };
    b.mesh?.dispose(false, false);
    // always 32 bits wide: the list grows and shrinks
    b.mesh = place(toMesh(`${this.label} ${b.key}`, { name: b.name, material: b.name, vertexCount: n, index, attributes }, this.scene, {}, true));
    b.mesh.receiveShadows = true;
    this.onMesh(b.mesh);
    if (this.onCaster) {
      b.caster?.dispose(false, false);
      b.caster = place(toMesh(`${this.label} caster ${b.key}`, { name: b.name, material: "shadow", vertexCount: n, index, attributes: { position: attributes.position } }, this.scene));
      b.caster.material = this.dark;
      b.caster.layerMask = 0;
      inPieces(b.caster, this.table(parts));
      this.onCaster(b.caster);
    }
    if (b.done) for (const p of parts) p.data = null;
    this.select(b);
  }

  /** The pieces of these parts, one after the other. */
  private table(parts: Part[]): Float32Array {
    const rows: number[] = [];
    let at = 0;
    for (const p of parts) {
      for (let k = 0; k < p.pieces.length; k += 8) rows.push(p.pieces[k] + at, ...p.pieces.subarray(k + 1, k + 8));
      at += p.index.length;
    }
    return new Float32Array(rows);
  }

  private select(b: Block): void {
    b.moved = false;
    if (!b.mesh) return;
    let m = 0, o = 0;
    for (const p of b.parts.values()) if (p.on) m += p.index.length;
    b.mesh.setEnabled(m > 0);
    if (!m) return;
    const index = new Uint32Array(m);
    for (const p of b.parts.values()) if (p.on) for (let i = 0; i < p.index.length; i++) index[o++] = p.index[i] + p.at;
    const box = b.mesh.getBoundingInfo();
    b.mesh.setIndices(index, b.mesh.getTotalVertices());
    b.mesh.setBoundingInfo(box);
    inPieces(b.mesh, this.table([...b.parts.values()].filter((p) => p.on)));
  }
}
