import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { Effect } from "@babylonjs/core/Materials/effect";
import type { Material } from "@babylonjs/core/Materials/material";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { Scene } from "@babylonjs/core/scene";
import { byChoice, view } from "../core/view";
import { TilePool } from "./tilePool";

/**
 * Small plants round the camera: blades of grass (grass.ts), leaves of ivy (ivy.ts). A worker spreads them over the ground of a tile, one cell at
 * a time and sorted into plots. What it sends goes to the graphics card once; from then on nothing is written any more, every picture only says
 * which plots it sees and how many of their plants, those with the lowest numbers. Turning, size and growth are up to the plant's vertex shader.
 *
 * What a shader gets for each plant: `gtuft` (the root in the world, and its number from 0 to 1, + 2 on a lot, + 4 at the edge of a lawn or bed)
 * and `gslope` (the slope along x and z, at an edge the way out instead).
 */
const TILE = 256;

/** A shape that is drawn for each plant: position, normal and two pairs of numbers of its own (attributes `uv` and `uv2`), ten numbers a vertex. */
export interface Shape { name: string; data: number[]; index: number[] }
export interface Plan {
  plant: "lawn" | "ivy";
  material: Material;
  shapes: Shape[];
  perM2: number;
  /** side of a cell, which is loaded at once, and plots along it */
  cell: number;
  plots: number;
  /** m, where they end */
  far: number;
  /** metres they can reach over their plot, and above it */
  reach: [number, number];
  /** plants at the edges in plots of their own */
  split: boolean;
  shape(d: number, edge: boolean): number;
  /** share of the plants that stand at this distance; the shader has the same rule and lets the last of them grow */
  share(d: number): number;
}

/** Where its plants lie in the buffer of the cell, and one vertex array for each shape, made when it is first drawn. */
interface Plot { x: number; z: number; low: number; high: number; first: number; n: number; edge: boolean; vao: (WebGLVertexArrayObject | null)[]; d: number }
interface Cell { x: number; z: number; busy: boolean; used: number; buffer: WebGLBuffer | null; plots: Plot[] }
interface Form { vertices: WebGLBuffer; index: WebGLBuffer; count: number; plots: Plot[]; cells: Cell[]; n: Int32Array }
type Engine = AbstractEngine & { _gl: WebGL2RenderingContext; _cachedVertexArrayObject: WebGLVertexArrayObject | null; _currentEffect: Effect; applyStates(): void; _reportDrawCall(): void };

export class Scatter {
  /** one worker for all of them: it has the tile at hand that both ask for */
  private static worker: TilePool | null = null;
  private readonly pool = (Scatter.worker ??= new TilePool(1));
  private readonly cells = new Map<string, Cell>();
  private readonly near: Cell[] = [];
  readonly forms: Form[];
  private readonly engine: Engine;
  private x = 0;
  private z = 0;
  /** the pass that the plots were chosen for */
  private turn = -1;
  /** where the shader wants its attributes; every vertex array is made for that */
  private at = "";
  /** bytes sent to the graphics card so far */
  sent = 0;

  constructor(scene: Scene, private readonly plan: Plan) {
    this.engine = scene.getEngine() as unknown as Engine;
    this.forms = plan.shapes.map((s, k) => {
      const gl = this.engine._gl, vertices = gl.createBuffer()!, index = gl.createBuffer()!, own = gl.createVertexArray();
      this.write(vertices, new Float32Array(s.data));
      gl.bindVertexArray(own);                       // or else the index would become that of whatever is bound now
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(s.index), gl.STATIC_DRAW);
      gl.bindVertexArray(this.engine._cachedVertexArrayObject ?? null);
      gl.deleteVertexArray(own);
      const form: Form = { vertices, index, count: s.index.length, plots: [], cells: [], n: new Int32Array(1024) };
      // Babylon sees one plant, sets the shader up for it, and then we draw
      const mesh = new Mesh(s.name, scene), d = new VertexData(), pick = (o: number, c: number) => Array.from({ length: (s.data.length / 10) * c }, (_v, i) => s.data[Math.floor(i / c) * 10 + o + (i % c)]);
      d.positions = pick(0, 3); d.normals = pick(3, 3); d.uvs = pick(6, 2); d.uvs2 = pick(8, 2); d.indices = s.index;
      d.applyToMesh(mesh);
      mesh.material = plan.material; mesh.alwaysSelectAsActiveMesh = true; mesh.doNotSyncBoundingInfo = true; mesh.isPickable = false; mesh.receiveShadows = true;
      byChoice(mesh, {
        pick: () => view.pass === "picture" && (this.choose(), form.plots.length > 0),
        draw: () => this.draw(form, k),
        get drawn() { let n = 0; for (let i = 0; i < form.plots.length; i++) n += form.n[i]; return (n * form.count) / 3; },
      });
      return form;
    });
  }

  get settled(): boolean {
    return this.pool.pending === 0;
  }

  update(x: number, y: number, z: number, ground: number): void {
    this.x = x; this.z = z;
    this.near.length = 0;
    if (y - ground > 25) return;
    const { cell, far } = this.plan, now = performance.now(), i0 = Math.floor(x / cell), j0 = Math.floor(z / cell), r = Math.ceil(far / cell);
    for (let j = j0 - r; j <= j0 + r; j++)
      for (let i = i0 - r; i <= i0 + r; i++) {
        const dx = Math.max(0, i * cell - x, x - (i + 1) * cell), dz = Math.max(0, j * cell - z, z - (j + 1) * cell);
        if (dx * dx + dz * dz > far * far) continue;
        const key = `${i} ${j}`;
        let c = this.cells.get(key);
        if (!c) { this.cells.set(key, (c = { x: i * cell, z: j * cell, busy: true, used: now, buffer: null, plots: [] })); void this.load(c, i, j, Math.hypot(dx, dz)); }
        c.used = now;
        if (c.plots.length) this.near.push(c);
      }
    if (this.cells.size > 160) for (const [k, c] of this.cells) if (!c.busy && now - c.used > 15000) { this.drop(c); this.cells.delete(k); }
  }

  /** Which plots the picture sees, the nearest first, and how many of their plants. */
  private choose(): void {
    if (this.turn === view.turn) return;
    this.turn = view.turn;
    const { x, z, plan } = this, S = plan.cell / plan.plots, [wide, high] = plan.reach;
    for (const f of this.forms) f.plots.length = f.cells.length = 0;
    for (const c of this.near)
      for (const p of c.plots) {
        const dx = Math.max(0, p.x - x, x - p.x - S), dz = Math.max(0, p.z - z, z - p.z - S);
        p.d = Math.sqrt(dx * dx + dz * dz);
        if (p.d > plan.far || !view.sees(p.x - wide, p.low - wide, p.z - wide, p.x + S + wide, p.high + high, p.z + S + wide)) continue;
        const f = this.forms[plan.shape(p.d, p.edge)];
        f.plots.push(p); f.cells.push(c);
      }
    for (const f of this.forms) {
      const order = f.plots.map((_, i) => i).sort((a, b) => f.plots[a].d - f.plots[b].d), plots = order.map((i) => f.plots[i]), cells = order.map((i) => f.cells[i]);
      for (let i = 0; i < plots.length; i++) { f.plots[i] = plots[i]; f.cells[i] = cells[i]; f.n[i] = Math.ceil(plots[i].n * plan.share(plots[i].d)); }
    }
  }

  private draw(f: Form, form: number): void {
    const e = this.engine, gl = e._gl, at = ["position", "normal", "uv", "uv2", "gtuft", "gslope"].map((n) => e._currentEffect.getAttributeLocationByName(n)), key = at.join();
    if (key !== this.at) {                           // another program: all vertex arrays anew
      this.at = key;
      for (const c of this.cells.values()) for (const p of c.plots) { for (const v of p.vao) gl.deleteVertexArray(v); p.vao.fill(null); }
    }
    e.applyStates();
    e._reportDrawCall();
    for (let i = 0; i < f.plots.length; i++) {
      const p = f.plots[i];
      gl.bindVertexArray((p.vao[form] ??= this.array(f, f.cells[i], p, at)));
      gl.drawElementsInstanced(gl.TRIANGLES, f.count, gl.UNSIGNED_SHORT, 0, f.n[i]);
    }
    gl.bindVertexArray(e._cachedVertexArrayObject ?? null);
  }

  private array(f: Form, c: Cell, p: Plot, at: number[]): WebGLVertexArrayObject {
    const gl = this.engine._gl, v = gl.createVertexArray()!, was = gl.getParameter(gl.ARRAY_BUFFER_BINDING) as WebGLBuffer | null;
    gl.bindVertexArray(v);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, f.index);
    const from = (b: WebGLBuffer | null, stride: number, list: [number, number, number][], per: number) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      for (const [a, size, offset] of list) if (a >= 0) { gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, size, gl.FLOAT, false, stride, offset); gl.vertexAttribDivisor(a, per); }
    };
    from(f.vertices, 40, [[at[0], 3, 0], [at[1], 3, 12], [at[2], 2, 24], [at[3], 2, 32]], 0);
    from(c.buffer, 24, [[at[4], 4, p.first * 24], [at[5], 2, p.first * 24 + 16]], 1);
    gl.bindBuffer(gl.ARRAY_BUFFER, was);
    return v;
  }

  /** Once and for all. Babylon believes to know which buffer is bound, so that one is bound again. */
  private write(b: WebGLBuffer, data: Float32Array): void {
    const gl = this.engine._gl, was = gl.getParameter(gl.ARRAY_BUFFER_BINDING) as WebGLBuffer | null;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, was);
    this.sent += data.byteLength;
  }

  private drop(c: Cell): void {
    const gl = this.engine._gl;
    for (const p of c.plots) for (const v of p.vao) gl.deleteVertexArray(v);
    gl.deleteBuffer(c.buffer);
  }

  private async load(c: Cell, i: number, j: number, d: number): Promise<void> {
    const { plant, cell, plots, perM2, split, shapes } = this.plan, per = TILE / cell, ti = Math.floor(i / per), tj = Math.floor(j / per), S = cell / plots;
    const got = await this.pool.request({ type: "grass", plant, url: `data/ground/${ti}_${tj}.sfm`, cell: [i - ti * per, j - tj * per, cell], tile: [ti * TILE, tj * TILE], density: perM2, plots, split }, () => d);
    const t = got?.[0]?.attributes.tuft.data as Float32Array | undefined, table = got?.[0]?.attributes.plot?.data as Float32Array | undefined;
    c.busy = false;
    if (!t?.length || !table) return;
    c.buffer = this.engine._gl.createBuffer();
    this.write(c.buffer!, t);
    for (let k = 0; k < table.length / 4; k++) {
      const [first, n, low, high] = table.subarray(k * 4, k * 4 + 4), at = k % (plots * plots);
      if (n) c.plots.push({ x: c.x + (at % plots) * S, z: c.z + Math.floor(at / plots) * S, low, high, first, n, edge: k >= plots * plots, vao: shapes.map(() => null), d: 0 });
    }
  }
}
