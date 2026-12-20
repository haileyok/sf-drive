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
 * On the player's machine this runs without a just-in-time compiler, so as little as possible happens per frame: which plots are near is asked
 * when the eye has moved 0.7 m, which of them are in sight when it has turned a few degrees as well, both with as much slack. All shapes are
 * drawn by one mesh, or Babylon would set up the same shader several times.
 *
 * What a shader gets for each plant: `gtuft` (the root in the world, and its number from 0 to 1, + 2 on a lot, + 4 at the edge of a lawn or bed, + 8 on a hill that nobody tends)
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
  /** m, from here on 2 x 2 plots are drawn as one; 0: never */
  wide: number;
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
interface Plot { x: number; z: number; size: number; low: number; high: number; first: number; n: number; edge: boolean; vao: (WebGLVertexArrayObject | null)[]; buffer: WebGLBuffer; d: number; form: number; show: number }
/** 2 x 2 plots, and all of them as one. */
interface Block { x: number; z: number; size: number; whole: Plot | null; plots: Plot[] }
interface Cell { x: number; z: number; busy: boolean; used: number; buffer: WebGLBuffer | null; blocks: Block[] }
interface Form { vertices: WebGLBuffer; index: WebGLBuffer; count: number }
type Engine = AbstractEngine & { _gl: WebGL2RenderingContext; _cachedVertexArrayObject: WebGLVertexArrayObject | null; _currentEffect: Effect; applyStates(): void; _reportDrawCall(): void };

export class Scatter {
  /** one worker for all of them: it has the tile at hand that both ask for */
  private static worker: TilePool | null = null;
  private readonly pool = (Scatter.worker ??= new TilePool(1));
  private readonly cells = new Map<string, Cell>();
  /** all plots within reach, the nearest first; and those of them that are in sight */
  private readonly near: Plot[] = [];
  private readonly seen: Plot[] = [];
  readonly forms: Form[];
  private readonly engine: Engine;
  private x = NaN;
  private y = NaN;
  private z = NaN;
  /** metres the eye may move until the plots are chosen anew */
  private loose = 0.7;
  /** something has come or gone */
  private fresh = false;
  /** where the eye looked when the plots in sight were chosen, and how wide */
  private readonly look = new Float64Array(4);
  private readonly scene: Scene;
  /** where the shader wants its attributes; every vertex array is made for that */
  private effect: Effect | null = null;
  private at: number[] = [];
  /** bytes sent to the graphics card so far */
  sent = 0;

  constructor(scene: Scene, private readonly plan: Plan) {
    this.scene = scene;
    this.engine = scene.getEngine() as unknown as Engine;
    this.forms = plan.shapes.map((s) => {
      const gl = this.engine._gl, vertices = gl.createBuffer()!, index = gl.createBuffer()!, own = gl.createVertexArray();
      this.write(vertices, new Float32Array(s.data));
      gl.bindVertexArray(own);                       // or else the index would become that of whatever is bound now
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(s.index), gl.STATIC_DRAW);
      gl.bindVertexArray(this.engine._cachedVertexArrayObject ?? null);
      gl.deleteVertexArray(own);
      return { vertices, index, count: s.index.length };
    });
    // Babylon sees one plant, sets the shader up for it, and then we draw
    const s = plan.shapes[0], mesh = new Mesh(s.name, scene), d = new VertexData(), pick = (o: number, c: number) => Array.from({ length: (s.data.length / 10) * c }, (_v, i) => s.data[Math.floor(i / c) * 10 + o + (i % c)]);
    d.positions = pick(0, 3); d.normals = pick(3, 3); d.uvs = pick(6, 2); d.uvs2 = pick(8, 2); d.indices = s.index;
    d.applyToMesh(mesh);
    mesh.material = plan.material; mesh.alwaysSelectAsActiveMesh = true; mesh.doNotSyncBoundingInfo = true; mesh.isPickable = false; mesh.receiveShadows = true;
    const forms = this.forms, seen = this.seen;
    byChoice(mesh, {
      pick: () => view.pass === "picture" && this.near.length > 0 && (this.choose(), seen.length > 0),
      draw: () => this.draw(),
      get drawn() { let n = 0; for (const p of seen) n += p.show * forms[p.form].count; return n / 3; },
    });
  }

  get settled(): boolean {
    return this.pool.pending === 0;
  }

  /** Which plots are near, the nearest first, how many of their plants stand, and in which shape. */
  update(x: number, y: number, z: number, ground: number): void {
    if (y - ground > 25) { this.near.length = this.seen.length = 0; this.x = NaN; return; }
    if (!this.fresh && Math.abs(x - this.x) < this.loose && Math.abs(z - this.z) < this.loose && Math.abs(y - this.y) < 0.5) return;
    this.x = x; this.y = y; this.z = z; this.fresh = false; this.look.fill(0);
    const loose = (this.loose = 0.7 + Math.max(0, view.speed - 4) * 0.1), { near, plan } = this, { cell, far, wide } = plan, reach = far + loose, few = plan.share(wide), now = performance.now();
    const away = (ax: number, az: number, size: number) => { const dx = Math.max(0, ax - x, x - ax - size), dz = Math.max(0, az - z, z - az - size); return Math.max(0, Math.sqrt(dx * dx + dz * dz) - loose); };
    const add = (p: Plot, d: number, of = 1) => { p.d = d; p.form = plan.shape(d + loose, p.edge); p.show = Math.ceil((p.n * plan.share(d)) / of); near.push(p); };
    near.length = 0;
    for (let j = Math.floor((z - reach) / cell); j * cell < z + reach; j++)
      for (let i = Math.floor((x - reach) / cell); i * cell < x + reach; i++) {
        const far0 = away(i * cell, j * cell, cell);
        if (far0 > far) continue;
        const key = `${i} ${j}`;
        let c = this.cells.get(key);
        if (!c) { this.cells.set(key, (c = { x: i * cell, z: j * cell, busy: true, used: now, buffer: null, blocks: [] })); void this.load(c, i, j, far0); }
        c.used = now;
        for (const b of c.blocks) {
          const d = away(b.x, b.z, b.size);
          if (d > far) continue;
          if (b.whole && d >= wide) add(b.whole, d, few);
          else for (const p of b.plots) { const e = away(p.x, p.z, p.size); if (e <= far) add(p, e); }
        }
      }
    near.sort((a, b) => a.d - b.d);
    if (!near.length) this.seen.length = 0;
    if (this.cells.size > 160) for (const [k, c] of this.cells) if (!c.busy && now - c.used > 15000) { this.drop(c); this.cells.delete(k); }
  }

  /** Which of them the picture sees: asked again when the eye has turned by three degrees, or its angle has changed. */
  private choose(): void {
    const m = this.scene.getTransformMatrix().m, L = this.look, zoom = m[0] * m[0] + m[4] * m[4] + m[8] * m[8];
    if (m[3] * L[0] + m[7] * L[1] + m[11] * L[2] > 0.9986 && Math.abs(zoom / L[3] - 1) < 0.02) return;
    L[0] = m[3]; L[1] = m[7]; L[2] = m[11]; L[3] = zoom;
    const { near, seen, plan } = this, [side, high] = plan.reach;
    seen.length = 0;
    for (const p of near) {
      const r = side + 0.5 * this.loose + 0.055 * (p.d + p.size);
      if (view.sees(p.x - r, p.low - side - 0.02 * p.d, p.z - r, p.x + p.size + r, p.high + high, p.z + p.size + r)) seen.push(p);
    }
  }

  private draw(): void {
    const e = this.engine, gl = e._gl, seen = this.seen, forms = this.forms;
    if (e._currentEffect !== this.effect) this.prepare(e._currentEffect);
    e.applyStates();
    e._reportDrawCall();
    for (let i = 0; i < seen.length; i++) {
      const p = seen[i], f = forms[p.form];
      gl.bindVertexArray((p.vao[p.form] ??= this.array(f, p)));
      gl.drawElementsInstanced(gl.TRIANGLES, f.count, gl.UNSIGNED_SHORT, 0, p.show);
    }
    gl.bindVertexArray(e._cachedVertexArrayObject ?? null);
  }

  /** Another program: if it wants the attributes elsewhere, all vertex arrays are made anew. */
  private prepare(effect: Effect): void {
    const gl = this.engine._gl, at = ["position", "normal", "uv", "uv2", "gtuft", "gslope"].map((n) => effect.getAttributeLocationByName(n));
    this.effect = effect;
    if (at.join() === this.at.join()) return;
    this.at = at;
    for (const c of this.cells.values()) for (const p of this.plots(c)) { for (const v of p.vao) gl.deleteVertexArray(v); p.vao.fill(null); }
  }

  private *plots(c: Cell): Generator<Plot> {
    for (const b of c.blocks) { if (b.whole) yield b.whole; yield* b.plots; }
  }

  private array(f: Form, p: Plot): WebGLVertexArrayObject {
    const gl = this.engine._gl, at = this.at, v = gl.createVertexArray()!, was = gl.getParameter(gl.ARRAY_BUFFER_BINDING) as WebGLBuffer | null;
    gl.bindVertexArray(v);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, f.index);
    const from = (b: WebGLBuffer | null, stride: number, list: [number, number, number][], per: number) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      for (const [a, size, offset] of list) if (a >= 0) { gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, size, gl.FLOAT, false, stride, offset); gl.vertexAttribDivisor(a, per); }
    };
    from(f.vertices, 40, [[at[0], 3, 0], [at[1], 3, 12], [at[2], 2, 24], [at[3], 2, 32]], 0);
    from(p.buffer, 24, [[at[4], 4, p.first * 24], [at[5], 2, p.first * 24 + 16]], 1);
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
    for (const p of this.plots(c)) for (const v of p.vao) gl.deleteVertexArray(v);
    gl.deleteBuffer(c.buffer);
  }

  private async load(c: Cell, i: number, j: number, d: number): Promise<void> {
    const { plant, cell, plots, perM2, split, wide, shapes } = this.plan, per = TILE / cell, ti = Math.floor(i / per), tj = Math.floor(j / per), few = wide ? this.plan.share(wide) : 0;
    const got = await this.pool.request({ type: "grass", plant, url: `data/ground/${ti}_${tj}.sfm`, cell: [i - ti * per, j - tj * per, cell], tile: [ti * TILE, tj * TILE], density: perM2, plots, split, wide: few }, () => d);
    const t = got?.[0]?.attributes.tuft.data as Float32Array | undefined, table = got?.[0]?.attributes.plot?.data as Float32Array | undefined;
    c.busy = false;
    if (!t?.length || !table) return;
    const buffer = (c.buffer = this.engine._gl.createBuffer()!), fine = plots * plots * (split ? 2 : 1), half = plots / 2;
    this.write(buffer, t);
    // `k`: number of the plot in the table, `a`: its place, `n` of them to a side
    const plot = (k: number, a: number, n: number, edge: boolean): Plot | null => {
      const size = cell / n, many = table[k * 4 + 1];
      return many ? { x: c.x + (a % n) * size, z: c.z + Math.floor(a / n) * size, size, low: table[k * 4 + 2], high: table[k * 4 + 3], first: table[k * 4], n: many, edge, vao: shapes.map(() => null), buffer, d: 0, form: 0, show: 0 } : null;
    };
    const blocks = new Map<number, Block>();
    for (let k = 0; k < fine; k++) {
      const a = k % (plots * plots), p = plot(k, a, plots, k >= plots * plots), at = Math.floor(Math.floor(a / plots) / 2) * half + Math.floor((a % plots) / 2);
      if (!p) continue;
      let b = blocks.get(at);
      if (!b) blocks.set(at, (b = { x: c.x + ((at % half) * cell) / half, z: c.z + (Math.floor(at / half) * cell) / half, size: cell / half, whole: few ? plot(fine + at, at, half, false) : null, plots: [] }));
      b.plots.push(p);
    }
    c.blocks = [...blocks.values()];
    this.fresh = true;
  }
}
