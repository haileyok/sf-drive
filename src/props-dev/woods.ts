// Every tree of the city beyond those that the lists of the streets near by hold (props.ts): some hundred thousand quads in a handful of draws. The file has neighbours
// next to each other, so that every `BLOCK` trees in a row lie in a small box; per picture the boxes beside the view are left out, a few hundred sums whatever the city holds.
//
// data/woods.bin (tools/woods.mjs) says what stands where, twelve bytes per tree, as the graphics card takes them. The pictures are those of farTrees.ts, a third as
// large and all in one file (blender/props/woods.py), and light and colour come from the same lines of shader. Trees within `NEAR` fold up in the vertex shader;
// round that distance both are drawn and dissolve into one another. All of it is fetched after the first picture; then the trees spread outwards.
import { Buffer, VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import type { DataBuffer } from "@babylonjs/core/Buffers/dataBuffer";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import { Constants } from "@babylonjs/core/Engines/constants";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import { X0, Z0 } from "../core/extent";
import { texture } from "../core/net";
import { inTurns, sent, turning } from "../core/turns";
import { looseOf, farEnd, farMaterial, farPixel, lightOf, thinOf, toneOf, type Woods as Pictures } from "./farTrees";
import type { Manifest } from "./loader";
import { LEAVES } from "./trees";

/** blender/props/woods.py prints it */
const WOODS = "woods.c12f76b0.json";
/** From so far on they take over, m: the lists of the streets reach to 700 m. */
const NEAR = 590, FULL = 690;
/** So fast they spread, m per s, and how far the last of them stand from anywhere. */
const SPREAD = 2600, ALL = 9000;
/** Trees per box, how far one reaches beyond its foot (m), and how many trees out of view are drawn rather than starting anew after them. */
const BLOCK = 512, REACH = 30, GAP = 1500;
interface Inner { _gl: WebGL2RenderingContext | undefined; _currentEffect: Effect | null; _uintIndicesCurrentlySet: boolean; _reportDrawCall(n?: number): void; _bindBuffer(b: DataBuffer | null, target: number): void }
interface Atlas { color: string; normal: string; size: [number, number]; at: Record<string, [number, number, number, number]> }

export class Woods {
  private readonly pictures: Pictures;
  private readonly mesh: Mesh;
  private born = 0;
  private drawn = 0;
  private buffer: Buffer | null = null;
  /** per block: middle x, z, half width x, z */
  private boxes = new Float32Array(0);
  /** first tree and how many, of what the picture sees */
  private readonly runs: number[] = [];
  /** The lists of the streets need not hold trees farther away than this. */
  reach = Infinity;
  /** for tools that compare the forms of a tree */
  readonly end = farEnd;
  count = 0;

  constructor(private readonly scene: Scene, private readonly base: string, private readonly manifest: () => Manifest) {
    this.pictures = { color: farPixel(scene, true), map: farPixel(scene, false), table: this.table(new Float32Array(20), 1) };
    const mesh = (this.mesh = new Mesh("trees of the city", scene)), v = new VertexData();
    v.positions = [-1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 1, 0];
    v.normals = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
    v.uvs = [0, 0, 1, 0, 1, 1, 0, 1];
    v.indices = [0, 1, 2, 0, 2, 3];
    v.applyToMesh(mesh);
    mesh.material = farMaterial(scene, "impostor_woods", this.pictures);
    mesh.receiveShadows = true;
    mesh.isPickable = false;
    mesh.alwaysSelectAsActiveMesh = true;
    mesh.doNotSyncBoundingInfo = true;
    mesh.freezeWorldMatrix();
    // Babylon's own instances want a matrix each
    (mesh as unknown as { _draw(sub: SubMesh, fill: number): void })._draw = (sub, fill) => this.draw(sub, fill);
    this.fill(new Uint8Array(12), 1);                                     // one that never shows, so that the program is made behind the loading screen
  }

  private table(data: Float32Array, rows: number): RawTexture {
    return new RawTexture(data, 5, rows, Constants.TEXTUREFORMAT_RGBA, this.scene, false, false, Texture.NEAREST_SAMPLINGMODE, Constants.TEXTURETYPE_FLOAT);
  }
  private fill(bytes: Uint8Array, n: number): void {
    const engine = this.scene.getEngine(), b = (this.buffer = new Buffer(engine, bytes, false, 12, false, true, true));
    this.mesh.setVerticesBuffer(new VertexBuffer(engine, b, "woodAt", false, false, 12, true, 0, 4, VertexBuffer.UNSIGNED_SHORT, false, true));
    this.mesh.setVerticesBuffer(new VertexBuffer(engine, b, "woodLook", false, false, 12, true, 8, 4, VertexBuffer.UNSIGNED_BYTE, false, true));
    this.drawn = n;
  }

  private draw(sub: SubMesh, fill: number): void {
    const e = this.scene.getEngine() as unknown as Inner & AbstractEngine, gl = e._gl, fx = e._currentEffect, { runs, boxes: B, drawn: n } = this;
    if (!gl || !fx || !B.length) { e.drawElementsType(fill, sub.indexStart, sub.indexCount, n); return; }
    // only the sides of the view: hardly a tree stands above or below it
    const planes = this.scene.frustumPlanes, l = planes[2], r = planes[3], lx = l.normal.x, lz = l.normal.z, rx = r.normal.x, rz = r.normal.z, ax = Math.abs(lx), az = Math.abs(lz), bx = Math.abs(rx), bz = Math.abs(rz);
    const ld = l.d + l.normal.y * 150 + Math.abs(l.normal.y) * 200, rd = r.d + r.normal.y * 150 + Math.abs(r.normal.y) * 200;
    runs.length = 0;
    for (let i = 0, from = 0, end = -GAP - 1; i < B.length; i += 4, from += BLOCK) {
      const x = B[i], z = B[i + 1], w = B[i + 2], d = B[i + 3];
      if (lx * x + lz * z + ax * w + az * d + ld < 0 || rx * x + rz * z + bx * w + bz * d + rd < 0) continue;
      if (from - end > GAP) runs.push(from, 0);
      end = Math.min(n, from + BLOCK);
      runs[runs.length - 1] = end - runs[runs.length - 2];
    }
    let sum = 0;
    for (let k = 1; k < runs.length; k += 2) sum += runs[k];
    if (sum > n * 0.7) { runs.length = 0; runs.push(0, n); }              // from a hill most of the city is seen: one draw is cheaper than a few more trees
    const at = fx.getAttributeLocationByName("woodAt"), look = fx.getAttributeLocationByName("woodLook");
    e._bindBuffer(this.buffer!.getBuffer(), gl.ARRAY_BUFFER);               // bindArrayBuffer would let go of the vertex array, and its list of corners with it
    for (let k = 0; k < runs.length; k += 2) {
      gl.vertexAttribPointer(at, 4, gl.UNSIGNED_SHORT, false, 12, runs[k] * 12);
      gl.vertexAttribPointer(look, 4, gl.UNSIGNED_BYTE, false, 12, runs[k] * 12 + 8);
      if (!k) e.drawElementsType(fill, sub.indexStart, sub.indexCount, runs[1]);   // sets the states that wait for a draw
      else gl.drawElementsInstanced(gl.TRIANGLES, sub.indexCount, e._uintIndicesCurrentlySet ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, 0, runs[k + 1]);
    }
    if (runs.length > 2) e._reportDrawCall(runs.length / 2 - 1);
  }

  /** Where each block of the list lies. */
  private *lay(at: Uint16Array, n: number): Generator<void> {
    const B = new Float32Array(Math.ceil(n / BLOCK) * 4);
    for (let b = 0; b * BLOCK < n; b++) {
      let x0 = 65535, x1 = 0, z0 = 65535, z1 = 0;
      for (let i = b * BLOCK * 6, end = Math.min(n, (b + 1) * BLOCK) * 6; i < end; i += 6) {
        const x = at[i], z = at[i + 1];
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (z < z0) z0 = z;
        if (z > z1) z1 = z;
      }
      B.set([X0 + (x0 + x1) / 16, Z0 + (z0 + z1) / 16, (x1 - x0) / 16 + REACH, (z1 - z0) / 16 + REACH], b * 4);
      if (b % 24 === 23) yield;
    }
    this.boxes = B;
  }

  /** After the first picture. Without its files the trees within the lists' reach stay all there are. */
  async load(): Promise<void> {
    try {
      const get = async (url: string) => { const r = await fetch(url); if (!r.ok || /html/.test(r.headers.get("content-type") ?? "")) throw new Error(`${url}: HTTP ${r.status}`); return r; };
      const [atlas, bytes] = await Promise.all([get(this.base + WOODS).then((r) => r.json() as Promise<Atlas>), get("data/woods.bin").then((r) => r.arrayBuffer())]);
      const long = new DataView(bytes).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, long))) as { n: number; looks: string[] };
      const { kinds, materials } = this.manifest(), rows = new Float32Array(head.looks.length * 20), [w, h] = atlas.size;
      head.looks.forEach((key, i) => {
        const e = kinds[key], f = e?.far as number[] | undefined, at = atlas.at[key], d = materials?.[`impostor_${e?.family}`] as { cell: number[] } | undefined;
        if (!f || !at || !d) return;                                      // a look that is gone: no size, nothing to see
        const [, half, hw, z0, z1, x, y, z, across, up] = f, tone = toneOf(this.manifest(), e.family as string).map((v) => v * lightOf(key));
        rows.set([half, hw, z0, z1, x, y, z, across, up, tone[0] * LEAVES.gain, tone[1] * LEAVES.gain, tone[2] * LEAVES.gain, at[0] / w, at[1] / h, at[3] / h, (2 * half * d.cell[1]) / d.cell[0], thinOf(this.manifest(), e.family as string), looseOf(e.family as string)], i * 20);
      });
      const picture = (url: string, srgb: boolean) => new Promise<Texture>((done, fail) => {
        const t = texture(this.base + url, this.scene, { invertY: false, onLoad: () => done(t), onError: (m) => fail(new Error(m)) });
        t.gammaSpace = srgb;
        t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
      });
      const [color, map] = await Promise.all([picture(atlas.color, true), picture(atlas.normal, false)]);
      this.pictures.color = color;
      this.pictures.map = map;
      this.pictures.table = this.table(rows, head.looks.length);
      const all = new Uint8Array(bytes, 4 + long, head.n * 12), lay = this.lay(new Uint16Array(bytes, 4 + long, head.n * 6), head.n), send = () => { this.fill(all, head.n); sent.mb += all.length / 1048576; };
      if (turning()) await inTurns((function* () { send(); yield; yield* lay; })()); else { send(); for (const _ of lay); }
      this.count = head.n;
      farEnd.from = NEAR;
      farEnd.to = FULL;
      this.born = performance.now();
    } catch (e) { console.error("the trees of the far city:", e); }
  }

  /** Once a frame. */
  update(): void {
    if (!this.born) return;
    farEnd.front = NEAR + ((performance.now() - this.born) / 1000) * SPREAD;
    if (farEnd.front < ALL) return;
    farEnd.front = 1e9;
    this.reach = FULL + 6;
    this.born = 0;
  }
}
