/** Writes one part of the scene in the format of engine/CONTRACT.md. Used by every exporter. */
import { mkdirSync, writeFileSync, renameSync, existsSync, copyFileSync, linkSync, rmSync, openSync, writeSync, closeSync } from 'node:fs';
import { join, basename } from 'node:path';
import { homedir } from 'node:os';

export const ORIGIN = [830, 0, 2135];
/** The finish a run makes (CONTRACT.md, "The whole map"): `SF_FINISH=plain` or `fine` (the default). */
export const FINISH = process.env.SF_FINISH === 'plain' ? 'plain' : 'fine';
const ENGINE = join(homedir(), 'scratch-ref/sf-drive/engine');
/** Where fine parts lie and where plain ones do; SF_PARTS, when it is set, names one folder for both. */
export const FINE_PARTS = process.env.SF_PARTS ?? join(ENGINE, 'parts'), PLAIN_PARTS = process.env.SF_PARTS ?? join(ENGINE, 'parts_plain');
/** Where this run writes. */
export const PARTS = FINISH === 'plain' ? PLAIN_PARTS : FINE_PARTS;
/** The tiles a run makes: `SF_TILES="i,j i,j ..."` or `SF_TILE=i,j` -> [[i, j], ...]; [] when neither is set ('far' and other words are left to the exporter). */
export function tilesOf(env = process.env) {
  const words = (env.SF_TILES ?? env.SF_TILE ?? '').trim().split(/\s+/).filter((w) => /^-?\d+,-?\d+$/.test(w));
  return words.map((w) => w.split(',').map(Number));
}
/** The box of tile (i, j) in world metres [x0, z0, x1, z1]: 256 m squares, the middle of (0, 0) at world (830, 2135). */
export const tileBox = (i, j) => [830 + 256 * i - 128, 2135 + 256 * j - 128, 830 + 256 * i + 128, 2135 + 256 * j + 128];

const bytes = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

export class Part {
  /** `root`: the folder of parts it goes to (one that is the same in both finishes, as part traffic, takes FINE_PARTS) */
  constructor(name, root = PARTS) {
    this.name = name;
    this.root = root;
    this.dir = join(root, `${name}.new`);
    rmSync(this.dir, { recursive: true, force: true });
    mkdirSync(join(this.dir, 'tex'), { recursive: true });
    this.fd = openSync(join(this.dir, 'part.bin'), 'w');
    this.at = 0;
    this.json = { part: name, bin: 'part.bin', meshes: [], instances: [], records: { offset: 0, count: 0 }, materials: [], textures: [], lights: [] };
    this.known = new Map();
    this.recs = [];
  }
  /** Puts an array into the file and returns where. */
  put(a) {
    const b = bytes(a), here = this.at;
    let done = 0;
    while (done < b.length) done += writeSync(this.fd, b, done, Math.min(b.length - done, 1 << 28));
    const pad = (16 - (b.length & 15)) & 15;
    if (pad) writeSync(this.fd, new Uint8Array(pad));
    this.at += b.length + pad;
    return here;
  }
  /** Copies a picture into the part, once, and returns its name there. */
  picture(file, as = basename(file)) {
    const key = `${file}>${as}`;
    // a hard link where it can be (the same library pictures are in every tile's part; their files are only ever written anew, never changed in place)
    if (!this.known.has(key)) { const to = join(this.dir, 'tex', as); try { linkSync(file, to); } catch { copyFileSync(file, to); } this.known.set(key, `tex/${as}`); }
    return this.known.get(key);
  }
  /** The same for a picture that lies in memory, already encoded (from a GLB). */
  pictureBytes(data, as) {
    if (!existsSync(join(this.dir, 'tex', as))) writeFileSync(join(this.dir, 'tex', as), data);
    return `tex/${as}`;
  }
  /** A further picture for a surface program; returns its number for `tex_part`. */
  texture(file, use = 'color') { this.json.textures.push({ file, use }); return this.json.textures.length - 1; }
  material(m) { this.json.materials.push({ family: 'pbr', flags: [], base: [1, 1, 1], rough: 1, metal: 1, bump: 1, emit: [0, 0, 0], ...m }); return this.json.materials.length - 1; }
  /** pos, nrm: Float32Array; uv: Float32Array; col: Uint8Array x4; x: Uint32Array; idx: Uint32Array; mat: number or mats: Uint16Array. Positions relative to ORIGIN (or to the model). */
  mesh({ name, pos, nrm, uv, col, x, idx, mat, mats }) {
    const verts = pos.length / 3, tris = idx.length / 3;
    if (nrm.length !== pos.length) throw new Error(`${name}: ${nrm.length} normals for ${pos.length}`);
    for (const [a, n, w] of [[uv, 2, 'uv'], [col, 4, 'col'], [x, 1, 'x']]) if (a && a.length !== verts * n) throw new Error(`${name}: ${w} has ${a.length}, wants ${verts * n}`);
    if (mats && mats.length !== tris) throw new Error(`${name}: ${mats.length} materials for ${tris} triangles`);
    const m = { name, verts, tris, pos: this.put(pos), nrm: this.put(nrm), idx: this.put(idx instanceof Uint32Array ? idx : Uint32Array.from(idx)) };
    if (uv) m.uv = this.put(uv);
    if (col) m.col = this.put(col);
    if (x) m.x = this.put(x);
    if (mats) m.mats = this.put(mats); else m.mat = mat ?? 0;
    this.json.meshes.push(m);
    return this.json.meshes.length - 1;
  }
  /** m: 12 numbers, rows of a 3x4 matrix. */
  instance(mesh, m = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], more = {}) { this.json.instances.push({ mesh, m: Array.from(m, (v) => +v.toFixed(6)), ...more }); }
  /** Adds one record of four words and returns its number. */
  record(a, b = 0, c = 0, d = 0) { this.recs.push(a >>> 0, b >>> 0, c >>> 0, d >>> 0); return this.recs.length / 4 - 1; }
  light(l) { this.json.lights.push(l); }
  done() {
    if (this.recs.length) this.json.records = { count: this.recs.length / 4, offset: this.put(Uint32Array.from(this.recs)) };
    closeSync(this.fd);
    writeFileSync(join(this.dir, 'part.json'), JSON.stringify(this.json));
    const to = join(this.root, this.name), old = join(this.root, `${this.name}.old`);
    rmSync(old, { recursive: true, force: true });
    if (existsSync(to)) renameSync(to, old);
    renameSync(this.dir, to);
    const j = this.json;
    const tris = j.meshes.reduce((s, m) => s + m.tris, 0), drawn = j.instances.reduce((s, i) => s + j.meshes[i.mesh].tris, 0);
    console.log(`${this.name}: ${j.meshes.length} meshes, ${(tris / 1e6).toFixed(2)} M triangles (${(drawn / 1e6).toFixed(2)} M with repeats), ${j.instances.length} instances, ${j.materials.length} materials, ${j.lights.length} lights, ${(this.at / 1e6).toFixed(0)} MB`);
  }
}
