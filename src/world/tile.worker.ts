/** Fetches and prepares tile geometry off the main thread. */
import { type MeshData, pack, parseSfm } from "../core/sfm";
import { readGlb, type ShadeWish } from "../props-dev/glb";
import { steady } from "../core/steady";
import { splitPieces } from "../core/view";
import { type ItemMesh, itemBytes, parseItems } from "./itemFile";

steady(6, (what) => console.error(what));

const KIND: Record<string, number> = {
  asphalt: 0, sidewalk: 1, sidewalk_brick: 2, curb: 3, lot: 4, grass: 5, dirt: 6, rock: 7, path: 8, structure: 9, patch: 11, tar: 12, bed: 13,
  paint_white: 14, paint_yellow: 15, paint_red: 16, paint_green: 17, tactile: 18, ramp: 19,
};

/** One mesh per tile: every ground material becomes a number per vertex. Water stays on its own. */
function mergeGround(meshes: MeshData[]): MeshData[] {
  const land = meshes.filter((m) => m.material in KIND);
  const out = meshes.filter((m) => !(m.material in KIND));
  if (!land.length) return out;
  let nv = 0, ni = 0;
  for (const m of land) { nv += m.vertexCount; ni += m.index.length; }
  const position = new Float32Array(nv * 3), normal = new Int8Array(nv * 4), guv = new Float32Array(nv * 2), kind = new Float32Array(nv), index = new Uint32Array(ni);
  let v = 0, i = 0;
  for (const m of land) {
    position.set(m.attributes.position.data as Float32Array, v * 3);
    normal.set(m.attributes.normal.data as Int8Array, v * 4);
    if (m.attributes.uv) guv.set(m.attributes.uv.data as Float32Array, v * 2);
    kind.fill(KIND[m.name === "ramp" ? "ramp" : m.material], v, v + m.vertexCount);
    const edge = m.attributes.edge?.data;                      // how near the rim of a lawn is, as the fraction 0 .. 0.4 of the kind
    if (edge) for (let k = 0; k < m.vertexCount; k++) kind[v + k] += 0.4 * edge[k];
    for (let k = 0; k < m.index.length; k++) index[i + k] = m.index[k] + v;
    v += m.vertexCount; i += m.index.length;
  }
  out.unshift({
    name: "ground", material: "ground", vertexCount: nv, index,
    attributes: {
      position: { data: position, size: 3, normalized: false }, normal: { data: normal, size: 4, normalized: true },
      guv: { data: guv, size: 2, normalized: false }, kind: { data: kind, size: 1, normalized: false },
    },
  });
  return out;
}

const own = (m: MeshData): MeshData => ({ ...m, index: m.index.slice(), attributes: Object.fromEntries(Object.entries(m.attributes).map(([k, a]) => [k, { ...a, data: a.data.slice() }])) });

export type TileRequest =
  | { id: number; type: "ground"; url: string }
  | { id: number; type: "sfm"; url: string }
  /** models of cars, trees and street furniture (props-dev/glb.ts) */
  | { id: number; type: "props"; url: string; nodes: string[]; shades: ShadeWish[] }
  | { id: number; type: "buildings"; url: string; lod: 0 | 1 | 2 | 3; ask?: { rows?: boolean; ids?: number[]; fine?: boolean; at?: [number, number] } }
  /** `fine`: which of the 4 x 4 parts of the cell get the fine models, one bit each; `lod` of the rest: 1 the coarse form, 3 the far form of what is
   *  large enough to be seen, 2 the far form of large things only */
  | { id: number; type: "items"; url: string; lib: string; cell: [number, number, number]; lod: 1 | 2 | 3; fine: number }
  | { id: number; type: "grass"; plant: "lawn" | "ivy"; url: string; cell: [number, number, number]; tile: [number, number]; density: number; plots: number; split: boolean };

type Build = { buildTile(json: unknown, lod: 0 | 1 | 2 | 3, ask?: object): MeshData[] };
const modules = import.meta.glob<Build>("../buildings/index.ts");
let buildings: Promise<Build> | null = null;

// ---- items (docs/ITEMS.md) ----
type Row = [kind: number, look: number, x: number, y: number, z: number, heading: number, scale: number, slopeX?: number, slopeZ?: number];
interface Placed { kinds: string[]; rows: Row[] }
const placed = new Map<string, Promise<Placed | null>>();
/** `near`: the pack that holds the coarse form, none for rare kinds */
type Catalogue = Record<string, { looks: number; size: number[]; near?: string }>;
let catalogue: Promise<Catalogue> | null = null;
/** Files of the item library that have been read, the one used last at the end. Every worker keeps its own; all of them together stay below 150 MB. */
const library = new Map<string, ItemMesh[] | null>();
const KEEP = 25e6, AT_ONCE = 6;
let kept = 0;
/** Coarse and far forms come in a few packs (blender/items/bundle.py), some 20 MB for all of them. What a pack doesn't have is a file of its own. */
interface Pack { bytes: ArrayBuffer; from: number; files: Record<string, [at: number, size: number]> }
const packs = new Map<string, Promise<Pack | null>>();
async function openPack(url: string): Promise<Pack | null> {
  const r = await fetch(url);
  if (!r.ok || r.headers.get("content-type")?.includes("html")) return null;
  const bytes = await r.arrayBuffer(), d = new DataView(bytes);
  if (bytes.byteLength < 8 || d.getUint32(0, true) !== 0x31504653) return null;
  const n = d.getUint32(4, true);
  return { bytes, from: 8 + n, files: (JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 8, n))) as Pick<Pack, "files">).files };
}
/** One file of the library, out of its pack or by itself; null if there is none. */
async function itemFile(lib: string, name: string, cat: Catalogue): Promise<ArrayBuffer | null> {
  const pack = name.endsWith(".l2") ? "far.l2" : name.endsWith(".l1") && cat[name.slice(0, -3)]?.near ? `${cat[name.slice(0, -3)].near}.l1` : "";
  if (pack) {
    let p = packs.get(pack);
    if (!p) { p = openPack(`${lib}lib/${pack}.sfm`); packs.set(pack, p); p.catch(() => packs.delete(pack)); }
    const got = await p, at = got?.files[name];
    if (got && at) return got.bytes.slice(got.from + at[0], got.from + at[0] + at[1]);
  }
  const r = await fetch(`${lib}lib/${name}.sfm`);
  return r.ok && !r.headers.get("content-type")?.includes("html") ? r.arrayBuffer() : null;
}
/** Beyond the reach of small things only what is larger than this is still drawn, in metres. */
const LARGE = 0.95, FLAT = 0.03;
/** How large a thing looks from the street: what lies flat on the ground (lids, paper) is seen at a low angle and is gone long before other things of its length. */
const seen = ([w, h, d]: number[]): number => (h < FLAT ? 0.12 * Math.max(w, d) : Math.max(h, 0.35 * w, 0.35 * d));
const json = async <T>(u: string): Promise<T | null> => { const r = await fetch(u); return r.ok && r.headers.get("content-type")?.includes("json") ? ((await r.json()) as T) : null; };

/** The newest `n` stay. */
function remember<K, V>(m: Map<K, V>, k: K, n: number, make: () => V): V {
  const v = m.get(k) ?? make();
  m.delete(k); m.set(k, v);
  if (m.size > n) m.delete(m.keys().next().value as K);
  return v;
}

// ---- houses: the descriptions used last; near the camera they are built one by one ----
const houses = new Map<string, Promise<unknown>>();
async function plan(url: string): Promise<unknown> {
  try {
    const r = await fetch(url);
    if (r.status === 404) return null; // no such tile
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return await r.json();
  } catch (e) { houses.delete(url); throw e; }
}

// ---- tufts on a jittered grid over the lawns (grass.ts) and the beds of ivy (ivy.ts), and a row of them along their edges ----
interface Lawn { p: Float32Array; index: Uint32Array; lot: boolean }
/** `rim`: x, y, z of both ends and the way out (x, z), eight numbers for each piece of an edge */
interface Plants { lawn: Lawn[]; ivy: Lawn[]; rim: { lawn: Float32Array; ivy: Float32Array } }
const plants = new Map<string, Promise<Plants>>();
const RIM_PER_M = { lawn: 11, ivy: 7 };

function plantsOf(meshes: MeshData[]): Plants {
  const at = (m: MeshData) => (m.attributes.position.data as Float32Array).slice();
  const lawn = meshes.filter((m) => m.material === "grass" || (m.material === "lot" && m.name === "lot")).map((m) => ({ p: at(m), index: m.index.slice(), lot: m.material === "lot" }));
  const ivy: Lawn[] = [], edge: number[] = [], brim: number[] = [];
  const out = (to: number[], p: Float32Array, a: number, b: number, c: number) => {           // a -> b is on the edge, c lies on the other side of it from `out`
    const dx = p[b * 3] - p[a * 3], dz = p[b * 3 + 2] - p[a * 3 + 2], l = Math.hypot(dx, dz);
    if (l < 0.01) return;
    const s = dz * (p[c * 3] - p[a * 3]) - dx * (p[c * 3 + 2] - p[a * 3 + 2]) > 0 ? -1 : 1;
    to.push(p[a * 3], p[a * 3 + 1], p[a * 3 + 2], p[b * 3], p[b * 3 + 1], p[b * 3 + 2], (s * dz) / l, (-s * dx) / l);
  };
  for (const m of meshes) {
    const e = m.attributes.edge?.data, I = m.index;                                            // paving beside a lawn: 1 at the lawn, 0 a hand away from it
    if (e) {
      const p = m.attributes.position.data as Float32Array, top = e instanceof Uint8Array ? 250 : 0.98;
      for (let t = 0; t < I.length; t += 3)
        for (let k = 0; k < 3; k++) {
          const a = I[t + k], b = I[t + ((k + 1) % 3)], c = I[t + ((k + 2) % 3)];
          if (e[a] >= top && e[b] >= top && e[c] < top) { const n = edge.length; out(edge, p, a, b, c); if (edge.length > n) { edge[n + 6] *= -1; edge[n + 7] *= -1; } }
        }
    }
    const uv = m.attributes.uv?.data;
    if (m.name !== "yard" || !uv) continue;
    const p = at(m), mine: number[] = [], sides = new Map<string, [number, number, number]>();
    const id = (v: number) => `${Math.round(p[v * 3] * 500)} ${Math.round(p[v * 3 + 2] * 500)}`;
    for (let t = 0; t < I.length; t += 3) {
      if (Math.abs(uv[I[t] * 2] - 3) > 0.1) continue;
      mine.push(I[t], I[t + 1], I[t + 2]);
      for (let k = 0; k < 3; k++) {                                                            // an edge that only one triangle has is the bed's own
        const a = I[t + k], b = I[t + ((k + 1) % 3)], c = I[t + ((k + 2) % 3)], A = id(a), B = id(b), key = A < B ? `${A} ${B}` : `${B} ${A}`;
        if (sides.has(key)) sides.delete(key); else sides.set(key, [a, b, c]);
      }
    }
    if (mine.length) ivy.push({ p, index: new Uint32Array(mine), lot: false });
    for (const [a, b, c] of sides.values()) out(brim, p, a, b, c);
  }
  return { lawn, ivy, rim: { lawn: new Float32Array(edge), ivy: new Float32Array(brim) } };
}

async function grass(q: TileRequest & { type: "grass" }): Promise<MeshData[]> {
  const all = await remember(plants, q.url, 6, async () => {
    const r = await fetch(q.url);
    return plantsOf(!r.ok || r.headers.get("content-type")?.includes("html") ? [] : parseSfm(await r.arrayBuffer()).meshes);
  }), L = all[q.plant], rim = all.rim[q.plant], per = RIM_PER_M[q.plant];
  const [ci, cj, size] = q.cell, x0 = ci * size, z0 = cj * size, n = Math.round(size * Math.sqrt(q.density)), step = size / n, out: number[] = [], taken = new Uint8Array(n * n);
  const h = (a: number, b: number, c: number) => { let v = Math.imul(a + 7919 * ci + q.tile[0], 374761393) ^ Math.imul(b + 104729 * cj + q.tile[1], 668265263) ^ Math.imul(c, 2147483647); v = Math.imul(v ^ (v >>> 13), 1274126177); return ((v ^ (v >>> 16)) >>> 0) / 4294967296; };
  for (const { p, index, lot } of L)
    for (let t = 0; t < index.length; t += 3) {
      const a = index[t] * 3, b = index[t + 1] * 3, c = index[t + 2] * 3, ax = p[a] - x0, az = p[a + 2] - z0, bx = p[b] - x0, bz = p[b + 2] - z0, cx = p[c] - x0, cz = p[c + 2] - z0;
      const lx = Math.min(ax, bx, cx), hx = Math.max(ax, bx, cx), lz = Math.min(az, bz, cz), hz = Math.max(az, bz, cz);
      if (lx > size || lz > size || hx < 0 || hz < 0) continue;
      const det = (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
      if (Math.abs(det) < 1e-6) continue;
      const ya = p[a + 1], yb = p[b + 1] - ya, yc = p[c + 1] - ya, sx = (yb * (cz - az) - yc * (bz - az)) / det, sz = (yc * (bx - ax) - yb * (cx - ax)) / det;
      if (sx * sx + sz * sz > 1.5) continue;
      for (let j = Math.max(0, Math.floor(lz / step) - 1); j <= Math.min(n - 1, Math.floor(hz / step) + 1); j++)
        for (let i = Math.max(0, Math.floor(lx / step) - 1); i <= Math.min(n - 1, Math.floor(hx / step) + 1); i++) {
          const x = (i + h(i, j, 1)) * step, z = (j + h(i, j, 2)) * step;
          const u = ((x - ax) * (cz - az) - (z - az) * (cx - ax)) / det, v = ((z - az) * (bx - ax) - (x - ax) * (bz - az)) / det;
          if (u < 0 || v < 0 || u + v > 1 || taken[j * n + i]) continue;
          taken[j * n + i] = 1;
          out.push(x + x0 + q.tile[0], ya + sx * (x - ax) + sz * (z - az), z + z0 + q.tile[1], sx, sz, h(i, j, 3) * 0.999 + (lot ? 2 : 0));
        }
    }
  // along the edges: 4 + number, and instead of the slope the way out
  for (let e = 0; e < rim.length; e += 8) {
    const x1 = rim[e], y1 = rim[e + 1], z1 = rim[e + 2], dx = rim[e + 3] - x1, dy = rim[e + 4] - y1, dz = rim[e + 5] - z1;
    if (Math.max(x1, x1 + dx) < x0 || Math.min(x1, x1 + dx) > x0 + size || Math.max(z1, z1 + dz) < z0 || Math.min(z1, z1 + dz) > z0 + size) continue;
    const s = Math.round(x1 * 100), w = Math.round(z1 * 100), many = Math.hypot(dx, dz) * per;
    for (let k = 0; k < many; k++) {
      const t = (k + h(s, w, k * 3 + 5)) / many, x = x1 + dx * t, z = z1 + dz * t;
      if (t > 1 || x < x0 || z < z0 || x >= x0 + size || z >= z0 + size) continue;
      out.push(x + q.tile[0], y1 + dy * t, z + q.tile[1], rim[e + 6], rim[e + 7], h(s, w, k * 3 + 6) * 0.999 + 4);
    }
  }
  // by plots, and in each by their number, which decides how far off a tuft is still drawn; as x, y, z, number, slope x, slope z
  const P = q.plots, many = out.length / 6, plot = (o: number) => (q.split && out[o + 5] >= 4 ? P * P : 0) + Math.min(P - 1, Math.floor(((out[o + 2] - q.tile[1] - z0) / size) * P)) * P + Math.min(P - 1, Math.floor(((out[o] - q.tile[0] - x0) / size) * P));
  const keys = Float64Array.from({ length: many }, (_, k) => plot(k * 6) * 2 + (out[k * 6 + 5] % 2)), rows = Array.from({ length: many }, (_, k) => k).sort((a, b) => keys[a] - keys[b]);
  const sorted = new Float32Array(out.length), table = new Float32Array(P * P * (q.split ? 8 : 4));            // for each plot (those of the edges after all others): first tuft, how many, lowest and highest
  for (let k = 0; k < table.length / 4; k++) { table[k * 4 + 2] = Infinity; table[k * 4 + 3] = -Infinity; }
  for (const [k, r] of rows.entries()) {
    const o = r * 6, t = plot(o) * 4, y = out[o + 1];
    sorted.set([out[o], y, out[o + 2], out[o + 5], out[o + 3], out[o + 4]], k * 6);
    if (!table[t + 1]++) table[t] = k;
    table[t + 2] = Math.min(table[t + 2], y); table[t + 3] = Math.max(table[t + 3], y);
  }
  return [{ name: "tufts", material: "grass", vertexCount: out.length / 6, index: new Uint32Array(0), attributes: { tuft: { data: sorted, size: 6, normalized: false }, plot: { data: table, size: 4, normalized: false } } }] as unknown as MeshData[];
}

/** Files of the item library by name, a few at once. One that isn't there is null; one that failed on the way is asked for again next time. */
async function read(lib: string, names: Set<string>, cat: Catalogue): Promise<Map<string, ItemMesh[] | null>> {
  const out = new Map<string, ItemMesh[] | null>(), todo = [...names].filter((n) => n), size = (l: ItemMesh[] | null): number => (l ?? []).reduce((a, m) => a + itemBytes(m), 0);
  await Promise.all(Array.from({ length: AT_ONCE }, async () => {
    for (let name = todo.pop(); name !== undefined; name = todo.pop()) {
      let l = library.get(name);
      if (l === undefined) {
        try {
          const b = await itemFile(lib, name, cat);
          l = b && parseItems(b);
        } catch (e) { console.error(`item ${name}:`, e); continue; }
        kept += size(l);
      }
      library.delete(name); library.set(name, l);
      out.set(name, l);
    }
  }));
  for (const [k, l] of library) { if (kept <= KEEP) break; library.delete(k); kept -= size(l); }
  return out;
}

async function items(q: TileRequest & { type: "items" }): Promise<MeshData[]> {
  const p = await remember(placed, q.url, 12, () => json<Placed>(q.url));
  if (!p) return [];
  const [ci, cj, size] = q.cell, rows = p.rows.filter((r) => Math.floor(r[2] / size) === ci && Math.floor(r[4] / size) === cj);
  if (!rows.length) return [];
  const cat = await (catalogue ??= json<Catalogue>(`${q.lib}catalogue.json`).then((c) => c ?? {}));
  const wanted: { r: Row; name: string; fine: string; coarse: string }[] = [];
  for (const r of rows) {
    const kind = p.kinds[r[0]], c = cat[kind];
    if (!c) continue;
    const name = `${kind}.v${r[1] < c.looks ? r[1] : 0}`;
    const part = Math.min(3, Math.floor((r[2] / size - ci) * 4)) + 4 * Math.min(3, Math.floor((r[4] / size - cj) * 4));
    wanted.push({ r, name, fine: (q.fine >> part) & 1 ? `${name}.l0` : "", coarse: `${kind}.l${q.lod === 1 ? 1 : 2}` });
    if (!wanted[wanted.length - 1].fine && (q.lod === 2 ? Math.max(...c.size) < LARGE || c.size[1] < FLAT : seen(c.size) < (q.lod === 3 ? 0.14 : 0.05))) wanted.pop();
  }
  // the fine model of one look, or the coarse ones of a kind; a fine one that isn't there leaves the coarse one
  const got = await read(q.lib, new Set(wanted.map((w) => w.fine || w.coarse)), cat);
  if (q.fine) for (const [k, v] of await read(q.lib, new Set(wanted.filter((w) => w.fine && !got.get(w.fine)).map((w) => w.coarse)), cat)) got.set(k, v);
  const parts: { m: ItemMesh; r: Row }[] = [];
  for (const { r, name, fine, coarse } of wanted) {
    const f = fine ? got.get(fine) : null, want = f ? `${name}.l0` : name + coarse.slice(-3);
    for (const m of f ?? got.get(coarse) ?? []) if (m.name === want) parts.push({ m, r });
  }
  const out: MeshData[] = [];
  for (const material of ["item", "item_cut", "glow"]) {
    const mine = parts.filter((e) => e.m.material === material);
    const nv = mine.reduce((a, e) => a + e.m.vertexCount, 0), ni = mine.reduce((a, e) => a + e.m.index.length, 0);
    if (!ni) continue;
    const position = new Float32Array(nv * 3), normal = new Int8Array(nv * 4), iuv = new Float32Array(nv * 2), itint = new Uint8Array(nv * 4), isurf = new Uint8Array(nv * 4), index = new Uint32Array(ni);
    let v = 0, i = 0;
    for (const { m, r } of mine) {
      const s = Math.sin(r[5]), c = Math.cos(r[5]), k = r[6], P = m.position, N = m.normal, h = m.step, [x0, y0, z0] = m.min;
      for (let a = 0; a < m.vertexCount; a++) {
        const x = P[a * 3] * h + x0, y = P[a * 3 + 1] * h + y0, z = P[a * 3 + 2] * h + z0, o = v + a, nx = N[a * 3], nz = N[a * 3 + 2];
        const dx = (x * c + z * s) * k, dz = (z * c - x * s) * k, e = m.palette[m.surf[a * 2]];
        position[o * 3] = r[2] + dx; position[o * 3 + 1] = r[3] + y * k + dx * (r[7] ?? 0) + dz * (r[8] ?? 0); position[o * 3 + 2] = r[4] + dz;
        normal[o * 4] = Math.round(nx * c + nz * s); normal[o * 4 + 1] = N[a * 3 + 1]; normal[o * 4 + 2] = Math.round(nz * c - nx * s);
        iuv[o * 2] = m.uv[a * 2] * e[5] + e[3]; iuv[o * 2 + 1] = m.uv[a * 2 + 1] * e[6] + e[4];
        isurf[o * 4] = e[0]; isurf[o * 4 + 1] = e[1]; isurf[o * 4 + 2] = e[2]; isurf[o * 4 + 3] = m.surf[a * 2 + 1];
      }
      itint.set(m.itint, v * 4);
      for (let a = 0; a < m.index.length; a++) index[i + a] = m.index[a] + v;
      v += m.vertexCount; i += m.index.length;
    }
    out.push({ name: material, material, vertexCount: nv, index, attributes: {
      position: { data: position, size: 3, normalized: false }, normal: { data: normal, size: 4, normalized: true }, iuv: { data: iuv, size: 2, normalized: false },
      itint: { data: itint, size: 4, normalized: true }, isurf: { data: isurf, size: 4, normalized: true },
    } });
  }
  return out;
}

async function run(q: TileRequest): Promise<MeshData[]> {
  if (q.type === "items") return items(q);
  if (q.type === "grass") return grass(q);
  if (q.type === "buildings") {
    const load = modules["../buildings/index.ts"];
    if (!load) return [];
    buildings ??= load().catch((e) => { buildings = null; throw e; });
    const { buildTile } = await buildings, d = await remember(houses, q.url, 10, () => plan(q.url));
    return d ? buildTile(d, q.lod, q.ask) : [];
  }
  const r = await fetch(q.url);
  if (r.status === 404 && q.type !== "props") return []; // no such tile
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const buf = await r.arrayBuffer();
  if (q.type === "props") return readGlb(buf, new Set(q.nodes), q.shades);
  if (buf.byteLength < 8 || new DataView(buf).getUint32(0, true) !== 0x314d4653) throw new Error(`not a tile (${r.headers.get("content-type")})`);
  const { meshes } = parseSfm(buf);
  return q.type === "ground" ? mergeGround(meshes) : meshes.map(own);
}

// the DOM typings describe a window; a worker's postMessage takes (message, options)
const scope = self as unknown as { onmessage: (e: MessageEvent<TileRequest>) => void; postMessage(m: unknown, o?: { transfer: Transferable[] }): void };

/** Bytes fetched since the last call, for the loading screen. */
const fetched = (): number => {
  const n = performance.getEntriesByType("resource").reduce((a, r) => a + ((r as PerformanceResourceTiming).transferSize || 0), 0);
  performance.clearResourceTimings();
  return n;
};

scope.onmessage = async (e) => {
  const q = e.data;
  try {
    let meshes = await run(q);
    // in squares: only those that are seen get drawn
    if (q.type === "items") meshes = meshes.map((m) => splitPieces(m, 16));
    else if (q.type === "ground") meshes = meshes.map((m) => splitPieces(m, q.url.includes("_far") ? 64 : 32));
    // houses.ts keeps its own lists
    if (q.type !== "grass" && q.type !== "buildings") meshes = meshes.map(pack);
    const list = new Set<ArrayBufferLike>();
    for (const m of meshes) {
      list.add(m.index.buffer);
      if (m.pieces) list.add(m.pieces.buffer);
      if (m.packed) { list.add(m.packed.bytes.buffer); list.add(m.packed.box.buffer); }
      for (const a of Object.values(m.attributes)) list.add(a.data.buffer);
    }
    scope.postMessage({ id: q.id, meshes, bytes: fetched() }, { transfer: [...list] as ArrayBuffer[] });
  } catch (err) {
    scope.postMessage({ id: q.id, error: `${q.url}: ${(err as Error).stack ?? err}` });
  }
};
