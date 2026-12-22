/** Fetches and prepares tile geometry off the main thread. */
import { type MeshData, pack, parseSfm } from "../core/sfm";
import { readGlb, type ShadeWish } from "../props-dev/glb";
import { steady } from "../core/steady";
import { splitPieces } from "../core/view";
import { buildItems, type ItemRequest } from "./itemBuild";

steady(6, (what) => console.error(what));

const KIND: Record<string, number> = {
  asphalt: 0, sidewalk: 1, sidewalk_brick: 2, curb: 3, lot: 4, grass: 5, dirt: 6, rock: 7, path: 8, structure: 9, patch: 11, tar: 12, bed: 13,
  paint_white: 14, paint_yellow: 15, paint_red: 16, paint_green: 17, tactile: 18, ramp: 19,
};

/** What of the ground stands up and throws a shadow, by the name of its mesh: freeways into all of the sun's maps, walls into the two finest, kerbs into the first. */
const FREEWAY = ["deck", "girder", "parapet", "column"], WALL = ["retaining", "seawall"], KERB = "curb";

/** Positions alone, the same faces as in the picture, so that nothing shades itself. `pieces`: the freeways, freeways and walls together, then the kerbs in squares of 32 m. */
function casters(meshes: MeshData[], far: boolean): MeshData[] {
  const high = meshes.filter((m) => FREEWAY.includes(m.name)), both = far ? high : [...high, ...meshes.filter((m) => WALL.includes(m.name))];
  const kerbs = far ? [] : meshes.filter((m) => m.name === KERB).map((m) => splitPieces(m, 32)), all = [...both, ...kerbs];
  if (!all.length) return [];
  const position = new Float32Array(all.reduce((a, m) => a + m.vertexCount * 3, 0)), index = new Uint32Array(all.reduce((a, m) => a + m.index.length, 0));
  let v = 0, i = 0;
  const pieces: number[] = [], box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity], done = () => pieces.push(0, i, ...(i ? box : [0, 0, 0, 0, 0, 0]));
  all.forEach((m, k) => {
    if (k === high.length) done();
    if (k === both.length) done();
    const p = m.attributes.position.data as Float32Array;
    position.set(p, v * 3);
    if (k < both.length) for (let t = 0; t < p.length; t++) { const c = t % 3; if (p[t] < box[c]) box[c] = p[t]; if (p[t] > box[c + 3]) box[c + 3] = p[t]; }
    else if (m.pieces) for (let o = 0; o < m.pieces.length; o += 8) pieces.push(m.pieces[o] + i, ...m.pieces.subarray(o + 1, o + 8));
    for (let t = 0; t < m.index.length; t++) index[i + t] = m.index[t] + v;
    v += m.vertexCount; i += m.index.length;
  });
  while (pieces.length < 16) done();
  return [{ name: "cast", material: "shadow", vertexCount: v, index, attributes: { position: { data: position, size: 3, normalized: false } }, pieces: new Float32Array(pieces) }];
}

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
    if (m.name === "meadow") for (let k = 0; k < m.vertexCount; k++) kind[v + k] += 0.4;       // grass that nobody tends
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

/** One mesh for each material, with the pieces of the old ones, or the box of one that has none: every mesh costs the page time in every picture. */
function join(meshes: MeshData[]): MeshData[] {
  const by = new Map<string, MeshData[]>();
  for (const m of meshes) if (m.index.length) by.set(m.material, [...(by.get(m.material) ?? []), m]);
  return [...by].map(([material, list]) => {
    const vertexCount = list.reduce((n, m) => n + m.vertexCount, 0), index = new Uint32Array(list.reduce((n, m) => n + m.index.length, 0)), rows: number[] = [];
    const attributes = Object.fromEntries(Object.entries(list[0].attributes).map(([k, a]) => [k, { ...a, data: new (a.data.constructor as new (n: number) => typeof a.data)(vertexCount * a.size) }]));
    let v = 0, i = 0;
    for (const m of list) {
      for (const key in attributes) attributes[key].data.set(m.attributes[key].data, v * attributes[key].size);
      for (let t = 0; t < m.index.length; t++) index[i + t] = m.index[t] + v;
      const p = m.attributes.position.data, o = rows.length;
      if (m.pieces) for (let t = 0; t < m.pieces.length; t++) rows.push(m.pieces[t] + (t % 8 ? 0 : i));
      else {
        rows.push(i, m.index.length, Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity);
        for (let t = 0; t < p.length; t++) { const c = t % 3; if (p[t] < rows[o + 2 + c]) rows[o + 2 + c] = p[t]; if (p[t] > rows[o + 5 + c]) rows[o + 5 + c] = p[t]; }
      }
      v += m.vertexCount; i += m.index.length;
    }
    return { name: material, material, vertexCount, index, attributes, pieces: new Float32Array(rows) };
  });
}

export type TileRequest =
  | { id: number; type: "ground"; url: string }
  /** `join`: one mesh for each material, in pieces of so many metres; 0: the meshes of the file are its pieces */
  | { id: number; type: "sfm"; url: string; join?: number }
  /** models of cars, trees and street furniture (props-dev/glb.ts) */
  | { id: number; type: "props"; url: string; nodes: string[]; shades: ShadeWish[] }
  /** `page`: the text behind `url`, if it is there already */
  | { id: number; type: "buildings"; url: string; page?: Uint8Array; lod: 0 | 1 | 2 | 3; ask?: { rows?: boolean; ids?: number[]; fine?: boolean; at?: [number, number]; eye?: [number, number]; from?: number[] } }
  | ({ id: number } & ItemRequest)
  | { id: number; type: "grass"; plant: "lawn" | "ivy"; url: string; cell: [number, number, number]; tile: [number, number]; density: number; plots: number; split: boolean; wide: number };

type Build = { buildTile(json: unknown, lod: 0 | 1 | 2 | 3, ask?: object): MeshData[]; furnish(url: string): Promise<void> };
const modules = import.meta.glob<Build>("../buildings/index.ts");
let buildings: Promise<Build> | null = null;

/** The newest `n` stay. */
function remember<K, V>(m: Map<K, V>, k: K, n: number, make: () => V): V {
  const v = m.get(k) ?? make();
  m.delete(k); m.set(k, v);
  if (m.size > n) m.delete(m.keys().next().value as K);
  return v;
}

// ---- houses: the descriptions used last; near the camera they are built one by one ----
const houses = new Map<string, Promise<unknown>>();
interface Plan { buildings: { id: string; landmark?: string }[] }
async function plan(url: string, page?: Uint8Array): Promise<Plan | null> {
  try {
    const read = async (): Promise<Plan | null> => {
      if (page) return JSON.parse(new TextDecoder().decode(page));
      const r = await fetch(url);
      if (r.status === 404) return null; // no such tile
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return await r.json();
    };
    const [d, gone] = await Promise.all([read(), (instead ??= landmarks(url))]);
    for (const b of d?.buildings ?? []) if (gone[b.id]) b.landmark = gone[b.id];
    return d;
  } catch (e) { houses.delete(url); throw e; }
}
/**
 * Houses that a landmark took the place of since the tiles were made: `replaces` in its manifest, {id of the house: name of the landmark}. The next data run writes the same
 * into the tiles, and takes away what else belongs to them. Without the list the ordinary houses stay.
 */
let instead: Promise<Record<string, string>> | null = null;
async function landmarks(url: string): Promise<Record<string, string>> {
  try {
    const r = await fetch(url.replace(/data\/buildings\/.*$/, "assets/landmarks/manifest.json"));
    return (r.ok && ((await r.json()) as { replaces?: Record<string, string> }).replaces) || {};
  } catch { return {}; }
}

// ---- tufts on a jittered grid over the lawns (grass.ts) and the beds of ivy (ivy.ts), and a row of them along their edges ----
interface Lawn { p: Float32Array; index: Uint32Array; lot: boolean; wild?: boolean }
/** `rim`: x, y, z of both ends and the way out (x, z), eight numbers for each piece of an edge */
interface Plants { lawn: Lawn[]; ivy: Lawn[]; rim: { lawn: Float32Array; ivy: Float32Array } }
const plants = new Map<string, Promise<Plants>>();
const RIM_PER_M = { lawn: 11, ivy: 7 };

/** The pieces of an edge where runners can go: over a wall or out on level paving, but not over the steps of a house (path lies under them) nor into a slope. */
function openEdge(rim: number[], meshes: MeshData[]): number[] {
  const ends = rim.length / 4, open = new Uint8Array(ends), cells = new Map<number, number[]>();        // two ends to each piece
  const x = (e: number) => rim[(e >> 1) * 8 + (e & 1) * 3], y = (e: number) => rim[(e >> 1) * 8 + (e & 1) * 3 + 1], z = (e: number) => rim[(e >> 1) * 8 + (e & 1) * 3 + 2];
  for (let e = 0; e < ends; e++)
    for (const c of new Set([-0.03, 0.03].flatMap((u) => [-0.03, 0.03].map((v) => Math.floor((x(e) + u) * 8) * 8192 + Math.floor((z(e) + v) * 8))))) { const l = cells.get(c); if (l) l.push(e); else cells.set(c, [e]); }
  if (ends) for (const m of meshes) {
    if (/^(path|retaining|stairs|curb|ramp|pond)/.test(m.name)) continue;
    const p = m.attributes.position.data, most = m.name === "yard" ? -0.2 : 0.08;
    for (let k = 0; k < p.length; k += 3) {
      const l = cells.get(Math.floor(p[k] * 8) * 8192 + Math.floor(p[k + 2] * 8));
      if (l) for (const e of l) if (p[k + 1] < y(e) + most && Math.abs(p[k] - x(e)) < 0.03 && Math.abs(p[k + 2] - z(e)) < 0.03) open[e] = 1;
    }
  }
  return rim.filter((_, i) => { const e = (i >> 3) * 2; return open[e] && open[e + 1]; });
}

function plantsOf(meshes: MeshData[]): Plants {
  const at = (m: MeshData) => (m.attributes.position.data as Float32Array).slice();
  const lawn = meshes.filter((m) => m.material === "grass" || (m.material === "lot" && m.name === "lot")).map((m) => ({ p: at(m), index: m.index.slice(), lot: m.material === "lot", wild: m.name === "meadow" }));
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
  return { lawn, ivy, rim: { lawn: new Float32Array(edge), ivy: new Float32Array(openEdge(brim, meshes)) } };
}

async function grass(q: TileRequest & { type: "grass" }): Promise<MeshData[]> {
  const all = await remember(plants, q.url, 6, async () => {
    const r = await fetch(q.url);
    return plantsOf(!r.ok || r.headers.get("content-type")?.includes("html") ? [] : parseSfm(await r.arrayBuffer()).meshes);
  }), L = all[q.plant], rim = all.rim[q.plant], per = RIM_PER_M[q.plant];
  const [ci, cj, size] = q.cell, x0 = ci * size, z0 = cj * size, n = Math.round(size * Math.sqrt(q.density)), step = size / n, out: number[] = [], taken = new Uint8Array(n * n);
  const h = (a: number, b: number, c: number) => { let v = Math.imul(a + 7919 * ci + q.tile[0], 374761393) ^ Math.imul(b + 104729 * cj + q.tile[1], 668265263) ^ Math.imul(c, 2147483647); v = Math.imul(v ^ (v >>> 13), 1274126177); return ((v ^ (v >>> 16)) >>> 0) / 4294967296; };
  for (const { p, index, lot, wild } of L)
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
          out.push(x + x0 + q.tile[0], ya + sx * (x - ax) + sz * (z - az), z + z0 + q.tile[1], sx, sz, h(i, j, 3) * 0.999 + (lot ? 2 : wild ? 8 : 0));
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
  // by plots, and in each by their number, which decides how far off a tuft is still drawn; as x, y, z, number, slope x, slope z.
  // `wide`: those with a number below it once more, by squares of 2 x 2 plots, for where the lawn is far
  const P = q.plots, H = q.wide ? P / 2 : 0, fine = P * P * (q.split ? 2 : 1), many = out.length / 6, table = new Float32Array((fine + H * H) * 4), keys: number[] = [];   // for each plot (those of the edges after all others): first tuft, how many, lowest and highest
  const square = (o: number, n: number) => Math.min(n - 1, Math.floor(((out[o + 2] - q.tile[1] - z0) / size) * n)) * n + Math.min(n - 1, Math.floor(((out[o] - q.tile[0] - x0) / size) * n));
  const key = (plot: number, u: number, k: number) => keys.push((plot * 1048576 + Math.floor(u * 1048575)) * 131072 + k);
  for (let k = 0; k < many; k++) {
    const o = k * 6, u = out[o + 5] % 2;
    key((q.split && out[o + 5] >= 4 && out[o + 5] < 8 ? P * P : 0) + square(o, P), u, k);
    if (u < q.wide) key(fine + square(o, H), u, k);
  }
  const rows = Float64Array.from(keys).sort(), sorted = new Float32Array(rows.length * 6);
  for (let k = 0; k < table.length / 4; k++) { table[k * 4 + 2] = Infinity; table[k * 4 + 3] = -Infinity; }
  for (let k = 0; k < rows.length; k++) {
    const o = (rows[k] % 131072) * 6, t = Math.floor(rows[k] / 137438953472) * 4, y = out[o + 1], s = k * 6;
    sorted[s] = out[o]; sorted[s + 1] = y; sorted[s + 2] = out[o + 2]; sorted[s + 3] = out[o + 5]; sorted[s + 4] = out[o + 3]; sorted[s + 5] = out[o + 4];
    if (!table[t + 1]++) table[t] = k;
    table[t + 2] = Math.min(table[t + 2], y); table[t + 3] = Math.max(table[t + 3], y);
  }
  return [{ name: "tufts", material: "grass", vertexCount: rows.length, index: new Uint32Array(0), attributes: { tuft: { data: sorted, size: 6, normalized: false }, plot: { data: table, size: 4, normalized: false } } }] as unknown as MeshData[];
}

async function run(q: TileRequest): Promise<MeshData[]> {
  if (q.type === "items") return buildItems(q);
  if (q.type === "grass") return grass(q);
  if (q.type === "buildings") {
    const load = modules["../buildings/index.ts"];
    if (!load) return [];
    buildings ??= load().catch((e) => { buildings = null; throw e; });
    const { buildTile, furnish } = await buildings, d = await remember(houses, q.url, 10, () => plan(q.url, q.page));
    // what stands in the shops comes with the first house that one gets that near to
    if (q.ask?.fine) await furnish(new URL("../../assets/facades/furniture.bin", q.url).href);
    return d ? buildTile(d, q.lod, q.ask) : [];
  }
  const r = await fetch(q.url);
  if (r.status === 404 && q.type !== "props") return []; // no such tile
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const buf = await r.arrayBuffer();
  if (q.type === "props") return readGlb(buf, new Set(q.nodes), q.shades);
  if (buf.byteLength < 8 || new DataView(buf).getUint32(0, true) !== 0x314d4653) throw new Error(`not a tile (${r.headers.get("content-type")})`);
  const { meshes } = parseSfm(buf);
  return q.type === "ground" ? [...mergeGround(meshes), ...casters(meshes, q.url.endsWith("_far.sfm"))] : q.join === undefined ? meshes.map(own) : join(meshes).map((m) => (q.join ? splitPieces(m, q.join) : m));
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
    if (q.type === "ground") meshes = meshes.map((m) => m.pieces ? m : splitPieces(m, q.url.includes("_far") ? 64 : 32));
    // houses.ts keeps its own lists, and items are packed already
    if (q.type === "ground" || q.type === "sfm" || q.type === "props") meshes = meshes.map(pack);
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
