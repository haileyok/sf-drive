/** Fetches and prepares tile geometry off the main thread. */
import { type MeshData, parseSfm } from "../core/sfm";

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
  | { id: number; type: "buildings"; url: string; lod: 0 | 1 | 2 }
  | { id: number; type: "items"; url: string; lib: string; cell: [number, number, number]; lod: 0 | 1 | 2 }
  | { id: number; type: "grass"; url: string; cell: [number, number, number]; tile: [number, number]; density: number };

type Build = { buildTile(json: unknown, lod: 0 | 1 | 2): MeshData[] };
const modules = import.meta.glob<Build>("../buildings/index.ts");
let buildings: Promise<Build> | null = null;

// ---- items (docs/ITEMS.md): one worker does them all, so it can keep the packs it has read ----
type Row = [kind: number, look: number, x: number, y: number, z: number, heading: number, scale: number, slopeX?: number, slopeZ?: number];
interface Placed { kinds: string[]; rows: Row[] }
const placed = new Map<string, Promise<Placed | null>>(), packs = new Map<string, Promise<Map<string, MeshData[]>>>();
let catalogue: Promise<Record<string, { pack: string; size: number[] }>> | null = null;
/** Beyond the reach of small things only what is larger than this is still drawn, in metres. */
const LARGE = 0.95;
const json = async <T>(u: string): Promise<T | null> => { const r = await fetch(u); return r.ok && r.headers.get("content-type")?.includes("json") ? ((await r.json()) as T) : null; };

/** The newest `n` stay. */
function remember<K, V>(m: Map<K, V>, k: K, n: number, make: () => V): V {
  const v = m.get(k) ?? make();
  m.delete(k); m.set(k, v);
  if (m.size > n) m.delete(m.keys().next().value as K);
  return v;
}

// ---- grass: tufts on a jittered grid over the lawns (grass.ts) ----
interface Lawn { p: Float32Array; index: Uint32Array; lot: boolean }
const lawns = new Map<string, Promise<Lawn[]>>();

async function grass(q: TileRequest & { type: "grass" }): Promise<MeshData[]> {
  const L = await remember(lawns, q.url, 6, async () => {
    const r = await fetch(q.url);
    if (!r.ok || r.headers.get("content-type")?.includes("html")) return [];
    return parseSfm(await r.arrayBuffer()).meshes.filter((m) => m.material === "grass" || m.material === "lot").map((m) => ({ p: (m.attributes.position.data as Float32Array).slice(), index: m.index.slice(), lot: m.material === "lot" }));
  });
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
  return [{ name: "tufts", material: "grass", vertexCount: out.length / 6, index: new Uint32Array(0), attributes: { tuft: { data: new Float32Array(out), size: 6, normalized: false } } }] as unknown as MeshData[];
}

async function items(q: TileRequest & { type: "items" }): Promise<MeshData[]> {
  const p = await remember(placed, q.url, 12, () => json<Placed>(q.url));
  if (!p) return [];
  const [ci, cj, size] = q.cell, rows = p.rows.filter((r) => Math.floor(r[2] / size) === ci && Math.floor(r[4] / size) === cj);
  if (!rows.length) return [];
  const cat = await (catalogue ??= json<Record<string, { pack: string; size: number[] }>>(`${q.lib}catalogue.json`).then((c) => c ?? {}));
  const parts: { m: MeshData; r: Row }[] = [];
  for (const r of rows) {
    const kind = p.kinds[r[0]], pack = cat[kind]?.pack;
    if (!pack || (q.lod === 2 && Math.max(...cat[kind].size) < LARGE)) continue;
    const lod = Math.min(q.lod, 1);
    const lib = await remember(packs, pack, 40, async () => {
      const buf = await (await fetch(`${q.lib}lib/${pack}.sfm`)).arrayBuffer(), out = new Map<string, MeshData[]>();
      for (const m of parseSfm(buf).meshes) out.set(m.name, [...(out.get(m.name) ?? []), m]);
      return out;
    });
    for (const m of lib.get(`${kind}.v${r[1]}.l${lod}`) ?? lib.get(`${kind}.v0.l${lod}`) ?? []) parts.push({ m, r });
  }
  const out: MeshData[] = [];
  for (const material of ["item", "item_cut", "glow"]) {
    const mine = parts.filter((e) => e.m.material === material);
    const nv = mine.reduce((a, e) => a + e.m.vertexCount, 0), ni = mine.reduce((a, e) => a + e.m.index.length, 0);
    if (!ni) continue;
    const position = new Float32Array(nv * 3), normal = new Int8Array(nv * 4), iuv = new Float32Array(nv * 2), itint = new Uint8Array(nv * 4), isurf = new Uint8Array(nv * 4), index = new Uint32Array(ni);
    let v = 0, i = 0;
    for (const { m, r } of mine) {
      const s = Math.sin(r[5]), c = Math.cos(r[5]), k = r[6], P = m.attributes.position.data, N = m.attributes.normal.data;
      for (let a = 0; a < m.vertexCount; a++) {
        const x = P[a * 3], y = P[a * 3 + 1], z = P[a * 3 + 2], o = v + a, nx = N[a * 4], nz = N[a * 4 + 2];
        const dx = (x * c + z * s) * k, dz = (z * c - x * s) * k;
        position[o * 3] = r[2] + dx; position[o * 3 + 1] = r[3] + y * k + dx * (r[7] ?? 0) + dz * (r[8] ?? 0); position[o * 3 + 2] = r[4] + dz;
        normal[o * 4] = Math.round(nx * c + nz * s); normal[o * 4 + 1] = N[a * 4 + 1]; normal[o * 4 + 2] = Math.round(nz * c - nx * s);
      }
      iuv.set(m.attributes.uv.data as Float32Array, v * 2);
      itint.set(m.attributes.itint.data as Uint8Array, v * 4);
      isurf.set(m.attributes.isurf.data as Uint8Array, v * 4);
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
  const r = await fetch(q.url);
  if (r.status === 404) return []; // no such tile
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  if (q.type === "buildings") {
    const load = modules["../buildings/index.ts"];
    if (!load) return [];
    buildings ??= load();
    const { buildTile } = await buildings;
    return buildTile(await r.json(), q.lod);
  }
  const buf = await r.arrayBuffer();
  if (buf.byteLength < 8 || new DataView(buf).getUint32(0, true) !== 0x314d4653) throw new Error(`not a tile (${r.headers.get("content-type")})`);
  const { meshes } = parseSfm(buf);
  return q.type === "ground" ? mergeGround(meshes) : meshes.map(own);
}

// the DOM typings describe a window; a worker's postMessage takes (message, options)
const scope = self as unknown as { onmessage: (e: MessageEvent<TileRequest>) => void; postMessage(m: unknown, o?: { transfer: Transferable[] }): void };

scope.onmessage = async (e) => {
  const q = e.data;
  try {
    const meshes = await run(q);
    const list = new Set<ArrayBufferLike>();
    for (const m of meshes) {
      list.add(m.index.buffer);
      for (const a of Object.values(m.attributes)) list.add(a.data.buffer);
    }
    scope.postMessage({ id: q.id, meshes }, { transfer: [...list] as ArrayBuffer[] });
  } catch (err) {
    scope.postMessage({ id: q.id, error: `${q.url}: ${(err as Error).stack ?? err}` });
  }
};
