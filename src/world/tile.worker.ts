/** Fetches and prepares tile geometry off the main thread. */
import { type MeshData, parseSfm } from "../core/sfm";

const KIND: Record<string, number> = {
  asphalt: 0, sidewalk: 1, sidewalk_brick: 2, curb: 3, lot: 4, grass: 5, dirt: 6, rock: 7, path: 8, structure: 9, patch: 11, tar: 12, bed: 13,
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
    kind.fill(KIND[m.material], v, v + m.vertexCount);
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
  | { id: number; type: "buildings"; url: string; lod: 0 | 1 | 2 };

type Build = { buildTile(json: unknown, lod: 0 | 1 | 2): MeshData[] };
const modules = import.meta.glob<Build>("../buildings/index.ts");
let buildings: Promise<Build> | null = null;

async function run(q: TileRequest): Promise<MeshData[]> {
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
