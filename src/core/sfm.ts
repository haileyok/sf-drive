/** Reader for the SFM1 mesh container (docs/ARCHITECTURE.md). No Babylon imports: also used in workers and Node. */
import { bytes as whole, corners, houses, positions, same, stretched, upward, type Blocks, type Small } from "./sfmSmall";

export type TypedAttr = Float32Array | Int8Array | Uint8Array | Int16Array | Uint16Array;

export interface MeshData {
  name: string;
  material: string;
  vertexCount: number;
  attributes: Record<string, { data: TypedAttr; size: number; normalized: boolean }>;
  index: Uint32Array;
  /** squares of the map the index list is sorted into: first index, count, box (view.ts) */
  pieces?: Float32Array;
  /** all attributes in one buffer, ready for the graphics card, and the box around the positions; `attributes` has no data then (`pack`) */
  packed?: { bytes: Uint8Array; at: Record<string, number>; box: Float32Array };
}

/** Puts everything into one buffer, one attribute after the other, the position first. For the worker, so that the page only has to hand it on. */
export function pack(d: MeshData): MeshData {
  const order = Object.entries(d.attributes).sort(([a], [b]) => Number(b === "position") - Number(a === "position")), at: Record<string, number> = {};
  let n = 0;
  for (const [k, a] of order) { at[k] = n; n += (a.data.byteLength + 3) & ~3; }
  const bytes = new Uint8Array(n), box = new Float32Array([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]), p = d.attributes.position.data;
  for (const [k, a] of order) bytes.set(new Uint8Array(a.data.buffer, a.data.byteOffset, a.data.byteLength), at[k]);
  for (let i = 0; i < p.length; i += 3) for (let k = 0; k < 3; k++) {
    const v = p[i + k];
    if (v < box[k]) box[k] = v;
    if (v > box[k + 3]) box[k + 3] = v;
  }
  const attributes = Object.fromEntries(Object.entries(d.attributes).map(([k, a]) => [k, { ...a, data: new (a.data.constructor as new (n: number) => TypedAttr)(0) }]));
  return { ...d, attributes, packed: { bytes, at, box } };
}

interface Header {
  meshes: {
    name: string;
    material: string;
    vertices: number;
    indices: number;
    attributes: Record<string, { offset: number; type: "f32" | "i8n" | "u8n"; size: number } | Small>;
    index: { offset: number; type: "u32" | "z16" | "z24" };
    blocks?: Blocks;
  }[];
  bounds: [number, number, number, number, number, number];
}

export function parseSfm(buf: ArrayBuffer): { meshes: MeshData[]; bounds: Header["bounds"] } {
  const view = new DataView(buf);
  if (view.getUint32(0, true) !== 0x314d4653) throw new Error("not an SFM1 file");
  const n = view.getUint32(4, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n))) as Header;
  const base = 8 + n, bytes = new Uint8Array(buf);
  return {
    bounds: head.bounds,
    meshes: head.meshes.map((m) => {
      if (m.blocks) return houses(bytes, base, { ...m, blocks: m.blocks });
      const attributes: MeshData["attributes"] = {};
      for (const [k, a] of Object.entries(m.attributes)) {
        const len = m.vertices * a.size;
        const at = base + a.offset;
        if (a.type === "same") { attributes[k] = { data: same(m.vertices, a), size: a.size, normalized: a.of !== "f32" }; continue; }
        if (a.type === "z8") { attributes[k] = { data: whole(bytes, at, m.vertices, a), size: a.size, normalized: true }; continue; }
        if (a.type === "z16" || a.type === "z24") { attributes[k] = { data: positions(bytes, at, m.vertices, a), size: a.size, normalized: false }; continue; }
        if (a.type === "up") { attributes[k] = { data: upward(bytes, at, m.vertices), size: 4, normalized: true }; continue; }
        if (a.type === "stretch") { attributes[k] = { data: stretched(attributes.position.data as Float32Array, a), size: 2, normalized: false }; continue; }
        attributes[k] = {
          data: a.type === "f32" ? new Float32Array(buf, at, len) : a.type === "i8n" ? new Int8Array(buf, at, len) : new Uint8Array(buf, at, len),
          size: a.size,
          normalized: a.type !== "f32",
        };
      }
      return { name: m.name, material: m.material, vertexCount: m.vertices, attributes, index: m.index.type !== "u32" ? corners(bytes, base + m.index.offset, m.indices, m.index.type === "z24") : new Uint32Array(buf, base + m.index.offset, m.indices) };
    }),
  };
}
