/** Reader for the SFM1 mesh container (docs/ARCHITECTURE.md). No Babylon imports: also used in workers and Node. */

export type TypedAttr = Float32Array | Int8Array | Uint8Array;

export interface MeshData {
  name: string;
  material: string;
  vertexCount: number;
  attributes: Record<string, { data: TypedAttr; size: number; normalized: boolean }>;
  index: Uint32Array;
  /** squares of the map the index list is sorted into: first index, count, box (view.ts) */
  pieces?: Float32Array;
}

interface Header {
  meshes: {
    name: string;
    material: string;
    vertices: number;
    indices: number;
    attributes: Record<string, { offset: number; type: "f32" | "i8n" | "u8n"; size: number }>;
    index: { offset: number; type: "u32" };
  }[];
  bounds: [number, number, number, number, number, number];
}

export function parseSfm(buf: ArrayBuffer): { meshes: MeshData[]; bounds: Header["bounds"] } {
  const view = new DataView(buf);
  if (view.getUint32(0, true) !== 0x314d4653) throw new Error("not an SFM1 file");
  const n = view.getUint32(4, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n))) as Header;
  const base = 8 + n;
  return {
    bounds: head.bounds,
    meshes: head.meshes.map((m) => {
      const attributes: MeshData["attributes"] = {};
      for (const [k, a] of Object.entries(m.attributes)) {
        const len = m.vertices * a.size;
        const at = base + a.offset;
        attributes[k] = {
          data: a.type === "f32" ? new Float32Array(buf, at, len) : a.type === "i8n" ? new Int8Array(buf, at, len) : new Uint8Array(buf, at, len),
          size: a.size,
          normalized: a.type !== "f32",
        };
      }
      return { name: m.name, material: m.material, vertexCount: m.vertices, attributes, index: new Uint32Array(buf, base + m.index.offset, m.indices) };
    }),
  };
}
