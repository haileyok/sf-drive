/** Reader for the small files of the item library (docs/ITEMS.md, written by blender/items/itemlib.py). Numbers stay as narrow as they are in the file. */

export interface ItemMesh {
  name: string;
  material: string;
  vertexCount: number;
  /** 3 per vertex: value * step + min */
  position: Uint16Array;
  step: number;
  min: [number, number, number];
  /** 3 per vertex */
  normal: Int8Array;
  /** 2 per vertex: value * scale + offset of the vertex's entry in `palette` */
  uv: Uint16Array;
  /** sRGB and occlusion */
  itint: Uint8Array;
  /** entry of `palette`, wear or dirt */
  surf: Uint8Array;
  /** surface layer, metal, roughness, u0, v0, scale u, scale v */
  palette: number[][];
  index: Uint16Array;
}

/** Small files that come as one (blender/items/bundle.py): "SFP1", uint32 length, JSON with where each lies behind it. */
export interface Pack { bytes: ArrayBuffer; from: number; files: Record<string, [at: number, size: number]> }
export async function openPack(url: string): Promise<Pack | null> {
  const r = await fetch(url);
  if (!r.ok || r.headers.get("content-type")?.includes("html")) return null;
  const bytes = await r.arrayBuffer(), d = new DataView(bytes);
  if (bytes.byteLength < 8 || d.getUint32(0, true) !== 0x31504653) return null;
  const n = d.getUint32(4, true);
  return { bytes, from: 8 + n, files: (JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 8, n))) as Pick<Pack, "files">).files };
}
export function fromPack(p: Pack | null | undefined, name: string): Uint8Array<ArrayBuffer> | null {
  const at = p?.files[name];
  return p && at ? new Uint8Array(p.bytes, p.from + at[0], at[1]) : null;
}

interface Head { step: number; meshes: { name: string; material: string; v: number; i: number; min: [number, number, number]; pal: number[][] }[] }

/** Undoes the differences: `size` planes of low bytes, then as many of high bytes. */
function wide(b: Uint8Array, at: number, n: number, size: number): Uint16Array {
  const out = new Uint16Array(n * size);
  for (let k = 0; k < size; k++) {
    let v = 0, lo = at + k * n, hi = lo + size * n;
    for (let i = k; i < out.length; i += size) { const z = b[lo++] | (b[hi++] << 8); v += z & 1 ? -((z + 1) >> 1) : z >> 1; out[i] = v; }
  }
  return out;
}

function bytes<T extends Uint8Array | Int8Array>(b: Uint8Array, at: number, n: number, size: number, out: T): T {
  for (let k = 0; k < size; k++) {
    let v = 0, p = at + k * n;
    for (let i = k; i < out.length; i += size) { v += b[p++]; out[i] = v; }
  }
  return out;
}

export function parseItems(buf: ArrayBuffer): ItemMesh[] {
  if (buf.byteLength < 8 || new DataView(buf).getUint32(0, true) !== 0x31494653) throw new Error("not an item file");
  const n = new DataView(buf).getUint32(4, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n))) as Head, b = new Uint8Array(buf, 8 + n);
  let at = 0;
  return head.meshes.map(({ name, material, v, i, min, pal }) => {
    const position = wide(b, at, v, 3), normal = bytes(b, at + 6 * v, v, 3, new Int8Array(v * 3)), uv = wide(b, at + 9 * v, v, 2);
    const c = bytes(b, at + 13 * v, v, 3, new Uint8Array(v * 3)), f = bytes(b, at + 16 * v, v, 3, new Uint8Array(v * 3)), index = wide(b, at + 19 * v, i, 3);
    at += 19 * v + 6 * i;
    const itint = new Uint8Array(v * 4), surf = new Uint8Array(v * 2);
    for (let k = 0; k < v; k++) {
      const g = c[k * 3], r = (g + c[k * 3 + 1]) & 255, l = (g + c[k * 3 + 2]) & 255, ao = f[k * 3];
      itint[k * 4] = (r << 1) | (r >> 6); itint[k * 4 + 1] = (g << 1) | (g >> 6); itint[k * 4 + 2] = (l << 1) | (l >> 6); itint[k * 4 + 3] = (ao << 2) | (ao >> 4);
      surf[k * 2] = f[k * 3 + 2]; surf[k * 2 + 1] = f[k * 3 + 1] << 2;
    }
    return { name, material, vertexCount: v, position, step: head.step, min, normal, uv, itint, surf, palette: pal, index };
  });
}

/** Roughly what a mesh takes in memory. */
export const itemBytes = (m: ItemMesh): number => m.vertexCount * 19 + m.index.byteLength;
