import { meshopt } from "../core/meshopt";
import type { MeshData, TypedAttr } from "../core/sfm";
import { joinedForm, treeForm } from "./shadeForms";

/**
 * Unpacks the models of blender/props in a worker (tile.worker.ts). Babylon's loader does it on the page itself, sends every buffer to the graphics card
 * once as it is in the file and once more turned into the game's frame, and stops the picture for 20 to 100 ms per car. This reads what those files use: flat
 * nodes with a place, a turn and a scale, triangles, quantized numbers, meshopt packing. Materials come from the manifest (loader.ts).
 */

/** A form that only throws a shadow: parts joined (`at`: where a wheel sits), or the light form of a tree. */
export type ShadeWish = { name: string; parts: { node: string; at?: number[] }[]; shrink: number } | { name: string; tree: string };

interface Accessor { bufferView: number; byteOffset?: number; componentType: number; normalized?: boolean; count: number; type: "SCALAR" | "VEC2" | "VEC3" | "VEC4" }
interface View { buffer: number; byteOffset?: number; byteLength: number; byteStride?: number; extensions?: { EXT_meshopt_compression?: { byteOffset?: number; byteLength: number; byteStride: number; count: number; mode: string; filter?: string } } }
interface Gltf {
  accessors: Accessor[]; bufferViews: View[];
  nodes: { name?: string; mesh?: number; translation?: number[]; rotation?: number[]; scale?: number[] }[];
  meshes: { primitives: { attributes: Record<string, number>; indices: number; material?: number }[] }[];
  materials?: { name?: string }[];
}
const SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
const TYPE = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array } as const;
const MOST = { 5120: 127, 5121: 255, 5122: 32767, 5123: 65535, 5125: 1, 5126: 1 } as const;

/** name = "<node>" or "<node>_primitive<n>", material = its slot. Shadow forms come last, with the material "shade". */
export async function readGlb(buf: ArrayBuffer, wanted: Set<string>, shades: ShadeWish[]): Promise<MeshData[]> {
  const d = new DataView(buf);
  if (d.getUint32(0, true) !== 0x46546c67) throw new Error("not a GLB file");
  const n = d.getUint32(12, true), g = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, n))) as Gltf, bin = 28 + n;
  const unpacker = await meshopt();
  const open = new Map<number, { bytes: Uint8Array; stride: number }>();
  const bytesOf = (i: number): { bytes: Uint8Array; stride: number } => {
    const have = open.get(i);
    if (have) return have;
    const v = g.bufferViews[i], x = v.extensions?.EXT_meshopt_compression;
    let r: { bytes: Uint8Array; stride: number };
    if (x) {
      r = { bytes: new Uint8Array(x.count * x.byteStride), stride: x.byteStride };
      unpacker.decodeGltfBuffer(r.bytes, x.count, x.byteStride, new Uint8Array(buf, bin + (x.byteOffset ?? 0), x.byteLength), x.mode, x.filter);
    } else r = { bytes: new Uint8Array(buf, bin + (v.byteOffset ?? 0), v.byteLength), stride: v.byteStride ?? 0 };
    open.set(i, r);
    return r;
  };
  /** The numbers of one attribute, without gaps. */
  const read = (i: number): { data: InstanceType<(typeof TYPE)[keyof typeof TYPE]>; size: number; type: keyof typeof TYPE; normalized: boolean } => {
    const a = g.accessors[i], type = a.componentType as keyof typeof TYPE, size = SIZE[a.type], T = TYPE[type], one = size * T.BYTES_PER_ELEMENT, { bytes, stride } = bytesOf(a.bufferView);
    const out = new Uint8Array(a.count * one), step = stride || one, from = a.byteOffset ?? 0;
    if (step === one) out.set(bytes.subarray(from, from + a.count * one));
    else for (let k = 0; k < a.count; k++) for (let b = 0; b < one; b++) out[k * one + b] = bytes[from + k * step + b];
    return { data: new T(out.buffer), size, type, normalized: !!a.normalized };
  };
  const out: MeshData[] = [], floats = new Map<string, { p: Float32Array; i: Uint32Array; n: Float32Array; m: MeshData }[]>();
  const made = new Set(g.nodes.map((q) => q.name!).filter((q) => shades.some((s) => s.name === q))); // shadow forms that lie ready in the file (blender/props/trees_outer.py)
  const sources = new Set(shades.flatMap((q) => (made.has(q.name) ? [] : "tree" in q ? [q.tree] : q.parts.map((p) => p.node)))); // a shadow form is still to be made from these
  const needed = new Set([...wanted, ...made, ...sources]);
  for (const node of g.nodes) {
    if (node.mesh === undefined || !node.name || !needed.has(node.name)) continue;
    const prims = g.meshes[node.mesh].primitives, t = node.translation ?? [0, 0, 0], s = node.scale ?? [1, 1, 1], [x, y, z, w] = node.rotation ?? [0, 0, 0, 1];
    const R = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
    const plain = !x && !y && !z && s[0] === s[1] && s[1] === s[2] && s[0] > 0, source = sources.has(node.name); // not turned: half the work, which counts where the browser has no compiler
    prims.forEach((p, k) => {
      const P = read(p.attributes.POSITION), nv = P.data.length / 3, f = P.normalized ? 1 / MOST[P.type] : 1, position = new Float32Array(nv * 3);
      // Babylon stands a glTF scene in its left-handed world by mirroring it: x changes its sign, and triangles run the other way round
      if (plain) {
        const D = P.data, e = f * s[0], [tx, ty, tz] = t;
        for (let v = 0; v < nv * 3; v += 3) { position[v] = -(D[v] * e + tx); position[v + 1] = D[v + 1] * e + ty; position[v + 2] = D[v + 2] * e + tz; }
      } else for (let v = 0; v < nv * 3; v += 3) {
        const a = P.data[v] * f * s[0], b = P.data[v + 1] * f * s[1], c = P.data[v + 2] * f * s[2];
        position[v] = -(R[0] * a + R[1] * b + R[2] * c + t[0]);
        position[v + 1] = R[3] * a + R[4] * b + R[5] * c + t[1];
        position[v + 2] = R[6] * a + R[7] * b + R[8] * c + t[2];
      }
      const attributes: MeshData["attributes"] = { position: { data: position, size: 3, normalized: false } }, N = p.attributes.NORMAL === undefined ? null : read(p.attributes.NORMAL);
      const nf = new Float32Array(source ? nv * 3 : 0);
      if (N) {
        const normal = new Int16Array(nv * 4), q = N.normalized ? 1 / MOST[N.type] : 1;           // 16 bits: paint mirrors the street, and 8 would show as steps
        if (plain && !source && N.normalized && (N.type === 5122 || N.type === 5120)) {
          const D = N.data, e = N.type === 5120 ? 258 : 1;
          for (let v = 0, a = 0, b = 0; v < nv; v++, a += 3, b += 4) { normal[b] = -D[a] * e; normal[b + 1] = D[a + 1] * e; normal[b + 2] = D[a + 2] * e; }
        } else for (let v = 0; v < nv; v++) {
          const a = N.data[v * 3] * q / s[0], b = N.data[v * 3 + 1] * q / s[1], c = N.data[v * 3 + 2] * q / s[2];
          const nx = -(R[0] * a + R[1] * b + R[2] * c), ny = R[3] * a + R[4] * b + R[5] * c, nz = R[6] * a + R[7] * b + R[8] * c, l = Math.hypot(nx, ny, nz) || 1;
          if (source) { nf[v * 3] = nx / l; nf[v * 3 + 1] = ny / l; nf[v * 3 + 2] = nz / l; }
          normal[v * 4] = Math.round((nx / l) * 32767); normal[v * 4 + 1] = Math.round((ny / l) * 32767); normal[v * 4 + 2] = Math.round((nz / l) * 32767);
        }
        attributes.normal = { data: normal, size: 4, normalized: true };
      }
      for (const [from, to] of [["TEXCOORD_0", "uv"], ["TEXCOORD_1", "uv2"], ["COLOR_0", "color"]] as const)
        if (p.attributes[from] !== undefined) { const a = read(p.attributes[from]); attributes[to] = { data: a.data as TypedAttr, size: a.size, normalized: a.normalized }; }
      const material = (g.materials?.[p.material ?? -1]?.name ?? "").replace(/\.\d+$/, "");
      // White where there are none: with and without vertex colours are two programs, and the glass of the first bus shelter had its own made in the middle of a drive.
      if (material !== "shade") attributes.color ??= { data: new Uint8Array(nv * 4).fill(255), size: 4, normalized: true };
      const I = read(p.indices).data, index = new Uint32Array(I.length);
      for (let q = 0; q < I.length; q += 3) { index[q] = I[q]; index[q + 1] = I[q + 2]; index[q + 2] = I[q + 1]; }
      const m: MeshData = { name: prims.length > 1 ? `${node.name}_primitive${k}` : node.name!, material, vertexCount: nv, attributes, index };
      if (wanted.has(node.name!) || made.has(node.name!)) out.push(m);
      (floats.get(node.name!) ?? floats.set(node.name!, []).get(node.name!)!).push({ p: position, i: index, n: nf, m });
    });
  }
  for (const w of shades) {
    if (made.has(w.name)) continue;
    let form = null;
    if ("tree" in w) {
      const all = floats.get(w.tree), one = all?.[0], U = one?.m.attributes.uv, C = one?.m.attributes.color;
      if (all?.length !== 1 || !one || !U || !C) continue;
      const plain = (a: { data: TypedAttr; normalized: boolean }) => (a.data instanceof Float32Array ? a.data : Float32Array.from(a.data, (v) => v / (a.data instanceof Uint16Array ? 65535 : 255)));
      form = treeForm(one.p, one.n, plain(U), C.size === 4 ? plain(C) : new Float32Array(0), one.i);
    } else form = joinedForm(w.parts.flatMap((q) => (floats.get(q.node) ?? []).map((m) => ({ p: m.p, i: m.i, at: q.at }))), w.shrink);
    if (!form.index.length) continue;
    out.push({ name: w.name, material: "shade", vertexCount: form.position.length / 3, index: form.index, attributes: {
      position: { data: form.position, size: 3, normalized: false }, ...(form.uv ? { uv: { data: form.uv, size: 2, normalized: false } } : {}) } });
  }
  return out;
}
