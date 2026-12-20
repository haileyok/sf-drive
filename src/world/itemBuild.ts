import type { MeshData } from "../core/sfm";
import { fromPack, type ItemMesh, itemBytes, openPack, type Pack, parseItems } from "./itemFile";

/*
 * Items, the part that runs in the worker (docs/ITEMS.md): reads where things stand and the forms they have, and copies all of one square of the map into a few
 * meshes that go to the graphics card as they are.
 */

/**
 * Forms, and what a square of each holds: `large` the far form of large things (seen to 330 m), `small` the far form of the others, `coarse` and `fine` everything.
 * `first` is what the first picture shows: the coarse form of what isn't too small in it (GLANCE), and further off the far one; it goes when `coarse` is there.
 * What stands above the roofs, cranes and frames of houses, has a list of its own (data/items/tall.json, x and z of the map): `tall` is their coarse form, `sky` their far one, seen from anywhere.
 */
export type Form = "sky" | "tall" | "large" | "small" | "coarse" | "fine" | "first";
export interface ItemRequest { type: "items"; url: string; lib: string; form: Form; /** which square of the tile, and how many metres it measures */ cell: [i: number, j: number, size: number]; /** `first`: where the camera is, in metres of the tile, and a pack to look into before the others */ eye?: [x: number, z: number]; first?: string }

/**
 * Bytes of a vertex. position 3 x int16, a share of `scale` around the middle of the mesh; 2 bytes: roughness (7 bits) and light (1), wear (6) and the upper half of
 * the metalness (2); normal 3 x int8; 1 byte: surface (6) and the lower half of the metalness (2); uv 2 x uint16, 0..1 of a label or 0..16 m; tint and occlusion 4 x uint8.
 * What stands in a shop has the last bit of u set, and instead of its wear the byte of the shop's light (shopLight.ts): six bits there, one each at the end of v and of the occlusion.
 */
export const STRIDE = 20;
/** Metres of a surface that the uv of a vertex can span. */
export const REACH = 16;
/** Vertices of one mesh: less than a megabyte, so that a frame never has to send more, and short indices do. */
const MOST = 36000;
/** Numbers of a piece in the table of a mesh: first index, count, box, and which part or cell it belongs to (`tag`). */
export const PIECE = 9;

type Row = [kind: number, look: number, x: number, y: number, z: number, heading: number, scale: number, slopeX?: number, slopeZ?: number, /** what stands in a shop: its byte in WORK/shops.json */ shop?: number];
interface Placed { kinds: string[]; rows: Row[] }
/** where the things of a tile stand, for the tiles used last */
const placed = new Map<string, Promise<Placed | null>>();
function standing(url: string): Promise<Placed | null> {
  const p = placed.get(url) ?? json<Placed>(url);
  placed.delete(url); placed.set(url, p);
  p.catch(() => placed.delete(url));
  if (placed.size > 12) placed.delete(placed.keys().next().value!);
  return p;
}
/** `near` and `far`: the packs that hold the coarse and the far form, none for large files and rare kinds */
export type Catalogue = Record<string, { looks: number; size: number[]; /** wild and round: on a slope only its foot follows the ground */ bush?: number; near?: string; far?: string }>;
/** What blender/items/bundle.py says about the library. */
export interface Library { sheets: number; first?: { pictures: string; starts: { x: number; z: number; pack: string }[] }; kinds: Catalogue }
let catalogue: Promise<Catalogue> | null = null;
/** metres that one picture of a surface covers */
let metres: Promise<number[]> | null = null;
/** Files of the item library that have been read, the one used last at the end. Every worker keeps its own; all of them together stay below 150 MB. */
const library = new Map<string, ItemMesh[] | null>();
const KEEP = 25e6, AT_ONCE = 6;
let kept = 0;
/** Small files come in packs, those together whose kinds stand in the same places (blender/items/bundle.py). What a pack doesn't have is a file of its own. */
const packs = new Map<string, Promise<Pack | null>>();
function pack(url: string): Promise<Pack | null> {
  let p = packs.get(url);
  if (!p) { p = openPack(url); packs.set(url, p); p.catch(() => packs.delete(url)); }
  return p;
}
/** One file of the library, out of a pack or by itself; null if there is none. `first`: the pack made for the place where a visit starts */
async function itemFile(lib: string, name: string, cat: Catalogue, first: string | undefined): Promise<ArrayBuffer | null> {
  const kind = cat[name.slice(0, -3)], own = name.endsWith(".l2") ? kind?.far && `${kind.far}.l2` : name.endsWith(".l1") ? kind?.near && `${kind.near}.l1` : "";
  for (const from of [first && `${first}.l1`, own]) {
    const got = from ? fromPack(await pack(`${lib}lib/${from}.sfm`), name) : null;
    if (got) return got.slice().buffer;
  }
  const r = await fetch(`${lib}lib/${name}.sfm`);
  return r.ok && !r.headers.get("content-type")?.includes("html") ? r.arrayBuffer() : null;
}
/** Beyond the reach of small things only what is larger than this is still drawn, in metres. */
const LARGE = 0.95, FLAT = 0.03;
const large = (s: number[]): boolean => Math.max(...s) >= LARGE && s[1] >= FLAT;
/** How large a thing looks from the street: what lies flat on the ground (lids, paper) is seen at a low angle and is gone long before other things of its length. */
const seen = ([w, h, d]: number[]): number => (h < FLAT ? 0.12 * Math.max(w, d) : Math.max(h, 0.35 * w, 0.35 * d));
/** What looks smaller than this, in radians, isn't waited for before the first picture: some twenty pixels at 1440 lines. And how far off the coarse forms and what stands in shops end in it. */
const GLANCE = 0.012, NEAR = 28;
const json = async <T>(u: string): Promise<T | null> => { const r = await fetch(u); return r.ok && r.headers.get("content-type")?.includes("json") ? ((await r.json()) as T) : null; };

/** Files of the item library by name, a few at once. One that isn't there is null; one that failed on the way is asked for again next time. */
async function read({ lib, first }: ItemRequest, names: Set<string>, cat: Catalogue): Promise<Map<string, ItemMesh[] | null>> {
  const out = new Map<string, ItemMesh[] | null>(), todo = [...names], size = (l: ItemMesh[] | null): number => (l ?? []).reduce((a, m) => a + itemBytes(m), 0);
  await Promise.all(Array.from({ length: AT_ONCE }, async () => {
    for (let name = todo.pop(); name !== undefined; name = todo.pop()) {
      let l = library.get(name);
      if (l === undefined) {
        try {
          const b = await itemFile(lib, name, cat, first);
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

/** One mesh of a thing at its place. `group`: what may share a mesh; `piece`: what is drawn together; `tag`: what items.ts asks about when it chooses */
interface Thing { m: ItemMesh; r: Row; group: number; piece: number; tag: number; /** height of a bush on a slope */ bush: number }
/** How much of the slope the crown of a bush leans with. */
const LEAN = 1 / 3;

export async function buildItems(q: ItemRequest): Promise<MeshData[]> {
  const start = q.form === "first" && q.first ? await pack(`${q.lib}lib/${q.first}.l1.sfm`) : null, chosen = fromPack(start, `rows/${q.url.replace(/^.*\//, "")}`);
  const p = chosen ? (JSON.parse(new TextDecoder().decode(chosen)) as Placed) : await standing(q.url);
  if (!p) return [];
  const [ci, cj, size] = q.cell, rows = p.rows.filter((r) => Math.floor(r[2] / size) === ci && Math.floor(r[4] / size) === cj);
  if (!rows.length) return [];
  const cat = await (catalogue ??= json<Library>(`${q.lib}packs.json`).then(async (l) => l?.kinds ?? (await json<Catalogue>(`${q.lib}catalogue.json`)) ?? {}));
  const width = await (metres ??= json<{ layers: { metres: number }[] }>(`${q.lib}surf/layers.json`).then((s) => (s?.layers ?? []).map((l) => l.metres)));
  // `file`: where the mesh is, one file for each fine look, otherwise one for all looks of a kind
  const wanted: { r: Row; kind: string; name: string; file: string }[] = [], last = q.form === "coarse" || q.form === "tall" ? ".l1" : ".l2";
  for (const r of rows) {
    const kind = p.kinds[r[0]], c = cat[kind];
    const name = `${kind}.v${c && r[1] < c.looks ? r[1] : 0}`;
    if (c && (q.form === "tall" || q.form === "sky")) { wanted.push({ r, kind, name, file: kind + last }); continue; }
    if (c && q.form === "first") {
      const d = Math.hypot(r[2] - q.eye![0], r[4] - q.eye![1]);
      if (chosen || (seen(c.size) * r[6] >= Math.max(0.05, GLANCE * d) && (r[9] === undefined || d < NEAR))) wanted.push({ r, kind, name, file: start?.files[`${name}.l1`] ? `${name}.l1` : kind + (d < NEAR ? ".l1" : ".l2") });
      continue;
    }
    if (r[9] !== undefined && (q.form === "large" || q.form === "small")) continue; // beyond 27 m the panes are pictures
    if (!c || (q.form === "large" ? !large(c.size) : q.form === "small" ? large(c.size) || seen(c.size) < 0.14 : q.form === "coarse" && seen(c.size) < 0.05)) continue;
    wanted.push({ r, kind, name, file: q.form === "fine" ? `${name}.l0` : kind + last });
  }
  const got = await read(q, new Set(wanted.map((w) => w.file)), cat);
  if (q.form === "fine") {                                                              // one that isn't there leaves the coarse one
    for (const w of wanted) if (!got.get(w.file)) w.file = `${w.kind}.l1`;
    for (const [k, v] of await read(q, new Set(wanted.filter((w) => !got.get(w.file)).map((w) => w.file)), cat)) got.set(k, v);
  }
  // things that stand close together share a mesh: the smaller it is, the finer are its steps
  const whole = q.form === "coarse" || q.form === "first", floor = q.form === "fine" ? 16 : whole ? 32 : q.form === "large" || q.form === "small" ? 96 : 1000, low = wanted.reduce((a, w) => Math.min(a, w.r[3]), Infinity), sets = new Map<number, Thing[]>();
  for (const { r, kind, name, file } of wanted) {
    const want = name + file.slice(-3);
    const x = Math.min(3, Math.floor((r[2] / size - ci) * 4)), z = Math.min(3, Math.floor((r[4] / size - cj) * 4)), quarter = (x >> 1) + 2 * (z >> 1);
    const group = (whole ? quarter : 0) + 4 * Math.floor((r[3] - low) / floor), piece = whole ? quarter * 16 + x + 4 * z : (z & 1 ? 3 - x : x) + 4 * z;
    for (const m of got.get(file) ?? []) {
      if (m.name !== want) continue;
      const g = group * 2 + (m.material === "item_cut" ? 1 : 0);
      let s = sets.get(g);
      if (!s) sets.set(g, (s = []));
      s.push({ m, r, bush: r[7] !== undefined && cat[kind].bush ? cat[kind].size[1] : 0, group: g, piece, tag: q.form === "large" ? quarter : q.form === "fine" ? 0 : x + 4 * z });
    }
  }
  const out: MeshData[] = [];
  for (const [g, things] of [...sets].sort((a, b) => a[0] - b[0])) {
    things.sort((a, b) => a.piece - b.piece);
    for (let from = 0, i = 0, n = 0; i <= things.length; i++) {
      const v = things[i]?.m.vertexCount ?? Infinity;
      if (n + v > MOST && i > from) { out.push(emit(things.slice(from, i), g & 1 ? "item_cut" : "item", width)); from = i; n = 0; }
      n += v;
    }
  }
  return out;
}

const space = new Float32Array(65536 * 3);

function emit(things: Thing[], material: string, metres: number[]): MeshData {
  const nv = things.reduce((a, t) => a + t.m.vertexCount, 0), ni = things.reduce((a, t) => a + t.m.index.length, 0), P = space;
  const buf = new ArrayBuffer(nv * STRIDE), I8 = new Int8Array(buf), U8 = new Uint8Array(buf), I16 = new Int16Array(buf), U16 = new Uint16Array(buf), index = new Uint16Array(ni);
  const table: number[] = [], all = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  let v = 0, i = 0, box = all;
  for (const [n, { m, r, bush, piece, tag }] of things.entries()) {
    if (!n || piece !== things[n - 1].piece) {
      box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
      table.push(i, 0, ...box, tag);
    }
    const inside = r[9] !== undefined, shop = r[9] ?? 0, s = Math.sin(r[5]), c = Math.cos(r[5]), k = r[6], Q = m.position, N = m.normal, h = m.step, [x0, y0, z0] = m.min, glow = m.material === "glow" ? 1 : 0;
    // per entry of the palette: first and second byte without the wear, third byte, and how to get from the file's uv to the card's
    const pal = m.palette.map(([layer, metal, rough, u0, v0, su, sv]) => {
      const label = layer > 200, w = label ? 1 : metres[layer] || 1, l = label ? 32 + 255 - layer : layer, e = Math.round((metal / 255) * 15), f = label ? 65535 : 65535 / REACH;
      const lift = (a: number, st: number, most: number) => (label ? a : a < 0 || a + st * most > REACH ? a - Math.floor(a / w) * w : a); // whole pictures don't show
      return [(Math.round((rough / 255) * 127) << 1) | glow, e >> 2, (l << 2) | (e & 3), lift(u0, su, 65535) * f, lift(v0, sv, 65535) * f, su * f, sv * f, label ? 1 : 0];
    });
    for (let a = 0, o = v; a < m.vertexCount; a++, o++) {
      const x = Q[a * 3] * h + x0, y = Q[a * 3 + 1] * h + y0, z = Q[a * 3 + 2] * h + z0, nx = N[a * 3], ny = N[a * 3 + 1], nz = N[a * 3 + 2], e = pal[m.surf[a * 2]], b = o * STRIDE;
      const dx = (x * c + z * s) * k, dz = (z * c - x * s) * k, X = r[2] + dx, Y = r[3] + y * k + (dx * (r[7] ?? 0) + dz * (r[8] ?? 0)) * (bush ? 1 - (1 - LEAN) * Math.min(1, Math.max(0, y / (0.4 * bush))) : 1), Z = r[4] + dz;
      P[o * 3] = X; P[o * 3 + 1] = Y; P[o * 3 + 2] = Z;
      if (X < box[0]) box[0] = X; if (Y < box[1]) box[1] = Y; if (Z < box[2]) box[2] = Z;
      if (X > box[3]) box[3] = X; if (Y > box[4]) box[4] = Y; if (Z > box[5]) box[5] = Z;
      U8[b + 6] = e[0]; U8[b + 7] = ((inside ? shop : m.surf[a * 2 + 1]) & 252) | e[1];
      I8[b + 8] = Math.round(nx * c + nz * s); I8[b + 9] = ny; I8[b + 10] = Math.round(nz * c - nx * s); U8[b + 11] = e[2];
      U16[(b + 12) >> 1] = (Math.max(0, Math.min(65535, Math.round(m.uv[a * 2] * e[5] + e[3]))) & 65534) | (inside ? 1 : 0);
      U16[(b + 14) >> 1] = (Math.max(0, Math.min(65535, Math.round(m.uv[a * 2 + 1] * e[6] + e[4]))) & 65534) | ((shop >> 1) & 1);
      // prints lie 0.4 mm in front of what they are on; the steps of the positions are nearly as large, so for now they are marked and pushed out below
      I16[b >> 1] = e[7];
    }
    for (let a = 0; a < m.vertexCount; a++) { const b = (v + a) * STRIDE + 16; U8[b] = m.itint[a * 4]; U8[b + 1] = m.itint[a * 4 + 1]; U8[b + 2] = m.itint[a * 4 + 2]; U8[b + 3] = inside ? (m.itint[a * 4 + 3] & 254) | (shop & 1) : m.itint[a * 4 + 3]; }
    for (let a = 0; a < m.index.length; a++) index[i + a] = m.index[a] + v;
    v += m.vertexCount; i += m.index.length;
    const t = table.length - PIECE;
    table[t + 1] += m.index.length;
    for (let a = 0; a < 6; a++) table[t + 2 + a] = box[a];
    for (let a = 0; a < 3; a++) { all[a] = Math.min(all[a], box[a]); all[a + 3] = Math.max(all[a + 3], box[a + 3]); }
  }
  const mid = [0, 1, 2].map((a) => (all[a] + all[a + 3]) / 2), scale = Math.max(all[3] - all[0], all[4] - all[1], all[5] - all[2]) / 2 + 0.01, f = 32767 / scale;
  for (let a = 0; a < nv; a++) {
    const o = a * (STRIDE / 2), n = a * STRIDE + 8, up = I16[o] / 127;
    for (let k = 0; k < 3; k++) I16[o + k] = Math.round((P[a * 3 + k] - mid[k]) * f + up * I8[n + k]);
  }
  return {
    name: material, material, vertexCount: nv, index: index as unknown as Uint32Array, attributes: {}, pieces: new Float32Array(table),
    packed: { bytes: U8, at: {}, box: new Float32Array([...all, ...mid, scale]) },
  };
}
