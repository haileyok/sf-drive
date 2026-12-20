import "@babylonjs/core/Meshes/thinInstanceMesh";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Buffer, type VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import { inside, TILE } from "../core/extent";
import type { Heights } from "../core/heights";
import { type Manifest, type ManifestEntry, loadManifest, loadProps, type Prop } from "../props-dev/loader";
import { paintFor } from "../props-dev/carPaint";
import { track } from "../core/progress";
import { view } from "../core/view";
import { FarTrees, type FarThing } from "../props-dev/farTrees";
import type { ShadeWish } from "../props-dev/glb";
import { setBand, setupTree, TREE_LODS, wind } from "../props-dev/trees";
import { casterLayers } from "../core/shadowCull";
import { BladePlugin, BladeText } from "./bladeText";
import { InstanceGlowPlugin } from "./instanceGlow";
import { TilePool } from "./tilePool";

/*
 * On the player's machine the page runs without a compiler, and every line here costs ten times as much. So nothing in `fill` grows with the number
 * of things in the city: tiles hold cells of 64 m, cells hold groups of things with the same reach, and a cell out of reach, behind the viewer or
 * behind houses is one test. What a thing needs to know about its kind is looked up once (Sort). A form remembers which thing stands at which
 * place of its list (`who`): only what is new there is written and sent to the graphics card, once for all meshes of the form.
 */

/** x, y, z (world), heading, scale, variant, then whatever the kind adds. */
export type Row = number[] & { extra?: unknown };
type Rows = Record<string, (number | string)[][]>;

/** How far away each family of things is still drawn, and where the coarse model takes over. */
const RANGE: [RegExp, number, number][] = [
  [/^tree_|^palm_/, 1400, 45],
  [/^lamp_|^signal_(mast|pole|post)|^utility_pole|^muni_pole/, 700, 45],
  [/^signal_head/, 500, 40],
  [/^parked_car/, 420, 16],
  [/^treefoot/, 130, 25],
  [/^bus_shelter|^subway|^ad_column|^street_toilet|^flagpole|^parklet|^cable_car/, 420, 45],
  [/^sign$|^street_blade|^sign_post/, 190, 22],
  [/./, 170, 18],
];

/** From here on all looks of a car or a pole share the form of the first: paint and place tell them apart, and every look less is a handful of draws less. */
const SHARED = 70;
const SHARES = /^(parked_car|lamp_|signal_|muni_pole|utility_pole|meter|hydrant|bike_rack|bin|sign\.v0)/;

/** From where on LOD2 and LOD3 stand in, as multiples of `near`. Cars have a middle form (LOD2 of four) of some 3,000 triangles from 45 m on; at 90 m a car is 60 pixels long. */
const steps = (key: string, forms: number): [number, number] => (!/^parked_car/.test(key) ? [5, Infinity] : forms > 3 ? [2.8, 7.4] : [5.75, Infinity]);
/** Shadows of cars come from meshes of their own (shade.ts): the finer one within so many metres, for the two sharpest maps, the coarse one for the third. */
const SHADE = 60, SHADE_FAR = 240, CARS = /^parked_car/;
/** A tree so far away may still shade what stands before the viewer: with a low sun its shadow is ten times as long as the tree is tall. */
const TREE_SHADE = 180;

/** One mesh of a form: a material's worth of triangles. */
interface Part {
  mesh: Mesh;
  slot: string;
  /** where Babylon keeps the number of instances to draw; its own setter checks more than is needed five times a frame */
  store: { instancesCount: number; matrixData: Float32Array | null; matrixBuffer: Buffer | null; matrixBufferSize: number };
  glow: Float32Array | null;
  glowAt: number;
  color: Float32Array | null;
  sign: Float32Array | null;
  layers: boolean[];
}
/** All meshes of one LOD of a kind, or one of its shadow meshes: the same things stand in all of them, at the same places. */
interface Form {
  kind: Kind;
  l: number;
  shade: boolean;
  parts: Part[];
  /** has parts with a glow or a street name of their own */
  glows: boolean;
  signs: boolean;
  paints: boolean;
  who: (Placed | null)[];
  matrix: Float32Array;
  buffer: Buffer | null;
  /** the round it was last filled in */
  round: number;
  n: number;
  /** Instances are sorted. The first `seen` stand in the picture, up to `fine` they throw their shadow into the finest map too, all of them into the coarser ones. */
  seen: number;
  fine: number;
  /** the places that changed */
  from: number;
  to: number;
  on: boolean;
  /** how far a thing reaches from its place, m, and the box round all of them */
  wide: number;
  tall: number;
  x0: number; y0: number; z0: number; x1: number; y1: number; z1: number;
  box: BoundingInfo;
}
/** What all things of one key have in common. */
interface Sort {
  key: string;
  entry: ManifestEntry;
  /** what stands for it beyond SHARED: often itself */
  plain: Sort;
  kind: Kind | null;
  state: "open" | "waiting" | "missing" | "there";
  range: number;
  /** height, half its length, and the radius for being in the picture, m at scale 1 */
  high: number;
  half: number;
  side: number;
  /** what a car runs into: 0 nothing, 1 a post, 2 a box, 3 a car */
  solid: number;
}
interface Kind {
  key: string;
  sort: Sort;
  prop: Prop;
  range: number;
  near: number;
  lods: Form[];
  /** Meshes for its shadow, if it has any of its own. Cars: a finer and a coarse one, all looks of a body use those of the first. Trees: one, for LOD0 and 1. */
  shade: Form[];
  own: boolean;
  /** where LOD2 and LOD3 begin, m */
  coarse: number;
  rough: number;
  /** a tree: from where to where its forms go over into one another (trees.ts), with the slack */
  tree: { n0: number; n1: number; f0: number; f1: number } | null;
  /** the LOD0 file: not asked for, on its way, there (or no such file) */
  close: "no" | "loading" | "yes";
  /** the LOD that throws the shadow into the finest map: cars have 70 to 90 k triangles near by, there LOD1 does it */
  fine: number;
  /** last time somebody stood near enough to need it, ms */
  used: number;
}
interface Placed {
  key: string;
  sort: Sort;
  m: Float32Array; // 16
  x: number; y: number; z: number;
  /** scale across and up */
  s: number;
  sy: number;
  tint: number;
  r: number; g: number; b: number; // the same, linear
  glow: Float32Array | null; // one value per emissive slot, owned by whoever drives it
  text?: [string, number, boolean]; // street name, block, large
  far: FarThing | null;
}
/** Things of one cell that are drawn as far as one another. */
interface Group { range: number; high: number; side: number; wait: boolean; sorts: Sort[]; things: Placed[]; box: Box }
/** Middle and radius of where they stand; the box holds all of them with their height. */
interface Box { cx: number; cz: number; r: number; x0: number; y0: number; z0: number; x1: number; y1: number; z1: number }
interface Cell { groups: Group[]; range: number; wait: boolean; high: number; box: Box }
interface Tile { cells: Cell[]; range: number; box: Box }

/** Emissive slots and the light they give when fully on (linear, scene units). */
export const SLOTS: Record<string, [number, number, number]> = {
  lens_red: [1.0, 0.035, 0.02], lens_yellow: [1.0, 0.42, 0.02], lens_green: [0.05, 1.0, 0.42],
  ped_hand: [1.0, 0.24, 0.02], ped_walk: [0.9, 0.95, 1.0], ped_count: [1.0, 0.24, 0.02],
  lamp_glow: [1.0, 0.86, 0.68], head_light: [1, 0.96, 0.9], tail_light: [1.0, 0.03, 0.02],
};

/** Side of a cell, m. */
const CELL = 64;
const span = (): Box => ({ cx: 0, cz: 0, r: 0, x0: 1e9, y0: 1e9, z0: 1e9, x1: -1e9, y1: -1e9, z1: -1e9 });
/** Takes a box with its circle into another one. */
function widen(b: Box, x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): void {
  if (x0 < b.x0) b.x0 = x0;
  if (y0 < b.y0) b.y0 = y0;
  if (z0 < b.z0) b.z0 = z0;
  if (x1 > b.x1) b.x1 = x1;
  if (y1 > b.y1) b.y1 = y1;
  if (z1 > b.z1) b.z1 = z1;
}
/** `list` without its last `.v<n>`: the looks of one thing. */
const family = (key: string): string => key.slice(0, Math.max(0, key.lastIndexOf(".v")));

export class Props {
  private manifest: Manifest = { kinds: {} };
  private readonly kinds = new Map<string, Kind>();
  private readonly sorts = new Map<string, Sort>();
  private readonly tiles = new Map<number, Tile | "loading">();
  /** Things placed by code: they stay, whatever becomes of the tile they stand in. */
  private readonly fixed = new Map<number, { all: Placed[]; tile: Tile | null }>();
  private lx = 1e9;
  private lz = 1e9;
  private lyaw = 9;
  /** where the tiles in reach were last looked through */
  private tx = 1e9;
  private tz = 1e9;
  private dirty = true;
  private loads = 0;
  private readonly names: BladeText;
  /** the forms in use, those of them with lamps, and those whose number differs from pass to pass */
  private live: Form[] = [];
  private lit: Form[] = [];
  private odd: Form[] = [];
  private pass = 0;
  private round = 0;
  /** some lamp has changed */
  private lamps = false;
  private lpitch = 9;
  /** in the last round nobody could say what houses hide */
  private blind = false;
  private readonly far: FarTrees;
  radius = 700;
  count = 0;
  /** With it, trees in lawns get a mound of bare soil with leaves round their foot. */
  heights: Heights | null = null;

  constructor(private readonly scene: Scene, private readonly env: Env, private readonly shadows: CascadedShadowGenerator | null) {
    this.names = new BladeText(scene);
    this.far = new FarTrees(scene, "assets/props/", () => this.manifest, shadows);
    // the shadow maps need things that the picture doesn't, and each map its own form of them
    const map = shadows?.getShadowMap();
    map?.onBeforeRenderObservable.add((layer) => this.counts(layer === 0 ? 1 : 2));
    map?.onAfterUnbindObservable.add(() => this.counts(0));
  }

  async init(): Promise<void> {
    this.manifest = await loadManifest("assets/props/");
  }

  get settled(): boolean {
    return this.loads === 0 && !this.dirty;
  }

  /** How many of each form the coming pass draws: 0 the picture, 1 the finest shadow map, 2 the others. */
  private counts(pass: number): void {
    if (pass === this.pass) return;
    this.pass = pass;
    const odd = this.odd;
    for (let i = 0; i < odd.length; i++) {
      const f = odd[i], n = (pass === 0 ? f.seen : pass === 1 ? f.fine : f.n) || f.n, parts = f.parts; // never 0: that would mean a plain mesh
      for (let k = 0; k < parts.length; k++) parts[k].store.instancesCount = n;
    }
  }

  /** What stands on the ground around x, z, as boxes a car can run into. */
  solids(x: number, z: number, r: number, out: { x: number; z: number; heading: number; length: number; width: number; v: number }[]): void {
    out.length = 0;
    const from = (t: Tile | "loading" | null | undefined) => {
      if (!t || t === "loading") return;
      for (const c of t.cells) {
        if (Math.abs(c.box.cx - x) > r + c.box.r || Math.abs(c.box.cz - z) > r + c.box.r) continue;
        for (const g of c.groups)
          for (const p of g.things) {
            const kind = p.sort.solid;
            if (!kind || Math.abs(p.x - x) > r || Math.abs(p.z - z) > r) continue;
            const size = p.sort.entry.size, car = kind === 3;
            out.push({ x: p.x, z: p.z, heading: Math.atan2(p.m[8], p.m[10]), length: kind > 1 ? size[2] : 0.34, width: car ? size[0] - 0.25 : kind === 2 ? size[0] : 0.34, v: 0 });
          }
      }
    };
    for (let j = Math.floor((z - r) / TILE); j <= Math.floor((z + r) / TILE); j++)
      for (let i = Math.floor((x - r) / TILE); i <= Math.floor((x + r) / TILE); i++) { from(this.tiles.get(at(i, j))); from(this.fixed.get(at(i, j))?.tile); }
  }

  /** Things placed by code rather than by tile files (signal heads). Returns handles whose `glow` may be changed. */
  addFixed(kind: string, variant: number, x: number, y: number, z: number, heading: number, glow: Float32Array | null): void {
    const key = this.look(`${kind}.v${variant}`, x, z, NOBODY) ?? this.resolve(kind, variant);
    if (!key) return;
    const id = at(Math.floor(x / TILE), Math.floor(z / TILE)), t = this.fixed.get(id) ?? this.fixed.set(id, { all: [], tile: null }).get(id)!;
    t.all.push(this.make(key, x, y, z, heading, 1, 0, 0, -1, glow));
    t.tile = null;
    this.dirty = true;
  }

  private resolve(kind: string, variant: number): string | null {
    const k = this.manifest.kinds;
    // a species without a model yet borrows one of about its shape
    if (kind.startsWith("tree_") && !(kind in k) && !(`${kind}.v0` in k)) kind = /ficus|magnolia|pitto|metros|olive|brisbane/.test(kind) ? "tree_ficus" : "tree_plane";
    return `${kind}.v${variant}` in k ? `${kind}.v${variant}` : kind in k ? kind : `${kind}.v0` in k ? `${kind}.v0` : null;
  }

  /** A look for something standing at x, z: always the same one for a spot, and not one that already stands within 45 m if that can be had. */
  private look(kind: string, x: number, z: number, out: Neighbours): string | null {
    const n = this.manifest.looks?.[kind] ?? 0;
    if (n < 2) return null;
    let h = (Math.imul(Math.round(x * 10), 73856093) ^ Math.imul(Math.round(z * 10), 19349663)) >>> 0;
    const near = out.alike(kind, x, z);
    let key = "";
    for (let k = 0; k < 8; k++) {
      h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
      key = `${kind}.v${((h ^ (h >>> 13)) >>> 0) % n}`;
      if (!near.has(key)) break;
    }
    return key in this.manifest.kinds ? key : null;
  }

  /** A tree of about the wanted height (scale x the kind's reference height). A look is drawn between 0.8 and 1.25 times its own size, so that leaves
   *  and bark keep theirs. The nearest height wins, but not over a look that already stands within 45 m; chance decides between equals. */
  private tree(kind: string, x: number, z: number, scale: number, out: Neighbours): { key: string; scale: number } | null {
    const n = this.manifest.looks?.[kind] ?? 0, ref = this.manifest.kinds[`${kind}.v0`]?.ref as number | undefined;
    if (n < 2 || !ref) return null;
    const near = out.alike(kind, x, z);
    let h = (Math.imul(Math.round(x * 10), 73856093) ^ Math.imul(Math.round(z * 10), 19349663)) >>> 0;
    let best: { key: string; scale: number } | null = null, least = Infinity;
    for (let k = 0; k < n; k++) {
      h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
      const key = `${kind}.v${k}`, own = this.manifest.kinds[key]?.height as number | undefined;
      if (!own) continue;
      const r = (scale * ref) / own, off = Math.abs(Math.log(r));
      const cost = Math.max(0, off - 0.223) * 20 + Math.max(0, off - 0.08) * 3 + (near.has(key) ? 1.2 : 0) + ((h ^ (h >>> 13)) >>> 0) / 4294967296;
      if (cost < least) [best, least] = [{ key, scale: Math.min(1.25, Math.max(0.8, r)) }, cost];
    }
    return best;
  }

  /** Bare soil with fallen leaves or needles for a tree in a lawn, turned to the slope. */
  private foot(key: string, t: Placed, out: Neighbours): Placed | null {
    const g = this.heights, c = g?.surfaceAt(t.x, t.z);
    if (!g || (c !== 4 && c !== 5) || !this.manifest.looks?.treefoot) return null;
    const own = (this.manifest.kinds[key].height as number | undefined) ?? 8, tall = own * t.sy;
    const needles = /cypress|pine|redwood/.test(key);
    const look = needles ? `treefoot.v${(Math.round(t.x * 7) & 1) * 4 + 2}` : this.look("treefoot", t.x, t.z, out);
    if (!look || !(look in this.manifest.kinds)) return null;
    const n = { x: 0, y: 1, z: 0 }, h = (Math.abs(Math.sin(t.x * 12.9898 + t.z * 78.233)) * 43758.5453) % 6.283;
    g.normalTo(t.x, t.z, n, 1);
    const cy = Math.cos(h), sy = Math.sin(h), side = n.x * cy - n.z * sy, front = n.x * sy + n.z * cy;
    return this.make(look, t.x, t.y - 0.025, t.z, h, Math.min(1.7, Math.max(0.6, 0.5 + tall / 16)), Math.atan2(front, n.y), -Math.asin(side), -1, null);
  }

  /** What is known about a key, worked out when the first thing of it is placed. */
  private sort(key: string): Sort {
    const have = this.sorts.get(key);
    if (have) return have;
    const entry = this.manifest.kinds[key], [, range] = RANGE.find(([re]) => re.test(key.replace(/(\.v\d+)+$/, "")))!, { size } = entry, long = Math.max(size[0], size[2]);
    const box = /^(bus_shelter|signal_cab|cable_car)/.test(key);
    const s: Sort = {
      key, entry, plain: null!, kind: null, state: "open", range, high: entry.max[1], half: 0.5 * long, side: 0.6 * long,
      solid: key.startsWith("parked_car") ? 3 : box ? 2 : /^(tree_|palm_|lamp_|signal_(pole|post)|muni_pole|utility_pole|hydrant|mailbox)/.test(key) ? 1 : 0 };
    this.sorts.set(key, s);
    const c = this.common(key);
    s.plain = c === key ? s : this.sort(c);
    return s;
  }

  /** The look that stands for all of them in the distance. */
  private common(key: string): string {
    const e = this.manifest.kinds[key], own = e?.own || e?.lods.some((l) => l.slots.some((q) => /^(paint_|car_cover)/.test(q))); // a company's van keeps its colours, a covered car its cover
    const c = SHARES.test(key) && !own ? key.replace(/(\.v\d+)\.v\d+$/, "$1.v0") : key;
    return c in this.manifest.kinds ? c : key;
  }

  private make(key: string, x: number, y: number, z: number, h: number, s: number, pitch: number, roll: number, tint: number, glow: Float32Array | null): Placed {
    // Babylon: rotation = (pitch, heading, roll) as yaw-pitch-roll, row vectors
    const cy = Math.cos(h), sy = Math.sin(h), cp = Math.cos(pitch), sp = Math.sin(pitch), cr = Math.cos(roll), sr = Math.sin(roll);
    const m = new Float32Array([
      s * (cr * cy + sr * sp * sy), s * sr * cp, s * (-cr * sy + sr * sp * cy), 0,
      s * (-sr * cy + cr * sp * sy), s * cr * cp, s * (sr * sy + cr * sp * cy), 0,
      s * cp * sy, s * -sp, s * cp * cy, 0,
      x, y, z, 1,
    ]);
    const c = tint < 0 ? 0xffffff : tint;
    return { key, sort: this.sort(key), m, x, y, z, s, sy: s, tint, r: Math.pow(((c >> 16) & 255) / 255, 2.2), g: Math.pow(((c >> 8) & 255) / 255, 2.2), b: Math.pow((c & 255) / 255, 2.2), glow, far: this.far.thing(key, m) };
  }

  private ensure(s: Sort): void {
    if (s.state !== "open") return;
    // everything in the same file comes along, so that it's fetched once
    const glb = s.entry.glb;
    const all = Object.keys(this.manifest.kinds).filter((n) => this.manifest.kinds[n].glb === glb).map((n) => this.sort(n));
    for (const q of all) q.state = "waiting";
    this.loads++;
    track("props", loadProps(this.scene, "assets/props/", this.manifest, all.map((q) => q.key), "far", (n) => this.shades(n)))
      .then((map) => {
        for (const q of all) {
          q.kind = this.prepare(q, map.get(q.key)!);
          q.state = "there";
          this.kinds.set(q.key, q.kind);
        }
      })
      .catch((e) => {
        console.error(`props ${glb}:`, e);
        for (const q of all) q.state = "missing";
      })
      .finally(() => {
        this.loads--;
        this.dirty = true;
      });
  }

  /** The meshes a kind needs for its shadow alone. Cars: a finer and a coarse one, for all looks of a body together; trees: a light one. */
  private shades(key: string): ShadeWish[] {
    const e = this.manifest.kinds[key], top = e.lods.length - 1, whole = (l: number, shrink: number): ShadeWish => ({ name: `shade ${key}.l${l}`, parts: [{ node: e.lods[l].node }], shrink });
    if (!this.shadows) return [];
    if (CARS.test(key)) return top > 1 && this.common(key) === key ? [whole(top - 1, top > 2 ? 0.01 : 0), whole(top, 0.03)] : [];
    return e.far && e.near ? [{ name: `shade ${key}`, tree: e.lods[1].node }] : [];
  }

  private prepare(sort: Sort, prop: Prop): Kind {
    const { key, entry } = sort, [, range, near] = RANGE.find(([re]) => re.test(key.replace(/(\.v\d+)+$/, "")))!;
    const wishes = this.shades(key), shade = prop.shade.filter((m) => !!m);
    const own = wishes.length ? shade.length === wishes.length : !!this.shadows && CARS.test(key) && prop.lods.length > 2; // its other forms then throw none
    const top = prop.lods.length - 1, [coarse, rough] = steps(key, top + 1), [n0, n1] = TREE_LODS.near, [f0, f1] = entry.far && entry.near ? TREE_LODS.far(entry.height as number) : [0, 0];
    const k: Kind = {
      key, sort, prop, range, near, lods: [], shade: [], own, coarse: near * coarse, rough: near * rough, tree: entry.far !== undefined && entry.near !== undefined ? { n0, n1, f0, f1 } : null,
      close: entry.near ? "no" : "yes", fine: /^parked_car/.test(key) && prop.lods.length > 1 ? 1 : 0, used: 0 };
    k.lods = prop.lods.map((meshes, l) => this.form(k, meshes, l));
    k.shade = shade.map((mesh, i) => this.form(k, [mesh], i, true));
    this.bands(k);
    return k;
  }

  /** Trees: from where to where each form shows. While LOD0 is on its way, LOD1 stands in for it. */
  private bands(k: Kind): void {
    if (!k.tree) return;
    const { n0, n1, f0, f1 } = k.tree;
    for (const b of k.lods[0].parts) setBand(b.mesh, -2, -1, n0, n1);
    for (const b of k.lods[1].parts) k.close === "yes" ? setBand(b.mesh, n0, n1, f0, f1) : setBand(b.mesh, -2, -1, f0, f1);
  }

  private form(k: Kind, meshes: Mesh[], l: number, shade = false): Form {
    const { size } = k.prop.entry, parts = meshes.map((m) => this.part(k, m, l, shade));
    const f: Form = {
      kind: k, l, shade, parts, glows: parts.some((p) => p.glow), signs: parts.some((p) => p.sign), paints: parts.some((p) => p.color),
      who: new Array<Placed | null>(16).fill(null), matrix: new Float32Array(16 * 16), buffer: null, round: -1, n: 0, seen: 0, fine: 0, from: 0, to: -1, on: false,
      wide: Math.max(size[0], size[2]) * 0.75, tall: size[1] + 1, x0: 0, y0: 0, z0: 0, x1: 0, y1: 0, z1: 0, box: new BoundingInfo(Vector3.Zero(), Vector3.Zero()) };
    for (const p of parts) {
      p.mesh.doNotSyncBoundingInfo = true;
      p.mesh.setBoundingInfo(f.box);
      if (!shade) p.mesh.isInFrustum = () => f.seen > 0;
    }
    return f;
  }

  private part(k: Kind, mesh: Mesh, l: number, shade: boolean): Part {
    const store = (mesh as unknown as { _thinInstanceDataStorage: Part["store"] })._thinInstanceDataStorage;
    if (shade) {
      this.shadows!.addShadowCaster(mesh, false);
      return { mesh, slot: "shade", store, glow: null, glowAt: 0, color: null, sign: null, layers: [] };
    }
    const { key } = k, mat = mesh.material as PBRMaterial | null;
    const slot = (mat?.name ?? "").replace(/\.\d+$/, "");
    const glows = slot in SLOTS;
    if (mat && glows && !mat.pluginManager?.getPlugin("InstanceGlow")) {
      mat.emissiveColor = Color3.Black();
      mat.emissiveTexture = null;
      new InstanceGlowPlugin(mat, SLOTS[slot], () => this.env.night);
    }
    const face = slot === "blade_face" || slot === "blade_text";
    if (mat && face && !mat.pluginManager?.getPlugin("SfBlade")) new BladePlugin(mat, this.names);
    if (mat) {
      mat.maxSimultaneousLights = 4;
      mat.zOffset = 0;
    }
    if (mat && /^(tree|palm)_/.test(key)) { // vertex colours are wind and shade data here
      const d = this.manifest.materials?.[slot] as { translucency?: { k: number }; tone?: number[] } | undefined;
      setupTree(mesh, true, d?.translucency, d?.tone);
    }
    mesh.isPickable = false;
    mesh.receiveShadows = true;
    mesh.alwaysSelectAsActiveMesh = true;
    if (l <= 1 && !glows && !k.own) {
      this.shadows?.addShadowCaster(mesh, false); // `finish` says into which maps
      if (/^tree_(bits|stake)/.test(slot)) this.shadows?.removeShadowCaster(mesh, false); // too small to tell
    }
    return { mesh, slot, store, glow: glows ? new Float32Array(16) : null, glowAt: GLOW_INDEX[slot] ?? 0, color: slot === "paint" ? new Float32Array(16 * 4) : null, sign: face ? new Float32Array(16 * 4) : null, layers: [] };
  }

  /** Fetches the close-up model of a kind that keeps it in a file of its own. */
  private approach(k: Kind): void {
    k.close = "loading";
    this.loads++;
    track("props", loadProps(this.scene, "assets/props/", this.manifest, [k.key], "near"))
      .then((map) => {
        k.lods[0] = this.form(k, map.get(k.key)!.lods[0], 0);
        k.close = "yes";
        this.close.push(k);
        this.bands(k);
      })
      .catch((e) => console.error(`props ${k.key} (near):`, e)) // stays "loading": not asked for again
      .finally(() => {
        this.loads--;
        this.dirty = true;
      });
  }
  /** kinds whose close-up model is here */
  private readonly close: Kind[] = [];

  /** Throws away close-up models nobody has been near for a while. */
  private leave(now: number): void {
    for (let i = this.close.length - 1; i >= 0; i--) {
      const k = this.close[i];
      if (now - k.used < 20000) continue;
      for (const b of k.lods[0].parts) {
        this.shadows?.removeShadowCaster(b.mesh, false);
        b.mesh.dispose(false, false);
      }
      k.lods[0] = this.form(k, [], 0);
      k.close = "no";
      this.bands(k);
      this.close.splice(i, 1);
    }
  }

  /** Placing the things of a tile takes tens of milliseconds, so it's done in turns of two, all tiles together; at once while the loading screen is there. */
  private spent = 0;
  private frame: Promise<void> | null = null;
  private async turn(t0: number): Promise<number> {
    this.spent += performance.now() - t0;
    this.frame ??= new Promise((r) => requestAnimationFrame(() => { this.spent = 0; this.frame = null; r(); }));
    while (this.spent > (TilePool.room > 50 ? 40 : 2) && !document.hidden) await (this.frame ?? Promise.resolve());
    return performance.now();
  }

  private async loadTile(i: number, j: number): Promise<void> {
    const id = at(i, j);
    this.tiles.set(id, "loading");
    this.loads++;
    const out = new Neighbours();
    let tile: Tile = { cells: [], range: 0, box: span() };
    try {
      const r = await fetch(`data/props/${i}_${j}.json`);
      if (r.ok && r.headers.get("content-type")?.includes("json")) {
        const rows = (await r.json()) as Rows;
        let t0 = await this.turn(performance.now()), k = 0;
        for (const [kind, list] of Object.entries(rows)) {
          const tall = /^(tree|palm)_/.test(kind), car = /^(parked_car|scooter|cable_)/.test(kind), lamp = kind.startsWith("lamp_");
          for (const q of list) {
            if (++k % 8 === 0 && performance.now() - t0 > 1) t0 = await this.turn(t0);
            const n = q as number[];
            const wx = n[0] + i * TILE, wz = n[2] + j * TILE;
            // looks of one variant (a car body, a post) go before looks of the whole kind
            const tree = tall ? this.tree(kind, wx, wz, n[4], out) : null;
            const key = tree?.key ?? this.look(`${kind}.v${n[5] ?? 0}`, wx, wz, out) ?? this.look(kind, wx, wz, out) ?? this.resolve(kind, n[5] ?? 0);
            if (!key) continue;
            // the list has trees in lawns and yards at the height of the road; the ground there lies a kerb higher
            const top = tall && this.heights ? this.heights.walkAt(wx, wz) - n[1] : 0;
            const p = this.make(key, wx, n[1] + (top > 0 && top < 0.4 ? top : 0), wz, n[3], tree?.scale ?? n[4], car ? (n[7] ?? 0) : 0, car ? (n[8] ?? 0) : 0, car ? (kind === "parked_car" ? paintFor(key, n[6], wx, wz, out.cars(wx, wz)) : n[6]) : -1, lamp ? this.lampGlow : null);
            if (kind === "street_blade") {
              p.text = [String(q[6] ?? ""), Number(q[7] ?? 0), n[5] === 1];
              const long = BladeText.length(p.text[0], p.text[2]);
              for (let a = 0; a < 3; a++) p.m[a] *= long; // the model is 1 m long
              p.s *= long;
            }
            out.add(p);
            const foot = tall ? this.foot(key, p, out) : null;
            if (foot) out.add(foot);
          }
        }
        t0 = await this.turn(t0);
        tile = this.cells(out.all, i, j);
        await this.turn(t0);
      }
    } catch (e) {
      console.error(`props tile ${i}_${j}:`, e);
    }
    this.loads--;
    if (this.tiles.get(id) !== "loading") return; // it has been left behind meanwhile
    this.tiles.set(id, tile);
    this.dirty = true;
  }

  /** Sorts things into cells, and in there by how far they are drawn, the farthest first. */
  private cells(all: Placed[], i: number, j: number): Tile {
    const cells = new Map<number, Map<number, Placed[]>>(), n = TILE / CELL;
    for (const p of all) {
      const id = Math.min(n - 1, Math.max(0, Math.floor((p.x - i * TILE) / CELL))) + n * Math.min(n - 1, Math.max(0, Math.floor((p.z - j * TILE) / CELL)));
      const c = cells.get(id) ?? cells.set(id, new Map()).get(id)!;
      (c.get(p.sort.range) ?? c.set(p.sort.range, []).get(p.sort.range)!).push(p);
    }
    const tile: Tile = { cells: [], range: 0, box: span() };
    /** The circle has to hold the places alone, the box all that stands there. */
    const close = (b: Box, at: { x: number; z: number; r: number }[]) => {
      let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9;
      for (const p of at) { x0 = Math.min(x0, p.x - p.r); x1 = Math.max(x1, p.x + p.r); z0 = Math.min(z0, p.z - p.r); z1 = Math.max(z1, p.z + p.r); }
      b.cx = (x0 + x1) / 2;
      b.cz = (z0 + z1) / 2;
      for (const p of at) b.r = Math.max(b.r, Math.hypot(p.x - b.cx, p.z - b.cz) + p.r);
      b.r += 0.01;
    };
    const round = (b: Box) => ({ x: b.cx, z: b.cz, r: b.r });
    for (const c of cells.values()) {
      const cell: Cell = { groups: [], range: 0, wait: true, high: 0, box: span() };
      for (const [range, things] of [...c].sort((a, b) => b[0] - a[0])) {
        const g: Group = { range, high: 0, side: 0, wait: true, sorts: [...new Set(things.flatMap((p) => [p.sort, p.sort.plain]))], things, box: span() };
        for (const p of things) {
          const half = Math.max(p.sort.half, p.sort.plain.half) * p.sy, high = Math.max(p.sort.high, p.sort.plain.high) * p.sy;
          g.high = Math.max(g.high, high);
          g.side = Math.max(g.side, Math.max(p.sort.side, p.sort.plain.side) * p.s);
          widen(g.box, p.x - half, p.y, p.z - half, p.x + half, p.y + high, p.z + half);
        }
        close(g.box, things.map((p) => ({ x: p.x, z: p.z, r: 0 })));
        const b = g.box;
        widen(cell.box, b.x0, b.y0, b.z0, b.x1, b.y1, b.z1);
        cell.range = Math.max(cell.range, range);
        cell.high = Math.max(cell.high, g.high);
        cell.groups.push(g);
      }
      close(cell.box, cell.groups.map((g) => round(g.box)));
      const b = cell.box;
      widen(tile.box, b.x0, b.y0, b.z0, b.x1, b.y1, b.z1);
      tile.range = Math.max(tile.range, cell.range);
      tile.cells.push(cell);
    }
    if (tile.cells.length) close(tile.box, tile.cells.map((c) => round(c.box)));
    return tile;
  }

  /** Shared by every street lamp. */
  readonly lampGlow = new Float32Array([0]);
  /** Call when a glow value changed. */
  touch(): void {
    this.lamps = true;
  }

  /** Asks for the tiles in reach and forgets those far behind. */
  private around(x: number, z: number): void {
    this.tx = x; this.tz = z;
    const ti = Math.floor(x / TILE), tj = Math.floor(z / TILE), R = Math.ceil(this.radius / TILE);
    const away = (i: number, j: number) => Math.hypot(Math.max(0, Math.abs(x - (i + 0.5) * TILE) - TILE / 2), Math.max(0, Math.abs(z - (j + 0.5) * TILE) - TILE / 2));
    for (let j = tj - R; j <= tj + R; j++)
      for (let i = ti - R; i <= ti + R; i++) if (inside(i, j) && !this.tiles.has(at(i, j)) && away(i, j) < this.radius) void this.loadTile(i, j);
    for (const [id, t] of this.tiles) if (t !== "loading" && away((id & 255) - 128, (id >> 8) - 128) > KEEP) this.tiles.delete(id);
  }

  update(x: number, y: number, z: number, yaw: number, fov: number): void {
    // the usual breeze from the ocean, west to east
    wind.x = 0.09; wind.z = 0.03; wind.flutter = 0.022; wind.time = performance.now() / 1000; wind.motion = true;
    const lamp = Math.round(Math.min(1, Math.max(0, (this.env.night - 0.25) * 4)) * 20) / 20;
    if (lamp !== this.lampGlow[0]) {
      this.lampGlow[0] = lamp;
      this.lamps = true;
    }
    const mx = x - this.lx, mz = z - this.lz, moved = Math.sqrt(mx * mx + mz * mz);
    let turn = Math.abs(yaw - this.lyaw) % (2 * Math.PI);
    if (turn > Math.PI) turn = 2 * Math.PI - turn;
    const v = this.scene.activeCamera?.getViewMatrix().m, pitch = v ? Math.asin(Math.min(1, Math.abs(v[6]))) : 0;
    const sure = this.blind && !!view.horizon?.known; // the look around comes from a worker, some pictures after a jump
    if ((!(this.dirty || sure) || view.speed > 16) && moved < Math.max(3, view.speed * 0.12) && turn < 0.12 && Math.abs(pitch - this.lpitch) < 0.1) {
      if (this.lamps) this.shine();
      return;
    }
    if (Math.abs(x - this.tx) + Math.abs(z - this.tz) > 8) this.around(x, z);
    // behind the loading screen every tile and model that arrives would start another round, and nobody sees any of them
    if (TilePool.room > 100 && this.loads && performance.now() - this.now < 1000) return;
    this.lx = x; this.lz = z; this.lyaw = yaw; this.lpitch = pitch;
    this.dirty = false;
    this.lamps = false;
    this.fill(x, y, z, yaw, fov);
  }

  /** One more instance for every mesh of a form. */
  private add(f: Form, p: Placed): void {
    if (f.round !== this.round) {
      f.round = this.round;
      f.n = f.seen = f.fine = 0;
      f.from = 1e9; f.to = -1;
      f.x0 = f.y0 = f.z0 = 1e9; f.x1 = f.y1 = f.z1 = -1e9;
      this.live.push(f);
    }
    const n = f.n++, w = f.wide * p.s, { x, y, z } = p;
    if (x - w < f.x0) f.x0 = x - w;
    if (x + w > f.x1) f.x1 = x + w;
    if (z - w < f.z0) f.z0 = z - w;
    if (z + w > f.z1) f.z1 = z + w;
    if (y < f.y0) f.y0 = y;
    const t = y + f.tall * p.s;
    if (t > f.y1) f.y1 = t;
    if (f.who[n] === p) return;
    if (n >= f.who.length) this.grow(f);
    f.who[n] = p;
    f.matrix.set(p.m, n * 16);
    if (n < f.from) f.from = n;
    f.to = n;
    if (f.paints)
      for (const { color: c } of f.parts) if (c) { const o = n * 4; c[o] = p.r; c[o + 1] = p.g; c[o + 2] = p.b; c[o + 3] = 1; }
  }

  private readonly asideForm: Form[] = [];
  private readonly asideThing: Placed[] = [];
  private readonly coarseForm: Form[] = [];
  private readonly coarseThing: Placed[] = [];

  private fill(x: number, y: number, z: number, yaw: number, fov: number): void {
    const last = this.live, now = performance.now(), horizon = view.off ? null : view.horizon;
    this.live = [];
    this.round++;
    this.blind = !horizon?.known;
    this.now = now;
    this.asideForm.length = this.asideThing.length = this.coarseForm.length = this.coarseThing.length = 0;
    const fx = (this.fx = Math.sin(yaw)), fz = (this.fz = Math.cos(yaw));
    // half the horizontal angle of a 2:1 view, plus room for turning between rebuilds
    const cut = (this.cut = Math.cos(Math.min(1.5, Math.atan(Math.tan(fov / 2) * 2.2) + 0.2))), cutSin = Math.sqrt(1 - cut * cut);
    this.far.begin();
    this.count = 0;
    // how far to the side the picture reaches, wider when looking up or down; the same room for turning
    const engine = this.scene.getEngine(), tv = Math.tan(fov / 2), down = Math.cos(this.lpitch + 0.1) - Math.sin(this.lpitch + 0.1) * tv;
    const half = down < 0.15 ? 4 : Math.atan((tv * engine.getRenderWidth()) / engine.getRenderHeight() / down) + 0.2;
    const hc = (this.halfCos = Math.cos(half)), hs = (this.halfSin = Math.sin(half));
    /** Is a circle on the ground wholly behind the viewer, beyond the reach of shadows? */
    const behind = (b: Box, dx: number, dz: number): boolean => {
      const along = dx * fx + dz * fz, side = Math.abs(dx * fz - dz * fx);
      return along * cut + side * cutSin <= 0 || side * cut - along * cutSin > b.r;
    };
    const tile = (t: Tile): void => {
      let dx = t.box.cx - x, dz = t.box.cz - z, away = Math.sqrt(dx * dx + dz * dz) - t.box.r;
      if (away > Math.max(400, t.range) || (away > 70 && behind(t.box, dx, dz))) return;
      for (let i = 0; i < t.cells.length; i++) {
        const c = t.cells[i], b = c.box;
        dx = b.cx - x; dz = b.cz - z;
        away = Math.sqrt(dx * dx + dz * dz) - b.r;
        if (away > (c.wait && c.range < 400 ? 400 : c.range) || (away > 70 && behind(b, dx, dz))) continue;
        if (c.wait) this.want(c, x, y, z);
        if (horizon && (away > 120 || (away > 25 && c.high < 3)) && horizon.hides(b.x0, b.y0, b.z0, b.x1, b.y1, b.z1, 3.5)) continue;
        for (let k = 0; k < c.groups.length; k++) {
          const g = c.groups[k], q = g.box;
          dx = q.cx - x; dz = q.cz - z;
          away = Math.sqrt(dx * dx + dz * dz) - q.r;
          if (away > (g.wait && g.range < 400 ? 400 : g.range)) continue;
          // a cell's low things often hide where its trees don't
          if (horizon && g.things.length > 2 && g.high < c.high * 0.7 && (away > 120 || (away > 25 && g.high < 3)) && horizon.hides(q.x0, q.y0, q.z0, q.x1, q.y1, q.z1, 3.5)) continue;
          let all = half > 3;
          let none = false;
          if (!all) {
            const along = dx * fx + dz * fz, side = Math.abs(dx * fz - dz * fx), out = side * hc - along * hs;
            all = out < -q.r;
            none = !all && away > g.side + 4 && out > q.r + g.side;
          }
          this.group(g.things, x, y, z, horizon, all, none);
        }
      }
    };
    for (const t of this.tiles.values()) if (t !== "loading") tile(t);
    for (const [id, f] of this.fixed) {
      f.tile ??= this.cells(f.all, (id & 255) - 128, (id >> 8) - 128);
      tile(f.tile);
    }
    this.far.end();
    const live = this.live;
    for (let i = 0; i < live.length; i++) live[i].seen = live[i].n;
    for (let i = 0; i < this.asideForm.length; i++) this.add(this.asideForm[i], this.asideThing[i]);
    for (let i = 0; i < live.length; i++) live[i].fine = live[i].n;
    for (let i = 0; i < this.coarseForm.length; i++) this.add(this.coarseForm[i], this.coarseThing[i]);
    this.odd = [];
    this.lit = [];
    this.pass = 0;
    for (let i = 0; i < live.length; i++) this.finish(live[i]);
    for (let i = 0; i < last.length; i++) {
      const f = last[i];
      if (f.round === this.round) continue;
      f.on = false;
      for (const p of f.parts) p.mesh.setEnabled(false);
    }
    this.names.flush();
    this.leave(now); // after the round, or everything is thrown away and fetched again whenever somebody has stood still
  }
  /** The viewer's direction, the angles that count, and the time, for `group`. */
  private fx = 0;
  private fz = 1;
  private cut = 0;
  private halfCos = 0;
  private halfSin = 0;
  private now = -1e9;

  /** Asks for the kinds of a cell that aren't here yet, also where houses hide it: others of them may stand in sight farther away. */
  private want(c: Cell, x: number, y: number, z: number): void {
    c.wait = false;
    for (const g of c.groups) {
      if (!g.wait) continue;
      if (!(g.wait = g.sorts.some((s) => s.state === "open" || s.state === "waiting"))) continue;
      c.wait = true;
      if (!g.sorts.some((s) => s.plain.state === "open")) continue;
      for (const p of g.things) {
        if (p.sort.plain.state !== "open") continue;
        const dx = p.x - x, dz = p.z - z, dy = p.y - y, d = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (d < 400 && (d < 70 || dx * this.fx + dz * this.fz > this.cut * d)) this.ensure(p.sort.plain);
      }
    }
  }

  /** The things of a cell that may be seen or throw a shadow that is. `all`, `none`: whether the picture holds them, where that is known for the whole group. */
  private group(things: Placed[], x: number, y: number, z: number, horizon: typeof view.horizon, all: boolean, none: boolean): void {
    const { fx, fz, cut, halfCos: hc, halfSin: hs } = this;
    for (let i = 0; i < things.length; i++) {
      const p = things[i], dx = p.x - x, dz = p.z - z, dy = p.y - y, flat2 = dx * dx + dz * dz, d = Math.sqrt(flat2 + dy * dy);
      const sort = d > SHARED ? p.sort.plain : p.sort, k = sort.kind;
      if (d > (k ? k.range : 400)) continue; // what isn't here yet is asked for within 400 m
      const along = dx * fx + dz * fz;
      if (d > 70 && along < cut * d) continue; // behind the camera, beyond the reach of its shadow
      if (!k) { this.ensure(sort); continue; }
      if (d > 25 && horizon) {
        // Behind houses or a hill. What is tall may still throw its shadow around the corner, unless it's far away.
        const h = sort.high * p.sy;
        if (h < 3 || d > 120) {
          const r = sort.half * p.sy;
          if (horizon.hides(p.x - r, p.y, p.z - r, p.x + r, p.y + h, p.z + r, 3.5)) continue;
        }
      }
      let seen = all;
      if (!all && !none) {
        const wide = sort.side * p.s, side = Math.abs(dx * fz - dz * fx), out = side * hc - along * hs;
        seen = out < 0 || (out < wide && along * hc + side * hs > 0) || flat2 < (wide + 4) * (wide + 4);
      }
      this.place(k, p, d, seen);
    }
  }

  private place(k: Kind, p: Placed, d: number, seen: boolean): void {
    const top = k.lods.length - 1, { own, tree, lods } = k;
    // things out of the picture only matter for their shadow; LOD2 has none, and LOD0 only where the finest map wants it
    if (own && !tree && d < SHADE_FAR) {
      const c = k.sort.plain, s = c.kind?.shade;
      if (!s) this.ensure(c);
      else if (s.length) {
        if (d < SHADE) d < 25 ? this.aside(s[0], p) : this.coarse(s[0], p);
        this.coarse(s[1], p);
      }
    }
    let l = d < k.near || top === 0 ? 0 : d < k.coarse || top === 1 ? 1 : d < k.rough || top === 2 ? 2 : 3;
    if (k.prop.entry.near && d < k.near * (k.fine ? 1.9 : 1.6)) {
      k.used = this.now;
      if (k.close === "no" && view.speed < 20) this.approach(k);
      if (l === 0 && k.close !== "yes") l = 1;
    }
    this.count++;
    if (!tree) {
      if (seen) this.add(lods[l], p);
      else if (!own && l < 2 && (l === 1 || k.fine === 0 || top === 0)) this.aside(lods[l], p);
      if (l === 0 && top > 0 && !own) k.fine === 0 ? this.coarse(lods[1], p) : this.aside(lods[1], p); // the shadow comes from LOD1: where LOD0 has its own in the finest map, only in the coarser ones
      return;
    }
    // trees: two forms round each limit, they dissolve into one another (trees.ts)
    const { n0, n1, f0, f1 } = tree, { slack } = TREE_LODS, close = k.close === "yes";
    if (close && d < n1 + slack) seen ? this.add(lods[0], p) : !own && k.fine === 0 && this.aside(lods[0], p);
    if ((!close || d > n0 - slack) && d < f1 + slack) seen ? this.add(lods[1], p) : !own && this.aside(lods[1], p);
    else if (d < f1 && !own) this.coarse(lods[1], p);
    if (own && d < f1 + slack) d < TREE_SHADE ? this.aside(k.shade[0], p) : this.coarse(k.shade[0], p);
    if (p.far && d > f0 - slack) this.far.put(p.far);
  }

  private aside(f: Form, p: Placed): void { this.asideForm.push(f); this.asideThing.push(p); }
  private coarse(f: Form, p: Placed): void { this.coarseForm.push(f); this.coarseThing.push(p); }

  /** After a round: sends what changed, says which shadow maps a form belongs to, where it stands and how often it's drawn. */
  private finish(f: Form): void {
    const { parts, n, l, kind: k } = f;
    if (!parts.length) return;
    if (!f.buffer) this.send(f);
    else if (f.to >= f.from) {
      f.buffer.updateDirectly(f.matrix.subarray(f.from * 16, (f.to + 1) * 16), f.from * 16);
      if (f.paints) for (const p of parts) if (p.color) p.mesh.thinInstancePartialBufferUpdate("color", p.color.subarray(f.from * 4, (f.to + 1) * 4), f.from * 4);
    }
    const b = f.box.boundingBox;
    if (b.minimum.x !== f.x0 || b.maximum.x !== f.x1 || b.minimum.z !== f.z0 || b.maximum.z !== f.z1 || b.minimum.y !== f.y0 - 1 || b.maximum.y !== f.y1) f.box.reConstruct(LO.set(f.x0, f.y0 - 1, f.z0), HI.set(f.x1, f.y1, f.z1));
    if (f.signs) this.sign(f);
    if (f.glows) { this.lit.push(f); this.glow(f); }
    const seen = f.seen || n, first = f.fine || n, one = k.lods.length === 1;
    if (seen !== n || first !== n) this.odd.push(f);
    // Three maps to about 240 m. Beyond that a texel is over a metre wide: only trees count there, and far ones have FarTrees for it.
    const a = f.shade ? l === 0 && f.fine > 0 : l === 0 ? k.fine === 0 : f.fine > 0, m1 = f.shade ? l === 0 : l > 0 || one, m2 = f.shade ? l > 0 || k.shade.length === 1 : m1, m3 = !f.shade && l > 0 && TREES.test(k.key) && !k.tree;
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i], q = p.layers;
      p.store.instancesCount = seen;
      if (q[0] !== a || q[1] !== m1 || q[2] !== m2 || q[3] !== m3) casterLayers.set(p.mesh, (p.layers = [a, m1, m2, m3]));
      if (!f.shade) p.mesh.alwaysSelectAsActiveMesh = f.seen > 0;
      if (!f.on) p.mesh.setEnabled(true);
    }
    f.on = true;
  }

  /** New buffers on the graphics card, the first time and whenever a form has grown: one for the places, shared by its meshes. */
  private send(f: Form): void {
    const old = f.buffer, b = (f.buffer = new Buffer(this.scene.getEngine(), f.matrix, true, 16, false, true)), rows: VertexBuffer[] = [];
    for (let i = 0; i < 4; i++) rows.push(b.createVertexBuffer(`world${i}`, i * 4, 4));
    for (const { mesh, store, color, glow, sign } of f.parts) {
      store.matrixBuffer = b;
      store.matrixData = f.matrix;
      store.matrixBufferSize = f.matrix.length;
      for (const r of rows) mesh.setVerticesBuffer(r, false);
      if (color) mesh.thinInstanceSetBuffer("color", color, 4, false);
      if (glow) mesh.thinInstanceSetBuffer("glow", glow, 1, false);
      if (sign) mesh.thinInstanceSetBuffer("sign", sign, 4, false);
      if (!old) (mesh as unknown as { _markSubMeshesAsAttributesDirty(): void })._markSubMeshesAsAttributesDirty(); // see traffic.ts
    }
    old?.dispose();
  }

  /** Street names: every one in sight is asked for in every round, or its place in the picture goes to another. */
  private sign(f: Form): void {
    for (const { mesh, sign: s } of f.parts) {
      if (!s) continue;
      let changed = false;
      for (let i = 0; i < f.n; i++) {
        const t = f.who[i]!.text, o = i * 4;
        if (!t) continue;
        const a = s[o], b = s[o + 1];
        this.names.rect(t[0], t[1], t[2], s, o);
        if (s[o] !== a || s[o + 1] !== b) changed = true;
      }
      if (changed) mesh.thinInstancePartialBufferUpdate("sign", s.subarray(0, f.n * 4), 0);
    }
  }

  /** The lamps of a form as they are now. */
  private glow(f: Form): void {
    for (const { mesh, slot, glow: g, glowAt } of f.parts) {
      if (!g) continue;
      const none = slot === "lamp_glow" ? -1 : 0;
      let changed = false;
      for (let i = 0; i < f.n; i++) {
        const w = f.who[i]!.glow, v = w ? w[Math.min(w.length - 1, glowAt)] : none;
        if (g[i] !== v) { g[i] = v; changed = true; }
      }
      if (changed) mesh.thinInstancePartialBufferUpdate("glow", g.subarray(0, f.n), 0);
    }
  }
  private shine(): void {
    this.lamps = false;
    for (const f of this.lit) this.glow(f);
  }

  private grow(f: Form): void {
    const up = (a: Float32Array | null) => { if (!a) return null; const c = new Float32Array(a.length * 2); c.set(a); return c; };
    f.matrix = up(f.matrix)!;
    for (let i = f.who.length; i > 0; i--) f.who.push(null);
    for (const p of f.parts) { p.color = up(p.color); p.glow = up(p.glow); p.sign = up(p.sign); }
    f.buffer?.dispose();
    f.buffer = null;
  }
}

const LO = new Vector3(), HI = new Vector3(), TREES = /^(tree|palm)_/;
/** Tiles stay until not even a tree of theirs can be seen, m. */
const KEEP = RANGE[0][1] + 60;
const at = (i: number, j: number): number => ((j + 128) << 8) | (i + 128);

/** What already stands in a tile that is being filled, so that nobody has to go through all of it for every new thing. */
class Neighbours {
  readonly all: Placed[] = [];
  private readonly looks = new Map<string, Placed[]>();
  private readonly parked = new Map<number, Placed[]>();

  add(p: Placed): void {
    this.all.push(p);
    const f = family(p.key);
    (this.looks.get(f) ?? this.looks.set(f, []).get(f)!).push(p);
    if (!p.key.startsWith("parked_car")) return;
    const c = Math.floor(p.x / 19) + Math.floor(p.z / 19) * 4096;
    (this.parked.get(c) ?? this.parked.set(c, []).get(c)!).push(p);
  }

  /** The looks of a kind that stand within 45 m. */
  alike(kind: string, x: number, z: number): Set<string> {
    const near = new Set<string>();
    for (const p of this.looks.get(kind) ?? []) if (Math.abs(p.x - x) < 45 && Math.abs(p.z - z) < 45) near.add(p.key);
    return near;
  }

  /** Parked cars within 19 m, and a few more. */
  cars(x: number, z: number): Placed[] {
    const out: Placed[] = [], i = Math.floor(x / 19), j = Math.floor(z / 19);
    for (let b = j - 1; b <= j + 1; b++) for (let a = i - 1; a <= i + 1; a++) { const l = this.parked.get(a + b * 4096); if (l) out.push(...l); }
    return out;
  }
}
const NOBODY = new Neighbours();

/** Where each slot finds its value in a `glow` array of a signal head. */
export const GLOW_INDEX: Record<string, number> = { lens_red: 0, lens_yellow: 1, lens_green: 2, ped_hand: 0, ped_walk: 1, ped_count: 2, lamp_glow: 0 };
