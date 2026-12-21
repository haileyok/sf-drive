import "@babylonjs/core/Meshes/thinInstanceMesh";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { ClusteredLightContainer } from "@babylonjs/core/Lights/Clustered/clusteredLightContainer";
import { PointLight } from "@babylonjs/core/Lights/pointLight";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Buffer } from "@babylonjs/core/Buffers/buffer";
import { Material } from "@babylonjs/core/Materials/material";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import { inside, TILE } from "../core/extent";
import type { Heights } from "../core/heights";
import { farFile, type Manifest, type ManifestEntry, loadManifest, loadProps, type Prop, slotMaterial, withFirst } from "../props-dev/loader";
import { paintFor } from "../props-dev/carPaint";
import { track } from "../core/progress";
import { inTurns, turning } from "../core/turns";
import { view } from "../core/view";
import { FarTrees, type FarThing } from "../props-dev/farTrees";
import { Woods } from "../props-dev/woods";
import { Gangs, type Hand, placesOf, type Store, storeOf, type Troop } from "../props-dev/gang";
import type { ShadeWish } from "../props-dev/glb";
import { plainLook } from "../props-dev/plain";
import { near as nearSoft, nextSoft, sharpen, softBusy, softly, toldAnew } from "../props-dev/soft";
import { StreetMirror } from "../props-dev/streetMirror";
import { oneForAll, setupTree, TREE_LODS, wind, withTrees } from "../props-dev/trees";
import { BladePlugin, BladeText } from "./bladeText";
import { InstanceGlowPlugin } from "./instanceGlow";
import { TilePool } from "./tilePool";
import { NIGHT } from "../core/accents";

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
  [/^stadium_mast/, 1400, 60],
  [/^signal_head/, 500, 40],
  [/^parked_car/, 420, 16],
  [/^treefoot/, 130, 25],
  [/^treebed/, 75, 18],
  [/^bus_shelter|^subway|^ad_column|^street_toilet|^flagpole|^parklet|^cable_car/, 420, 45],
  [/^sign$|^street_blade|^sign_post/, 190, 22],
  [/./, 170, 18],
];

/** A file that waits for its turn. `d`: how near something that needs it stands; `first`: so near it has to be there before anybody sees the street. */
interface Order { d: number; first: number; go: () => Promise<void> }
/** Trees whose own forms aren't here yet stand as their far pictures (FarTrees), which is good enough from so far on. */
const FLAT = 45;
/** So far beyond their reach the forms of a tree are fetched, but never from farther than AHEAD, and those behind houses from HIDDEN; what stands farther away only needs its far pictures. */
const EARLY = 45, AHEAD = 230, HIDDEN = 110;
/** The forms of a tree that come while somebody looks spread outwards from the eye in so many seconds. */
const GROW = 1.2;

/** What stands behind somebody waits as if it were so many times as far away. */
const BEHIND = 2.5;

/** What stands in the street but isn't missed for a second: its files, some nine megabytes, are fetched after the first picture (blender/props/bundle.py keeps them apart). */
const LATE = /^(delineator|paystation|news_rack|bollard|lamp_(acorn|dragon|golden_triangle|path_of_gold)|bus_shelter|ad_column|street_toilet|flagpole|stadium_mast|parklet|scooter|cyclist|cable_)/;

/** From here on all looks of a car or a pole share the form of the first: paint and place tell them apart, and every look less is a handful of draws less. */
const SHARED = 70;
const SHARES = /^(parked_car|lamp_|signal_|muni_pole|utility_pole|meter|hydrant|bike_rack|bin|sign\.v0)/;

/** From where on LOD2 and LOD3 stand in, as multiples of `near`. Cars have a middle form (LOD2 of four) of some 3,000 triangles from 45 m on; at 90 m a car is 60 pixels long. */
const steps = (key: string, forms: number): [number, number] => (!/^parked_car/.test(key) ? [5, Infinity] : forms > 3 ? [2.8, 7.4] : [5.75, Infinity]);
/** Shadows of cars come from meshes of their own (shade.ts): the finer one within so many metres, for the two sharpest maps, the coarse one for the third. */
/** candela of the lamps of one end of a cable car, on the scale of accents.ts: about 100 lux on the benches */
const CABIN = 1.2;
const SHADE = 60, SHADE_FAR = 240, CARS = /^parked_car/;
/** A tree so far away may still shade what stands before the viewer: with a low sun its shadow is ten times as long as the tree is tall. */
const TREE_SHADE = 180;
/** From here on trees of a kind that are about as tall and as wide throw the same shadow: every look less is a draw less in each of the maps, whose texels are half a metre wide there. */
const TREE_ALIKE = 90;
/** So far round the viewer the finest map reaches (19 m ahead, more in the corners), with room for driving on until the next round. */
const FINEST = 38;

/** One mesh of a form: a material's worth of triangles. */
interface Part {
  mesh: Mesh;
  slot: string;
  /** where Babylon keeps the number of instances to draw; its own setter checks more than is needed five times a frame */
  store: Store;
  glow: Float32Array | null;
  glowAt: number;
  color: Float32Array | null;
  sign: Float32Array | null;
  hand: Hand;
}
/** All meshes of one LOD of a kind, or one of its shadow meshes: the same things stand in all of them, at the same places. */
interface Form extends Troop {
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
  /** needs new buffers on the graphics card */
  grown: boolean;
  /** the round it was last filled in */
  round: number;
  n: number;
  /** Instances are sorted. The first `seen` stand in the picture, up to `fine` they throw their shadow into the finest map too, all of them into the coarser ones. */
  seen: number;
  fine: number;
  maps: Int32Array;
  /** the places that changed */
  from: number;
  to: number;
  /** the box round all of them, while a round is under way */
  a0: number; b0: number; c0: number; a1: number; b1: number; c1: number;
  /** how far a thing reaches from its place, m */
  wide: number;
  tall: number;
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
  /** the file with its far forms, whether that waits for the first picture (LATE), and from how near on a tree needs it */
  file: string;
  late: boolean;
  ahead: number;
}
interface Kind {
  key: string;
  sort: Sort;
  prop: Prop;
  range: number;
  near: number;
  lods: Form[];
  /** Trees: the outermost leaves of LOD0, a form of their own. They stay on top of LOD1 in the middle distance, so that the crown keeps its edge. */
  fringe: Form | null;
  /** Meshes for its shadow, if it has any of its own. Cars: a finer and a coarse one, all looks of a body use those of the first. Trees: one, for LOD0 and 1. */
  shade: Form[];
  own: boolean;
  /** Trees: the kind whose shadow stands for this one's from TREE_ALIKE on. */
  stand: Kind | null;
  /** where LOD2 and LOD3 begin, m */
  coarse: number;
  rough: number;
  /** a tree: from where to where its forms go over into one another (trees.ts), with the slack */
  tree: { n0: number; n1: number; f0: number; f1: number } | null;
  /** Trees: 0 to 1, how much of LOD1's reach it has taken over from the far pictures since it came, and when that began, s */
  grow: number;
  born: number;
  /** the LOD0 file: not asked for, on its way, there (or no such file) */
  close: "no" | "loading" | "yes";
  /** the same for LOD1, where that has a file of its own: until it is there LOD2 stands in */
  mid: "no" | "loading" | "yes";
  /** how near one of them stands in this round, m; its pictures, and up to where the large ones make a difference */
  at: number;
  pictures: [string, number][];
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

/** The street lamps, which wet paint and chrome show at night as the brightest thing by far. */
const LAMPS = /^(lamp_|signal_mast_lamp)/;
/** Emissive slots and the light they give when fully on (linear, scene units). */
export const SLOTS: Record<string, [number, number, number]> = {
  lens_red: [1.0, 0.035, 0.02], lens_yellow: [1.0, 0.42, 0.02], lens_green: [0.05, 1.0, 0.42],
  ped_hand: [1.0, 0.24, 0.02], ped_walk: [0.9, 0.95, 1.0], ped_count: [1.0, 0.24, 0.02],
  lamp_glow: [1.0, 0.86, 0.68], head_light: [1, 0.87, 0.66], tail_light: [1.0, 0.03, 0.02], // the last two: a cable car's, with a bulb behind its large lens
};

/** Side of a cell, m. */
const CELL = 64;
/** `l` of the form with a tree's outermost leaves: throws no shadow of its own, and is drawn after the crown under it. */
const FRINGE = 9;
/** Props.kerb: the four ways to look for the roadway, and how the edge may move from one metre to the next. */
const AXES = [[0, 1], [1, 0], [0, -1], [-1, 0]], STEPS = [0, 1, -1, 2, -2];
const AT = new Float64Array(16), EDGE = new Float64Array(16);
/** Metres from the trunk that belong to the four numbers of `under` in the list of props. */
const UNDER = [2, 3, 4, 5.5];
/** One look of a tree, as Props.tree() weighs it: height, its logarithm, the kind's usual height, lowest leaves, trunk, pruned for a street or not. */
interface Grown { key: string; own: number; size: number; ref: number; under: number[] | null; wide: number; street: boolean }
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
/** cosine of 15 degrees */
const LEVEL = 0.966;
/** Looks that are broken: so often a spot gets one when its turn comes, whatever stands next to it. By the rule for the others every third post in a row was run over. */
const SELDOM: Record<string, number> = { "delineator.v0.v4": 0.5, "delineator.v0.v5": 0.4 };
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
  /** the forms in use, and those of them with lamps */
  private live: Form[] = [];
  private lit: Form[] = [];
  /** Babylon sees one mesh for each material */
  private readonly gangs: Gangs;
  private round = 0;
  /** some lamp has changed */
  private lamps = false;
  private lpitch = 9;
  /** in the last round nobody could say what houses hide */
  private blind = false;
  private readonly far: FarTrees;
  /** all trees of the city, for those beyond the tiles in reach */
  readonly woods: Woods;
  private readonly looks = new Map<string, Grown[]>();
  private readonly beds: { key: string; size: number; bark: number }[] = [];
  /** what kerb() was asked last */
  private readonly edge: { x: number; z: number; is: { far: number; heading: number } | null } = { x: NaN, z: NaN, is: null };
  radius = 700;
  count = 0;
  /** With it, trees in lawns get a mound of bare soil with leaves round their foot. */
  heights: Heights | null = null;

  constructor(private readonly scene: Scene, private readonly env: Env, private readonly shadows: CascadedShadowGenerator | null) {
    this.names = new BladeText(scene);
    this.far = new FarTrees(scene, "assets/props/", () => this.manifest, shadows);
    this.woods = new Woods(scene, "assets/props/", () => this.manifest);
    this.gangs = new Gangs(scene, shadows);
  }

  /** Four lamps in the grid of the street lamps, for the two cable cars that stand nearest at night: their globes light benches, floor and running boards. */
  lights(grid: ClusteredLightContainer): void {
    for (let i = 0; i < 4; i++) {
      const l = new PointLight(`cabin${i}`, new Vector3(0, -1000, 0), this.scene, true);
      l.diffuse = l.specular = new Color3(1, 0.82, 0.58);
      l.range = 7;
      l.intensity = 0;
      l.isEnabled = () => l.intensity > 0; // see byIntensity in streetLights.ts
      this.cabins.push(l);
      grid.addLight(l);
    }
  }
  private readonly cabins: PointLight[] = [];
  private readonly cable = new Map<string, Placed>();
  private light(): void {
    if (!this.cable.size) return;
    const on = this.lampGlow[0], near = on ? [...this.cable.values()].map((p) => ({ p, d: Math.hypot(p.x - this.lx, p.z - this.lz) })).filter((q) => q.d < 160).sort((a, b) => a.d - b.d) : [];
    this.cabins.forEach((l, i) => {
      const m = near[i >> 1]?.p.m, o = i & 1 ? 1.9 : -1.9;
      l.intensity = m ? CABIN * on : 0;
      if (m) l.position.set(m[4] * 2.15 + m[8] * o + m[12], m[5] * 2.15 + m[9] * o + m[13], m[6] * 2.15 + m[10] * o + m[14]);
    });
  }

  async init(): Promise<void> {
    this.manifest = await track("props", withFirst("assets/props/", withTrees("assets/props/", loadManifest("assets/props/"))));
    softly("assets/props/", this.manifest.soft);
    this.muster();
  }

  /** One gang of each sort of material that the manifest knows, with nothing in it: their programs are made behind the loading screen, also those of kinds that come later. A new
   *  program holds the page for a twentieth of a second. */
  private muster(): void {
    const sorts = new Set<string>(), { kinds, materials } = this.manifest;
    for (const [key, e] of Object.entries(kinds)) for (const [l, { slots }] of e.lods.entries()) for (const slot of slots) {
      const d = materials?.[slot], tree = TREES.test(key);
      if (!d) continue;
      const sort = [d.alpha !== undefined, !!d.mirror, d.coat !== undefined, d.cutoff !== undefined, !!d.twoSided, slot === "lamp_glow" || slot in SLOTS, slot === "lamp_glow", /^blade_/.test(slot) && slot, tree && slot.replace(/_.*/, ""), /^tree(foot|bed)/.test(slot)].join();
      if (sorts.has(sort)) continue;
      sorts.add(sort);
      const mesh = new Mesh(`${key} muster`, this.scene), v = new VertexData();
      v.positions = new Float32Array(9); v.normals = new Float32Array(9); v.uvs = new Float32Array(6); v.colors = new Float32Array(12).fill(1); v.indices = [0, 1, 2];
      v.applyToMesh(mesh);
      mesh.material = slotMaterial(this.scene, "assets/props/", this.manifest, slot)!;
      mesh.sideOrientation = Material.ClockWiseSideOrientation;
      mesh.hasVertexAlpha = true;                                         // as fromWorker() in loader.ts leaves them
      this.part({ key, own: false } as Kind, { l: Math.min(l, 1), shade: false } as Form, mesh);
      mesh.dispose(false, false);
    }
  }

  /** Is all here that is to be seen? Before the first picture (`later`) that is only what stands near, after it everything within reach with its large pictures. */
  get settled(): boolean {
    return this.loads === 0 && !this.dirty && !this.growing.length && !this.job.on && !this.next() && (this.early ? this.gangs.ready() : (!nextSoft() && !softBusy()));
  }

  private readonly orders = new Map<string, Order>();
  private early = true;
  /** The first picture is there: now for the rest. */
  later(): void {
    this.early = false;
    this.dirty = true;
  }
  /** Puts a file on the list, or moves it up. */
  private order(file: string, d: number, first: number, go: () => Promise<void>): void {
    const o = this.orders.get(file);
    if (!o) this.orders.set(file, { d, first, go });
    else if (d < o.d) o.d = d;
  }
  /** The file whose turn it is. */
  private next(): string | null {
    let best: string | null = null, least = 1e9;
    for (const [file, o] of this.orders) if (o.d < least && (!this.early || o.d <= o.first)) [best, least] = [file, o.d];
    return best;
  }
  private flying = 0;
  /** the trees of the whole city are on their way: once what stands near has been fetched */
  private asked = false;
  /** Begins what is next, a few files at a time once somebody looks around, so that what comes into sight doesn't wait behind what is far away. */
  private pump(): void {
    const most = TilePool.room > 50 ? 24 : 3;
    if (!this.early && !this.asked && !((this.orders.get(this.next() ?? "")?.d ?? 1e9) < 200)) { this.asked = true; void this.woods.load(); }
    while (this.flying + softBusy() < most) {
      const file = this.next(), picture = this.early ? null : nextSoft(), o = file ? this.orders.get(file)! : null;
      if (picture && (!o || picture.d < o.d)) { void sharpen(picture); continue; }
      if (!o) return;
      this.orders.delete(file!);
      this.flying++;
      this.loads++;
      void o.go().finally(() => {
        this.flying--;
        this.loads--;
        this.dirty = true;
      });
    }
  }
  /** Work that would hold up a picture, in pieces; at once while there is none. */
  private async pieces(steps: Generator<void, void>): Promise<void> {
    if (turning()) return inTurns(steps);
    while (!steps.next().done);
  }

  /** others who know of something that stands there: the items */
  also: ((x: number, z: number, r: number, out: { x: number; z: number; heading: number; length: number; width: number; v: number }[]) => void) | null = null;

  /** What stands on the ground around x, z, as boxes a car can run into; crown: how far a tree reaches from its trunk. */
  solids(x: number, z: number, r: number, out: { x: number; z: number; heading: number; length: number; width: number; v: number; crown?: number }[]): void {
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
            out.push({ x: p.x, z: p.z, heading: Math.atan2(p.m[8], p.m[10]), length: kind > 1 ? size[2] : 0.34, width: car ? size[0] - 0.25 : kind === 2 ? size[0] : 0.34, v: 0, crown: kind === 1 && Math.min(size[0], size[2]) > 2 ? (size[0] + size[2]) / 4 * Math.hypot(p.m[0], p.m[1], p.m[2]) : 0 });
          }
      }
    };
    for (let j = Math.floor((z - r) / TILE); j <= Math.floor((z + r) / TILE); j++)
      for (let i = Math.floor((x - r) / TILE); i <= Math.floor((x + r) / TILE); i++) { from(this.tiles.get(at(i, j))); from(this.fixed.get(at(i, j))?.tile); }
    this.also?.(x, z, r, out);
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
    const near = out.alike(kind, x, z), { kinds } = this.manifest;
    let key = `${kind}.v0`;
    for (let k = 0; k < 8; k++) {
      h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
      const next = `${kind}.v${((h ^ (h >>> 13)) >>> 0) % n}`, share = kinds[next]?.share ?? 1;
      if (share < 1 && (Math.imul(h, 2654435769) >>> 24) / 256 >= share) continue; // a cab, a car under a sheet: few of them
      if (next in SELDOM && (k || (Math.imul(h, 2654435769) >>> 24) / 256 >= SELDOM[next])) continue;
      key = next;
      if (!near.has(key)) break;
    }
    return key in kinds ? key : null;
  }

  /** A tree of about the wanted height (scale x the kind's reference height). A look is drawn between 0.8 and 1.25 times its own size, so that leaves
   *  and bark keep theirs. The nearest height wins, but not over a look that already stands within 45 m; chance decides between equals.
   *  In paving and beside a roadway: seldom taller than 12 m or thicker than 45 cm (the lists have the height of what the laser met, which may be a house
   *  behind it), no leaf lower than 2.5 m over the ground, and the side that is pruned higher (trees_grow.clear) towards the kerb. */
  private tree(kind: string, x: number, z: number, scale: number, out: Neighbours): { key: string; scale: number; heading?: number } | null {
    const looks = this.grown(kind), ref = looks[0]?.ref ?? 0;
    if (looks.length < 2 || !ref) return null;
    const palm = kind.startsWith("palm"), young = kind === "tree_young", c = palm ? 6 : (this.heights?.surfaceAt(x, z) ?? 6), kerb = c === 6 || c === 8 ? null : this.kerb(x, z, c === 4 || c === 5 ? 4 : 5);
    const paved = !palm && this.paving(x, z) !== 0, street = !palm && !young && (paved || (kerb !== null && kerb.far < 2.6)), high = /eucal|cypress|pine|redwood/.test(kind) ? 14 : 12;
    let want = scale * ref, steep = 0;
    if (paved && want > high) want = high + (want - high) * 0.25;
    if (street) {
      want = Math.max(want, 4.8);
      const s = { x: 0, y: 1, z: 0 };
      this.heights!.normalTo(x, z, s, 2.5);
      steep = Math.min(0.35, Math.hypot(s.x, s.z) / s.y);
    }
    const near = out.alike(kind, x, z), size = Math.log(want);
    let h = (Math.imul(Math.round(x * 10), 73856093) ^ Math.imul(Math.round(z * 10), 19349663)) >>> 0;
    let best: Grown | null = null, scaled = 1, least = Infinity;
    for (let k = 0; k < looks.length; k++) {
      h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
      const e = looks[k], off = Math.abs(size - e.size);
      let cost = (off > 0.223 ? (off - 0.223) * 20 : 0) + (off > 0.08 ? (off - 0.08) * 3 : 0) + ((h ^ (h >>> 13)) >>> 0) / 4294967296;
      if (cost >= least || (near.has(e.key) && (cost += 1.2) >= least)) continue; // what follows only makes it dearer
      let s = Math.min(1.25, Math.max(0.8, want / e.own));
      if (street) {
        if (e.under) {
          let low = 9; // how high the leaves hang at 2, 3, 4 and 5.5 m from the trunk, over ground that rises
          for (let i = 0; i < 4; i++) low = Math.min(low, e.under[i] - steep * UNDER[i]);
          const up = Math.min(1.25, s * Math.min(1.2, Math.max(1, 2.5 / (Math.max(low, 0.1) * s))));
          if (up > s) cost += Math.log(up / s) * 5;
          s = up;
          cost += Math.max(0, 2.5 - low * s) * 8;
        }
        const w = e.wide * s;
        if (paved) cost += Math.max(0, w / 0.45 - 1) * 4 + (w > 0.6 ? 4 : 0);
      }
      if (cost < least) [best, scaled, least] = [e, s, cost];
    }
    if (!best) return null;
    return { key: best.key, scale: scaled, heading: street && kerb && best.street ? kerb.heading + (((h >>> 8) & 255) / 255 - 0.5) * 0.4 : undefined };
  }

  /** What tree() asks about the looks of a kind, gathered once. */
  private grown(kind: string): Grown[] {
    const have = this.looks.get(kind);
    if (have) return have;
    const list: Grown[] = [], { kinds, looks } = this.manifest;
    for (let k = 0, n = looks?.[kind] ?? 0; k < n; k++) {
      const key = `${kind}.v${k}`, e = kinds[key] as (ManifestEntry & { height?: number; ref?: number; under?: number[]; wide?: number; street?: boolean }) | undefined;
      if (e?.height) list.push({ key, own: e.height, size: Math.log(e.height), ref: e.ref ?? 0, under: e.under ?? null, wide: e.wide ?? 0, street: !!e.street });
    }
    this.looks.set(kind, list);
    return list;
  }

  /** Is it paved round x, z? 0 no (lawn, soil, a yard behind the houses), 1 a sidewalk, 2 a plaza, a path, a car park, or the strip between sidewalk and house. */
  private paving(x: number, z: number): 0 | 1 | 2 {
    const g = this.heights, c = g?.surfaceAt(x, z);
    if (!g || c === undefined) return 0;
    if (c === 2) return 1;
    if (c === 1 || c === 7 || c === 8) return 2;
    if (c === 0) for (let a = 0; a < 6.2; a += Math.PI / 4) if (g.surfaceAt(x + Math.sin(a) * 2.6, z + Math.cos(a) * 2.6) === 2) return 2;
    return 0;
  }

  /** Metres to the kerb and the heading towards it. The map of surfaces has cells of 1 m, so the edge of the roadway is followed for 7 m to both sides and a line laid through it: right to 15 cm. */
  private kerb(x: number, z: number, reach = 5): { far: number; heading: number } | null {
    const last = this.edge;
    if (last.x === x && last.z === z) return last.is; // the bed asks right after the tree
    last.x = x;
    last.z = z;
    last.is = null;
    const g = this.heights!, X = Math.floor(x) + 0.5, Z = Math.floor(z) + 0.5;
    let ux = 0, uz = 0, d = 0; // the nearest roadway along the map's axes: u across the street, v = (uz, ux) along it
    for (let r = 1; r <= reach && !d; r++)
      for (let k = 0; k < 4; k++) if (g.surfaceAt(X + AXES[k][0] * r, Z + AXES[k][1] * r) === 1) { [ux, uz] = AXES[k]; d = r; break; }
    if (!d) return null;
    let n = 1, sv = 0, se = d, vv = 0, ve = 0;
    AT[0] = 0;
    EDGE[0] = d;
    for (let side = 1; side > -2; side -= 2)
      for (let k = 1, e = d; k <= 7; k++) {
        const v = k * side, i = X + uz * v, j = Z + ux * v;
        let q = 0, found = false;
        for (let t = 0; t < STEPS.length && !found; t++) {
          q = STEPS[t];
          found = g.surfaceAt(i + ux * (e + q), j + uz * (e + q)) === 1 && g.surfaceAt(i + ux * (e + q - 1), j + uz * (e + q - 1)) !== 1;
        }
        if (!found) break;
        e += q;
        AT[n] = v;
        EDGE[n++] = e;
        sv += v;
        se += e;
        vv += v * v;
        ve += v * e;
      }
    let a = 0, b = 0;
    for (let pass = 0; pass < 2; pass++) { // the second time without what lies off the line: driveways, corners
      b = n > 2 ? (ve - (sv * se) / n) / (vv - (sv * sv) / n) : 0;
      a = (se - b * sv) / n;
      let left = 0, lv = 0, le = 0, lvv = 0, lve = 0;
      for (let i = 0; i < n; i++) {
        const v = AT[i], e = EDGE[i];
        if (Math.abs(e - a - b * v) >= 0.9) continue;
        left++;
        lv += v;
        le += e;
        lvv += v * v;
        lve += v * e;
      }
      if (pass || left === n || left < 3) break;
      n = left;
      sv = lv;
      se = le;
      vv = lvv;
      ve = lve;
    }
    const l = Math.hypot(1, b), px = x - X, pz = z - Z; // the edge lies half a cell before the middle of the first cell of roadway
    return (last.is = { far: (a - 0.5 + b * (px * uz + pz * ux) - px * ux - pz * uz) / l, heading: Math.atan2(ux - b * uz, uz - b * ux) });
  }

  /** The ground at the foot of a tree, turned to the slope: a mound of soil with leaves or needles in a lawn, in paving an open bed as wide as the roots
   *  need, with broken and lifted slabs round it (blender/props/trees_foot.py, trees_bed.py). Thin trees on a sidewalk have theirs in the ground itself.
   *  A bed belongs to even paving: on a slope a tree stands in earth. `lie`: the tree's own row, which knows better than the heights here how the ground rises
   *  (6: to the east, 7: to the north) and how far it is to the next wall (8; 0: nothing fits); pipeline/streets_walls.py. With a bed also how far its plane is raised (9),
   *  the metres to the line of the kerb (10; 0: as reckoned here) and the room for the bed where a wide one wouldn't lie flat (11); pipeline/feet/lay.py. */
  private foot(key: string, t: Placed, out: Neighbours, lie: number[] | null): Placed | null {
    const g = this.heights, { looks, kinds } = this.manifest, palm = key.startsWith("palm"), c = g?.surfaceAt(t.x, t.z), own = (kinds[key].height as number | undefined) ?? 8;
    if (!g || c === 6) return null;
    const free = lie ? Math.min(lie[8], lie[11] ?? 9) : 9;
    if (free < 0.5) return null;
    let paved = looks?.treebed ? this.paving(t.x, t.z) : 0;
    const dice = (Math.abs(Math.sin(t.x * 12.9898 + t.z * 78.233)) * 43758.5453) % 1, n = { x: 0, y: 1, z: 0 };
    if (lie) {
      n.y = 1 / Math.hypot(lie[6], 1, lie[7]);
      n.x = -lie[6] * n.y;
      n.z = -lie[7] * n.y;
    } else g.normalTo(t.x, t.z, n, 1);
    const root = ((kinds[key].foot as number | undefined) ?? Math.min(1, 0.15 + own * 0.05)) * t.s, earth = paved !== 1 && (n.y < LEVEL || free < root + 0.3);
    if (earth) paved = 0;
    const put = (look: string, x: number, y: number, z: number, h: number, s: number): Placed => {
      const cy = Math.cos(h), sy = Math.sin(h), side = n.x * cy - n.z * sy, front = n.x * sy + n.z * cy;
      return this.make(look, x, y, z, h, s, Math.atan2(front, n.y), -Math.asin(side), -1, null);
    };
    if (!paved) {
      if (!looks?.treefoot || (palm && c !== 4 && c !== 5) || n.y < 0.85) return null; // steeper than 32 degrees nothing stays lying
      const look = /cypress|pine|redwood/.test(key) ? `treefoot.v${(Math.round(t.x * 7) & 1) * 4 + 2}` : this.look("treefoot", t.x, t.z, out);
      return look && look in kinds ? put(look, t.x, t.y - 0.025, t.z, dice * 6.283, Math.min(1.7, Math.max(0.6, 0.5 + (own * t.sy) / 16), (free - 0.05) / kinds[look].max[0])) : null;
    }
    if (paved === 1 && root < 0.42) return null;
    const need = root + 0.14 + 0.12 * dice, bark = /eucal/.test(key) ? 1 : 0, near = out.alike("treebed", t.x, t.z);
    if (!this.beds.length) for (let k = 0; k < looks!.treebed; k++) this.beds.push({ key: `treebed.v${k}`, size: Math.log((kinds[`treebed.v${k}`].bed as number[])[1]), bark: kinds[`treebed.v${k}`].bark as number });
    let look = "", least = Infinity;
    for (let k = 0, size = Math.log(need); k < this.beds.length; k++) {
      const q = this.beds[k], off = Math.abs(size - q.size);
      const cost = off + Math.max(0, off - 0.2) * 8 + (q.bark === bark ? 0 : bark ? 0.5 : 0.12) + (near.has(q.key) ? 0.12 : 0) + ((dice * 97 * (k + 1)) % 1) * 0.1;
      if (cost < least) [look, least] = [q.key, cost];
    }
    // towards the kerb it ends before the kerb's top: moved away from it, and narrower if that isn't enough
    const [, half, , front] = kinds[look].bed as number[], s = Math.min(1.3, Math.max(0.8, need / half), (free - 0.1) / half), k = this.kerb(t.x, t.z), h = k?.heading ?? t.x * 0.7;
    const over = k ? Math.max(0, front * s + 0.2 - (lie?.[10] || k.far)) : 0, back = Math.min(over, half * s * 0.3), thin = Math.max(0.6, 1 - (over - back) / (front * s));
    const x = t.x - Math.sin(h) * back, z = t.z - Math.cos(h) * back, p = put(look, x, t.y + (lie?.[9] ?? 0) - (n.x * (x - t.x) + n.z * (z - t.z)) / n.y, z, h, s);
    for (let a = 8; a < 11; a++) p.m[a] *= thin;
    return p;
  }

  /** What is known about a key, worked out when the first thing of it is placed. */
  private sort(key: string): Sort {
    const have = this.sorts.get(key);
    if (have) return have;
    const entry = this.manifest.kinds[key], [, range] = RANGE.find(([re]) => re.test(key.replace(/(\.v\d+)+$/, "")))!, { size } = entry, long = Math.max(size[0], size[2]);
    const box = /^(bus_shelter|signal_cab|cable_car)/.test(key);
    const s: Sort = {
      key, entry, plain: null!, kind: null, state: "open", range, high: entry.max[1], half: 0.5 * long, side: 0.6 * long,
      solid: key.startsWith("parked_car") ? 3 : box ? 2 : /^(tree_|palm_|lamp_|signal_(pole|post)|muni_pole|utility_pole|hydrant|mailbox)/.test(key) ? 1 : 0, file: "", late: false,
      ahead: entry.far ? Math.min(AHEAD, TREE_LODS.far(entry.height as number)[1] + EARLY) : 1e9 };
    s.file = farFile(entry);
    s.late = LATE.test(key);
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

  /** Something of this sort stands `d` metres away and its file isn't here. */
  private ensure(s: Sort, d: number): void {
    if (s.state !== "open" || (this.early && s.late)) return;
    this.order(s.file, d, s.entry.far && s.entry.near ? FLAT : 1e8, () => this.come(s.file));
  }
  /** Everything in the same file comes along, so that it's fetched once. */
  private async come(file: string): Promise<void> {
    const all = Object.keys(this.manifest.kinds).filter((n) => farFile(this.manifest.kinds[n]) === file).map((n) => this.sort(n));
    for (const q of all) q.state = "waiting";
    try {
      const map = await track("props", loadProps(this.scene, "assets/props/", this.manifest, all.map((q) => q.key), "far", (n) => this.shades(n))), made: Kind[] = [], self = this;
      await this.pieces((function* () { for (const q of all) { made.push(self.prepare(q, map.get(q.key)!)); yield; } })());
      all.forEach((q, i) => {
        q.kind = made[i];
        q.state = "there";
        this.kinds.set(q.key, made[i]);
        if (made[i].tree) this.grew.push(made[i]);
      });
    } catch (e) {
      console.error(`props ${file}:`, e);
      for (const q of all) q.state = "missing";
    }
  }
  /** Looks of trees whose own forms came: from the end of the next round on they take over from the far pictures. */
  private readonly grew: Kind[] = [];
  private readonly ripe: Kind[] = [];
  private readonly growing: Kind[] = [];
  private spread(): void {
    for (let i = this.growing.length - 1; i >= 0; i--) {
      const k = this.growing[i], t = (k.grow = Math.min(1, (wind.time - k.born) / GROW)), [a, b] = this.reach(k);
      for (const { hand } of k.lods[1].parts) if (hand.band) { hand.band[2] = a; hand.band[3] = b; }
      this.far.from(k.key, a, b);
      if (t < 1) continue;
      this.growing.splice(i, 1);
      this.dirty = true;                                                  // the far pictures under it can go
    }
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
      key, sort, prop, range, near, lods: [], fringe: null, shade: [], own, stand: null, coarse: near * coarse, rough: near * rough, tree: entry.far !== undefined && entry.near !== undefined ? { n0, n1, f0, f1 } : null, grow: this.early ? 1 : 0, born: 0,
      close: entry.near ? "no" : "yes", mid: entry.light && entry.mid ? "no" : "yes", at: 1e9, pictures: this.pictures(key, entry), fine: /^parked_car/.test(key) && prop.lods.length > 1 ? 1 : 0, used: 0 };
    k.lods = prop.lods.map((meshes, l) => this.form(k, meshes, l));
    k.shade = shade.map((mesh, i) => this.form(k, [mesh], i, true));
    if (k.tree && own) {
      const all = (this.stands[entry.family as string] ??= []), near = (a: number, b: number) => Math.abs(Math.log(a / b)) < 0.14, [w, h, b] = entry.size;
      k.stand = all.find((o) => near(o.prop.entry.size[1], h) && near(o.prop.entry.size[0] + o.prop.entry.size[2], w + b)) ?? k;
      if (k.stand === k) all.push(k);
    }
    this.bands(k);
    return k;
  }

  /** Trees: by family those kinds whose shadow stands for others (Kind.stand). */
  private readonly stands: Record<string, Kind[]> = {};

  /** Where LOD1 of a tree goes over into its far pictures. */
  private reach(k: Kind): [number, number] {
    const { f0, f1 } = k.tree!, t = k.grow, a = f0 * t * t * (3 - 2 * t) - (f1 - f0) * (1 - t);
    return [a, a + f1 - f0];
  }

  /** Trees: from where to where each form shows. While LOD0 is on its way, LOD1 stands in for it (-4: the shader knows LOD1 by it, trees.ts). */
  private bands(k: Kind): void {
    if (!k.tree) return;
    const { n0, n1 } = k.tree, [f0, f1] = this.reach(k);
    for (const b of k.lods[0].parts) b.hand.band = new Float32Array([-2, -1, n0, n1]);
    for (const b of k.fringe?.parts ?? []) b.hand.band = new Float32Array([-2, -1, ...TREE_LODS.mid]);
    for (const b of k.lods[1].parts) b.hand.band = new Float32Array(k.close === "yes" ? [n0, n1, f0, f1] : [-4, -3, f0, f1]);
  }

  private form(k: Kind, meshes: Mesh[], l: number, shade = false): Form {
    const { size } = k.prop.entry;
    const f: Form = {
      kind: k, l, shade, parts: [], glows: false, signs: false, paints: false, picture: 0, maps: new Int32Array(4), mirror: 0,
      who: new Array<Placed | null>(16).fill(null), matrix: new Float32Array(16 * 16), buffer: null, grown: false, round: -1, n: 0, seen: 0, fine: 0, from: 0, to: -1,
      wide: Math.max(size[0], size[2]) * 0.75, tall: size[1] + 1, a0: 0, b0: 0, c0: 0, a1: 0, b1: 0, c1: 0, x0: 0, y0: 0, z0: 0, x1: 0, y1: 0, z1: 0 };
    f.parts = meshes.map((m) => this.part(k, f, m));
    f.glows = f.parts.some((p) => p.glow);
    f.signs = f.parts.some((p) => p.sign);
    f.paints = f.parts.some((p) => p.color);
    return f;
  }

  private part(k: Kind, f: Form, mesh: Mesh): Part {
    const { l, shade } = f;
    mesh.doNotSyncBoundingInfo = true;
    const store = storeOf(mesh);
    if (shade) return { mesh, slot: "shade", store, glow: null, glowAt: 0, color: null, sign: null, hand: this.gangs.join(mesh, f, true, []) };
    const { key } = k, mat = mesh.material as PBRMaterial | null;
    const slot = (mat?.name ?? "").replace(/\.\d+$/, "");
    const glows = slot in SLOTS;
    if (mat && glows && !mat.pluginManager?.getPlugin("InstanceGlow")) {
      mat.emissiveColor = Color3.Black();
      mat.emissiveTexture = null;
      new InstanceGlowPlugin(mat, SLOTS[slot], () => this.env.night, slot === "lamp_glow" ? NIGHT.streetLamp : slot === "tail_light" ? NIGHT.tail : slot === "head_light" ? NIGHT.head / 4 : NIGHT.signal);
    }
    const face = slot === "blade_face" || slot === "blade_text";
    if (mat && face && !mat.pluginManager?.getPlugin("SfBlade")) new BladePlugin(mat, this.names);
    if (mat) {
      mat.maxSimultaneousLights = 4;
      mat.zOffset = 0;
    }
    const tree = !!mat && TREES.test(key);
    if (tree) { // vertex colours are wind and shade data here
      const d = this.manifest.materials?.[slot] as { translucency?: { k: number }; tone?: number[] } | undefined;
      setupTree(mesh, true, d?.translucency, d?.tone);
      oneForAll(mat!, (name, leaves) => slotMaterial(this.scene, "assets/props/", { kinds: {}, materials: { [name]: { color: "#ffffff", ...(leaves ? { cutoff: 0.42, twoSided: true } : {}) } } }, name)!);
    }
    mesh.isPickable = false;
    mesh.receiveShadows = true;
    if (/^tree(foot|bed)/.test(slot)) (mesh.material as PBRMaterial).metallicF0Factor = 0.3; // soil doesn't shine, not against a low sun either
    if (mat && !tree) plainLook(mat);
    const color = slot === "paint", extra = [...(color ? ["instanceColor"] : []), ...(glows ? ["glow"] : []), ...(face ? ["sign"] : [])];
    const casts = l <= 1 && !glows && !k.own && !/^tree(_bits|_stake|foot|bed)/.test(slot); // those are too small or too low to tell
    return { mesh, slot, store, glow: glows ? new Float32Array(16) : null, glowAt: GLOW_INDEX[slot] ?? 0, color: color ? new Float32Array(16 * 4) : null, sign: face ? new Float32Array(16 * 4) : null,
      hand: this.gangs.join(mesh, f, casts, extra, tree ? new Float32Array([-2, -1, 1e8, 2e8]) : null) };
  }

  /** Fetches the close-up model of a kind that keeps it in a file of its own. */
  private approach(k: Kind, d: number): void {
    this.order(k.prop.entry.near!, d, k.tree ? 26 : CARS.test(k.key) ? 20 : 12, async () => {
      k.close = "loading"; // stays so if it doesn't come: not asked for again
      try {
        const all = (await track("props", loadProps(this.scene, "assets/props/", this.manifest, [k.key], "near"))).get(k.key)!.lods[0], leaves = k.tree ? all.filter((m) => m.material?.name.startsWith("leaves_")) : [];
        const outer = leaves.length > 1 ? leaves.pop() : undefined; // the last ones in the file (blender/props/trees_outer.py)
        this.came.push([k, 0, this.form(k, all.filter((m) => m !== outer), 0), outer ? this.form(k, [outer], FRINGE) : null]);
      } catch (e) { console.error(`props ${k.key} (near):`, e); }
    });
  }
  /** Fetches LOD1 of all kinds that have it in the same file as this one. Cars look good enough without; of small things LOD2 is for far away and throws no shadow. */
  private middle(k: Kind, d: number): void {
    const file = k.prop.entry.mid!;
    this.order(file, d, CARS.test(k.key) ? -1 : FLAT, async () => {
      const all = [...this.kinds.values()].filter((q) => q.prop.entry.mid === file && q.mid === "no"), self = this;
      for (const q of all) q.mid = "loading";
      try {
        const map = await track("props", loadProps(this.scene, "assets/props/", this.manifest, all.map((q) => q.key), "mid")), made: [Kind, number, Form, null][] = [];
        await this.pieces((function* () { for (const q of all) { made.push([q, 1, self.form(q, map.get(q.key)!.lods[1], 1), null]); yield; } })());
        this.came.push(...made);
      } catch (e) { console.error(`props ${file}:`, e); }
    });
  }
  /** Forms that came since the last round. They join at the start of one, and the other forms make room at its end: in between a tree would be nowhere. */
  private readonly came: [Kind, number, Form, Form | null][] = [];
  private readonly fresh: Kind[] = [];
  private arrive(): void {
    for (const [k, l, form, fringe] of this.came) {
      k.lods[l] = form;
      if (l) { k.mid = "yes"; continue; }
      k.fringe = fringe;
      k.close = "yes";
      this.close.push(k);
      this.fresh.push(k);
    }
    this.came.length = 0;
  }
  /** The pictures of a kind, and how near it has to stand for the large ones to show: bark is only on LOD0, single leaves are smaller than a pixel from LOD1's end on. */
  private pictures(key: string, e: ManifestEntry): [string, number][] {
    const out = new Map<string, number>(), tree = TREES.test(key);
    for (const l of e.lods) for (const slot of l.slots) {
      const far = !tree ? 1e8 : slot.startsWith("bark_") ? 32 : 150;
      for (const v of Object.values(this.manifest.materials?.[slot] ?? {})) if (typeof v === "string" && v.startsWith("tex/")) out.set("assets/props/" + v, far);
    }
    return [...out];
  }
  /** After a round: how near which pictures are, and files nobody asked for in it are taken off the list. */
  private tell(): void {
    for (const [file, o] of this.orders) if (o.d > 1e8) this.orders.delete(file);
    if (this.early || !toldAnew()) return;
    for (const k of this.kinds.values()) {
      const all = k.pictures;
      if (k.at < 1e8) for (let i = all.length - 1; i >= 0; i--) if (k.at < all[i][1] && !nearSoft(all[i][0], k.at)) all.splice(i, 1); // it is the large one already
    }
    this.far.pictures((name) => nearSoft(name, 45));                       // half a metre is one texel of the small ones: that shows more than what a pole nearby lacks
  }
  /** kinds whose close-up model is here */
  private readonly close: Kind[] = [];

  /** Throws away close-up models nobody has been near for a while. */
  private leave(now: number): void {
    for (let i = this.close.length - 1; i >= 0; i--) {
      const k = this.close[i];
      if (now - k.used < 20000) continue;
      for (const f of [k.lods[0], k.fringe]) {
        for (const b of f?.parts ?? []) b.mesh.dispose(false, false);
        f?.buffer?.dispose();
      }
      k.lods[0] = this.form(k, [], 0);
      k.fringe = null;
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
    if (this.heights && !this.heights.exact(i * TILE - 16, j * TILE - 16, (i + 1) * TILE + 16, (j + 1) * TILE + 16)) await this.heights.whole;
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
            const p = this.make(key, wx, tall ? this.root(n, wx, wz) : n[1], wz, tree?.heading ?? n[3], tree?.scale ?? n[4], car ? (n[7] ?? 0) : 0, car ? (n[8] ?? 0) : 0, car ? (kind === "parked_car" ? paintFor(key, n[6], wx, wz, out.cars(wx, wz)) : n[6]) : -1, lamp ? this.lampGlow : null);
            if (kind === "street_blade") {
              p.text = [String(q[6] ?? ""), Number(q[7] ?? 0), n[5] === 1];
              const long = BladeText.length(p.text[0], p.text[2]);
              for (let a = 0; a < 3; a++) p.m[a] *= long; // the model is 1 m long
              p.s *= long;
            }
            out.add(p);
            if (kind === "cable_car") this.cable.set(`${Math.round(wx)},${Math.round(wz)}`, p);
            const foot = tall ? this.foot(key, p, out, n.length > 8 ? n : null) : null;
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

  /** The height a tree stands at. The list has some in lawns and yards at the height of the road; the ground there lies a kerb higher. Those that say how their ground lies stand right. */
  private root(n: number[], x: number, z: number): number {
    const top = n.length < 9 && this.heights ? this.heights.walkAt(x, z) - n[1] : 0;
    return n[1] + (top > 0 && top < 0.4 ? top : 0);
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
    if (this.growing.length) this.spread();
    this.woods.update();
    const lamp = Math.round(Math.min(1, Math.max(0, (this.env.night - 0.25) * 4)) * 20) / 20;
    if (lamp !== this.lampGlow[0]) {
      this.lampGlow[0] = lamp;
      this.lamps = true;
    }
    StreetMirror.lit = lamp > 0;
    const mx = x - this.lx, mz = z - this.lz, moved = Math.sqrt(mx * mx + mz * mz);
    let turn = Math.abs(yaw - this.lyaw) % (2 * Math.PI);
    if (turn > Math.PI) turn = 2 * Math.PI - turn;
    const rate = Math.abs(yaw - this.yaw), { job } = this;
    this.yaw = yaw;
    this.names.flush(view.speed > 16 ? 2 : 64);
    if (!this.early && !job.on && ++this.pause % 12 === 0) this.gangs.warm();
    if (!job.on) this.pump();
    if (job.on) { // whoever turns or jumps needs the rest at once
      if (this.go(Math.abs(yaw - job.yaw) > 0.08 || Math.abs(x - job.x) + Math.abs(z - job.z) > Math.max(6, view.speed * 0.4) ? 1e9 : job.share)) this.commit();
      return;
    }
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
    // spread over a few pictures, fewer while one looks around
    const frames = TilePool.room > 50 ? 1 : Math.min(5, Math.floor(0.07 / (rate + 1e-4)));
    this.begin(x, y, z, yaw, fov, frames);
    if (this.go(job.share)) this.commit();
  }

  /** One more instance for every mesh of a form. */
  private add(f: Form, p: Placed): void {
    if (f.round !== this.round) {
      f.round = this.round;
      f.n = f.seen = f.fine = 0;
      f.from = 1e9; f.to = -1;
      f.a0 = f.b0 = f.c0 = 1e9; f.a1 = f.b1 = f.c1 = -1e9;
      this.live.push(f);
    }
    const n = f.n++, w = f.wide * p.s, { x, y, z } = p;
    if (x - w < f.a0) f.a0 = x - w;
    if (x + w > f.a1) f.a1 = x + w;
    if (z - w < f.c0) f.c0 = z - w;
    if (z + w > f.c1) f.c1 = z + w;
    if (y < f.b0) f.b0 = y;
    const t = y + f.tall * p.s;
    if (t > f.b1) f.b1 = t;
    if (f.who[n] === p) return;
    if (n >= f.who.length) this.grow(f);
    f.who[n] = p;
    f.matrix.set(p.m, n * 16);
    if (n < f.from) f.from = n;
    f.to = n;
    if (f.paints)
      for (const { color: c } of f.parts) if (c) { const o = n * 4; c[o] = p.r; c[o + 1] = p.g; c[o + 2] = p.b; c[o + 3] = 1; }
  }

  private pause = 0;
  private yaw = 0;
  /** the forms of the last round, while the next one is under way */
  private last: Form[] = [];
  /** things placed so far in this round */
  private sum = 0;
  private readonly asideForm: Form[] = [];
  private readonly asideThing: Placed[] = [];
  private readonly coarseForm: Form[] = [];
  private readonly coarseThing: Placed[] = [];

  /** A round that is under way. The graphics card shows the last one until this one is complete. */
  private readonly job = { on: false, x: 0, y: 0, z: 0, yaw: 0, tile: 0, cell: 0, aside: -1, coarse: 0, ms: 0, share: 0 };
  private readonly todo: Tile[] = [];
  /** ms that a round takes, without its end */
  private whole = 0;

  private begin(x: number, y: number, z: number, yaw: number, fov: number, frames: number): void {
    const { job } = this;
    job.on = true;
    if (this.came.length) this.arrive();
    this.ripe.push(...this.grew);
    this.grew.length = 0;
    for (const o of this.orders.values()) o.d = 1e9;
    for (const k of this.kinds.values()) k.at = 1e9;
    job.x = x; job.y = y; job.z = z; job.yaw = yaw;
    job.tile = job.cell = job.coarse = job.ms = 0;
    job.aside = -1;
    job.share = frames > 1 ? Math.max(0.5, this.whole / frames) : 1e9;
    this.last = this.live;
    this.live = [];
    this.round++;
    this.blind = !view.off && !view.horizon?.known;
    this.now = performance.now();
    this.asideForm.length = this.asideThing.length = this.coarseForm.length = this.coarseThing.length = 0;
    this.fx = Math.sin(yaw); this.fz = Math.cos(yaw);
    const sun = this.shadows?.getLight().getShadowDirection();
    if (sun) { const y = Math.max(0.05, -sun.y); this.sx = sun.x / y; this.sz = sun.z / y; }
    // half the horizontal angle of a 2:1 view, plus room for turning between rebuilds
    this.cut = Math.cos(Math.min(1.5, Math.atan(Math.tan(fov / 2) * 2.2) + 0.2)); this.cutSin = Math.sqrt(1 - this.cut * this.cut);
    this.far.begin();
    this.sum = 0;
    // how far to the side the picture reaches, wider when looking up or down; the same room for turning
    const engine = this.scene.getEngine(), tv = Math.tan(fov / 2), down = Math.cos(this.lpitch + 0.1) - Math.sin(this.lpitch + 0.1) * tv;
    this.half = down < 0.15 ? 4 : Math.atan((tv * engine.getRenderWidth()) / engine.getRenderHeight() / down) + 0.2;
    this.halfCos = Math.cos(this.half); this.halfSin = Math.sin(this.half);
    this.todo.length = 0;
    for (const t of this.tiles.values()) if (t !== "loading" && this.reaches(t.box, t.range)) this.todo.push(t);
    for (const [id, f] of this.fixed) {
      f.tile ??= this.cells(f.all, (id & 255) - 128, (id >> 8) - 128);
      if (this.reaches(f.tile.box, f.tile.range)) this.todo.push(f.tile);
    }
  }

  /** Goes on with the round for so many ms; true once it is complete. */
  private go(ms: number): boolean {
    const { job, todo } = this, t0 = performance.now(), end = t0 + ms, horizon = view.off ? null : view.horizon;
    if (horizon && !horizon.known) this.blind = true;
    for (; job.tile < todo.length; job.tile++, job.cell = 0) {
      const { cells } = todo[job.tile];
      while (job.cell < cells.length)
        if (this.cell(cells[job.cell++], horizon) && performance.now() > end) { job.ms += performance.now() - t0; return false; }
    }
    // first come all that stand in the picture, then those that throw a shadow into the finest map too, then the others
    const { live, asideForm, coarseForm } = this;
    if (job.aside < 0) {
      for (let i = 0; i < live.length; i++) live[i].seen = live[i].n;
      job.aside = 0;
    }
    while (job.aside < asideForm.length) {
      this.add(asideForm[job.aside], this.asideThing[job.aside]);
      if ((++job.aside & 63) === 0 && performance.now() > end) { job.ms += performance.now() - t0; return false; }
    }
    if (job.coarse === 0) for (let i = 0; i < live.length; i++) live[i].fine = live[i].n;
    while (job.coarse < coarseForm.length) {
      this.add(coarseForm[job.coarse], this.coarseThing[job.coarse]);
      if ((++job.coarse & 63) === 0 && performance.now() > end) { job.ms += performance.now() - t0; return false; }
    }
    job.ms += performance.now() - t0;
    this.whole += (job.ms - this.whole) * (this.whole ? 0.3 : 1);
    return true;
  }

  /** The end of a round: everything it has changed goes to the graphics card, all in one picture. */
  private commit(): void {
    const { live, last } = this;
    this.job.on = false;
    this.count = this.sum;
    for (const k of this.ripe) {
      k.born = wind.time;
      if (k.grow < 1) this.growing.push(k);
      else this.far.from(k.key, ...this.reach(k));
    }
    this.ripe.length = 0;
    this.far.end();
    this.lamps = false;
    this.lit = [];
    this.light();
    this.gangs.clear();
    for (let i = 0; i < live.length; i++) this.finish(live[i]);
    this.gangs.sort();
    for (const k of this.fresh) this.bands(k);
    this.fresh.length = 0;
    this.names.flush(view.speed > 16 ? 2 : 64);
    for (let i = 0; i < last.length; i++) {
      const f = last[i];
      if (f.round === this.round) continue;
      for (const p of f.parts) p.store.instancesCount = 0;
    }
    this.last = [];
    StreetMirror.late = true;
    this.tell();
    this.leave(this.now); // after the round, or everything is thrown away and fetched again whenever somebody has stood still
  }

  /** Is anything in this circle near enough, and not wholly behind the viewer, beyond the reach of shadows? */
  private reaches(b: Box, range: number): boolean {
    const dx = b.cx - this.job.x, dz = b.cz - this.job.z, away = Math.sqrt(dx * dx + dz * dz) - b.r;
    if (away > Math.max(400, Math.min(range, this.woods.reach))) return false;
    if (away <= 70) return true;
    const along = dx * this.fx + dz * this.fz, side = Math.abs(dx * this.fz - dz * this.fx);
    return along * this.cut + side * this.cutSin > 0 && side * this.cut - along * this.cutSin <= b.r;
  }

  /** The things of one cell; false if there was nothing to do. */
  private cell(c: Cell, horizon: typeof view.horizon): boolean {
    const { x, y, z } = this.job, { fx, fz, half, halfCos: hc, halfSin: hs } = this, b = c.box;
    let dx = b.cx - x, dz = b.cz - z, away = Math.sqrt(dx * dx + dz * dz) - b.r;
    if (away > (c.wait && c.range < 400 ? 400 : Math.min(c.range, this.woods.reach)) || !this.reaches(b, c.range)) return false;
    if (c.wait) this.want(c, x, z);
    if (horizon && (away > 120 || (away > 25 && c.high < 3)) && horizon.hides(b.x0, b.y0, b.z0, b.x1, b.y1, b.z1, 3.5)) return true;
    for (let k = 0; k < c.groups.length; k++) {
      const g = c.groups[k], q = g.box;
      dx = q.cx - x; dz = q.cz - z;
      away = Math.sqrt(dx * dx + dz * dz) - q.r;
      if (away > (g.wait && g.range < 400 ? 400 : Math.min(g.range, this.woods.reach))) continue;
      // a cell's low things often hide where its trees don't
      if (horizon && g.things.length > 2 && g.high < c.high * 0.7 && (away > 120 || (away > 25 && g.high < 3)) && horizon.hides(q.x0, q.y0, q.z0, q.x1, q.y1, q.z1, 3.5)) continue;
      let all = half > 3, none = false;
      if (!all) {
        const along = dx * fx + dz * fz, side = Math.abs(dx * fz - dz * fx), out = side * hc - along * hs;
        all = out < -q.r;
        none = !all && away > g.side + 4 && out > q.r + g.side;
      }
      this.group(g.things, x, y, z, horizon, all, none);
    }
    return true;
  }
  /** The viewer's direction, the angles that count, and the time, for `group`. */
  private fx = 0;
  private fz = 1;
  private cut = 0;
  private cutSin = 1;
  private half = 0;
  private halfCos = 0;
  private halfSin = 0;
  private now = -1e9;

  /** Asks for the kinds of a cell that aren't here yet, also where houses hide it: others of them may stand in sight farther away. What stands in sight says itself how near it is (`group`). */
  private want(c: Cell, x: number, z: number): void {
    c.wait = false;
    for (const g of c.groups) {
      if (!g.wait) continue;
      if (!(g.wait = g.sorts.some((s) => s.state === "open" || s.state === "waiting"))) continue;
      c.wait = true;
      if (this.early) continue;
      const dx = g.box.cx - x, dz = g.box.cz - z, away = Math.sqrt(dx * dx + dz * dz), d = away - g.box.r;
      if (d > 400 || (d > 70 && dx * this.fx + dz * this.fz + g.box.r < this.cut * away)) continue;
      for (const { plain: s } of g.sorts) if (s.state === "open" && (d < HIDDEN || !s.entry.far)) this.ensure(s, Math.max(d, 150));
    }
  }

  /** The things of a cell that may be seen or throw a shadow that is. `all`, `none`: whether the picture holds them, where that is known for the whole group. */
  private group(things: Placed[], x: number, y: number, z: number, horizon: typeof view.horizon, all: boolean, none: boolean): void {
    const { fx, fz, cut, halfCos: hc, halfSin: hs } = this, { reach } = this.woods;
    for (let i = 0; i < things.length; i++) {
      const p = things[i], dx = p.x - x, dz = p.z - z, dy = p.y - y, flat2 = dx * dx + dz * dz, d = Math.sqrt(flat2 + dy * dy);
      const sort = d > SHARED ? p.sort.plain : p.sort, k = sort.kind;
      if (d > (k || p.far ? Math.min(sort.range, reach) : 400)) continue; // what isn't here yet is asked for within 400 m
      const along = dx * fx + dz * fz;
      if (d > 70 && along < cut * d) continue; // behind the camera, beyond the reach of its shadow
      if (!k) {
        if (!p.far || d < sort.ahead) this.ensure(sort, along < cut * d ? d * BEHIND : d);
        if (!p.far) continue;
      }
      if (d > 25 && horizon) {
        // Behind houses or a hill. What is tall may still throw its shadow around the corner, unless it's far away.
        const h = sort.high * p.sy;
        if (h < 3 || d > 120) {
          const r = sort.half * p.sy;
          if (horizon.hides(p.x - r, p.y, p.z - r, p.x + r, p.y + h, p.z + r, 3.5)) continue;
        }
      }
      if (!k) { this.far.put(p.far!); continue; } // its far pictures stand in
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
      if (!s) this.ensure(c, d);
      else if (s.length) {
        if (d < SHADE) d < 25 ? this.aside(s[0], p) : this.coarse(s[0], p);
        this.coarse(s[1], p);
      }
    }
    if (d < k.at) k.at = d;
    let l = d < k.near || top === 0 ? 0 : d < k.coarse || top === 1 ? 1 : d < k.rough || top === 2 ? 2 : 3;
    if (k.prop.entry.near && d < k.near * (k.fine ? 1.9 : 1.6)) {
      k.used = this.now;
      if (k.close === "no" && view.speed < 20) this.approach(k, seen ? d : d * BEHIND);
      if (l === 0 && k.close !== "yes") l = 1;
    }
    if (k.mid === "no" && (l === 1 || (l === 0 && !own))) this.middle(k, d);
    if (l === 1 && k.mid !== "yes") l = 2;
    this.sum++;
    if (!tree) {
      if (seen) this.add(lods[l], p);
      else if (!own && l < 2 && (l === 1 || k.fine === 0 || top === 0)) this.aside(lods[l], p);
      if (l === 0 && top > 0 && !own) k.fine === 0 ? this.coarse(lods[1], p) : this.aside(lods[1], p); // the shadow comes from LOD1: where LOD0 has its own in the finest map, only in the coarser ones
      return;
    }
    // trees: two forms round each limit, they dissolve into one another (trees.ts)
    const { n0, n1, f0, f1 } = tree, { slack } = TREE_LODS, close = k.close === "yes";
    if (close && d < n1 + slack) seen ? this.add(lods[0], p) : !own && k.fine === 0 && this.aside(lods[0], p);
    if (seen && k.fringe && d < TREE_LODS.mid[1] + slack) this.add(k.fringe, p);
    if ((!close || d > n0 - slack) && d < f1 + slack) seen ? this.add(lods[1], p) : !own && this.aside(lods[1], p);
    else if (d < f1 && !own) this.coarse(lods[1], p);
    if (own && d < f1 + slack) {
      const shade = (d > TREE_ALIKE && k.stand ? k.stand : k).shade[0];
      d < TREE_SHADE && this.shades0(k, p) ? this.aside(shade, p) : this.coarse(shade, p);
    }
    if (p.far && (d > f0 - slack || k.grow < 1)) this.far.put(p.far);
  }

  /** Metres that a shadow moves over flat ground for each metre of height. */
  private sx = 0;
  private sz = 0;
  /** Does the shadow of this tree come into the finest map? Most trees of a street stand too far down it. */
  private shades0(k: Kind, p: Placed): boolean {
    const ax = p.x - this.job.x, az = p.z - this.job.z, h = k.sort.high * p.sy * 1.3, bx = this.sx * h, bz = this.sz * h; // 1.3: downhill it reaches further
    const t = Math.min(1, Math.max(0, -(ax * bx + az * bz) / (bx * bx + bz * bz + 1e-6))), x = ax + bx * t, z = az + bz * t, r = FINEST + k.sort.half * p.s;
    return x * x + z * z < r * r;
  }

  private aside(f: Form, p: Placed): void { this.asideForm.push(f); this.asideThing.push(p); }
  private coarse(f: Form, p: Placed): void { this.coarseForm.push(f); this.coarseThing.push(p); }

  /** After a round: sends what changed, says which shadow maps a form belongs to, where it stands and how often it's drawn. */
  private finish(f: Form): void {
    const { parts, n, l, kind: k } = f;
    if (!parts.length) return;
    if (!f.buffer || f.grown) this.send(f);
    else if (f.to >= f.from) {
      f.buffer.updateDirectly(f.matrix.subarray(f.from * 16, (f.to + 1) * 16), f.from * 16);
      if (f.paints) for (const p of parts) if (p.color) p.mesh.thinInstancePartialBufferUpdate("color", p.color.subarray(f.from * 4, (f.to + 1) * 4), f.from * 4);
    }
    f.x0 = f.a0; f.y0 = f.b0 - 1; f.z0 = f.c0; f.x1 = f.a1; f.y1 = f.b1; f.z1 = f.c1;
    if (f.signs) this.sign(f);
    if (f.glows) { this.lit.push(f); this.glow(f); }
    const { maps, shade } = f, one = k.lods.length === 1, tree = !shade && TREES.test(k.key), seen = f.seen || n;
    f.picture = shade ? 0 : f.seen;
    f.mirror = tree && l !== FRINGE ? seen : LAMPS.test(k.key) && !shade ? n : 0;
    // Three maps to about 240 m. Beyond that a texel is over a metre wide: only trees count there, and far ones have FarTrees for it.
    maps[0] = (shade ? l === 0 && f.fine > 0 : l === 0 ? k.fine === 0 : f.fine > 0) ? f.fine || n : 0;
    maps[1] = (shade ? l === 0 : l > 0 || one) ? n : 0;
    maps[2] = (shade ? l > 0 || k.shade.length === 1 : l > 0 || one) ? n : 0;
    maps[3] = tree && l > 0 && !k.tree ? n : 0;
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i];
      p.store.instancesCount = seen;                           // streetMirror.ts looks where the cars are
      p.hand.gang.add(p.hand);
    }
  }

  /** New buffers on the graphics card, the first time and whenever a form has grown: one for the places, shared by its meshes. */
  private send(f: Form): void {
    const old = f.buffer;
    f.grown = false;
    f.buffer = placesOf(this.scene.getEngine(), f.matrix, f.parts.map((p) => p.mesh));
    for (const { mesh, color, glow, sign, hand } of f.parts) {
      if (color) mesh.thinInstanceSetBuffer("color", color, 4, false);
      if (glow) mesh.thinInstanceSetBuffer("glow", glow, 1, false);
      if (sign) mesh.thinInstanceSetBuffer("sign", sign, 4, false);
      hand.bound.clear();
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
      const none = slot === "lamp_glow" || slot === "head_light" || slot === "tail_light" ? -1 : 0; // the last two: a cable car's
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
    this.light();
    for (const f of this.lit) this.glow(f);
  }

  private grow(f: Form): void {
    const up = (a: Float32Array | null) => { if (!a) return null; const c = new Float32Array(a.length * 2); c.set(a); return c; };
    f.matrix = up(f.matrix)!;
    for (let i = f.who.length; i > 0; i--) f.who.push(null);
    for (const p of f.parts) { p.color = up(p.color); p.glow = up(p.glow); p.sign = up(p.sign); }
    f.grown = true; // the graphics card shows the old ones until the end of the round
  }
}

const TREES = /^(tree|palm)_/;
/** Tiles stay until not even a tree of theirs can be seen, m. */
const KEEP = RANGE[0][1] + 60;
const at = (i: number, j: number): number => ((j + 128) << 8) | (i + 128);

/** What already stands in a tile that is being filled, so that nobody has to go through all of it for every new thing. */
export class Neighbours {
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
