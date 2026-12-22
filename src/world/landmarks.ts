import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import type { Sky } from "../core/sky";
import { sharper, texture } from "../core/net";
import { fillArray, LayerTexture, openBundle } from "../core/textures";
import { turning, whenIdle } from "../core/turns";
import { byChoice, type News, Pieces, view } from "../core/view";
import { loadManifest, loadProps, type Manifest, type ManifestEntry, type SharedMaterial } from "../props-dev/loader";
import { type Rooms, Wear } from "./landmarkWear";

/** A form in a file of its own, and up to which distance it shows. */
type Form = ManifestEntry["lods"][0] & { glb: string; to: number };
/** What the manifest says of a landmark besides the usual (blender/landmarks/lkit.py, publish). `forms`: finest first; its hull is one of `Hulls`. */
interface Entry extends ManifestEntry { x: number; z: number; heading: number; base_y: number; forms?: Form[]; clock?: Clock; wear?: Worn }
/** Dirt, and what the building's floodlights and lamps throw on it at night: `lux` where `light` is white (blender/landmarks/weather.py). */
interface Worn { dirt: string; light?: string; lux?: number; color?: string; /** all the light has that colour */ one?: boolean }
/** A clock face of the model: its middle x, y, z and the direction x, z to the right for someone who looks at it, in the frame of the file. */
type Dial = [number, number, number, number, number];
/** `hands`: hour and minute hand, each its length, width, metres before the wall, and tail. */
interface Clock { faces: Dial[]; hands: [number, number, number, number][] }
/** `glow`: what a material gives off after dark, a map or "#rrggbb" */
type Sheets = Record<string, SharedMaterial & { glow?: { map?: string; color?: string; strength: number }; rooms?: Rooms }>;
/**
 * All hulls in one mesh with one material, where they stand in the city (blender/landmarks/atlas.py). `rows`: each one's run of indices, and its box.
 * `first`: the same buildings in the same order, coarser, for the first picture; its sheets are small copies of the good ones, which come after it.
 */
interface Hulls { glb: string; lods: ManifestEntry["lods"]; rows: { name: string; first: number; count: number; box: number[] }[]; first?: Hulls }

interface Mark {
  name: string; entry: Entry; x: number; y: number; z: number; forms: Form[];
  /** the meshes of each form, null until they are there */
  lods: (Mesh[] | null)[];
  /** which forms are on their way */
  coming: Set<number>;
  /** the form that shows; as many as there are forms: the hull; -1: to be decided */
  shown: number;
  /** the hands of its clocks; `from`: for each corner the middle it turns round, the direction to the right, how far right and up it is at twelve, 0 hour or 1 minute hand */
  hands: { mesh: Mesh; from: Float32Array; now: Float32Array }[];
  /** half minute the hands show */
  tick: number;
}

/** Forms are fetched this many metres before they show, but only once the first picture is there. */
const AHEAD = 250;
/** pictures of halls: eight of them, by day and by lamplight (blender/landmarks/halls.py, NAMES) */
const HALLS = 16;

/** `hud=0`, a picture is being taken: there is no loading screen that ends (`__street`), and it waits until all is there, the good hulls as well. */
const PICTURE = new URLSearchParams(location.search).get("hud") === "0";

/** Single buildings with a model of their own (docs/LANDMARKS.md). The generated houses in their place are left out by src/buildings. */
export class Landmarks {
  private readonly all: Mark[] = [];
  /** what gives off light after dark, with its full strength */
  private readonly lit = new Map<PBRMaterial, number>();
  private readonly maps = new Map<string, Texture>();
  private night = -1;
  private asked = false;
  private hulls = false;
  /** fetches the good hulls, once the first picture is there */
  private better: (() => Promise<void>) | null = null;
  private bettering = false;
  /** small copies some pictures begin with, by the picture's address, and the textures that still have one */
  private readonly small = new Map<string, string>();
  private readonly blurred: Texture[] = [];
  /** update() has looked for what is near since the hulls came */
  private looked = false;
  /** whether each hull is in the picture, and whether it throws the shadow of its building */
  private seen = new Uint8Array(0);
  private casts = new Uint8Array(0);
  /** counts whenever `seen` or `casts` change */
  private readonly news: News = { n: 0 };
  /** those with clocks */
  private readonly clocks: Mark[] = [];
  private open = false;
  private x = 0;
  private y = 0;
  private z = 0;
  /** metres to go until the next form can be due: nothing is asked before */
  private free = 0;
  /** the materials of each building, by its name and the slot: they differ in their dirt and light */
  private readonly one = new Map<string, PBRMaterial>();
  /** the pictures of rooms that the houses have (src/buildings/material.ts), no second copy of them */
  private readonly rooms: BaseTexture;
  private readonly furnished: boolean;
  /** halls of the landmarks' own, by their file; they come with the first building that has one, which waits for them (`fetch`) */
  private readonly halls = new Map<string, LayerTexture>();
  private pixel: { clean: Texture; white: Texture; glow: Texture } | null = null;
  private sheets: Sheets = {};
  private base = "";

  /** `sky`: for what the glass of halls and lobbies mirrors (buildings/mirror.ts); without it they mirror the bare sky */
  constructor(private readonly scene: Scene, private readonly env: Env, private readonly shadows: CascadedShadowGenerator | null, private readonly sky: Sky | null = null) {
    const have = scene.textures.find((t) => t.name === "facade rooms");
    this.rooms = have ?? new LayerTexture(scene, "no rooms");
    this.furnished = !!have;
  }

  /** All hulls are there, and the finer forms of what stands near the camera. */
  get settled(): boolean { return this.looked && !this.bettering && this.all.every((a) => !a.coming.size); }

  /** Has them loaded, the first time it is called. */
  start(): void {
    if (this.asked) return;
    this.asked = true;
    this.init().catch((e) => console.error("no landmarks:", e)).finally(() => { this.hulls = true; });
  }

  private async init(base = "assets/landmarks/"): Promise<void> {
    const manifest = await loadManifest(base) as Manifest & { sheets?: Sheets; hulls?: Hulls };
    this.base = base;
    this.sheets = manifest.sheets ?? {};
    const h = manifest.hulls;
    if (!h) throw new Error("the manifest has no hulls: blender/landmarks/atlas.py");
    this.seen = new Uint8Array(h.rows.length).fill(1);
    this.casts = this.seen.slice();
    const good = h.lods[0].slots[0], small = h.first && this.sheets[h.first.lods[0].slots[0]], { color, normal, orm, glow } = this.sheets[good];
    if (small) for (const [k, v] of [[color, small.color], [normal, small.normal], [orm, small.orm], [glow?.map, small.glow?.map]]) if (k && v) this.small.set(k, v);
    const coat = new PBRMaterial(good, this.scene);
    coat.transparencyMode = PBRMaterial.PBRMATERIAL_OPAQUE;
    coat.enableSpecularAntiAliasing = true;
    coat.albedoTexture = this.sheet(color, true);
    coat.bumpTexture = this.sheet(normal!, false);
    coat.metallicTexture = this.sheet(orm!, false);
    coat.metallic = coat.roughness = 1;
    coat.invertNormalMapX = !this.scene.useRightHandedSystem;
    coat.invertNormalMapY = this.scene.useRightHandedSystem;
    const first = await this.far(h.first ?? h, coat);
    first.setEnabled(true);
    this.shadows?.addShadowCaster(first);
    if (h.first) this.better = () => this.swap(first, h, coat);
    for (const { name } of h.rows) {
      const e = manifest.kinds[name] as Entry, forms = e.forms ?? [];
      this.all.push({ name, entry: e, x: e.x, y: e.base_y, z: e.z, forms, lods: forms.map(() => null), coming: new Set(), shown: -1, hands: [], tick: -1 });
    }
  }

  /** One of the pictures the manifest names; one with a small copy begins with that (`swap`). */
  private sheet(url: string, srgb: boolean): Texture {
    const s = this.small.get(url), get = async (u: string) => { const r = await fetch(this.base + u); if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.blob(); };
    const t = texture(this.base + url, this.scene, { invertY: false }, s ? get(s).catch(() => get(url)) : undefined);
    t.gammaSpace = srgb;
    t.anisotropicFilteringLevel = 8;
    if (s) this.blurred.push(t);
    return t;
  }

  /** The mesh of the hulls, not shown yet. `coat`: their one material, the same for the first ones and the good ones. */
  private async far(h: Hulls, coat: PBRMaterial): Promise<Mesh> {
    const bare = Object.fromEntries(h.lods[0].slots.map((s) => [s, { color: "#ffffff" }])); // or the loader would fetch the sheets
    const [[m]] = await this.load("hulls", h.glb, h.lods, bare);
    m.name = "landmark hulls";
    m.setEnabled(false);
    m.material = coat;
    this.put("hulls", { x: 0, z: 0, heading: 0, base_y: 0 }, [m]);
    const table = new Float32Array(h.rows.length * 9);
    h.rows.forEach((r, i) => table.set([r.first, r.count, ...r.box, i], i * 9));
    byChoice(m, new Pieces(table, 0, 0, 0, (i) => (view.pass === "shadow" ? this.casts : this.seen)[i] > 0, this.news));
    m.alwaysSelectAsActiveMesh = true;                                    // the pieces say what is in sight
    m.metadata = { names: h.rows.map((r) => r.name), seen: this.seen, casts: this.casts }; // for tools/landmarks.mjs
    return m;
  }

  /**
   * The good hulls instead of those for the first picture: the mesh between two pictures, its sheets one after the other in the place of their small copies.
   * The material stays. A texture that gets a new picture in Babylon's way costs a frame of 80 ms, in which every material of the city is asked for its program.
   */
  private async swap(was: Mesh, h: Hulls, coat: PBRMaterial): Promise<void> {
    await whenIdle()();
    const now = await this.far(h, coat);
    for (let i = 0; i < 1200 && !now.isReady(true); i++) await new Promise((r) => requestAnimationFrame(r));
    now.setEnabled(true);
    this.shadows?.addShadowCaster(now);
    this.shadows?.removeShadowCaster(was);
    was.dispose();
    for (const t of this.blurred.splice(0)) await sharper(t);
  }

  /** The meshes of one file. With all of its materials in `sheets` a worker unpacks it, and the page makes every material once. */
  private async load(name: string, glb: string, lods: ManifestEntry["lods"], materials: Sheets = this.sheets): Promise<Mesh[][]> {
    const kinds = { [name]: { family: name, glb, lods, size: [], min: [], max: [] } };
    return (await loadProps(this.scene, this.base, { kinds, materials }, [name])).get(name)?.lods ?? [];
  }

  /** Puts meshes where the building stands. */
  private put(name: string, at: Pick<Entry, "x" | "z" | "heading" | "base_y" | "wear">, meshes: Mesh[]): void {
    for (const m of meshes) {
      m.position.set(at.x, at.base_y, at.z);
      m.rotation.y = at.heading;
      m.freezeWorldMatrix();
      m.receiveShadows = true;
      m.isPickable = false;
      m.hasVertexAlpha = false; // alpha is light here (landmarkWear.ts)
      if (!m.isVerticesDataPresent("uv2")) m.setVerticesData("uv2", new Float32Array(m.getTotalVertices() * 2), false, 2);
      m.material = this.dress(name, at, m.material as PBRMaterial);
    }
  }

  /**
   * A building's own copy of a material all of them share. Every one has the same maps, if need be as one pixel, so that all landmarks are drawn by one
   * program, and that one is there with the hulls, before the first picture.
   */
  private dress(name: string, at: Pick<Entry, "wear">, from: PBRMaterial): PBRMaterial {
    const slot = from.name.replace(/\.\d+$/, ""), key = `${name}/${slot}`, have = this.one.get(key);
    if (have) return have;
    const px = (v: number) => {
      const t = RawTexture.CreateRGBATexture(new Uint8Array([v, v, v, 255]), 1, 1, this.scene, false, false, Texture.NEAREST_SAMPLINGMODE);
      t.gammaSpace = false;
      return t;
    };
    if (!this.pixel) {
      this.pixel = { clean: px(204), white: px(255), glow: px(255) };
      this.pixel.glow.gammaSpace = true;       // as the maps of the windows are; white is white either way
    }
    const m = new PBRMaterial(slot, this.scene), g = this.sheets[slot]?.glow, w = at.wear;
    m.transparencyMode = from.transparencyMode;
    m.enableSpecularAntiAliasing = from.enableSpecularAntiAliasing;
    m.albedoColor = from.albedoColor;
    m.albedoTexture = from.albedoTexture;
    m.bumpTexture = from.bumpTexture;
    m.metallic = from.metallic;
    m.roughness = from.roughness;
    m.metallicTexture = from.metallicTexture;
    m.useAmbientOcclusionFromMetallicTextureRed = m.useRoughnessFromMetallicTextureGreen = m.useMetallnessFromMetallicTextureBlue = true;
    m.useRoughnessFromMetallicTextureAlpha = false;
    m.invertNormalMapX = from.invertNormalMapX;
    m.invertNormalMapY = from.invertNormalMapY;
    if (/rooms_windows$/.test(slot)) m.indexOfRefraction = 2; // two panes, each with two sides that throw light back: 11 %, not 4
    m.emissiveTexture = this.pixel.glow;
    m.emissiveColor = Color3.Black();
    if (g && /_(windows|glow)$/.test(slot)) {
      if (g.map) {
        m.emissiveTexture = this.sheet(g.map, true);
      }
      m.emissiveColor = g.color ? Color3.FromHexString(g.color).toLinearSpace() : Color3.White();
      this.lit.set(m, g.strength);
      this.night = -1;
    }
    const room = this.furnished ? this.sheets[slot]?.rooms ?? null : null, wear = new Wear(m, this.env, this.pixel.clean, this.pixel.white, room?.halls ? this.hall(room.halls) : this.rooms, this.sky);
    wear.room = room;
    if (w) {
      const map = (url: string, srgb: boolean) => {
        const t = this.maps.get(url) ?? texture(this.base + url, this.scene, { invertY: false });
        this.maps.set(url, t);
        t.gammaSpace = srgb;
        t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
        t.anisotropicFilteringLevel = 8;
        return t;
      };
      wear.dirt = map(w.dirt, false);
      if (w.light) {
        wear.light = map(w.light, false);
        wear.shine(w.lux ?? 0, w.color ?? "#ffffff", w.one);
        m.metadata = { ...m.metadata, ownLight: true };         // haze.ts
      }
    }
    this.one.set(key, m);
    return m;
  }

  private hall(file: string): LayerTexture {
    const have = this.halls.get(file);
    if (have) return have;
    const t = new LayerTexture(this.scene, `landmark halls ${file}`), bundle = openBundle(this.base + file);
    t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
    this.halls.set(file, t);
    fillArray(t, 1024, Array.from({ length: HALLS }, (_, i) => `${this.base}h_${i}.webp`), { bundle, lenient: true }, turning() ? whenIdle() : undefined).catch((e) => console.error("the halls:", e));
    return t;
  }

  /** Makes the hands of the clocks once more, in the mesh with the material lm_hands: what came with the file only the card has, and it points to twelve. */
  private wind(a: Mark, { faces, hands }: Clock, meshes: Mesh[]): void {
    for (const mesh of meshes) {
      if (!mesh.material?.name.startsWith("lm_hands")) continue;
      const from: number[] = [], normal: number[] = [], index: number[] = [];
      for (const [x, y, z, rx, rz] of faces) hands.forEach(([long, wide, out, tail], k) => {
        const ring = [[-tail, -0.42], [0.3 * long, -0.32], [0.62 * long, -0.3], [0.74 * long, -0.85], [long, 0], [0.74 * long, 0.85], [0.62 * long, 0.3], [0.3 * long, 0.32], [-tail, 0.42]];
        const put = (up: number, side: number, d: number, n: number[]) => {   // rz, -rx is the way to whoever looks at the dial
          from.push(x + rz * d, y, z - rx * d, rx, rz, side * wide, up, k);
          normal.push(n[0] * rx + n[2] * rz, n[1], n[0] * rz - n[2] * rx);
          return from.length / 8 - 1;
        };
        const mid = put(0.7 * long, 0, out, [0, 0, 1]), rim = ring.map(([u, s]) => put(u, s, out, [0, 0, 1]));
        ring.forEach(([u, s], i) => {
          const j = (i + 1) % ring.length, [v, w] = ring[j], l = Math.hypot(v - u, (w - s) * wide), n = [(v - u) / l, (s - w) * wide / l, 0];
          const p = put(u, s, out, n), q = put(v, w, out, n), o = put(u, s, out - 0.06, n), e = put(v, w, out - 0.06, n);
          index.push(mid, rim[i], rim[j], p, o, q, q, o, e);
        });
      });
      const n = from.length / 8, now = new Float32Array(n * 3), black = new Float32Array(n * 4);
      for (let i = 0; i < n; i++) black.set([0.006, 0.007, 0.007, 0], i * 4);
      mesh.setVerticesData("position", now, true, 3);
      mesh.setVerticesData("normal", normal, false, 3);
      mesh.setVerticesData("color", black, false, 4);
      for (const kind of ["uv", "uv2"]) mesh.setVerticesData(kind, new Float32Array(n * 2), false, 2);
      mesh.setIndices(index, n);
      mesh.material = this.dress(`${a.name} hands`, {}, mesh.material as PBRMaterial);
      mesh.alwaysSelectAsActiveMesh = true;                               // four dials round a tower, and only near the building
      a.hands.push({ mesh, from: Float32Array.from(from), now });
      a.tick = -1;
    }
  }

  /** Sets the clocks: a small upload of some 400 corners every half minute of the game's day, and only where the building shows a form that has hands. */
  private tell(a: Mark): void {
    const t = Math.floor(this.env.hours * 120);
    if (t === a.tick || a.shown === a.forms.length) return;
    a.tick = t;
    const turn = [(t / 120) % 12 / 12, (t / 120) % 1].map((v) => v * 2 * Math.PI), c = turn.map(Math.cos), s = turn.map(Math.sin);
    for (const { mesh, from, now } of a.hands) {
      for (let i = 0, j = 0; j < now.length; i += 8, j += 3) {
        const k = from[i + 7], right = from[i + 5] * c[k] + from[i + 6] * s[k];
        now[j] = from[i] + right * from[i + 3];
        now[j + 1] = from[i + 1] - from[i + 5] * s[k] + from[i + 6] * c[k];
        now[j + 2] = from[i + 2] + right * from[i + 4];
      }
      mesh.updateVerticesData("position", now);
    }
  }

  private async fetch(a: Mark, l: number): Promise<void> {
    a.coming.add(l);
    try {
      const [meshes] = await this.load(a.name, a.forms[l].glb, [a.forms[l]]);
      if (!meshes?.length) return;
      this.put(a.name, a.entry, meshes);
      // shown only when all of it is on the card: what isn't would be a hole in the wall
      for (let i = 0; i < 1200 && !meshes.every((m) => m.isReady(true)); i++) await new Promise((r) => requestAnimationFrame(r));
      for (const m of meshes) {
        m.setEnabled(false);
        if (l === a.forms.length - 1) this.shadows?.addShadowCaster(m);
      }
      if (a.entry.clock) {
        this.wind(a, a.entry.clock, meshes);
        if (a.hands.length && !this.clocks.includes(a)) this.clocks.push(a);
      }
      a.lods[l] = meshes;
      a.shown = -1;
      this.free = 0;
    } finally { a.coming.delete(l); }
  }

  /**
   * Shows form `want`. Far off the shadow maps take the hull, near a building its middle form (the finer one if there is no other), so that columns and
   * cornices shade the wall behind them. All four maps take the same: the flat front of the hull would darken every wall that lies behind its plane.
   */
  private show(i: number, want: number): void {
    const a = this.all[i], last = a.forms.length - 1, close = want <= last && !!a.lods[last]?.length;
    a.shown = want;
    this.seen[i] = want > last ? 1 : 0;
    this.casts[i] = close ? 0 : 1;
    this.news.n++;
    a.lods.forEach((ms, l) => ms?.forEach((m) => {
      if (this.shadows && l === last) m.layerMask = want === l ? 0x0fffffff : 0; // hidden from the camera, but it throws the shadow
      m.setEnabled(want === l || (!!this.shadows && l === last && close));
    }));
  }

  /** Metres to the box round the building, not to its middle: City Hall is 128 m long. */
  private away(a: Mark, x: number, y: number, z: number): number {
    const { min, max, heading } = a.entry, c = Math.cos(heading), s = Math.sin(heading), dx = x - a.x, dz = z - a.z;
    const lx = dx * c - dz * s, lz = dx * s + dz * c;
    return Math.hypot(Math.max(min[0] - lx, 0, lx - max[0]), Math.max(0, y - a.y - 200), Math.max(min[2] - lz, 0, lz - max[2]));
  }

  update(x: number, y: number, z: number): void {
    const open = window.__street !== undefined || PICTURE; // before the first picture only what it needs
    this.free -= Math.hypot(x - this.x, y - this.y, z - this.z);
    this.x = x; this.y = y; this.z = z;
    if (this.free <= 0 || open !== this.open) {
      this.open = open;
      this.free = this.all.length ? 1e4 : 0;
      for (let i = 0; i < this.all.length; i++) {
        const a = this.all[i], d = this.away(a, x, y, z);
        let want = a.forms.length;
        for (let l = want - 1; l >= 0; l--) {
          const { to } = a.forms[l], ahead = to + (open ? AHEAD : 0), there = a.lods[l] !== null;
          if (d < ahead && !there && !a.coming.has(l)) this.fetch(a, l).catch((e) => { console.error(`${a.name}, form ${l}:`, e); a.lods[l] = []; });
          const edge = to * (a.shown === l ? 1.08 : 1);
          if (d < edge && a.lods[l]?.length) want = l;
          this.free = Math.min(this.free, Math.max(0.1, Math.abs(d - edge)), there ? 1e4 : Math.max(0.1, Math.abs(d - ahead)));
        }
        if (want !== a.shown) { this.show(i, want); this.free = 0; }      // its edges have moved
      }
    }
    for (const a of this.clocks) this.tell(a);
    this.looked = this.hulls;
    if (open && this.better) {
      const go = this.better;
      this.better = null;
      this.bettering = true;
      go().catch((e) => console.error("the good hulls:", e)).finally(() => { this.bettering = false; }); // else the coarse ones stay
    }
    const n = this.env.night;
    if (Math.abs(n - this.night) < 0.004) return;
    this.night = n;
    for (const [m, full] of this.lit) m.emissiveIntensity = full * n * (/_windows/.test(m.name) ? 0.3 : 0.75); // no office is lit on all floors
  }
}
