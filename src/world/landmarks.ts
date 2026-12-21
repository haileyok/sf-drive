import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import { texture } from "../core/net";
import { casterLayers } from "../core/shadowCull";
import { loadManifest, loadProps, type Manifest, type ManifestEntry, type SharedMaterial } from "../props-dev/loader";
import { Wear } from "./landmarkWear";

/** A form in a file of its own, and up to which distance it shows. */
type Form = ManifestEntry["lods"][0] & { glb: string; to: number };
/** What the manifest says of a landmark besides the usual (blender/landmarks/lkit.py, publish). `glb` holds the hull alone; `forms`: finest first. */
interface Entry extends ManifestEntry { x: number; z: number; heading: number; base_y: number; forms?: Form[]; clock?: Dial[]; wear?: Worn }
/** Dirt, and what the building's floodlights and lamps throw on it at night: `lux` where `light` is white (blender/landmarks/weather.py). */
interface Worn { dirt: string; light?: string; lux?: number; color?: string }
/** A clock face of the model: its middle x, y, z and the direction x, z to the right for someone who looks at it, in the frame of the file. */
type Dial = [number, number, number, number, number];
/** `glow`: what a material gives off after dark, a map or "#rrggbb"; `later`: larger maps of a hull, for when the building is near enough to need them */
type Sheets = Record<string, SharedMaterial & { glow?: { map?: string; color?: string; strength: number }; later?: { color: string; normal?: string; orm?: string; glow?: string } }>;

interface Mark {
  name: string; entry: Entry; x: number; y: number; z: number; forms: Form[];
  /** the meshes of each form, null until they are asked for; the hull comes last */
  lods: (Mesh[] | null)[];
  /** which forms are on their way */
  coming: Set<number>;
  /** the hull has its large maps, or they are on their way */
  sharp: boolean;
  shown: number;
  /** the hands of its clocks: each corner's place when they point to twelve, as metres to the right of the dial's middle, above it, and from the wall */
  hands: { mesh: Mesh; at: Dial[]; from: Float32Array; now: Float32Array }[];
  /** half minute the hands show */
  tick: number;
}

/** Forms are fetched this many metres before they show; within SHARP metres a hull gets its large maps. Both only once the first picture is there. */
const AHEAD = 250, SHARP = 1600;

/** Single buildings with a model of their own (docs/LANDMARKS.md). The generated houses in their place are left out by src/buildings. */
export class Landmarks {
  private readonly all: Mark[] = [];
  /** what gives off light after dark, with its full strength */
  private readonly lit = new Map<PBRMaterial, number>();
  private readonly maps = new Map<string, Texture>();
  private night = -1;
  private asked = false;
  private hulls = false;
  /** update() has looked for what is near since the hulls came */
  private looked = false;
  /** the materials of each building, by its name and the slot: they differ in their dirt and light */
  private readonly one = new Map<string, PBRMaterial>();
  private pixel: { clean: Texture; white: Texture } | null = null;
  private sheets: Sheets = {};
  private base = "";

  constructor(private readonly scene: Scene, private readonly env: Env, private readonly shadows: CascadedShadowGenerator | null) {}

  /** All hulls are there, and the finer forms of what stands near the camera. */
  get settled(): boolean { return this.looked && this.all.every((a) => !a.coming.size); }

  /** Has them loaded, the first time it is called. */
  start(): void {
    if (this.asked) return;
    this.asked = true;
    this.init().catch((e) => console.error("no landmarks:", e)).finally(() => { this.hulls = true; });
  }

  private async init(base = "assets/landmarks/"): Promise<void> {
    const manifest = await loadManifest(base) as Manifest & { sheets?: Sheets };
    this.base = base;
    this.sheets = manifest.sheets ?? {};
    await Promise.all(Object.entries(manifest.kinds).map(async ([name, e]) => {
      const [hull] = await this.load(name, e.glb, e.lods.slice(-1));
      if (hull?.length) this.place(name, e as Entry, hull);
    }));
  }

  /** The meshes of one file. With all of its materials in `sheets` a worker unpacks it, and the page makes every material once. */
  private async load(name: string, glb: string, lods: ManifestEntry["lods"]): Promise<Mesh[][]> {
    const kinds = { [name]: { family: name, glb, lods, size: [], min: [], max: [] } };
    return (await loadProps(this.scene, this.base, { kinds, materials: this.sheets }, [name])).get(name)?.lods ?? [];
  }

  /** Puts meshes where the building stands. */
  private put(name: string, at: Entry, meshes: Mesh[]): void {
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
  private dress(name: string, at: Entry, from: PBRMaterial): PBRMaterial {
    const slot = from.name.replace(/\.\d+$/, ""), key = `${name}/${slot}`, have = this.one.get(key);
    if (have) return have;
    const px = (v: number) => {
      const t = RawTexture.CreateRGBATexture(new Uint8Array([v, v, v, 255]), 1, 1, this.scene, false, false, Texture.NEAREST_SAMPLINGMODE);
      t.gammaSpace = false;
      return t;
    };
    this.pixel ??= { clean: px(204), white: px(255) };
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
    m.backFaceCulling = from.backFaceCulling;
    m.twoSidedLighting = from.twoSidedLighting;
    m.invertNormalMapX = from.invertNormalMapX;
    m.invertNormalMapY = from.invertNormalMapY;
    if (/rooms_windows$/.test(slot)) m.indexOfRefraction = 2; // two panes, each with two sides that throw light back: 11 %, not 4
    m.emissiveTexture = this.pixel.white;
    m.emissiveColor = Color3.Black();
    if (g && /_(windows|glow)$/.test(slot)) {
      if (g.map) {
        const t = m.emissiveTexture = texture(this.base + g.map, this.scene, { invertY: false });
        t.anisotropicFilteringLevel = 8;
      }
      m.emissiveColor = g.color ? Color3.FromHexString(g.color).toLinearSpace() : Color3.White();
      this.lit.set(m, g.strength);
      this.night = -1;
    }
    const wear = new Wear(m, this.env, this.pixel.clean, this.pixel.white), far = /_far_windows$/.test(slot); // a hull has both in its own sheets
    if (w && !far) {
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
        wear.shine(w.lux ?? 0, w.color ?? "#ffffff");
      }
    }
    this.one.set(key, m);
    return m;
  }

  private place(name: string, e: Entry, hull: Mesh[]): void {
    this.put(name, e, hull);
    this.cast(hull);
    const forms = e.forms ?? [];
    this.all.push({ name, entry: e, x: e.x, y: e.base_y, z: e.z, forms, lods: [...forms.map(() => null), hull], coming: new Set(), sharp: false, shown: -1, hands: [], tick: -1 });
  }

  /** Meshes that throw a shadow are always enabled; `show` hides them from the camera by their layer. */
  private cast(meshes: Mesh[]): void {
    if (!this.shadows) return;
    for (const m of meshes) {
      this.shadows.addShadowCaster(m);
      m.layerMask = 0;
      m.setEnabled(true);
    }
  }

  /** The large maps of a hull take the place of the small ones, all at once and only when they are on the card. */
  private async sharpen(a: Mark): Promise<void> {
    for (const m of a.lods[a.lods.length - 1]!) {
      const mat = m.material as PBRMaterial, big = this.sheets[mat.name]?.later;
      if (!big) continue;
      const get = (url: string | undefined, was: Texture | null) => new Promise<Texture | null>((done, fail) => {
        if (!url || !was) return done(null);
        const t = texture(this.base + url, this.scene, { invertY: false, onLoad: () => done(t), onError: (e) => fail(new Error(e)) });
        t.gammaSpace = was.gammaSpace;
        t.anisotropicFilteringLevel = was.anisotropicFilteringLevel;
      });
      const old = [mat.albedoTexture, mat.bumpTexture, mat.metallicTexture, mat.emissiveTexture] as (Texture | null)[];
      const [c, n, o, e] = await Promise.all([get(big.color, old[0]), get(big.normal, old[1]), get(big.orm, old[2]), get(big.glow, old[3])]);
      if (c) mat.albedoTexture = c;
      if (n) mat.bumpTexture = n;
      if (o) mat.metallicTexture = o;
      if (e) mat.emissiveTexture = e;
      [c, n, o, e].forEach((t, i) => { if (t) old[i]?.dispose(); });
    }
  }

  /** Takes the hands of the clocks apart, all of them in the mesh with the material lm_hands. */
  private wind(a: Mark, at: Dial[], meshes: Mesh[]): void {
    for (const mesh of meshes) {
      const p = mesh.material?.name.startsWith("lm_hands") && mesh.getVerticesData("position");
      if (!p) continue;
      const from = new Float32Array(p.length), now = Float32Array.from(p);
      for (let i = 0; i < p.length; i += 3) {
        const d = at.reduce((b, c) => Math.hypot(p[i] - c[0], p[i + 2] - c[2]) < Math.hypot(p[i] - b[0], p[i + 2] - b[2]) ? c : b);
        const x = p[i] - d[0], z = p[i + 2] - d[2];
        from[i] = x * d[3] + z * d[4];
        from[i + 1] = p[i + 1] - d[1];
        from[i + 2] = Math.abs(x * d[4] - z * d[3]);
      }
      mesh.setVerticesData("position", now, true);
      a.hands.push({ mesh, at, from, now });
      a.tick = -1;
    }
  }

  /** Sets the clocks: a small upload of about 400 corners every half minute of the game's day, and only where the building shows a form that has hands. */
  private tell(a: Mark): void {
    const t = Math.floor(this.env.hours * 120);
    if (t === a.tick || a.shown === a.lods.length - 1) return;
    a.tick = t;
    const hour = (t / 120) % 12 / 12 * 2 * Math.PI, minute = (t / 120) % 1 * 2 * Math.PI;
    const ch = Math.cos(hour), sh = Math.sin(hour), cm = Math.cos(minute), sm = Math.sin(minute);
    for (const { mesh, at, from, now } of a.hands) {
      for (let i = 0; i < from.length; i += 3) {
        const d = at.reduce((b, c) => Math.hypot(now[i] - c[0], now[i + 2] - c[2]) < Math.hypot(now[i] - b[0], now[i + 2] - b[2]) ? c : b);
        const low = from[i + 2] < 0.41, c = low ? ch : cm, s = low ? sh : sm; // the hour hand lies under the other
        const x = now[i] - d[0], z = now[i + 2] - d[2], was = x * d[3] + z * d[4], to = from[i] * c + from[i + 1] * s;
        now[i] += (to - was) * d[3];
        now[i + 2] += (to - was) * d[4];
        now[i + 1] = d[1] - from[i] * s + from[i + 1] * c;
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
      if (l === a.forms.length - 1) this.cast(meshes);
      if (a.entry.clock) this.wind(a, a.entry.clock, meshes);
      a.lods[l] = meshes;
      a.shown = -1;
    } finally { a.coming.delete(l); }
  }

  /**
   * Shows form `want`. Far off the shadow maps take the hull, near a building its middle form (the finer one if there is no other), so that columns and
   * cornices shade the wall behind them. All four maps take the same: the flat front of the hull would darken every wall that lies behind its plane.
   */
  private show(a: Mark, want: number): void {
    const last = a.lods.length - 1, close = want < last && !!a.lods[last - 1];
    a.shown = want;
    a.lods.forEach((ms, l) => ms?.forEach((m) => {
      if (this.shadows && l >= last - 1) {
        m.layerMask = want === l ? 0x0fffffff : 0;
        if (l < last) m.setEnabled(close);
        casterLayers.set(m, Array(4).fill(l < last || !close));
      } else m.setEnabled(want === l);
    }));
  }

  /** Metres to the box round the building, not to its middle: City Hall is 128 m long. */
  private away(a: Mark, x: number, y: number, z: number): number {
    const { min, max, heading } = a.entry, c = Math.cos(heading), s = Math.sin(heading), dx = x - a.x, dz = z - a.z;
    const lx = dx * c - dz * s, lz = dx * s + dz * c;
    return Math.hypot(Math.max(min[0] - lx, 0, lx - max[0]), Math.max(0, y - a.y - 200), Math.max(min[2] - lz, 0, lz - max[2]));
  }

  update(x: number, y: number, z: number): void {
    const shown = window.__street !== undefined; // before the first picture only what it needs
    for (const a of this.all) {
      const d = this.away(a, x, y, z);
      let want = a.lods.length - 1;
      for (let l = want - 1; l >= 0; l--) {
        const to = a.forms[l].to;
        if (d < to + (shown ? AHEAD : 0) && !a.lods[l] && !a.coming.has(l)) this.fetch(a, l).catch((e) => { console.error(`${a.name}, form ${l}:`, e); a.lods[l] = []; });
        if (d < to * (a.shown === l ? 1.08 : 1) && a.lods[l]?.length) want = l;
      }
      if (!a.sharp && shown && d < SHARP) {
        a.sharp = true;
        this.sharpen(a).catch((e) => console.error(`${a.name}, large maps:`, e));
      }
      if (want !== a.shown) this.show(a, want);
      if (a.hands.length) this.tell(a);
    }
    this.looked = this.hulls;
    const n = this.env.night;
    if (Math.abs(n - this.night) < 0.004) return;
    this.night = n;
    for (const [m, full] of this.lit) m.emissiveIntensity = full * n * (/_windows/.test(m.name) ? 0.3 : 0.75); // no office is lit on all floors
  }
}
