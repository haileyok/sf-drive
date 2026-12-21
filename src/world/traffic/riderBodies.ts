import { Buffer, VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import type { DataBuffer } from "@babylonjs/core/Buffers/dataBuffer";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import { Constants } from "@babylonjs/core/Engines/constants";
import type { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { Material } from "@babylonjs/core/Materials/material";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { RawTexture2DArray } from "@babylonjs/core/Materials/Textures/rawTexture2DArray";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Geometry } from "@babylonjs/core/Meshes/geometry";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { track } from "../../core/progress";
import { casterLayers } from "../../core/shadowCull";
import { fillArray, LayerTexture, loadArray } from "../../core/textures";
import { byChoice, view } from "../../core/view";
import { CLOTHS, CROWD_FRAGMENT, LOOK_WIDE, PALETTES, WIDE } from "../people/crowdShade";

/*
 * Who sits on the bicycles: people of the same make as those on foot (docs/PEOPLE.md: corners, 24 bones, pictures, clips), but placed by riders.ts in every
 * picture, for they ride among the cars and lean with their bicycles. Within `MIDDLE` metres they take the place of the plain figures in riders.bin.
 */

/** People on the card at once, and numbers for each: twice (now, and in the last picture) x, y, z, heading;  pitch, roll of the first pose, roll of the second, look;
 *  first pose: two rows of the clips, how far from one to the other, its share;  second pose: the same, but colours in place of the share. */
export const BODIES = 12, NUMBERS = 32;
const PARTS = ["skin", "hair", "top", "jacket", "legs", "shoes", "helmet"] as const, WOVEN = ["top", "jacket", "legs", "shoes", "bag", "skin"] as const;

interface Range { corner: number; corners: number; tri: number; tris: number; file: string }
export interface Clip { first: number; moments: number; seconds: number }
type Files = Record<"colour" | "tint" | "bump" | "hollow", string>;
/** One look in riders.json. `bike`: which of the ten bicycles it sits on (contacts.json, blender/props/kerb/rider.py --fit); `clips`: names in the list of clips. */
export interface BodyFile {
  name: string; bike: number; /** metres that its saddle is pulled out */ saddle?: number; /** 1024 for the finer form, 512 for the other */ pictures: Files; far: Files; tint: Partial<Record<(typeof PARTS)[number], number[][]>>; /** kind of cloth, a name of the list in the file */ cloth?: Partial<Record<(typeof WOVEN)[number], string>>;
  clips: Record<"ride" | "stop" | "right" | "left", string>; forms: [Range, Range];
}
interface BodiesFile { moves: string; rows: number; clips: Record<string, Clip>; looks: BodyFile[]; /** pictures of threads, as in people.json */ cloth?: Record<string, { slope: string; rough: string }>; /** 2: hair and lashes of the finer form are drawn from both sides, as in people.json */ sides?: number }
export interface Body { look: number; saddle: number; ride: Clip; stop: Clip; right: Clip; left: Clip; choices: number[] }

const VERTEX = /* glsl */ `
uniform highp usampler2D rbCorners; uniform highp sampler2D rbMoves; uniform highp sampler2D rbLooks;
uniform highp vec4 rbWho[${BODIES * NUMBERS / 4}]; uniform highp vec3 rbDraw;
vec3 cwP = vec3(0.0); vec3 cwN = vec3(0.0, 1.0, 0.0); vec3 cwWas = vec3(0.0); vec2 cwUV = vec2(0.0); float cwPart = 0.0; float cwLook = 0.0; vec3 cwTint = vec3(0.5); vec3 cwAt = vec3(0.0); float cwCloth = 0.0;
/** one pose: rows a.x and a.y of the clips, a.z of the way between them */
void rbPose(vec4 a, uint bones, vec3 w, float roll, float share, vec4 r, vec3 n, inout vec3 p, inout vec3 m) {
  if (share < 0.004) return;
  vec4 x = vec4(0.0), y = x, z = x;
  for (int i = 0; i < 6; i++) {
    float q = w[i >> 1] * ((i & 1) == 0 ? 1.0 - a.z : a.z);
    if (q < 0.004) continue;
    int b = int((bones >> (5u * uint(i >> 1))) & 31u) * 3, k = int((i & 1) == 0 ? a.x : a.y);
    x += texelFetch(rbMoves, ivec2(b, k), 0) * q; y += texelFetch(rbMoves, ivec2(b + 1, k), 0) * q; z += texelFetch(rbMoves, ivec2(b + 2, k), 0) * q;
  }
  vec3 s = vec3(dot(x, r), dot(y, r), dot(z, r)), d = vec3(dot(x.xyz, n), dot(y.xyz, n), dot(z.xyz, n));
  float c = cos(roll), e = sin(roll);
  p += share * vec3(c * s.x - e * s.y, e * s.x + c * s.y, s.z); m += share * vec3(c * d.x - e * d.y, e * d.x + c * d.y, d.z);
}
/** a corner in the world; o: where the numbers of this body begin */
vec3 rbPlace(int o, uint bones, vec3 w, vec4 r, inout vec3 n) {
  vec4 at = rbWho[o], q = rbWho[o + 1], a = rbWho[o + 2], b = rbWho[o + 3];
  vec3 p = vec3(0.0), m = vec3(0.0);
  rbPose(a, bones, w, q.y, a.w, r, n, p, m); rbPose(b, bones, w, q.z, 1.0 - a.w, r, n, p, m);
  float c = cos(q.x), s = sin(q.x);
  p.yz = vec2(c * p.y - s * p.z, s * p.y + c * p.z); m.yz = vec2(c * m.y - s * m.z, s * m.y + c * m.z);
  c = cos(at.w); s = sin(at.w);
  n = vec3(c * m.x + s * m.z, m.y, c * m.z - s * m.x);
  return at.xyz + vec3(c * p.x + s * p.z, p.y, c * p.z - s * p.x);
}
/** rbDraw: first body, first corner of its look, form */
void rbCorner(bool old) {
  int o = (int(rbDraw.x + 0.5) + gl_InstanceID) * ${NUMBERS / 4}, c = int(rbDraw.y + 0.5) + gl_VertexID;
  uvec4 q = texelFetch(rbCorners, ivec2(c & ${WIDE - 1}, c >> 11), 0);
  vec4 r = vec4(vec3(q.x & 0xffffu, q.x >> 16u, q.y & 0xffffu) * (2.2 / 65535.0) - vec3(1.1, 0.1, 1.1), 1.0);
  vec2 e = vec2((q.y >> 16u) & 0xffu, q.y >> 24u) * (2.0 / 255.0) - 1.0, w = vec2((q.w >> 19u) & 127u, q.w >> 26u) / 127.0;
  vec3 m = vec3(e.x, 1.0 - abs(e.x) - abs(e.y), e.y), ws = vec3(1.0 - w.x - w.y, w);
  if (m.y < 0.0) m.xz = (1.0 - abs(m.zx)) * vec2(m.x < 0.0 ? -1.0 : 1.0, m.z < 0.0 ? -1.0 : 1.0);
  cwUV = vec2(q.z & 0xffffu, q.z >> 16u) / 65535.0;
  int part = int((q.w >> 15u) & 15u), pal = part == 9 ? 6 : part;
  cwPart = part == 9 ? 5.0 : float(part);                                          // a helmet has a colour of its own and shines like a shoe
  cwLook = rbWho[o + 1].w;
  cwAt = r.xyz;
  if (part != 1 && part < 7) { bool own = part > 1 && part < 6; vec4 h = texelFetch(rbLooks, ivec2(own ? ${CLOTHS} : ${CLOTHS + 1}, int(cwLook + 0.5)), 0); cwCloth = own ? h[part - 2] : part == 6 ? h.x : h.y; }
  vec3 n = m;
  cwP = rbPlace(o, q.w, ws, r, n); cwN = normalize(n);
  cwWas = old ? rbPlace(o + 4, q.w, ws, r, m) : cwP;
  if (part < 6 || part == 9) { int pick = int(floor(rbWho[o + 3].w / exp2(3.0 * float(pal)))) & 7; cwTint = texelFetch(rbLooks, ivec2(${PALETTES} + pal * 8 + pick, int(cwLook + 0.5)), 0).rgb; }
}`;

const CODE = {
  CUSTOM_VERTEX_DEFINITIONS: `${VERTEX}
varying vec2 vCwUv; varying vec2 vCwGo; varying vec3 vCwAt; flat varying vec4 vCwTint; flat varying vec3 vCwOf;`,
  CUSTOM_VERTEX_UPDATE_POSITION: "rbCorner(true); positionUpdated = cwP;",
  CUSTOM_VERTEX_UPDATE_NORMAL: "normalUpdated = cwN;",
  // in the shadow maps they are coarser: a point asks for its shade a little outside
  CUSTOM_VERTEX_UPDATE_WORLDPOS: "worldPos.xyz += cwN * 0.012 - rbSun.xyz * mix(0.12, 0.02, smoothstep(0.12, 0.40, -dot(cwN, rbSun.xyz)));",
  CUSTOM_VERTEX_MAIN_END: /* glsl */ `
    vec4 rb_a = viewProjection * vec4(cwP, 1.0), rb_b = viewProjection * vec4(cwWas, 1.0);
    vCwGo = min(rb_a.w, rb_b.w) > 0.1 ? (rb_a.xy / rb_a.w - rb_b.xy / rb_b.w) * vec2(960.0, 540.0) : vec2(0.0);
    vCwUv = cwUV; vCwTint = vec4(cwTint, cwPart); vCwOf = vec3(cwLook, rbDraw.z, cwCloth); vCwAt = cwAt; gl_Position = rb_a;`,
};
const SHADE = {
  vertexSource: `precision highp float; precision highp int;
${VERTEX}
uniform mat4 see; uniform float thin;
void main(void) {
  rbCorner(false);
  vec4 p = see * vec4(cwP - cwN * thin, 1.0);
  gl_Position = vec4(p.xy, clamp(p.z, 0.0, 1.0), 1.0);
}`,
  fragmentSource: "precision highp float; void main(void) { gl_FragColor = vec4(1.0); }",
};

type Shapes = Record<"rbCorners" | "rbMoves" | "rbLooks", BaseTexture>;
type Pictures = Record<"cwColour" | "cwBump", BaseTexture>;

class BodiesPlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial, private readonly of: () => Record<string, BaseTexture>[]) {
    super(m, "RiderBodies", 190, { SFBODIES: false }, false);
    this._pluginManager._addPlugin(this);
    this._enable(true);
  }
  override getClassName() { return "BodiesPlugin"; }
  override prepareDefines(d: MaterialDefines) { (d as unknown as { SFBODIES: boolean }).SFBODIES = true; }
  override getSamplers(s: string[]) { s.push("rbCorners", "rbMoves", "rbLooks", "cwColour", "cwBump", "cwWeave"); }
  override getUniforms() { return { ubo: [{ name: "rbSun", size: 4, type: "vec4" }], vertex: "uniform highp vec4 rbSun;", externalUniforms: ["rbWho", "rbDraw", "cwDraw"] }; }
  override bindForSubMesh(u: UniformBuffer, scene: Scene) {
    const d = (scene.lights[0] as DirectionalLight).direction, n = Math.hypot(d.x, d.y, d.z) || 1;
    u.updateFloat4("rbSun", d.x / n, d.y / n, d.z / n, 0);
    for (const all of this.of()) for (const [k, t] of Object.entries(all)) u.setTexture(k, t);
  }
  override getCustomCode(type: string): Record<string, string> { return type === "vertex" ? CODE : CROWD_FRAGMENT; }
}

type Engine = AbstractEngine & { _gl: WebGL2RenderingContext; _currentEffect: Effect; applyStates(): void; _reportDrawCall(n?: number): void; bindVertexArrayObject(v: WebGLVertexArrayObject, i: DataBuffer | null): void };
interface Shape { _bind(e: Effect, i?: DataBuffer | null): void; _vertexArrayObjects: Record<string, WebGLVertexArrayObject> | null; getIndexBuffer(): DataBuffer | null }
/** Bodies with the same look and form, which stand one after the other in `who`. */
interface Run { look: number; form: number; first: number; n: number; x: number; y: number; z: number; r: number }

const get = async (url: string): Promise<Response> => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r; };

export class RiderBodies {
  readonly who = new Float32Array(BODIES * NUMBERS);
  n = 0;
  /** for each bicycle those who ride it; empty until they have come */
  readonly on: Body[][] = [];
  private readonly runs: Run[] = [];
  private many = 0;
  private readonly seen: Run[] = [];
  /** for each look the first corner of its two forms, and the first index and how many */
  private readonly forms: { corner: number; at: number; count: number }[][] = [];
  private shapes: Shapes;
  /** for the finer form and for the other */
  private pictures: [Pictures, Pictures];
  private weave: { cwWeave: BaseTexture };
  private readonly engine: Engine;
  private readonly shade: Effect;
  private readonly bound = new Map<Effect, WebGLVertexArrayObject>();
  private mesh: Mesh;
  private known = false;
  private both = false;

  /** Made while the loading screen is there, so that both programs are; the people come later (`load`). */
  constructor(private readonly scene: Scene, private readonly shadows: CascadedShadowGenerator | null) {
    const engine = (this.engine = scene.getEngine() as unknown as Engine), C = Constants, m = new PBRMaterial("rider bodies", scene), none = (): BaseTexture =>
      new RawTexture2DArray(new Uint8Array(4), 1, 1, 1, C.TEXTUREFORMAT_RGBA, scene, false, false, Texture.NEAREST_SAMPLINGMODE);
    this.shapes = {
      rbCorners: this.raw("rider corners", new Uint32Array(4), 1, 1, C.TEXTUREFORMAT_RGBA_INTEGER, C.TEXTURETYPE_UNSIGNED_INTEGER), rbMoves: this.raw("rider moves", new Uint16Array(4), 1, 1, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_HALF_FLOAT),
      rbLooks: this.raw("rider looks", new Float32Array(4), 1, 1, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_FLOAT) };
    this.pictures = [{ cwColour: none(), cwBump: none() }, { cwColour: none(), cwBump: none() }];
    this.weave = { cwWeave: none() };
    m.metallic = 0; m.roughness = 0.8; m.maxSimultaneousLights = 4;
    new BodiesPlugin(m, () => [this.shapes, this.pictures[0], this.weave]);
    this.shade = engine.createEffect(SHADE, [], ["see", "thin", "rbWho", "rbDraw"], Object.keys(this.shapes), "") as Effect;
    this.mesh = this.build(new Uint16Array([0, 1, 2]), 3);
    this.mesh.material = m;
    byChoice(this.mesh, { pick: () => this.pick(), draw: () => (view.pass === "picture" ? this.draw() : this.cast()), get drawn() { return 0; } });
    shadows?.addShadowCaster(this.mesh, false);
  }

  private readonly raw = (name: string, data: ArrayBufferView, w: number, h: number, format: number, type: number): RawTexture => {
    const t = new RawTexture(data, w, h, format, this.scene, false, false, Texture.NEAREST_SAMPLINGMODE, type);
    t.name = name; t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
    return t;
  };

  /** The shader takes its corners from a texture, but Babylon wants a place and a direction for each: zeros. */
  private build(tris: Uint16Array, corners: number): Mesh {
    const { scene, engine } = this, mesh = new Mesh("rider bodies", scene), box = new BoundingInfo(new Vector3(-2, 0, -2), new Vector3(2, 2, 2));
    this.fill(mesh, tris, corners, box, engine);
    mesh.setBoundingInfo(box);
    mesh.sideOrientation = Material.CounterClockWiseSideOrientation;     // as the pedestrians' triangles run
    mesh.isPickable = false; mesh.receiveShadows = true; mesh.alwaysSelectAsActiveMesh = true; mesh.doNotSyncBoundingInfo = true;
    casterLayers.set(mesh, [true, true, true, false]);
    return mesh;
  }
  private fill(mesh: Mesh, tris: Uint16Array, corners: number, box: BoundingInfo, engine: Engine): void {
    const g = Geometry.CreateGeometryForMesh(mesh), buf = new Buffer(engine, new Int8Array(corners * 4), false, 0, false, false, true);
    g.useBoundingInfoFromGeometry = true;
    (g as unknown as { _boundingInfo: BoundingInfo })._boundingInfo = box;
    [VertexBuffer.PositionKind, VertexBuffer.NormalKind].forEach((kind, i) => mesh.setVerticesBuffer(new VertexBuffer(engine, buf, kind, false, false, 4, false, 0, 3, Constants.BYTE, true, true, 1, i === 0), true, corners));
    (buf as unknown as { _data: null })._data = null;
    mesh.setIndices(tris, corners);
  }

  /** Everybody, one after the other, each when `turn` says so. */
  async load(dir: string, turn: () => Promise<void>): Promise<void> {
    const { moves, rows, clips, looks, cloth = {}, sides } = await track("props", get(dir + "riders.json").then((r) => r.json() as Promise<BodiesFile>)), C = Constants;
    const rowsOf = new Uint16Array(await track<ArrayBuffer>("props", get(dir + moves).then((r) => r.arrayBuffer()))), files = new Map<string, ArrayBuffer>();
    for (const { file } of looks.flatMap((l) => l.forms)) if (!files.has(file)) { await turn(); files.set(file, await track("props", get(dir + file).then((r) => r.arrayBuffer()))); }
    const all = looks.flatMap((l) => l.forms), nc = all.reduce((n, f) => n + f.corners, 0), nt = all.reduce((n, f) => n + f.tris * 3, 0), h = Math.ceil(nc / WIDE), most = Math.max(...all.map((f) => f.corners));
    const corners = new Uint32Array(h * WIDE * 4), tris = new Uint16Array(nt), table = new Float32Array(LOOK_WIDE * looks.length * 4);
    const threads = Object.keys(cloth);
    this.both = sides === 2;
    let c = 0, t = 0;
    looks.forEach((l, i) => {
      this.forms.push(l.forms.map((f) => {
        const file = files.get(f.file)!, many = new Uint32Array(file, 0, 1)[0];
        corners.set(new Uint32Array(file, 8 + f.corner * 16, f.corners * 4), c * 4); tris.set(new Uint16Array(file, 8 + many * 16 + f.tri * 6, f.tris * 3), t);
        const o = { corner: c, at: t, count: f.tris * 3 };
        c += f.corners; t += f.tris * 3;
        return o;
      }));
      WOVEN.forEach((p, k) => { table[(i * LOOK_WIDE + CLOTHS) * 4 + k] = 1 + threads.indexOf(l.cloth?.[p] ?? ""); });
      PARTS.forEach((p, k) => (l.tint[p]?.length ? l.tint[p] : [[0.5, 0.5, 0.5]]).slice(0, 8).forEach((q, j) => table.set(q, (i * LOOK_WIDE + PALETTES + k * 8 + j) * 4)));
    });
    const picture = async (name: string, size: number, set: "pictures" | "far", a: "colour" | "bump", b: "tint" | "hollow") => {
      const p = new LayerTexture(this.scene, name);
      p.wrapU = p.wrapV = Texture.CLAMP_ADDRESSMODE; p.anisotropicFilteringLevel = 8;
      await fillArray(p, size, looks.map((l) => dir + l[set][a]), { alpha: looks.map((l) => dir + l[set][b]) }, turn);
      return p as unknown as BaseTexture;
    };
    const set = async (size: number, of: "pictures" | "far"): Promise<Pictures> => ({ cwColour: await picture(`rider colour ${size}`, size, of, "colour", "tint"), cwBump: await picture(`rider bump ${size}`, size, of, "bump", "hollow") });
    const far = await set(512, "far"), near = await set(1024, "pictures");
    if (threads.length) {
      const w = Object.values(cloth), t = await loadArray(this.scene, "rider cloth", 512, w.map((q) => dir + q.slope), w.map((q) => dir + q.rough));
      this.weave.cwWeave.dispose();
      this.weave = { cwWeave: t as unknown as BaseTexture };
    }
    await turn();
    const old = [this.shapes, ...this.pictures].flatMap((o) => Object.values(o));
    this.shapes = {
      rbCorners: this.raw("rider corners", corners, WIDE, h, C.TEXTUREFORMAT_RGBA_INTEGER, C.TEXTURETYPE_UNSIGNED_INTEGER), rbMoves: this.raw("rider moves", rowsOf, 72, rows, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_HALF_FLOAT),
      rbLooks: this.raw("rider looks", table, LOOK_WIDE, looks.length, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_FLOAT) };
    this.pictures = [near, far];
    for (const o of old) o.dispose();
    this.bound.clear();
    this.fill(this.mesh, tris, most, this.mesh.getBoundingInfo(), this.engine);
    looks.forEach((l, look) => {
      const of = (k: keyof BodyFile["clips"]) => { const e = clips[l.clips[k]]; if (!e) throw new Error(`riders.json: ${l.name} has no clip ${k}`); return e; };
      (this.on[l.bike] ??= []).push({ look, saddle: l.saddle ?? 0, ride: of("ride"), stop: of("stop"), right: of("right"), left: of("left"), choices: PARTS.map((p) => Math.min(8, l.tint[p]?.length || 1)) });
    });
  }

  /** The next body of `who` has this look and form. */
  put(look: number, form: number, x: number, y: number, z: number): void {
    let r = this.many ? this.runs[this.many - 1] : null;
    if (!r || r.look !== look || r.form !== form) {
      r = this.runs[this.many] ??= {} as Run;
      this.many++;
      r.look = look; r.form = form; r.first = this.n; r.n = 0; r.x = x; r.y = y + 0.9; r.z = z; r.r = 1.8;
    } else r.r = Math.max(r.r, Math.hypot(x - r.x, y + 0.9 - r.y, z - r.z) + 1.8);
    r.n++;
    this.n++;
  }
  clear(): void { this.n = this.many = 0; }
  done(): void { const on = this.n > 0 || !this.known; if (this.mesh.isEnabled() !== on) this.mesh.setEnabled(on); }

  private pick(): boolean {
    const { seen } = this;
    seen.length = 0;
    if (view.pass === "mirror") return false;
    for (let i = 0; i < this.many; i++) { const r = this.runs[i]; if (view.sees(r.x - r.r, r.y - r.r, r.z - r.r, r.x + r.r, r.y + r.r, r.z + r.r)) seen.push(r); }
    return seen.length > 0 && (view.pass === "picture" || this.shade.isReady()) || (view.pass === "picture" && !this.known);
  }
  private draw(): void {
    this.known = true;
    this.pass(this.engine._currentEffect, 0, this.pictures);
  }
  private cast(): void {
    const see = this.shadows!.getCascadeTransformMatrix(view.map), fx = this.shade;
    if (!see) return;
    this.engine.enableEffect(fx);
    for (const [k, t] of Object.entries(this.shapes)) fx.setTexture(k, t);
    fx.setMatrix("see", see);
    fx.setFloat("thin", 0.006);
    this.pass(fx, 1);
  }
  /** `coarse`: no finer form than this; `pictures`: of each form, those of the first are on. */
  private pass(fx: Effect, coarse: number, pictures?: [Pictures, Pictures]): void {
    const e = this.engine, gl = e._gl, { seen } = this;
    if (!seen.length) return;
    const shape = this.mesh.geometry as unknown as Shape;
    let vao = this.bound.get(fx);
    if (!vao) { shape._bind(fx); this.bound.set(fx, (vao = shape._vertexArrayObjects![fx.key])); }
    e.bindVertexArrayObject(vao, shape.getIndexBuffer());                 // through Babylon, so that it knows what is bound
    fx.setFloatArray4("rbWho", this.who);
    e.applyStates();
    let on = 0;
    for (const r of seen) {
      const form = Math.max(coarse, r.form);
      if (pictures && form !== on) for (const [k, t] of Object.entries(pictures[(on = form)])) fx.setTexture(k, t);
      const { corner, at, count } = this.forms[r.look][form];
      fx.setFloat3("rbDraw", r.first, corner, form);
      if (pictures) fx.setFloat4("cwDraw", 0, form, this.scene.getRenderId() % 61 / 61, 0);   // hair has another grain in every picture
      const both = this.both && pictures && !form;
      if (both) gl.disable(gl.CULL_FACE);
      gl.drawElementsInstanced(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, at * 2, r.n);
      if (both) gl.enable(gl.CULL_FACE);
      this.scene._activeIndices.addCount(count * r.n, false);
    }
    if (on) for (const [k, t] of Object.entries(pictures![0])) fx.setTexture(k, t);
    e._reportDrawCall(seen.length);
  }
}
