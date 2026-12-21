import { Buffer, VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import type { DataBuffer } from "@babylonjs/core/Buffers/dataBuffer";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import { Constants } from "@babylonjs/core/Engines/constants";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { Material } from "@babylonjs/core/Materials/material";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Geometry } from "@babylonjs/core/Meshes/geometry";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { NIGHT } from "../../core/accents";
import { CROWD_GLSL } from "../../core/movers";
import { casterLayers } from "../../core/shadowCull";
import { inTurns } from "../../core/turns";
import { byChoice, view } from "../../core/view";
import { slotMaterial } from "../../props-dev/loader";

/*
 * What people on bicycles look like (riders.ts moves them). All of it is one mesh with one program: each corner knows which part it belongs to, a wheel, a
 * thigh, a pedal, and the card turns the parts. So the page's own thread only says where somebody is and how the cranks stand: twenty numbers for each.
 */

/** Riders on the card at once, and numbers for each: `FIELDS` below. */
export const ROOM = 18, FIELDS = 20;
export const NONE = 1e9;
/** Radians that a bicycle leans when a foot is on the ground. */
export const LEAN = 0.21;

/** One look in riders.bin (blender/props/kerb/rider.py), measures of the bicycle in metres, places as [y up, z ahead]. */
export interface LookFile {
  key: string; axle: number[]; hip: number[]; thigh: number; shin: number; crank: number; foot: number; post: number[]; hubs: number[][]; top: number; length: number;
  /** first byte and how many of its corners, and of its triangles' numbers; for each of the three forms the first number, how many, and how many of them are the bicycle alone */
  corners: number[]; tris: number[]; forms: number[][];
}

/**
 * rdWho, five for each rider:  0 x, y, z, heading  1 pitch, roll, cranks, foot on the ground (0..1)  2 way the wheels have rolled, how far they rolled since the last
 * picture, how far the cranks and the heading have turned since  3 colour of the top, lamps (whole: 0..255 of the front one; rest: of the rear one)
 * 4 way since the last picture, x, y, z, and how far it has tipped over since
 */
const VERTEX = /* glsl */ `
attribute vec2 rdPart; attribute float rdSky;
uniform highp vec4 rdWho[${ROOM * 5}]; uniform highp vec4 rdRig[4]; uniform highp vec3 rdRun;
vec3 rdP = vec3(0.0); vec3 rdN = vec3(0.0, 1.0, 0.0); vec3 rdWas = vec3(0.0); vec4 rdTint = vec4(1.0);
/** turned in the plane one rides in: what is ahead goes up */
vec3 rdTurn(vec3 p, float a) { float c = cos(a), s = sin(a); return vec3(p.x, c * p.y + s * p.z, c * p.z - s * p.y); }
/** a corner of part b, in the frame of the bicycle */
void rdLimb(int b, float crank, float foot, float way, inout vec3 p, inout vec3 n) {
  if (b == 0) return;
  if (b == 12) { p.yz += rdRun.yz; return; }                         // the saddle, for longer legs
  if (b < 3) { vec3 h = b == 1 ? rdRig[2].yzw : rdRig[3].xyz; float a = -way / h.z; p = rdTurn(p, a) + vec3(0.0, h.xy); n = rdTurn(n, a); return; }
  if (b == 9) { p = rdTurn(p, crank) + vec3(0.0, rdRig[0].xy); n = rdTurn(n, crank); return; }
  float side = (b & 1) == (b > 9 ? 0 : 1) ? 1.0 : -1.0, s = sin(crank) * side, c = cos(crank) * side, tilt = 0.1 + 0.3 * max(0.0, s);
  vec3 at = vec3(rdRig[0].w * side, rdRig[0].x - s * rdRig[0].z, rdRig[0].y - c * rdRig[0].z);
  if (b > 9) { p = rdTurn(p, -tilt * 0.6) + at; n = rdTurn(n, -tilt * 0.6); return; }
  vec3 hip = vec3(rdRig[1].x * side, rdRig[1].yz);
  at.y += 0.012;
  if (side > 0.0 && foot > 0.001) {                                  // the right one goes to the ground beside the wheel, on tiptoe
    float down = foot * foot * (3.0 - 2.0 * foot);
    at += (vec3(0.34, 0.34 * ${Math.tan(LEAN).toFixed(4)} + 0.055, hip.z + 0.2) - at) * down;
    at.y += 0.12 * sin(3.1416 * down); tilt += (0.72 - tilt) * down;
  }
  if (b > 6) { p = rdTurn(p, -tilt) + at; n = rdTurn(n, -tilt); return; }
  float ct = cos(tilt), st = sin(tilt), t = rdRig[1].w, h = rdRig[2].x;
  vec3 e = at + vec3(0.0, 0.105 * st + 0.087 * ct, 0.087 * st - 0.105 * ct) - hip;
  float far = length(e), l = min(far, (t + h) * 0.995), u = (t * t - h * h + l * l) / (2.0 * l);
  e /= far;
  vec3 q = vec3(0.1 * side, 0.2, 1.0);                               // the knee: ahead, a little to the side, square to the line from hip to ankle
  q -= e * dot(q, e); q *= sqrt(max(0.0, t * t - u * u)) / length(q);
  vec3 knee = hip + e * u + q, a = b < 5 ? hip : knee, z = b < 5 ? knee : hip + e * l, up = normalize(a - z), x = normalize(vec3(1.0, 0.0, 0.0) - up * up.x), f = cross(x, up);
  p = a + p.x * x + p.y * up + p.z * f; n = n.x * x + n.y * up + n.z * f;
}
vec3 rdBody(vec3 p, float heading, float pitch, float roll) {
  float c = cos(roll), s = sin(roll); p.xy = vec2(c * p.x - s * p.y, s * p.x + c * p.y);
  c = cos(pitch); s = sin(pitch); p.yz = vec2(c * p.y - s * p.z, s * p.y + c * p.z);
  c = cos(heading); s = sin(heading); return vec3(c * p.x + s * p.z, p.y, c * p.z - s * p.x);
}
void rdCorner(vec3 at, vec3 dir, bool old) {
  int i = (int(rdRun.x + 0.5) + gl_InstanceID) * 5, b = int(rdPart.x + 0.5);
  vec4 a = rdWho[i], r = rdWho[i + 1], w = rdWho[i + 2];
  rdTint = rdWho[i + 3];
  vec3 p = at * SCALE, n = dir;
  rdLimb(b, r.z, r.w, w.x, p, n);
  rdP = a.xyz + rdBody(p, a.w, r.x, r.y); rdN = normalize(rdBody(n, a.w, r.x, r.y));
  rdWas = rdP;
  if (!old) return;
  vec4 d = rdWho[i + 4];
  p = at * SCALE; n = dir;
  rdLimb(b, r.z - w.z, r.w, w.x - w.y, p, n);
  rdWas = a.xyz - d.xyz + rdBody(p, a.w - w.w, r.x, r.y - d.w);
}`;

const CODE = {
  CUSTOM_VERTEX_UPDATE_POSITION: "rdCorner(position, normal, true); positionUpdated = rdP;",
  CUSTOM_VERTEX_UPDATE_NORMAL: "normalUpdated = rdN;",
  // the form that throws the shadow is a coarser one: a point asks for its shade a little outside
  CUSTOM_VERTEX_UPDATE_WORLDPOS: "worldPos.xyz += rdN * 0.012;",
  CUSTOM_VERTEX_MAIN_END: /* glsl */ `
    vec4 rd_a = viewProjection * vec4(rdP, 1.0), rd_b = viewProjection * vec4(rdWas, 1.0);
    vRdGo = min(rd_a.w, rd_b.w) > 0.1 ? (rd_a.xy / rd_a.w - rd_b.xy / rd_b.w) * vec2(960.0, 540.0) : vec2(0.0);
    vRdOf = vec3(rdPart.y, floor(rdTint.w) / 255.0, fract(rdTint.w)); vRdSky = rdSky;
    if (rdPart.y > 0.5 && rdPart.y < 1.5) vColor.rgb *= rdTint.rgb;
    gl_Position = rd_a;`,
};
const FRAGMENT = {
  CUSTOM_FRAGMENT_DEFINITIONS: `varying vec2 vRdGo; varying float vRdSky; flat varying vec3 vRdOf; int rdLight = 0;${CROWD_GLSL}`,
  // the sun is always the first light. Below the skin it spreads, red the furthest; cloth has a fuzz that catches it at the edge
  "!diffuseBase\\+=info\\.diffuse\\*shadow;": /* glsl */ `
    if (rdLight == 0 && vRdOf.x != 0.0) {
      vec3 w = vRdOf.x > 4.5 ? vec3(0.22, 0.09, 0.06) : vec3(0.0), d = clamp((dot(normalW, preInfo.L) + w) / ((1.0 + w) * (1.0 + w)), 0.0, 1.0);
      if (vRdOf.x < 4.5) d += pow(1.0 - clamp(NdotV, 0.0, 1.0), 4.0) * 0.3 * clamp((dot(normalW, preInfo.L) + 0.3) / 1.3, 0.0, 1.0);
      diffuseBase += d * shadow * mix(0.55, 1.0, vRdSky) * diffuse0.rgb * 0.3183;
    } else diffuseBase += info.diffuse * shadow * vRdSky;
    rdLight++;`,
  CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
#ifdef REFLECTION
    finalIrradiance *= vRdSky; finalRadianceScaled *= vRdSky * vRdSky;
#endif
    if (vRdOf.x > 1.5 && vRdOf.x < 3.5) {
      float rd_to = pow(clamp(dot(normalW, viewDirectionW), 0.0, 1.0), 6.0);
      finalEmissive += vRdOf.x < 2.5 ? vec3(0.9, 0.95, 1.0) * vRdOf.y * rdGlow.x * (1.0 + rdGlow.y * rd_to) : vec3(1.0, 0.03, 0.02) * vRdOf.z * rdGlow.z;
    }`,
  CUSTOM_FRAGMENT_BEFORE_FRAGCOLOR: "finalColor = packCrowd(vRdGo, finalColor, fract(sin(dot(gl_FragCoord.xy, vec2(73.156, 52.235))) * 43758.5453));",
};
const vertex = (scale: number): string => VERTEX.replaceAll("SCALE", scale.toFixed(4));

class RidersPlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial, private readonly scale: number, private readonly night: () => number) {
    super(m, "Riders", 190, { SFRIDERS: false }, false);
    this._pluginManager._addPlugin(this);
    this._enable(true);
  }
  override getClassName() { return "RidersPlugin"; }
  override prepareDefines(d: MaterialDefines) { (d as unknown as { SFRIDERS: boolean }).SFRIDERS = true; }
  override getAttributes(a: string[]) { a.push("rdPart", "rdSky"); }
  override getUniforms() { return { ubo: [{ name: "rdGlow", size: 4, type: "vec4" }], fragment: "uniform vec4 rdGlow;", externalUniforms: ["rdWho", "rdRig", "rdRun"] }; }
  override bindForSubMesh(u: UniformBuffer) { const n = this.night(); u.updateFloat4("rdGlow", 5 + (NIGHT.head - 5) * n, NIGHT.beam * 0.5 * n, 5 + (NIGHT.tail - 5) * n, 0); }
  override getCustomCode(type: string): Record<string, string> {
    return type === "vertex" ? { CUSTOM_VERTEX_DEFINITIONS: `${vertex(this.scale)}\nvarying vec2 vRdGo; varying float vRdSky; flat varying vec3 vRdOf;`, ...CODE } : FRAGMENT;
  }
}

/** The same people in one of the sun's maps, a little thinner than they are. */
const shadeProgram = (scale: number) => ({
  vertexSource: `precision highp float; precision highp int;
attribute vec3 position; attribute vec3 normal;
${vertex(scale)}
uniform mat4 see; uniform float thin;
void main(void) {
  rdCorner(position, normal, false);
  vec4 p = see * vec4(rdP - rdN * thin, 1.0);
  gl_Position = vec4(p.xy, clamp(p.z, 0.0, 1.0), 1.0);
}`,
  fragmentSource: "precision highp float; void main(void) { gl_FragColor = vec4(1.0); }",
});

type Engine = AbstractEngine & { _gl: WebGL2RenderingContext; _currentEffect: Effect; applyStates(): void; _reportDrawCall(n?: number): void; bindVertexArrayObject(v: WebGLVertexArrayObject, i: DataBuffer | null): void };
interface Shape { _bind(e: Effect, i?: DataBuffer | null): void; _vertexArrayObjects: Record<string, WebGLVertexArrayObject> | null; getIndexBuffer(): DataBuffer | null }
/** kind, numbers, type, whole numbers stand for 0..1, first byte: one corner of riders.bin */
const LAYOUT: [string, number, number, boolean, number][] = [
  [VertexBuffer.PositionKind, 3, Constants.SHORT, true, 0], ["rdPart", 2, Constants.UNSIGNED_BYTE, false, 6], [VertexBuffer.NormalKind, 3, Constants.BYTE, true, 8], ["rdSky", 1, Constants.UNSIGNED_BYTE, true, 11],
  [VertexBuffer.UVKind, 2, Constants.UNSIGNED_SHORT, true, 12], [VertexBuffer.ColorKind, 3, Constants.UNSIGNED_BYTE, true, 16],
], CORNER = 20, SCALE = 2.2;

/** Some riders with the same look and form, which stand one after the other in `RidersShade.who`. */
interface Run { look: number; form: number; alone: number; first: number; n: number; x0: number; y0: number; z0: number; x1: number; y1: number; z1: number }

export class RidersShade {
  /** numbers of all that are drawn now, those with the same look and form one after the other */
  readonly who = new Float32Array(ROOM * FIELDS);
  /** how many there are; `run()` says which */
  n = 0;
  private readonly runs: Run[] = [];
  private many = 0;
  private readonly seen: Run[] = [];
  private readonly shapes: { mesh: Mesh; rig: Float32Array; post: number[]; forms: number[][]; bound: Map<Effect, WebGLVertexArrayObject> }[] = [];
  private readonly shade: Effect;
  private readonly engine: Engine;
  private readonly mesh: Mesh;
  private known = false;

  /** Made while the loading screen is there, so that both programs are; the riders themselves come later (`load`). */
  constructor(private readonly scene: Scene, private readonly shadows: CascadedShadowGenerator | null, night: () => number) {
    const engine = (this.engine = scene.getEngine() as unknown as Engine), m = slotMaterial(scene, "assets/props/", { kinds: {}, materials: { rider: { color: "tex/kerb_c.webp", normal: "tex/kerb_n.webp", orm: "tex/kerb_orm.webp" } } }, "rider")!;
    m.maxSimultaneousLights = 4;
    new RidersPlugin(m, SCALE, night);
    this.shade = engine.createEffect(shadeProgram(SCALE), ["position", "normal", "rdPart", "rdSky"], ["see", "thin", "rdWho", "rdRig", "rdRun"], [], "") as Effect;
    const mesh = (this.mesh = this.body("riders", new Uint8Array(CORNER * 3), 3, new Uint16Array([0, 1, 2]), 2));
    mesh.material = m;
    mesh.receiveShadows = true; mesh.alwaysSelectAsActiveMesh = true; mesh.doNotSyncBoundingInfo = true;
    casterLayers.set(mesh, [true, true, true, false]);
    byChoice(mesh, { pick: () => this.pick(), draw: () => (view.pass === "picture" ? this.draw() : this.cast()), get drawn() { return 0; } });
    shadows?.addShadowCaster(mesh, false);
  }

  private body(name: string, corners: Uint8Array, n: number, tris: Uint16Array, size: number): Mesh {
    const { scene } = this, engine = this.engine, mesh = new Mesh(name, scene), box = new BoundingInfo(new Vector3(-size, 0, -size), new Vector3(size, size, size)), g = Geometry.CreateGeometryForMesh(mesh);
    g.useBoundingInfoFromGeometry = true;                                 // or Babylon reads all of the corners
    (g as unknown as { _boundingInfo: BoundingInfo })._boundingInfo = box;
    const buf = new Buffer(engine, corners, false, 0, false, false, true);
    LAYOUT.forEach(([kind, size, type, whole, at], i) => mesh.setVerticesBuffer(new VertexBuffer(engine, buf, kind, false, false, CORNER, false, at, size, type, whole, true, 1, i === 0), true, n));
    (buf as unknown as { _data: null })._data = null;
    mesh.setIndices(tris, n);
    mesh.setBoundingInfo(box);
    mesh.sideOrientation = Material.CounterClockWiseSideOrientation;
    mesh.isPickable = false;
    return mesh;
  }

  /** `looks` and `at` (the first byte after the text) of riders.bin: to the card, one look after the other. */
  load(looks: LookFile[], file: ArrayBuffer, at: number): Promise<void> {
    const self = this;
    return inTurns((function* () {
      for (const l of looks) {
        const mesh = self.body(l.key, new Uint8Array(file, at + l.corners[0], l.corners[1] * CORNER), l.corners[1], new Uint16Array(file, at + l.tris[0], l.tris[1]), 2);
        self.scene.removeMesh(mesh);
        const [f, r] = l.hubs;
        self.shapes.push({ mesh, forms: l.forms, bound: new Map(), post: l.post, rig: Float32Array.of(l.axle[0], l.axle[1], l.crank, l.foot, l.hip[0], l.hip[1], l.hip[2], l.thigh, l.shin, f[0], f[1], f[2], r[0], r[1], r[2], 0) });
        yield;
      }
    })());
  }

  /** The next rider of `who` has this look and form. `alone`: only the bicycle, for somebody else sits on it (riderBodies.ts), and so many metres they pulled the saddle out; NONE: all of it. */
  put(look: number, form: number, alone: number, x: number, y: number, z: number): void {
    let r = this.many ? this.runs[this.many - 1] : null;
    if (!r || r.look !== look || r.form !== form || r.alone !== alone) {
      r = this.runs[this.many] ??= {} as Run;
      this.many++;
      r.look = look; r.form = form; r.alone = alone; r.first = this.n; r.n = 0;
      r.x0 = r.y0 = r.z0 = 1e9; r.x1 = r.y1 = r.z1 = -1e9;
    }
    r.n++;
    this.n++;
    if (x - 1.6 < r.x0) r.x0 = x - 1.6; if (x + 1.6 > r.x1) r.x1 = x + 1.6;
    if (y - 0.3 < r.y0) r.y0 = y - 0.3; if (y + 2 > r.y1) r.y1 = y + 2;
    if (z - 1.6 < r.z0) r.z0 = z - 1.6; if (z + 1.6 > r.z1) r.z1 = z + 1.6;
  }
  clear(): void { this.n = this.many = 0; }
  /** After the last one: only what is there costs anything. */
  done(): void { const on = this.n > 0 || !this.known; if (this.mesh.isEnabled() !== on) this.mesh.setEnabled(on); }

  private pick(): boolean {
    const { seen } = this;
    seen.length = 0;
    if (view.pass === "mirror") return false;
    for (let i = 0; i < this.many; i++) { const r = this.runs[i]; if (view.sees(r.x0, r.y0, r.z0, r.x1, r.y1, r.z1)) seen.push(r); }
    return seen.length > 0 && (view.pass === "picture" || this.shade.isReady()) || (view.pass === "picture" && !this.known);
  }

  private draw(): void {
    this.known = true;                                                    // Babylon only comes here once there is a program
    this.pass(this.engine._currentEffect, 0);
  }

  /** Into the map of the sun that is being drawn, with a program of their own. */
  private cast(): void {
    const see = this.shadows!.getCascadeTransformMatrix(view.map), fx = this.shade;
    if (!see) return;
    this.engine.enableEffect(fx);
    fx.setMatrix("see", see);
    fx.setFloat("thin", view.map < 2 ? 0.006 : 0.015);
    this.pass(fx, view.map < 2 ? 1 : 2);
  }

  /** `coarse`: no finer form than this. */
  private pass(fx: Effect, coarse: number): void {
    const e = this.engine, gl = e._gl, { seen } = this;
    if (!seen.length) return;
    fx.setFloatArray4("rdWho", this.who);
    e.applyStates();
    for (const r of seen) {
      const s = this.shapes[r.look], shape = s.mesh.geometry as unknown as Shape, [at, all, bare] = s.forms[Math.max(coarse, r.form)], own = r.alone === NONE, count = own ? all : bare, up = own ? 0 : r.alone;
      let vao = s.bound.get(fx);
      if (!vao) { shape._bind(fx); s.bound.set(fx, (vao = shape._vertexArrayObjects![fx.key])); }
      e.bindVertexArrayObject(vao, shape.getIndexBuffer());               // through Babylon, so that it knows what is bound
      fx.setFloatArray4("rdRig", s.rig);
      fx.setFloat3("rdRun", r.first, up * s.post[0], up * s.post[1]);
      gl.drawElementsInstanced(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, at * 2, r.n);
      this.scene._activeIndices.addCount(count * r.n, false);
    }
    e._reportDrawCall(seen.length);
  }
}
