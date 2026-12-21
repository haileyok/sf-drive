import { Constants } from "@babylonjs/core/Engines/constants";
import type { Engine } from "@babylonjs/core/Engines/engine";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Scene } from "@babylonjs/core/scene";

/**
 * Things that move as a whole: cars, people. The averaging of frames (post.ts) must know where each of their points was a frame ago, or they
 * smear. A moving thing writes its number into the picture's alpha, as a value from 2 upwards (everything else is 0..1, trees below zero), and
 * the averaging looks up in a small table how a thing with that number moved. Exact at any speed.
 */
export const MOVERS = 1024;

/** How fast the crowd's steps grow with the way: the last one is 0.6 (e^20G - 1) = 130 pixels. Who rides beside a cyclist at 3 m sees both the street and the rider go that far in a picture, against one another. */
const GROW = 0.27;

export const MOVER_GLSL = /* glsl */ `
/** number of the thing (1 ..) and share of ambient light in one 16-bit float */
float packMover(float id, float amb, float noise) { return unpackHalf2x16(0x4000u + uint(id + 0.5) * 8u + uint(clamp(amb, 0.0, 1.0) * 7.0 + noise)).x; }
int moverId(float a) { return a < 1.75 ? 0 : int(((packHalf2x16(vec2(a, 0.0)) & 0xffffu) - 0x4000u) >> 3u); }
float moverAmbient(float a) { uint b = packHalf2x16(vec2(a, 0.0)) & 0xffffu; return b >= 0x6000u ? float(b & 3u) / 3.0 : float(b & 7u) / 7.0; }
/** a mover from 1024 on is somebody in the crowd: how far this point of them went over the picture since the last one, as shares of its width and height */
vec2 crowdMotion(vec4 c) {
  int n = int(((packHalf2x16(vec2(c.a, 0.0)) & 0xffffu) - 0x6000u) >> 2u); uint r = packHalf2x16(vec2(c.r, 0.0)), g = packHalf2x16(vec2(c.g, 0.0)), b = packHalf2x16(vec2(c.b, 0.0));
  vec2 k = vec2(float(n % 41), float(n / 41)) - 20.0, part = vec2(float((r & 7u) * 2u + (g & 1u)), float((b & 7u) * 2u + ((g >> 1u) & 1u))) / 16.0 + 0.03125;
  return sign(k) * 0.6 * (exp(${GROW} * (abs(k) - 1.0 + part)) - 1.0) / vec2(1920.0, 1080.0);
}`;

/**
 * The people of the crowd (world/people) have no numbers: their alpha says how far each point of them went over the picture, arms and legs for themselves.
 * `go` in 1920ths and 1080ths of it, 41 x 41 steps that grow with the way. A step alone is a quarter of the way, which frays the edges of whoever walks
 * past close by: the last bits of red, green and blue, less than one can see, say where between two steps it lies, in sixteenths. Glass in front wipes them out.
 */
export const CROWD_GLSL = /* glsl */ `
vec2 crowdStep(float go) { float k = min(${(1 / GROW).toFixed(4)} * log(1.0 + abs(go) / 0.6), 19.99); return abs(go) < 0.01 ? vec2(0.0) : vec2(sign(go) * (floor(k) + 1.0), floor(fract(k) * 16.0)); }
vec4 packCrowd(vec2 go, vec4 c, float noise) {
  vec2 x = crowdStep(go.x), y = crowdStep(go.y); uint i = uint(x.y), j = uint(y.y); vec3 rgb = clamp(c.rgb, 0.0, 6e4);
  uint r = (packHalf2x16(vec2(rgb.r, 0.0)) & 0xfff8u) | (i >> 1u), g = (packHalf2x16(vec2(rgb.g, 0.0)) & 0xfff8u) | (i & 1u) | ((j & 1u) << 1u), b = (packHalf2x16(vec2(rgb.b, 0.0)) & 0xfff8u) | (j >> 1u);
  return vec4(unpackHalf2x16(r).x, unpackHalf2x16(g).x, unpackHalf2x16(b).x,
    unpackHalf2x16(0x6000u + uint(x.x + 20.0 + 41.0 * (y.x + 20.0) + 0.5) * 4u + uint(clamp(c.a, 0.0, 1.0) * 3.0 + noise)).x);
}`;

/** Ground after dark or in the wet: share of ambient light and roughness in one 16-bit float from 1 to 1.75 (768 steps). */
export const GROUND_GLSL = /* glsl */ `
float packGround(float amb, float rough, float noise) { return 1.0 + (floor(clamp(rough, 0.0, 1.0) * 47.0 + 0.5) * 16.0 + min(floor(clamp(amb, 0.0, 1.0) * 15.0 + noise), 15.0)) / 1024.0; }
vec2 unpackGround(float a) { float n = floor((a - 1.0) * 1024.0 + 0.5), r = floor(n / 16.0); return vec2((n - r * 16.0) / 15.0, r / 47.0); }`;

export class Movers {
  readonly texture: RawTexture;
  private readonly data = new Float32Array(MOVERS * 3 * 4);
  private readonly was = new Float32Array(MOVERS * 16);
  private readonly now = new Float32Array(MOVERS * 16);
  private readonly known = new Uint8Array(MOVERS);                // 0 = free, 1 = new, 2 = has a last place
  private top = 1;

  constructor(scene: Scene) {
    this.texture = RawTexture.CreateRGBATexture(this.data, MOVERS, 3, scene, false, false, Texture.NEAREST_SAMPLINGMODE, Constants.TEXTURETYPE_FLOAT);
  }

  /** A number for a new moving thing; 0 when all are taken (it's then treated as standing still). */
  take(): number {
    for (let i = 1; i < MOVERS; i++) if (!this.known[i]) { this.known[i] = 1; this.top = Math.max(this.top, i + 1); return i; }
    return 0;
  }

  free(id: number): void {
    this.known[id] = 0;
  }

  /** The thing's matrix (Babylon's row order, no scaling) for this frame. */
  set(id: number, m: Float32Array, at = 0): void {
    if (id) this.now.set(m.subarray(at, at + 16), id * 16);
  }

  /** Called once per frame by the averaging, just before it needs the table. */
  upload(eye: Vector3, before: Vector3): void {
    const { now: N, was: W, data: D } = this;
    for (let id = 1; id < this.top; id++) {
      if (!this.known[id]) continue;
      const o = id * 16;
      if (this.known[id] === 1) { W.copyWithin(o, o, o); W.set(N.subarray(o, o + 16), o); this.known[id] = 2; }
      // point now -> the thing's own frame -> where that was a frame ago; both relative to the eye of their frame
      const ex = eye.x - N[o + 12], ey = eye.y - N[o + 13], ez = eye.z - N[o + 14];
      for (let j = 0; j < 3; j++) {
        const a = N[o] * W[o + j] + N[o + 4] * W[o + 4 + j] + N[o + 8] * W[o + 8 + j];
        const b = N[o + 1] * W[o + j] + N[o + 5] * W[o + 4 + j] + N[o + 9] * W[o + 8 + j];
        const c = N[o + 2] * W[o + j] + N[o + 6] * W[o + 4 + j] + N[o + 10] * W[o + 8 + j];
        const k = (j * MOVERS + id) * 4;
        D[k] = a; D[k + 1] = b; D[k + 2] = c;
        D[k + 3] = ex * a + ey * b + ez * c + W[o + 12 + j] - (j === 0 ? before.x : j === 1 ? before.y : before.z);
      }
    }
    W.set(N.subarray(0, this.top * 16));
    if (this.top > 1) this.texture.update(D);
  }
}

/** Writes the number of the instance (attribute `mover`) into alpha. Without the attribute a thing counts as standing still. */
export class MoverPlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial) {
    super(m, "Mover", 215, { MOVER: false });
    this._enable(true);
  }
  static on(m: PBRMaterial): void {
    if (!m.pluginManager?.getPlugin("Mover")) new MoverPlugin(m);
  }
  override getClassName() { return "MoverPlugin"; }
  override prepareDefines(d: MaterialDefines) { d.MOVER = true; }
  override getAttributes(a: string[]) { a.push("mover"); }
  override bindForSubMesh(_u: UniformBuffer, _s: Scene, _e: AbstractEngine) {}
  override getCustomCode(type: string): Record<string, string> {
    return type === "vertex"
      ? { CUSTOM_VERTEX_DEFINITIONS: "attribute float mover; flat varying float vMover;", CUSTOM_VERTEX_MAIN_END: "vMover = mover;" }
      : {
          CUSTOM_FRAGMENT_DEFINITIONS: "flat varying float vMover;" + MOVER_GLSL,
          CUSTOM_FRAGMENT_BEFORE_FRAGCOLOR: `
#ifndef ALPHABLEND
if (vMover > 0.5) finalColor.a = packMover(vMover, finalColor.a, fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453));
#endif`,
        };
  }
}

/** Glass, wires and the like let the alpha of what lies behind them stand: it holds numbers, not coverage. */
export function keepAlphaUnderGlass(engine: Engine): void {
  const set = engine.setAlphaMode.bind(engine), GL = WebGL2RenderingContext;
  engine.setAlphaMode = (mode: number, noDepthWriteChange?: boolean, targetIndex?: number) => {
    set(mode, noDepthWriteChange, targetIndex);
    if (mode === Constants.ALPHA_COMBINE) engine.alphaState.setAlphaBlendFunctionParameters(GL.SRC_ALPHA, GL.ONE_MINUS_SRC_ALPHA, GL.ZERO, GL.ONE);
  };
}
