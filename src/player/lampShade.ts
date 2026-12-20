import { VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import { Constants } from "@babylonjs/core/Engines/constants";
import { Effect } from "@babylonjs/core/Materials/effect";
import { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial";
import { Vector3, Vector4 } from "@babylonjs/core/Maths/math.vector";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import type { Rig } from "./rig";

/** The body as rods between joints, thickness at both ends in metres. */
const RODS: [string, string, number, number][] = [
  ["hips", "neck", 0.15, 0.13], ["neck", "head", 0.06, 0.1], ["thighL", "shinL", 0.085, 0.065], ["shinL", "footL", 0.065, 0.05], ["thighR", "shinR", 0.085, 0.065], ["shinR", "footR", 0.065, 0.05],
  ["uarmL", "farmL", 0.06, 0.05], ["farmL", "handL", 0.045, 0.045], ["uarmR", "farmR", 0.06, 0.05], ["farmR", "handR", 0.045, 0.045], ["footL", "toeL", 0.05, 0.04], ["footR", "toeR", 0.05, 0.04],
];
const ALONG = 12, WIDTH = 0.85;

Effect.ShadersStore.lampShadeVertexShader = /* glsl */ `
precision highp float; attribute vec3 position; uniform mat4 viewProjection; uniform vec3 at; varying vec3 vP;
void main() { vP = position; gl_Position = viewProjection * vec4(position + at, 1.0); }`;
Effect.ShadersStore.lampShadeFragmentShader = /* glsl */ `
precision highp float; varying vec3 vP; uniform vec4 lamp; uniform vec4 a[${RODS.length}]; uniform vec4 b[${RODS.length}];
void main() {
  vec3 l = lamp.xyz - vP; float far = length(l); l /= far;
  float lit = 1.0;
  for (int i = 0; i < ${RODS.length}; i++) {
    // where the way to the lamp comes nearest to the rod
    vec3 r = vP - a[i].xyz, d = b[i].xyz - a[i].xyz;
    float dd = dot(d, d), dl = dot(d, l), dr = dot(d, r), lr = dot(l, r), k = max(dd - dl * dl, 1e-5);
    float t = clamp((dr - dl * lr) / k, 0.0, 1.0), s = max(0.0, t * dl - lr);
    vec3 q = r + l * s - d * t;
    float gap = length(q) - mix(a[i].w, b[i].w, t), soft = 0.018 + s * 0.055;
    lit *= smoothstep(-soft, soft, gap);
  }
  gl_FragColor = vec4(0.0, 0.0, 0.0, (1.0 - lit) * lamp.w);
}`;

/**
 * The shadow of a person under the two nearest street lamps. The lamps' light on the streets is baked, so nothing that moves can stand in its way: here a strip
 * of the ground behind her is darkened by the share of the light that comes from that lamp, worked out from a dozen rods instead of a shadow map.
 */
export class LampShade {
  private readonly strips: { mesh: Mesh; material: ShaderMaterial; at: Float32Array; buffer: VertexBuffer; lamp: Vector4 }[] = [];
  /** the nearest lamp in the world, and its share of the light here */
  readonly lamp = new Float32Array(4);
  private drawn = true;
  private readonly ends: { a: number; b: number; ra: number; rb: number }[];
  private readonly a: Float32Array; private readonly b: Float32Array;
  private readonly from = new Vector3();

  constructor(scene: Scene, private readonly rig: Rig, private readonly env: Env, private readonly lamps: { pool: { position: Vector3 }[] }, private readonly level: (x: number, z: number) => number) {
    this.ends = RODS.map(([a, b, ra, rb]) => ({ a: rig.index(a), b: rig.index(b), ra, rb }));
    this.a = new Float32Array(RODS.length * 4); this.b = new Float32Array(RODS.length * 4);
    for (let i = 0; i < 2; i++) {
      const mesh = new Mesh(`lampShade${i}`, scene), v = new VertexData(), at = new Float32Array((ALONG + 1) * 9), idx: number[] = [];
      for (let k = 0; k < ALONG; k++) for (let j = 0; j < 2; j++) { const o = k * 3 + j; idx.push(o, o + 1, o + 3, o + 1, o + 4, o + 3); }
      v.positions = at; v.indices = idx; v.applyToMesh(mesh, true);
      const m = new ShaderMaterial(`lampShade${i}`, scene, "lampShade", { attributes: ["position"], uniforms: ["viewProjection", "at", "lamp", "a", "b"], needAlphaBlending: true });
      m.backFaceCulling = false; m.disableDepthWrite = true; m.alphaMode = Constants.ALPHA_COMBINE; m.zOffset = -3;
      mesh.material = m; mesh.isPickable = false; mesh.alwaysSelectAsActiveMesh = true; mesh.doNotSyncBoundingInfo = true;
      this.strips.push({ mesh, material: m, at, buffer: mesh.getVertexBuffer(VertexBuffer.PositionKind)!, lamp: new Vector4() });
      const lamp = this.strips[i].lamp; m.setVector3("at", this.from); m.setVector4("lamp", lamp); m.setArray4("a", this.a as never); m.setArray4("b", this.b as never);
    }
  }

  /** x, z: between her feet; w: her matrix */
  update(x: number, y: number, z: number, w: Float32Array, shown: boolean): void {
    const on = shown && this.env.night > 0.15;
    this.lamp[3] = 0;
    if (!on) { if (this.drawn) for (const s of this.strips) s.mesh.setEnabled(false); this.drawn = false; return; }
    // light of each lamp here: falls with the square of the distance and with the slant
    let first = -1, second = -1, e1 = 0, e2 = 0, sum = 0;
    const pool = this.lamps.pool;
    for (let i = 0; i < 12 && i < pool.length; i++) {
      const p = pool[i].position, h = p.y - y, d = (p.x - x) ** 2 + (p.z - z) ** 2 + h * h;
      if (h < 1.5 || d > 1600) continue;
      const e = h / (d * Math.sqrt(d)); sum += e;
      if (e > e1) { second = first; e2 = e1; first = i; e1 = e; } else if (e > e2) { second = i; e2 = e; }
    }
    const { rig, a, b, ends } = this, m = rig.m, at = rig.at;
    if (first >= 0) for (let i = 0; i < ends.length; i++) for (let k = 0; k < 2; k++) {
      const e = ends[i], j = k ? e.b : e.a, o = j * 3, q = j * 16, u = at[o], v = at[o + 1], t = at[o + 2];
      const px = u * m[q] + v * m[q + 4] + t * m[q + 8] + m[q + 12], py = u * m[q + 1] + v * m[q + 5] + t * m[q + 9] + m[q + 13], pz = u * m[q + 2] + v * m[q + 6] + t * m[q + 10] + m[q + 14], to = k ? b : a;
      to[i * 4] = px * w[0] + py * w[4] + pz * w[8] + w[12] - x; to[i * 4 + 1] = px * w[1] + py * w[5] + pz * w[9] + w[13] - y; to[i * 4 + 2] = px * w[2] + py * w[6] + pz * w[10] + w[14] - z; to[i * 4 + 3] = k ? e.rb : e.ra;
    }
    // the last rod but the feet ends in the middle of the head
    if (first >= 0) b[1 * 4 + 1] += 0.09;
    for (let i = 0; i < 2; i++) {
      const s = this.strips[i], n = i ? second : first, e = i ? e2 : e1, share = n < 0 ? 0 : (e / (sum + e1 * 0.22)) * Math.min(1, e * 900);
      if (share < 0.06) { s.mesh.setEnabled(false); continue; }
      s.mesh.setEnabled(true);
      const p = pool[n].position, lx = p.x - x, ly = p.y - y, lz = p.z - z, r = Math.hypot(lx, lz) || 1, dx = -lx / r, dz = -lz / r, long = Math.min(6.5, (r * 1.8) / Math.max(0.6, ly - 1.8)) + 0.5;
      for (let k = 0; k <= ALONG; k++) {
        const f = -0.6 + ((long + 0.6) * k) / ALONG;
        for (let j = 0; j < 3; j++) { const c = (j - 1) * WIDTH, px = dx * f - dz * c, pz = dz * f + dx * c, o = (k * 3 + j) * 3; s.at[o] = px; s.at[o + 1] = this.level(x + px, z + pz) - y + 0.018; s.at[o + 2] = pz; }
      }
      s.buffer.update(s.at);
      this.from.set(x, y, z);
      s.lamp.set(lx, ly, lz, share);
      if (!i) { this.lamp[0] = p.x; this.lamp[1] = p.y; this.lamp[2] = p.z; this.lamp[3] = share; }
    }
    this.drawn = true;
  }

  dispose(): void { for (const s of this.strips) s.mesh.dispose(false, true); this.strips.length = 0; }

  /** prepares the program */
  async ready(): Promise<void> { await Promise.all(this.strips.map((s) => s.material.forceCompilationAsync(s.mesh))); }
}
