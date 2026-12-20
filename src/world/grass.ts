import { mapUv } from "../core/extent";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import "@babylonjs/core/Meshes/thinInstanceMesh";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { Scene } from "@babylonjs/core/scene";
import { view } from "../core/view";
import type { GroundTextures } from "./groundMaterial";
import { LAWN_GLSL } from "./lawn";
import { TilePool } from "./tilePool";

/**
 * Blades of grass round the camera. A worker spreads tufts over the lawns of a tile, 16 m by 16 m at a time; two instanced meshes draw
 * them: full tufts up close, fewer and wider blades further out, shrinking into the ground's own picture before they end.
 * Colour, and on lots whether there is a lawn at all, follow the same rule as the ground shader (kinds 4 and 5).
 */
const TILE = 256, CELL = 16, NEAR = 9, FAR = 30, PER_M2 = 26;

const VERT = /* glsl */ `
attribute vec4 gtuft;
#ifndef UV2
attribute vec2 uv2;
#endif
uniform sampler2D gRoad; uniform sampler2D gNoise; uniform sampler2D gAerial;
varying vec4 vBlade;
${LAWN_GLSL}
float g_noise(vec2 p) { return textureLod(gNoise, p, 0.0).r; }`;

const MOVE = /* glsl */ `
{
#ifdef INSTANCES
  vec3 root = world3.xyz;
#else
  vec3 root = world[3].xyz;
#endif
  vec2 p = root.xz, uv = ${mapUv("p")};
  bool lot = gtuft.y > 0.5;
  vec3 road = textureLod(gRoad, uv, 0.0).rgb; float kerb = (road.r * 255.0 - 128.0) * 0.05;
  float m = g_noise(p * 0.05) * 0.5 + g_noise(p * 0.33) * 0.5;
  vec2 rule = lawnAt(p, lot, m, kerb), bare = lot ? vec2(0.0) : bareAt(vec2(kerb, road.b), false, g_noise(p * 0.13 + 0.61) * 0.40 + g_noise(p * 0.71 + 0.23) * 0.38 + g_noise(p * 2.9) * 0.22);
  float lawn = rule.y * (1.0 - bare.x), k = rule.x * (1.0 - 0.62 * bare.y);
  float d = distance(vEyePosition.xz, p), tall = 0.72 + 0.5 * g_noise(p * 0.21 + 0.3) + (g_noise(p * 1.3) > 0.66 ? 0.35 : 0.0);
  tall *= (1.0 - smoothstep(${(FAR * 0.62).toFixed(1)}, ${FAR.toFixed(1)}, d)) * mix(0.55, 1.0, k);
  if (lawn < 0.5) tall = 0.0;
  positionUpdated = vec3(positionUpdated.x * step(0.01, tall), positionUpdated.y * tall, positionUpdated.z * step(0.01, tall));
  // every blade its own green, some of them dead
  float own = fract(uv2.x * 7.31 + gtuft.x * 5.17), dead = step(0.95 - 0.45 * (1.0 - k), fract(own * 13.7));
  vec3 lush = LAWN_LUSH * mix(vec3(0.85, 0.92, 0.75), vec3(1.5, 1.28, 1.4), own), brown = LAWN_DRY * (0.8 + 0.6 * own);
  vBlade = vec4(mix(lush, brown, dead) * mix(0.62, 1.32, uv2.y), uv2.y);
}`;

class Defines {
  SFGRASS = false;
}

class GrassPlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial, private readonly tex: GroundTextures, private readonly noise: BaseTexture) {
    super(m, "SfGrass", 200, new Defines() as unknown as Record<string, boolean>, false);
    this._pluginManager._addPlugin(this);
    this._enable(true);
  }
  override getClassName() {
    return "SfGrassPlugin";
  }
  override prepareDefines(d: MaterialDefines): void {
    (d as unknown as Defines).SFGRASS = true;
  }
  override isReadyForSubMesh() {
    return this.tex.road.isReady() && this.tex.aerial.isReady() && this.noise.isReady();
  }
  override getSamplers(s: string[]) {
    s.push("gRoad", "gNoise", "gAerial");
  }
  override getAttributes(a: string[]) {
    a.push("gtuft", "uv2");
  }
  override bindForSubMesh(u: UniformBuffer) {
    u.setTexture("gRoad", this.tex.road);
    u.setTexture("gNoise", this.noise);
    u.setTexture("gAerial", this.tex.aerial);
  }
  override getCustomCode(type: string): Record<string, string> {
    if (type === "vertex") return { CUSTOM_VERTEX_DEFINITIONS: VERT, CUSTOM_VERTEX_UPDATE_POSITION: MOVE };
    return {
      CUSTOM_FRAGMENT_DEFINITIONS: `varying vec4 vBlade; uniform sampler2D gAerial; uniform sampler2D gNoise;\n${LAWN_GLSL}`,
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: "surfaceAlbedo = vBlade.rgb;",
      // a lawn is lit as a whole: blades keep only some of their own tilt
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: /* glsl */ `
        vec3 g_n = normalize(vNormalW); if (dot(g_n, vEyePosition.xyz - vPositionW) < 0.0) g_n = -g_n;
        normalW = normalize(vec3(0.0, 1.0, 0.0) + g_n * 0.55);`,
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
        #ifdef REFLECTION
        finalIrradiance *= mix(0.45, 1.0, vBlade.a); finalRadianceScaled *= 0.15 * vBlade.a;
        #endif
        #ifdef SPECULARTERM
        finalSpecularScaled *= 0.35 * vBlade.a;               // a little gleam on the tips
        #endif
        finalDiffuse *= lawnThrough(vPositionW - vEyePosition.xyz, hazeLight.xy);`,
    };
  }
}

/** One tuft: blades leaning outwards. uv2 = own number of the blade, height along it. */
function tuft(name: string, blades: number, radius: number, wide: number, joints: 1 | 2, scene: Scene): Mesh {
  let seed = 7;
  const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8) / 16777216;
  const pos: number[] = [], nor: number[] = [], uv: number[] = [], idx: number[] = [];
  for (let b = 0; b < blades; b++) {
    const a = rnd() * 6.283, r = radius * Math.sqrt(rnd()), h = 0.042 + 0.045 * rnd(), w = wide * (0.7 + 0.6 * rnd()), own = rnd();
    const dir = a + (rnd() - 0.5) * 2.4, lean = 0.012 + 0.035 * rnd() ** 2, dx = Math.cos(dir), dz = Math.sin(dir), turn = rnd() * 6.283;
    const sx = (Math.cos(turn) * w) / 2, sz = (Math.sin(turn) * w) / 2, x = Math.cos(a) * r, z = Math.sin(a) * r, v = pos.length / 3;
    const put = (px: number, py: number, pz: number, t: number) => { pos.push(px, py, pz); nor.push(-sz / w * 2, 0.25, sx / w * 2); uv.push(own, t); };
    put(x - sx, -0.004, z - sz, 0); put(x + sx, -0.004, z + sz, 0);
    if (joints === 2) {
      put(x + dx * lean * 0.3 - sx * 0.8, h * 0.6, z + dz * lean * 0.3 - sz * 0.8, 0.6);
      put(x + dx * lean * 0.3 + sx * 0.8, h * 0.6, z + dz * lean * 0.3 + sz * 0.8, 0.6);
      idx.push(v, v + 1, v + 3, v, v + 3, v + 2, v + 2, v + 3, v + 4);
    } else idx.push(v, v + 1, v + 2);
    put(x + dx * lean, h, z + dz * lean, 1);
  }
  const m = new Mesh(name, scene), d = new VertexData();
  d.positions = pos; d.normals = nor; d.uvs2 = uv; d.indices = idx;
  d.applyToMesh(m);
  m.alwaysSelectAsActiveMesh = true; m.doNotSyncBoundingInfo = true; m.isPickable = false; m.receiveShadows = true;
  return m;
}

interface Cell { tufts: Float32Array | null; busy: boolean; used: number }
interface Batch { mesh: Mesh; matrix: Float32Array; own: Float32Array; n: number }

export class Grass {
  private readonly pool = new TilePool(1);
  private readonly cells = new Map<string, Cell>();
  private readonly near: Batch;
  private readonly far: Batch;
  private lx = 1e9;
  private lz = 1e9;
  private dirty = false;

  constructor(scene: Scene, tex: GroundTextures, noise: BaseTexture) {
    const m = new PBRMaterial("grass", scene);
    m.metallic = 0; m.roughness = 0.75; m.specularIntensity = 0.5; m.maxSimultaneousLights = 4; m.backFaceCulling = false;
    new GrassPlugin(m, tex, noise);
    const batch = (mesh: Mesh, cap: number): Batch => { mesh.material = m; mesh.isVisible = false; return { mesh, matrix: new Float32Array(cap * 16), own: new Float32Array(cap * 4), n: 0 }; };
    this.near = batch(tuft("grass near", 30, 0.12, 0.0046, 2, scene), 9000);
    this.far = batch(tuft("grass far", 15, 0.13, 0.0095, 1, scene), 42000);
    for (const b of [this.near, this.far]) {
      b.mesh.thinInstanceSetBuffer("matrix", b.matrix, 16, false);
      b.mesh.thinInstanceSetBuffer("gtuft", b.own, 4, false);
      b.mesh.thinInstanceCount = 0;
    }
  }

  get settled(): boolean {
    return this.pool.pending === 0 && !this.dirty;
  }

  update(x: number, y: number, z: number, ground: number): void {
    const high = y - ground > 25;
    // in a fast drive not in every frame
    const gone = Math.hypot(x - this.lx, z - this.lz);
    if (gone < 1.2 + view.speed * 0.1 && !(this.dirty && (view.speed < 8 || gone > 1))) return;
    this.lx = x; this.lz = z; this.dirty = false;
    this.near.n = this.far.n = 0;
    const now = performance.now(), i0 = Math.floor(x / CELL), j0 = Math.floor(z / CELL), r = Math.ceil(FAR / CELL);
    if (!high)
      for (let j = j0 - r; j <= j0 + r; j++)
        for (let i = i0 - r; i <= i0 + r; i++) {
          const dx = Math.max(0, i * CELL - x, x - (i + 1) * CELL), dz = Math.max(0, j * CELL - z, z - (j + 1) * CELL);
          if (dx * dx + dz * dz > FAR * FAR) continue;
          const key = `${i} ${j}`;
          let c = this.cells.get(key);
          if (!c) { this.cells.set(key, (c = { tufts: null, busy: true, used: now })); void this.load(c, i, j, Math.hypot(dx, dz)); }
          c.used = now;
          if (c.tufts) this.fill(c.tufts, x, z);
        }
    for (const b of [this.near, this.far]) {
      b.mesh.isVisible = b.n > 0;
      b.mesh.thinInstanceCount = b.n;
      if (!b.n) continue;
      b.mesh.thinInstancePartialBufferUpdate("matrix", b.n, 0);
      b.mesh.thinInstancePartialBufferUpdate("gtuft", b.n, 0);
    }
    if (this.cells.size > 160) for (const [k, c] of this.cells) if (!c.busy && now - c.used > 15000) this.cells.delete(k);
  }

  /** Rows of 6: x, y, z in the world, slope along x and z, number + 2 on a lot. */
  private fill(t: Float32Array, x: number, z: number): void {
    for (let k = 0; k < t.length; k += 6) {
      const dx = t[k] - x, dz = t[k + 2] - z, d2 = dx * dx + dz * dz;
      if (d2 > FAR * FAR) continue;
      const lot = t[k + 5] >= 2, u = t[k + 5] - (lot ? 2 : 0), b = d2 < NEAR * NEAR ? this.near : this.far;
      if (b === this.far && u > 0.55) continue;
      if ((b.n + 1) * 16 > b.matrix.length) continue;
      const a = u * 6283.1, c = Math.cos(a), s = Math.sin(a), size = 0.85 + 0.35 * ((u * 97) % 1), sx = t[k + 3], sz = t[k + 4], o = b.n * 16, M = b.matrix;
      M[o] = size * c; M[o + 1] = size * (c * sx - s * sz); M[o + 2] = -size * s; M[o + 3] = 0;
      M[o + 4] = 0; M[o + 5] = size; M[o + 6] = 0; M[o + 7] = 0;
      M[o + 8] = size * s; M[o + 9] = size * (s * sx + c * sz); M[o + 10] = size * c; M[o + 11] = 0;
      M[o + 12] = t[k]; M[o + 13] = t[k + 1]; M[o + 14] = t[k + 2]; M[o + 15] = 1;
      b.own[b.n * 4] = u; b.own[b.n * 4 + 1] = lot ? 1 : 0;
      b.n++;
    }
  }

  private async load(c: Cell, i: number, j: number, d: number): Promise<void> {
    const per = TILE / CELL, ti = Math.floor(i / per), tj = Math.floor(j / per);
    const got = await this.pool.request({ type: "grass", url: `data/ground/${ti}_${tj}.sfm`, cell: [i - ti * per, j - tj * per, CELL], tile: [ti * TILE, tj * TILE], density: PER_M2 }, () => d);
    c.tufts = (got?.[0]?.attributes.tuft.data as Float32Array | undefined) ?? new Float32Array(0);
    c.busy = false;
    this.dirty = true;
  }
}
