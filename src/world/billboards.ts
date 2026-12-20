import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import { enlist } from "../core/crew";
import { toMesh } from "../core/meshes";
import { texture } from "../core/net";
import { NIGHT } from "../core/accents";
import { view } from "../core/view";

interface Site { x: number; y: number; z: number; heading: number; w: number; h: number; on: "roof" | "wall" | "pole"; lift: number; design: number; street: string }

/** A picture is fetched from this far away, and from this far by somebody who races past: the board is twenty pixels wide there. */
const REACH = 1300, RACING = 650;

/** Collects boxes given in a board's own frame: x to the right seen from the front, y up, z out of the front. */
class Boxes {
  readonly p: number[] = [];
  readonly n: number[] = [];
  readonly c: number[] = [];
  readonly i: number[] = [];
  constructor(private readonly s: Site) {}
  private put(x: number, y: number, z: number): [number, number, number] {
    const { s } = this, a = Math.sin(s.heading), b = Math.cos(s.heading);
    return [s.x + z * a + x * b, s.y + y, s.z + z * b - x * a];
  }
  /** A beam from a to b, `t` thick within the plane of the board and `u` deep. */
  beam(a: number[], b: number[], t: number, col: number[], u = t): void {
    const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], L = Math.hypot(...d) || 1, f = d.map((v) => v / L);
    // two directions square to the beam
    let r = Math.abs(f[1]) > 0.9 ? [1, 0, 0] : [f[2], 0, -f[0]];
    const rl = Math.hypot(...r); r = r.map((v) => v / rl);
    const q = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]];
    const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
    const A = [f, r, q], H = Math.abs(f[1]) > 0.9 ? [L / 2, t / 2, u / 2] : [L / 2, u / 2, t / 2];
    for (let k = 0; k < 3; k++)
      for (const sg of [-1, 1]) {
        const N = A[k].map((v) => v * sg), U = A[(k + 1) % 3], V = A[(k + 2) % 3], hu = H[(k + 1) % 3], hv = H[(k + 2) % 3], at = this.p.length / 3;
        for (const [eu, ev] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
          const o = [0, 1, 2].map((e) => m[e] + N[e] * H[k] + U[e] * eu * hu + V[e] * ev * hv);
          this.p.push(...this.put(o[0], o[1], o[2]));
          const g = this.put(N[0], N[1], N[2]), z = this.put(0, 0, 0);
          this.n.push(g[0] - z[0], g[1] - z[1], g[2] - z[2]);
          this.c.push(col[0], col[1], col[2], 1);
        }
        // counter-clockwise seen from outside, whichever way the frame turned
        const P = (e: number) => [0, 1, 2].map((w) => this.p[(at + e) * 3 + w]), p0 = P(0), p1 = P(1), p2 = P(2);
        const e1 = p1.map((v, w) => v - p0[w]), e2 = p2.map((v, w) => v - p0[w]);
        const c = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        const same = c[0] * this.n[at * 3] + c[1] * this.n[at * 3 + 1] + c[2] * this.n[at * 3 + 2] < 0; // left-handed
        this.i.push(...(same ? [at, at + 1, at + 2, at, at + 2, at + 3] : [at, at + 2, at + 1, at, at + 3, at + 2]));
      }
  }
}

function structure(s: Site): Boxes {
  const b = new Boxes(s), W = s.w, H = s.h, y0 = s.lift, y1 = y0 + H, steel = [0.17, 0.18, 0.17], dark = [0.075, 0.08, 0.075], back = [0.24, 0.25, 0.24];
  b.beam([-W / 2, (y0 + y1) / 2, -0.12], [W / 2, (y0 + y1) / 2, -0.12], H, back, 0.2);
  for (const [a, c] of [[[-W / 2 - 0.1, y0 - 0.06], [W / 2 + 0.1, y0 - 0.06]], [[-W / 2 - 0.1, y1 + 0.06], [W / 2 + 0.1, y1 + 0.06]], [[-W / 2 - 0.06, y0], [-W / 2 - 0.06, y1]], [[W / 2 + 0.06, y0], [W / 2 + 0.06, y1]]]) b.beam([...a, -0.04], [...c, -0.04], 0.13, dark, 0.32);
  const posts = Math.max(3, Math.round(W / 3));
  if (s.on === "wall") {
    for (let k = 0; k < posts; k++) { const x = (k / (posts - 1) - 0.5) * (W - 1); b.beam([x, y0 + 0.4, -0.34], [x, y0 + 0.4, -0.2], 0.14, steel); b.beam([x, y1 - 0.4, -0.34], [x, y1 - 0.4, -0.2], 0.14, steel); }
  } else {
    for (const f of [0.15, 0.5, 0.85]) b.beam([-W / 2, y0 + H * f, -0.32], [W / 2, y0 + H * f, -0.32], 0.14, steel);
    if (s.on === "roof")
      for (let k = 0; k < posts; k++) {
        const x = (k / (posts - 1) - 0.5) * (W - 1);
        b.beam([x, 0, -0.48], [x, y1 - 0.2, -0.48], 0.18, steel);
        b.beam([x, 0, -0.48 - H * 0.62], [x, y0 + H * 0.72, -0.5], 0.11, steel);
        b.beam([x, 0.12, -0.48 - H * 0.62], [x, 0.12, -0.3], 0.12, steel);
        if (k > 0) { const w = (k - 1) / (posts - 1) - 0.5; b.beam([w * (W - 1), 0.2, -0.56], [x, y0 + H * 0.5, -0.56], 0.05, steel); }
      }
    else {
      b.beam([0, -0.5, -0.75], [0, y1 - 0.6, -0.75], 0.85, steel);
      b.beam([-W * 0.42, y0 + 0.5, -0.62], [W * 0.42, y0 + 0.5, -0.62], 0.34, steel);
      b.beam([-W * 0.42, y1 - 0.8, -0.62], [W * 0.42, y1 - 0.8, -0.62], 0.34, steel);
    }
  }
  // walkway under the picture, with the lamps on arms in front of it
  b.beam([-W / 2, y0 - 0.32, 0.42], [W / 2, y0 - 0.32, 0.42], 0.05, dark, 0.62);
  b.beam([-W / 2, y0 - 0.22, 0.74], [W / 2, y0 - 0.22, 0.74], 0.05, steel);
  const lamps = W > 10 ? 4 : 2;
  for (let k = 0; k < lamps; k++) {
    const x = ((k + 0.5) / lamps - 0.5) * W;
    b.beam([x, y0 - 0.3, 0.5], [x, y0 - 0.45, 1.75], 0.05, steel);
    b.beam([x - 0.28, y0 - 0.38, 1.78], [x + 0.28, y0 - 0.38, 1.78], 0.2, dark, 0.26);
  }
  return b;
}

/** The city's billboards: frames are always there, pictures come when somebody is near enough to read them. */
export class Billboards {
  private sites: Site[] = [];
  private readonly faces: (Mesh | null)[] = [];
  private readonly art = new Map<number, PBRMaterial>();
  private readonly steel: PBRMaterial;
  private waiting = 0;

  constructor(private readonly scene: Scene, private readonly env: Env, private readonly shadows: CascadedShadowGenerator | null) {
    this.steel = new PBRMaterial("billboard steel", scene);
    this.steel.metallic = 0.35;
    this.steel.roughness = 0.62;
  }

  async init(): Promise<void> {
    const r = await fetch("data/billboards.json");
    if (!r.ok || !r.headers.get("content-type")?.includes("json")) return;
    this.sites = (await r.json()) as Site[];
    for (const s of this.sites) {
      const b = structure(s), n = b.p.length / 3, pos = new Float32Array(b.p);
      for (let k = 0; k < n; k++) { pos[k * 3] -= s.x; pos[k * 3 + 1] -= s.y; pos[k * 3 + 2] -= s.z; }
      const m = toMesh(`billboard frame ${s.street}`, { name: "frame", material: "steel", vertexCount: n, index: new Uint32Array(b.i), attributes: {
        position: { data: pos, size: 3, normalized: false }, normal: { data: Int8Array.from(b.n.flatMap((v, k) => (k % 3 === 2 ? [v * 127, 0] : [v * 127]))), size: 4, normalized: true },
        color: { data: Float32Array.from(b.c), size: 4, normalized: false },
      } }, this.scene);
      m.position.set(s.x, s.y, s.z);
      m.freezeWorldMatrix();
      m.material = this.steel;
      m.receiveShadows = true;
      enlist("billboard frames", m, { shadows: this.shadows });
      this.faces.push(null);
    }
  }

  get settled(): boolean {
    return this.waiting === 0;
  }

  private picture(i: number): PBRMaterial {
    const have = this.art.get(i);
    if (have) return have;
    const m = new PBRMaterial(`billboard ${i}`, this.scene);
    this.waiting++;
    const done = () => { this.waiting--; };
    const t = texture(`assets/billboards/bulletin_${i}.png`, this.scene, { onLoad: done, onError: done });
    t.anisotropicFilteringLevel = 16;
    t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
    m.albedoTexture = m.emissiveTexture = t;
    m.albedoColor = new Color3(0.82, 0.82, 0.8); // printed vinyl, a little faded
    m.metallic = 0;
    m.roughness = 0.5;
    this.art.set(i, m);
    return m;
  }

  update(x: number, z: number): void {
    // floodlights from below at night
    const lit = NIGHT.billboard * Math.min(1, Math.max(0, (this.env.night - 0.2) * 3));
    for (const m of this.art.values()) m.emissiveColor.set(lit, lit * 0.95, lit * 0.86);
    const reach = view.speed > 20 ? RACING : REACH;
    this.sites.forEach((s, k) => {
      if (Math.hypot(s.x - x, s.z - z) > reach || this.faces[k]) return;
      const a = Math.sin(s.heading), b = Math.cos(s.heading), at = (u: number, v: number) => [u * b + 0.012 * a, v, -u * a + 0.012 * b];
      const m = toMesh(`billboard ${s.street}`, { name: "face", material: "art", vertexCount: 4, index: new Uint32Array([0, 2, 1, 0, 3, 2]), attributes: {
        // seen from the front, the board's own x runs to the left
        position: { data: new Float32Array([...at(-s.w / 2, s.lift), ...at(s.w / 2, s.lift), ...at(s.w / 2, s.lift + s.h), ...at(-s.w / 2, s.lift + s.h)]), size: 3, normalized: false },
        normal: { data: new Int8Array(Array.from({ length: 4 }, () => [a * 127, 0, b * 127, 0]).flat()), size: 4, normalized: true },
        uv: { data: new Float32Array([1, 0, 0, 0, 0, 1, 1, 1]), size: 2, normalized: false },
      } }, this.scene);
      m.position.set(s.x, s.y, s.z);
      m.freezeWorldMatrix();
      m.material = this.picture(s.design);
      m.material.backFaceCulling = false;
      m.receiveShadows = true;
      this.faces[k] = m;
    });
  }
}
