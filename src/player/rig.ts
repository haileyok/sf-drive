import { Bone } from "@babylonjs/core/Bones/bone";
import { Skeleton } from "@babylonjs/core/Bones/skeleton";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Matrix } from "@babylonjs/core/Maths/math.vector";
import type { Scene } from "@babylonjs/core/scene";
import type { Movers } from "../core/movers";

export interface BoneInfo { name: string; parent: number; at: number[] }

/** c = a * b, quaternions x y z w */
export function mul(a: ArrayLike<number>, i: number, b: ArrayLike<number>, j: number, c: Float32Array, k: number): void {
  const ax = a[i], ay = a[i + 1], az = a[i + 2], aw = a[i + 3], bx = b[j], by = b[j + 1], bz = b[j + 2], bw = b[j + 3];
  c[k] = aw * bx + ax * bw + ay * bz - az * by;
  c[k + 1] = aw * by - ax * bz + ay * bw + az * bx;
  c[k + 2] = aw * bz + ax * by - ay * bx + az * bw;
  c[k + 3] = aw * bw - ax * bx - ay * by - az * bz;
}

/**
 * The bones of a person. In the pose the model was made in no bone is turned, so a bone's turn is simply how far it has turned from there: `q` against
 * its parent, `g` against the person. All in flat arrays; no objects are made in a frame.
 * Three kinds: the trunk, arms and hair are turned by `q`; the legs are set as whole matrices (`limb`), from where the feet stand; fingers and eyes
 * keep their pose in the hand or head for many frames (`hold`) and cost one product each.
 */
export class Rig {
  readonly n: number;
  readonly names: string[];
  readonly parent: Int16Array;
  /** where the joints are in the model */
  readonly at: Float32Array;
  readonly q: Float32Array;
  /** of the hips, added to their place in the model */
  readonly shift = new Float32Array(3);
  readonly g: Float32Array;
  readonly p: Float32Array;
  /** what the corners are multiplied with, a row-order matrix each */
  readonly m: Float32Array;
  readonly skeleton: Skeleton;
  private readonly texture: RawTexture;
  private readonly ids: Int32Array;
  private readonly one = new Float32Array(16);
  /** bones turned by q, parents first */
  private readonly free: Int16Array;
  /** fingers and eyes, and the bone each group hangs on */
  private readonly held: Int16Array;
  private readonly holder: Int16Array;
  private readonly hold: Float32Array;
  /** bones the averaging of frames knows by themselves */
  private readonly own: Int16Array;

  constructor(scene: Scene, bones: BoneInfo[], private readonly movers?: Movers) {
    const n = (this.n = bones.length);
    this.names = bones.map((b) => b.name);
    this.parent = Int16Array.from(bones, (b) => b.parent);
    this.at = Float32Array.from(bones.flatMap((b) => b.at));
    this.q = new Float32Array(n * 4);
    this.g = new Float32Array(n * 4);
    this.p = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) this.q[i * 4 + 3] = this.g[i * 4 + 3] = 1;
    this.m = new Float32Array((n + 1) * 16);
    for (let i = 0; i <= n; i++) for (let k = 0; k < 4; k++) this.m[i * 16 + k * 5] = 1;
    const all = [...this.names.keys()], stem = (i: number) => this.names[i].replace(/[LR]$/, "");
    const held = all.filter((i) => /^(thumb|index|middle|ring|pinky)\d|^eye/.test(this.names[i])), leg = all.filter((i) => /^(thigh|shin|foot|toe)$/.test(stem(i)));
    this.held = Int16Array.from(held);
    this.holder = Int16Array.from(held, (i) => { let k = i; while (held.includes(k)) k = this.parent[k]; return k; });
    this.hold = new Float32Array(held.length * 12);
    this.free = Int16Array.from(all.filter((i) => !held.includes(i) && !leg.includes(i)));
    const own = all.filter((i) => !held.includes(i) && !/^[uf]tw/.test(this.names[i]));
    this.own = Int16Array.from(own);
    this.texture = RawTexture.CreateRGBATexture(this.m, (n + 1) * 4, 1, scene, false, false, 1, 1);
    this.ids = new Int32Array(n);
    for (const i of own) this.ids[i] = movers?.take() ?? 0;
    for (const i of all) if (!own.includes(i)) { let k = i; while (!own.includes(k)) k = this.parent[k]; this.ids[i] = this.ids[k]; }
    const s = (this.skeleton = new Skeleton("figure", "figure", scene));
    for (const b of bones) new Bone(b.name, s, null, Matrix.Identity());
    // Babylon's own way over bones and matrices as objects is left out: it only gets to see the finished matrices
    const inside = s as unknown as { prepare(): void; _transformMatrices: Float32Array; _transformMatrixTexture: RawTexture; _isDirty: boolean; _textureWidth: number; _textureHeight: number };
    inside.prepare = () => {};
    inside._transformMatrices = this.m;
    inside._transformMatrixTexture = this.texture;
    inside._textureWidth = (n + 1) * 4;
    inside._textureHeight = 1;
    inside._isDirty = false;
    this.grip();
    this.solve();
  }

  index(name: string): number { return this.names.indexOf(name); }
  /** the number under which the averaging of frames knows a bone */
  mover(bone: number): number { return this.ids[bone]; }

  /** Works out the fingers' and eyes' place in the hand and head, after their `q` have been changed. */
  grip(): void {
    const { held, holder, hold, q, at, parent } = this, g = new Float32Array(this.n * 4), p = new Float32Array(this.n * 3), t = new Float32Array(16), v = new Float32Array(3);
    for (let h = 0; h < held.length; h++) {
      const i = held[h], j = parent[i], a = i * 4, o = i * 3;
      if (j === holder[h]) for (let k = 0; k < 4; k++) g[a + k] = q[a + k]; else mul(g, j * 4, q, a, g, a);
      if (j === holder[h]) for (let k = 0; k < 3; k++) p[o + k] = at[o + k];
      else { spin(g, j * 4, at[o] - at[j * 3], at[o + 1] - at[j * 3 + 1], at[o + 2] - at[j * 3 + 2], v); for (let k = 0; k < 3; k++) p[o + k] = p[j * 3 + k] + v[k]; }
      turn(g[a], g[a + 1], g[a + 2], g[a + 3], t, 0);
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) hold[h * 12 + r * 3 + c] = t[r * 4 + c];
      for (let c = 0; c < 3; c++) hold[h * 12 + 9 + c] = p[o + c] - (at[o] * t[c] + at[o + 1] * t[4 + c] + at[o + 2] * t[8 + c]);
    }
  }

  /** The trunk, arms and hair: from the turns against the parents to turns, places and matrices in the person's space. `from`: place in the list to begin at. */
  solve(from = 0, to = this.free.length): void {
    const { free, parent, at, q, g, p } = this;
    for (let f = from; f < to; f++) {
      const i = free[f], j = parent[i], a = i * 4, o = i * 3;
      const bx = q[a], by = q[a + 1], bz = q[a + 2], bw = q[a + 3];
      if (j < 0) {
        g[a] = bx; g[a + 1] = by; g[a + 2] = bz; g[a + 3] = bw;
        p[o] = at[o] + this.shift[0]; p[o + 1] = at[o + 1] + this.shift[1]; p[o + 2] = at[o + 2] + this.shift[2];
      } else {
        const b = j * 4, r = j * 3, ax = g[b], ay = g[b + 1], az = g[b + 2], aw = g[b + 3];
        g[a] = aw * bx + ax * bw + ay * bz - az * by;
        g[a + 1] = aw * by - ax * bz + ay * bw + az * bx;
        g[a + 2] = aw * bz + ax * by - ay * bx + az * bw;
        g[a + 3] = aw * bw - ax * bx - ay * by - az * bz;
        const x = at[o] - at[r], y = at[o + 1] - at[r + 1], z = at[o + 2] - at[r + 2];
        const tx = 2 * (ay * z - az * y), ty = 2 * (az * x - ax * z), tz = 2 * (ax * y - ay * x);
        p[o] = p[r] + x + aw * tx + ay * tz - az * ty;
        p[o + 1] = p[r + 1] + y + aw * ty + az * tx - ax * tz;
        p[o + 2] = p[r + 2] + z + aw * tz + ax * ty - ay * tx;
      }
      this.lay(i);
    }
  }
  /** first place in the list of `solve` of a bone */
  place(name: string): number { return this.free.indexOf(this.index(name)); }

  /** matrix of a bone from its turn and place */
  lay(i: number): void {
    const { g, p, at, m } = this, a = i * 4, o = i * 3, k = i * 16;
    const x = g[a], y = g[a + 1], z = g[a + 2], w = g[a + 3], x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, yy = y * y2, zz = z * z2, xy = x * y2, xz = x * z2, yz = y * z2, xw = w * x2, yw = w * y2, zw = w * z2;
    const a0 = 1 - yy - zz, a1 = xy + zw, a2 = xz - yw, b0 = xy - zw, b1 = 1 - xx - zz, b2 = yz + xw, c0 = xz + yw, c1 = yz - xw, c2 = 1 - xx - yy;
    m[k] = a0; m[k + 1] = a1; m[k + 2] = a2; m[k + 4] = b0; m[k + 5] = b1; m[k + 6] = b2; m[k + 8] = c0; m[k + 9] = c1; m[k + 10] = c2;
    const u = at[o], v = at[o + 1], t = at[o + 2];
    m[k + 12] = p[o] - u * a0 - v * b0 - t * c0;
    m[k + 13] = p[o + 1] - u * a1 - v * b1 - t * c1;
    m[k + 14] = p[o + 2] - u * a2 - v * b2 - t * c2;
  }

  /** A bone set whole: its joint and its three axes (where x, y and z of the model go). */
  limb(i: number, px: number, py: number, pz: number, a0: number, a1: number, a2: number, b0: number, b1: number, b2: number, c0: number, c1: number, c2: number): void {
    const { at, m } = this, o = i * 3, k = i * 16, u = at[o], v = at[o + 1], t = at[o + 2];
    m[k] = a0; m[k + 1] = a1; m[k + 2] = a2; m[k + 4] = b0; m[k + 5] = b1; m[k + 6] = b2; m[k + 8] = c0; m[k + 9] = c1; m[k + 10] = c2;
    m[k + 12] = px - u * a0 - v * b0 - t * c0;
    m[k + 13] = py - u * a1 - v * b1 - t * c1;
    m[k + 14] = pz - u * a2 - v * b2 - t * c2;
  }

  /** fingers and eyes after hand and head, then all to the graphics card */
  skin(): void {
    const { held, holder, hold: h, m } = this;
    for (let i = 0, a = 0; i < held.length; i++, a += 12) {
      const k = held[i] * 16, j = holder[i] * 16;
      const a0 = m[j], a1 = m[j + 1], a2 = m[j + 2], b0 = m[j + 4], b1 = m[j + 5], b2 = m[j + 6], c0 = m[j + 8], c1 = m[j + 9], c2 = m[j + 10];
      let x = h[a], y = h[a + 1], z = h[a + 2];
      m[k] = x * a0 + y * b0 + z * c0; m[k + 1] = x * a1 + y * b1 + z * c1; m[k + 2] = x * a2 + y * b2 + z * c2;
      x = h[a + 3]; y = h[a + 4]; z = h[a + 5];
      m[k + 4] = x * a0 + y * b0 + z * c0; m[k + 5] = x * a1 + y * b1 + z * c1; m[k + 6] = x * a2 + y * b2 + z * c2;
      x = h[a + 6]; y = h[a + 7]; z = h[a + 8];
      m[k + 8] = x * a0 + y * b0 + z * c0; m[k + 9] = x * a1 + y * b1 + z * c1; m[k + 10] = x * a2 + y * b2 + z * c2;
      x = h[a + 9]; y = h[a + 10]; z = h[a + 11];
      m[k + 12] = x * a0 + y * b0 + z * c0 + m[j + 12]; m[k + 13] = x * a1 + y * b1 + z * c1 + m[j + 13]; m[k + 14] = x * a2 + y * b2 + z * c2 + m[j + 14];
    }
    this.texture.update(m);
  }

  /** tells the averaging of frames where every bone is; w: the person's matrix; `upright`: only a turn about y and a place */
  tell(w: Float32Array, upright = true): void {
    if (!this.movers) return;
    const { own, m, one, ids } = this, c = w[0], s = w[8], x = w[12], y = w[13], z = w[14];
    if (!upright) { for (const b of own) { chain(m, b * 16, w, one); this.movers.set(ids[b], one); } return; }
    for (let i = 0; i < own.length; i++) {
      const b = own[i], k = b * 16;
      for (let r = 0; r < 16; r += 4) { const u = m[k + r], v = m[k + r + 2]; one[r] = u * c + v * s; one[r + 1] = m[k + r + 1]; one[r + 2] = v * c - u * s; }
      one[12] += x; one[13] += y; one[14] += z; one[15] = 1;
      this.movers.set(ids[b], one);
    }
  }
}

/** c = a * b, matrices in row order whose last column is 0 0 0 1 */
export function chain(a: Float32Array, i: number, b: Float32Array, c: Float32Array, k = 0): void {
  for (let r = 0; r < 16; r += 4) {
    const x = a[i + r], y = a[i + r + 1], z = a[i + r + 2], w = r === 12 ? 1 : 0;
    c[k + r] = x * b[0] + y * b[4] + z * b[8] + w * b[12]; c[k + r + 1] = x * b[1] + y * b[5] + z * b[9] + w * b[13]; c[k + r + 2] = x * b[2] + y * b[6] + z * b[10] + w * b[14]; c[k + r + 3] = w;
  }
}

/** v turned by the quaternion at a[i] */
export function spin(a: ArrayLike<number>, i: number, x: number, y: number, z: number, out: Float32Array): void {
  const ax = a[i], ay = a[i + 1], az = a[i + 2], aw = a[i + 3], tx = 2 * (ay * z - az * y), ty = 2 * (az * x - ax * z), tz = 2 * (ax * y - ay * x);
  out[0] = x + aw * tx + ay * tz - az * ty; out[1] = y + aw * ty + az * tx - ax * tz; out[2] = z + aw * tz + ax * ty - ay * tx;
}

/** rows of the matrix for a turn (Babylon's order: v * M) */
export function turn(x: number, y: number, z: number, w: number, m: Float32Array, k: number): void {
  const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, xw = x * w, yw = y * w, zw = z * w;
  m[k] = 1 - 2 * (yy + zz); m[k + 1] = 2 * (xy + zw); m[k + 2] = 2 * (xz - yw); m[k + 3] = 0;
  m[k + 4] = 2 * (xy - zw); m[k + 5] = 1 - 2 * (xx + zz); m[k + 6] = 2 * (yz + xw); m[k + 7] = 0;
  m[k + 8] = 2 * (xz + yw); m[k + 9] = 2 * (yz - xw); m[k + 10] = 1 - 2 * (xx + yy); m[k + 11] = 0;
}
