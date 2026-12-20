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
  readonly skeleton: Skeleton;
  private readonly m: Float32Array;
  private readonly texture: RawTexture;
  private readonly ids: Int32Array;
  private readonly one = new Float32Array(16);

  constructor(scene: Scene, bones: BoneInfo[], private readonly movers?: Movers) {
    const n = (this.n = bones.length);
    this.names = bones.map((b) => b.name);
    this.parent = Int16Array.from(bones, (b) => b.parent);
    this.at = Float32Array.from(bones.flatMap((b) => b.at));
    this.q = new Float32Array(n * 4);
    this.g = new Float32Array(n * 4);
    this.p = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) this.q[i * 4 + 3] = 1;
    this.m = new Float32Array((n + 1) * 16);
    this.texture = RawTexture.CreateRGBATexture(this.m, (n + 1) * 4, 1, scene, false, false, 1, 1);
    this.ids = Int32Array.from(bones, () => movers?.take() ?? 0);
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
    this.solve();
    this.skin();
  }

  index(name: string): number { return this.names.indexOf(name); }
  /** the number under which the averaging of frames knows a bone */
  mover(bone: number): number { return this.ids[bone]; }

  /** from the turns against the parents to turns and places in the person's space; `from`: first bone to work out again */
  solve(from = 0): void {
    const { n, parent, at, q, g, p } = this;
    for (let i = from; i < n; i++) {
      const j = parent[i], a = i * 4, o = i * 3;
      if (j < 0) {
        for (let k = 0; k < 4; k++) g[a + k] = q[a + k];
        for (let k = 0; k < 3; k++) p[o + k] = at[o + k] + this.shift[k];
        continue;
      }
      const b = j * 4, r = j * 3;
      mul(g, b, q, a, g, a);
      const x = at[o] - at[r], y = at[o + 1] - at[r + 1], z = at[o + 2] - at[r + 2], qx = g[b], qy = g[b + 1], qz = g[b + 2], qw = g[b + 3];
      const tx = 2 * (qy * z - qz * y), ty = 2 * (qz * x - qx * z), tz = 2 * (qx * y - qy * x);
      p[o] = p[r] + x + qw * tx + qy * tz - qz * ty;
      p[o + 1] = p[r + 1] + y + qw * ty + qz * tx - qx * tz;
      p[o + 2] = p[r + 2] + z + qw * tz + qx * ty - qy * tx;
    }
  }

  /** the matrices for the graphics card */
  skin(): void {
    const { n, at, g, p, m } = this;
    for (let i = 0; i < n; i++) {
      const a = i * 4, o = i * 3, k = i * 16;
      turn(g[a], g[a + 1], g[a + 2], g[a + 3], m, k);
      const x = at[o], y = at[o + 1], z = at[o + 2];
      m[k + 12] = p[o] - (x * m[k] + y * m[k + 4] + z * m[k + 8]);
      m[k + 13] = p[o + 1] - (x * m[k + 1] + y * m[k + 5] + z * m[k + 9]);
      m[k + 14] = p[o + 2] - (x * m[k + 2] + y * m[k + 6] + z * m[k + 10]);
      m[k + 15] = 1;
    }
    this.texture.update(m);
  }

  /** tells the averaging of frames where every bone is; w: the person's matrix (row order, no scaling) */
  tell(w: Float32Array): void {
    if (!this.movers) return;
    const { n, m, one, ids } = this;
    for (let i = 0; i < n; i++) {
      const k = i * 16;
      for (let r = 0; r < 4; r++) for (let c = 0; c < 3; c++) one[r * 4 + c] = m[k + r * 4] * w[c] + m[k + r * 4 + 1] * w[4 + c] + m[k + r * 4 + 2] * w[8 + c] + (r === 3 ? w[12 + c] : 0);
      one[3] = one[7] = one[11] = 0; one[15] = 1;
      this.movers.set(ids[i], one);
    }
  }
}

/** rows of the matrix for a turn (Babylon's order: v * M) */
export function turn(x: number, y: number, z: number, w: number, m: Float32Array, k: number): void {
  const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, xw = x * w, yw = y * w, zw = z * w;
  m[k] = 1 - 2 * (yy + zz); m[k + 1] = 2 * (xy + zw); m[k + 2] = 2 * (xz - yw); m[k + 3] = 0;
  m[k + 4] = 2 * (xy - zw); m[k + 5] = 1 - 2 * (xx + zz); m[k + 6] = 2 * (yz + xw); m[k + 7] = 0;
  m[k + 8] = 2 * (xz + yw); m[k + 9] = 2 * (yz - xw); m[k + 10] = 1 - 2 * (xx + yy); m[k + 11] = 0;
}
