import { X0, Z0 } from "../core/extent";
import type { MeshData } from "../core/sfm";
import { LAYERS } from "./layers";

/*
 * Houses on their way to the graphics card: 28 bytes a vertex next to the camera and 24 farther off, 12 more for glass.
 *
 * position  four times 16 bits: x, y, z in steps of 1/512, 1/1024 and 1/512 m, and what doesn't fit (below). Exact sums in the shader: the steps are powers of two.
 * normal    three bytes; the fourth has the last bits of the position, down to 1/4096 m, for the picture. The maps of the sun do without them.
 * fuv       two floats, or from level 1 on two times 16 bits: steps of 1/64 m, or 1/1024 where they are places in an atlas.
 */

/** A corner below and beside everything, in whole steps of the high parts (128, 64 and 128 m; there are 64, 8 and 64 of them). */
const OX = X0 - 384, OY = -128, OZ = Z0 - 384;
const ATLAS = LAYERS.map((l) => l.size === 0);

/** The mesh with its attributes packed, and the box around it. Everything has to lie between y = -64 and y = 384. `far`: short texture coordinates; ax, az: where the tile lies. */
export function packHouses<M extends MeshData>(m: M, far: boolean, ax = 0, az = 0): M & { box: number[] } {
  const A = m.attributes, n = m.vertexCount, p = A.position.data, nor = A.normal.data as Int8Array, uv = A.fuv.data, dat = A.fdat.data, glass = !!A.fwin;
  const P = new Uint16Array(n * 4), S = far ? new Int16Array(n * 2) : null, sign = far ? 32768 : 0;
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  // some browsers never compile this: few steps rather than short ones
  for (let i = 0, a = 0, b = 0; i < n; i++, a += 3, b += 4) {
    const x = p[a] + ax, y = p[a + 1], z = p[a + 2] + az, X = ((x - OX) * 4096 + 0.5) | 0, Y = ((y - OY) * 2048 + 0.5) | 0, Z = ((z - OZ) * 4096 + 0.5) | 0;
    if (x < x0) x0 = x; if (x > x1) x1 = x;
    if (y < y0) y0 = y; if (y > y1) y1 = y;
    if (z < z0) z0 = z; if (z > z1) z1 = z;
    P[b] = X >> 3; P[b + 1] = Y >> 1; P[b + 2] = Z >> 3;
    P[b + 3] = sign | ((X >> 19) << 9) | ((Z >> 19) << 3) | (Y >> 17);
    nor[b + 3] = (X & 7) | ((Z & 7) << 3) | ((Y & 1) << 6);
  }
  if (S)
    for (let a = 0, e = n * 2; a < e; a += 2) {
      const k = !glass && ATLAS[dat[a * 2]] ? 1024 : 64;
      let u = uv[a] * k + 0.5, v = uv[a + 1] * k + 0.5;
      // or it would begin again at the other end
      if (u > 32767 || u < -32767 || v > 32767 || v < -32767) { u = Math.max(-32767, Math.min(32767, u)); v = Math.max(-32767, Math.min(32767, v)); }
      S[a] = Math.floor(u); S[a + 1] = Math.floor(v);
    }
  const box = [x0, y0, z0, x1, y1, z1];
  A.position = { data: P, size: 4, normalized: false };
  if (S) A.fuv = { data: S, size: 2, normalized: false };
  return Object.assign(m, { box });
}

/** `housePlace(position, w)`: where a vertex is. w: the last bits, 0 without them. Meshes that aren't packed have a one as fourth number, which no packed vertex has. */
export const PLACE_GLSL = /* glsl */ `
vec3 housePlace(vec4 p, float w) {
  if (p.w < 1.5) return p.xyz;
  int h = int(p.w + 0.5), l = int(w * 127.0 + 0.5);
  return vec3(float((h >> 9) & 63), float(h & 7), float((h >> 3) & 63)) * vec3(128.0, 64.0, 128.0) + vec3(${OX}.0, ${OY}.0, ${OZ}.0) + p.xyz / vec3(512.0, 1024.0, 512.0) + vec3(float(l & 7), float((l >> 6) & 1) * 2.0, float((l >> 3) & 7)) / 4096.0;
}`;

/** The texture coordinates of a vertex; l: its layer. */
export const PLACE_UV_GLSL = /* glsl */ `
vec2 houseUv(vec2 uv, float w, int l) {
  if (w < 32767.5) return uv;
  #ifndef FAC_GLASS
  if (${ATLAS.flatMap((a, i) => (a ? [`l == ${i}`] : [])).join(" || ")}) return uv / 1024.0;
  #endif
  return uv / 64.0;
}`;
