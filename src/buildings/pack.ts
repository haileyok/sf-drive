import type { MeshData } from "../core/sfm";
import { LAYERS } from "./layers";

/*
 * Houses on their way to the graphics card: 28 bytes a vertex next to the camera and 24 farther off, 12 more for glass.
 *
 * position  four times 16 bits: x, y, z in steps of 1/512, 1/1024 and 1/512 m, and what doesn't fit (below). Exact sums in the shader: the steps are powers of two.
 * normal    three bytes; the fourth has the last bits of the position, down to 1/4096 m, for the picture. The maps of the sun do without them.
 * fuv       two floats, or from level 1 on two times 16 bits: steps of 1/64 m, or 1/1024 where they are places in an atlas.
 */

/** A corner below and beside everything, in whole steps of the high parts (128, 64 and 128 m). */
const OX = -2944, OY = -128, OZ = -2688;
const ATLAS = LAYERS.map((l) => l.size === 0);

/** The mesh with its attributes packed, and the box around it. Everything has to lie between y = -64 and y = 384. `far`: short texture coordinates. */
export function packHouses<M extends MeshData>(m: M, far: boolean): M & { box: number[] } {
  const A = m.attributes, n = m.vertexCount, p = A.position.data, nor = A.normal.data as Int8Array, uv = A.fuv.data, dat = A.fdat.data, glass = !!A.fwin;
  const P = new Uint16Array(n * 4), box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity], S = far ? new Int16Array(n * 2) : null;
  for (let i = 0; i < n; i++) {
    const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2], X = Math.round((x - OX) * 4096), Y = Math.round((y - OY) * 2048), Z = Math.round((z - OZ) * 4096);
    if (x < box[0]) box[0] = x; if (x > box[3]) box[3] = x;
    if (y < box[1]) box[1] = y; if (y > box[4]) box[4] = y;
    if (z < box[2]) box[2] = z; if (z > box[5]) box[5] = z;
    P[i * 4] = X >> 3; P[i * 4 + 1] = Y >> 1; P[i * 4 + 2] = Z >> 3;
    P[i * 4 + 3] = (far ? 32768 : 0) | ((X >> 19) << 9) | ((Z >> 19) << 3) | (Y >> 17);
    nor[i * 4 + 3] = (X & 7) | ((Z & 7) << 3) | ((Y & 1) << 6);
    if (S) { const k = !glass && ATLAS[dat[i * 4]] ? 1024 : 64; for (const c of [0, 1]) S[i * 2 + c] = Math.max(-32768, Math.min(32767, Math.round(uv[i * 2 + c] * k))); }
  }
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
