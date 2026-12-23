/**
 * A tile's ground for whoever walks and drives, as part ground@i_j brings it (`ground.pak`, engine/export/fine/map.py write_pak): 1024 x 1024
 * cells of 25 cm over the tile, row 0 at its south edge. Some 200 KB on the line instead of 5 MB; opened in some 50 ms.
 *
 *   kinds first (so that whoever wants only where one can stand may stop reading there), then the heights in steps of 1/256 m, as what a
 *   predictor (left + below - below-left) leaves of each, zigzagged, low bytes and then high bytes, all of it gzipped.
 */
export interface TileGround {
  n: number;            // cells each way
  cell: number;         // metres
  x0: number; z0: number;   // the south-west corner, scene coordinates
  h: Float32Array;      // world y of the highest flat ground in the middle of each cell, NaN where there is none (in a building)
  k: Uint8Array;        // 0 other ground, 1 road, 2 kerb top, 3 walk, 4 water (nobody stands there; the shore is where land, pier or quay ends), 255 none
}

/** The cells of a `ground.pak` file's bytes (still gzipped). */
export async function openGroundPak(packed: ArrayBuffer | Uint8Array): Promise<TileGround> {
  const raw = new Uint8Array(await new Response(new Blob([packed as BlobPart]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  return readGroundPak(raw);
}

/** The same of the bytes once ungzipped. */
export function readGroundPak(raw: Uint8Array): TileGround {
  const d = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  if (raw[0] !== 0x53 || raw[1] !== 0x46 || raw[2] !== 0x47 || raw[3] !== 0x31) throw new Error("ground.pak: not SFG1");
  const n = d.getUint32(4, true), cell = d.getFloat32(8, true), x0 = d.getFloat32(12, true), z0 = d.getFloat32(16, true), base = d.getFloat32(20, true), step = d.getFloat32(24, true);
  const N = n * n, k = raw.slice(32, 32 + N), lo = raw.subarray(32 + N, 32 + 2 * N), hi = raw.subarray(32 + 2 * N, 32 + 3 * N);
  if (raw.length < 32 + 3 * N) throw new Error("ground.pak: short");
  const q = new Uint16Array(N), h = new Float32Array(N);
  for (let y = 0, i = 0; y < n; y++) {
    for (let x = 0; x < n; x++, i++) {
      const p = y === 0 ? (x === 0 ? 0 : q[i - 1]) : x === 0 ? q[i - n] : q[i - 1] + q[i - n] - q[i - n - 1];
      const z = lo[i] | (hi[i] << 8), r = z & 1 ? -((z + 1) >> 1) : z >> 1;
      q[i] = (p + r) & 0xffff;
      h[i] = k[i] === 255 ? NaN : base + step * q[i];
    }
  }
  return { n, cell, x0, z0, h, k };
}

/** Height at (x, z) in scene coordinates: the cell's own (no blending across kerbs), NaN outside the tile or where there is no ground. */
export function heightAt(g: TileGround, x: number, z: number): number {
  const c = Math.floor((x - g.x0) / g.cell), r = Math.floor((z - g.z0) / g.cell);
  return c < 0 || r < 0 || c >= g.n || r >= g.n ? NaN : g.h[r * g.n + c];
}
