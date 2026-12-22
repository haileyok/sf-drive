/** Adds to a scene's description where the trees of its moving meshes lie (written by bvh.cpp into meshat.bin). */
import { readFileSync } from 'node:fs';
interface Moving { name: string; mesh: number; node?: number; tri?: number; box?: number[] }
export function withPlaces<T extends { moving?: Moving[] }>(json: T, file: string): T {
  const b = readFileSync(file), u = new Uint32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)), f = new Float32Array(u.buffer);
  for (const m of json.moving ?? []) { const o = m.mesh * 8; m.node = u[o]; m.tri = u[o + 1]; m.box = [...f.subarray(o + 2, o + 8)]; }
  return json;
}
