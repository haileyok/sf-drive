/** What a part's description says (engine/CONTRACT.md); shared by pack.ts and world.ts. */
import { readFileSync } from 'node:fs';
export const FLAG = { cutout: 1, thin: 2, glass: 4, lit: 8, nocast: 16, timed: 32 } as Record<string, number>;
export interface Mesh { name: string; verts: number; tris: number; pos: number; nrm: number; nrmFormat?: string; uv?: number; col?: number; x?: number; idx: number; mat?: number; mats?: number }
export type Map1 = string | [string, number];
export interface Mat { name: string; family?: string; flags?: string[]; color?: string; detail?: string | { normal?: string; gl?: boolean; rough?: Map1; metal?: Map1 }; height?: string; emissive?: string; base?: number[]; rough?: number; metal?: number; bump?: number; emit?: number[]; p?: number[]; when?: string | number[] }
export interface PartFile { bin: string; meshes: Mesh[]; instances: { mesh: number; m: number[]; x?: number; tint?: number[]; /** which picture draws it, where a thing comes twice: only `live` is taken */ form?: 'reference' | 'live' }[]; records?: { offset: number; count: number }; materials: Mat[]; textures?: { file: string; use: string }[]; lights?: object[]; moving?: string[]; data?: string; /** further files of the data (moves.<name>), named moves_<part>.<name> in the scene */ files?: string[] }

export function sizeOf(file: string): number {
  const b = readFileSync(file);
  if (b[0] === 0x89) return Math.max(b.readUInt32BE(16), b.readUInt32BE(20));
  if (b.toString('latin1', 0, 4) === 'RIFF') {
    const k = b.toString('latin1', 12, 16);
    if (k === 'VP8X') return Math.max(1 + b.readUIntLE(24, 3), 1 + b.readUIntLE(27, 3));
    if (k === 'VP8L') { const v = b.readUInt32LE(21); return Math.max((v & 0x3fff) + 1, ((v >> 14) & 0x3fff) + 1); }
    return Math.max(b.readUInt16LE(26) & 0x3fff, b.readUInt16LE(28) & 0x3fff);
  }
  if (b[0] === 0xff) for (let i = 2; i < b.length;) { const m = b[i + 1], l = b.readUInt16BE(i + 2); if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return Math.max(b.readUInt16BE(i + 5), b.readUInt16BE(i + 7)); i += 2 + l; }
  throw new Error(`what is ${file}?`);
}
