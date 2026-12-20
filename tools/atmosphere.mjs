// The sky's two tables, worked out once: node tools/atmosphere.mjs [--check]
// Writes src/core/atmosphere.bin from src/core/atmosphere.ts: three floats per cell, transmittance first. --check only says whether the file still fits the code.
import { readFileSync, writeFileSync } from "node:fs";
const { AtmosphereModel } = await import("../src/core/atmosphere.ts");
const m = new AtmosphereModel(1), file = new URL("../src/core/atmosphere.bin", import.meta.url);
const out = Float32Array.from([m.transmittance, m.multi].flatMap((t) => [...t].filter((_, i) => i % 4 < 3)));
if (process.argv.includes("--check")) {
  const b = readFileSync(file), have = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
  const off = have.length === out.length ? out.reduce((a, v, i) => Math.max(a, Math.abs(v - have[i])), 0) : Infinity;
  console.log(off < 1e-6 ? "atmosphere.bin fits" : `atmosphere.bin doesn't fit the code (off by ${off}): run tools/atmosphere.mjs`);
  process.exit(off < 1e-6 ? 0 : 1);
}
writeFileSync(file, Buffer.from(out.buffer));
console.log(`${out.length} numbers, ${out.length * 4} bytes`);
