// node tools/woods.mjs <data folder> <trees.<hash>.json> [beds.json]
// Writes <data>/woods.bin: every tree of the city as the page would place it (Props.tree in src/world/props.ts), for those that stand too far away for their
// lists to be loaded (src/props-dev/woods.ts). Run it whenever trees in data/props move, change or go, and when the list of looks does.
// beds.json: with a third name, the open beds as the page would lay them instead, [tile, kind, row in it, look of the bed, height of the tree, matrix (16)], for pipeline/feet/lay.py; woods.bin stays as it is.
//
// woods.bin   u32 length of the head, the head {n, looks: [key of each look]} as JSON filled up to a multiple of 4, then 12 bytes per tree, as the graphics card takes them:
//             u16 x, z in 1/8 m from the south-west corner of the map; u16 y in cm from 10 m below the sea; u8 size in 1/100, u8 heading in 1/256 of a turn; u8 look; 3 empty
import { readFileSync, writeFileSync, readdirSync } from "node:fs";
import { inflateSync } from "node:zlib";
import { createServer } from "vite";

const [data, list, beds] = process.argv.slice(2);
globalThis.location ??= { search: "", href: "http://localhost/" };

/** An 8-bit picture with one channel, as pipeline/ground.py writes surface.png. */
function grey(file) {
  const b = readFileSync(file), w = b.readUInt32BE(16), h = b.readUInt32BE(20), parts = [];
  if (b[24] !== 8 || ![0, 3].includes(b[25]) || b[28]) throw new Error(`${file}: not one channel of 8 bits`);
  for (let o = 8; o < b.length; ) { const n = b.readUInt32BE(o); if (b.toString("latin1", o + 4, o + 8) === "IDAT") parts.push(b.subarray(o + 8, o + 8 + n)); o += n + 12; }
  const raw = inflateSync(Buffer.concat(parts)), out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (w + 1)], r = y * (w + 1) + 1, o = y * w;
    for (let x = 0; x < w; x++) {
      const a = x ? out[o + x - 1] : 0, u = y ? out[o + x - w] : 0, c = x && y ? out[o + x - w - 1] : 0, p = a + u - c, pa = Math.abs(p - a), pb = Math.abs(p - u), pc = Math.abs(p - c);
      out[o + x] = raw[r + x] + (f === 1 ? a : f === 2 ? u : f === 3 ? (a + u) >> 1 : f === 4 ? (pa <= pb && pa <= pc ? a : pb <= pc ? u : c) : 0);
    }
  }
  return { w, h, out };
}

const vite = await createServer({ configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, hmr: false, ws: false, watch: null }, optimizeDeps: { noDiscovery: true } });
const { Props, Neighbours } = await vite.ssrLoadModule("/src/world/props.ts"), { Heights } = await vite.ssrLoadModule("/src/core/heights.ts"), { TILE, X0, Z0 } = await vite.ssrLoadModule("/src/core/extent.ts");
const b = readFileSync(`${data}/height.bin`), s = grey(`${data}/surface.png`), manifest = JSON.parse(readFileSync(list));
const heights = new Heights(JSON.parse(readFileSync(`${data}/height.json`)), new Uint16Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), s.out, s.w, s.h);
const props = Object.assign(Object.create(Props.prototype), { manifest, heights, looks: new Map(), beds: [], sort: () => ({}), far: { thing: () => null }, edge: { x: NaN, z: NaN, is: null } });

const keys = Object.keys(manifest.kinds).filter((k) => manifest.kinds[k].far), row = new Map(keys.map((k, i) => [k, i])), all = [], laid = [];
if (keys.length > 256) throw new Error("more looks than a byte can tell apart");
let without = 0;
for (const f of readdirSync(`${data}/props`)) {
  const m = /^(-?\d+)_(-?\d+)\.json$/.exec(f);
  if (!m) continue;
  const [i, j] = [+m[1], +m[2]], out = new Neighbours();
  for (const [kind, rows] of Object.entries(JSON.parse(readFileSync(`${data}/props/${f}`)))) {
    if (!/^(tree|palm)_/.test(kind)) continue;
    for (const [r, n] of rows.entries()) {
      const x = n[0] + i * TILE, z = n[2] + j * TILE, t = props.tree(kind, x, z, n[4], out), key = t?.key ?? `${kind}.v0`, y = props.root(n, x, z);
      if (beds) {
        const p = props.make(key, x, y, z, t?.heading ?? n[3], t?.scale ?? n[4], 0, 0, 0, null);
        out.add(p);
        const b = row.has(key) && props.foot(key, p, out, n.length > 8 ? n : null);
        if (b) out.add(b);
        if (b?.key.startsWith("treebed")) laid.push([f.slice(0, -5), kind, r, b.key, y, ...b.m]);
        continue;
      }
      out.add({ key, x, z });
      if (!row.has(key)) { without++; continue; }
      all.push([x, y, z, t?.heading ?? n[3], t?.scale ?? n[4], row.get(key)]);
    }
  }
}
await vite.close();
if (beds) {
  writeFileSync(beds, JSON.stringify(laid));
  process.exit(0);
}
// neighbours lie next to each other: that packs best, and the card meets them in turn
const morton = (x, z) => { let o = 0; for (let k = 0; k < 10; k++) o |= (((x >> k) & 1) << (2 * k)) | (((z >> k) & 1) << (2 * k + 1)); return o; };
for (const t of all) t.push(morton(Math.floor((t[0] - X0) / 16), Math.floor((t[2] - Z0) / 16)));
all.sort((a, b) => a[6] - b[6] || a[5] - b[5]);
let head = JSON.stringify({ n: all.length, looks: keys });
while (Buffer.byteLength(head) % 4) head += " ";
const H = Buffer.byteLength(head), o = Buffer.alloc(4 + H + all.length * 12), clip = (v, top) => Math.min(top, Math.max(0, Math.round(v)));
o.writeUInt32LE(H, 0);
o.write(head, 4);
all.forEach(([x, y, z, h, sc, k], i) => {
  const q = 4 + H + i * 12;
  o.writeUInt16LE(clip((x - X0) * 8, 65535), q);
  o.writeUInt16LE(clip((z - Z0) * 8, 65535), q + 2);
  o.writeUInt16LE(clip((y + 10) * 100, 65535), q + 4);
  o[q + 6] = clip(sc * 100, 255);
  o[q + 7] = Math.round((((h / 6.2831853) % 1) + 1) * 256) & 255;
  o[q + 8] = k;
});
writeFileSync(`${data}/woods.bin`, o);
console.log(all.length, "trees,", new Set(all.map((t) => t[5])).size, "of", keys.length, "looks,", o.length, "bytes;", without, "without far pictures");
