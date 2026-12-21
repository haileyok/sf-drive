// tools/brotli.mjs <folder of a copy>: writes a brotli form (x.sfm.br) beside every packable file, a third smaller than what gzip makes on the fly; static.mjs sends it
// to browsers that take it. The packed forms are kept in ~/scratch-ref/sf-drive/work/br by content and linked into the copy: only what is new costs time.
import { createHash } from "node:crypto"; import { promises as fs } from "node:fs"; import { availableParallelism, homedir } from "node:os"; import { extname, join } from "node:path"; import { promisify } from "node:util"; import { brotliCompress, constants as C } from "node:zlib";
process.env.UV_THREADPOOL_SIZE ??= String(Math.min(24, availableParallelism()));
const PACK = new Set([".sfm", ".bin", ".z", ".json", ".js", ".html", ".glb"]), pack = promisify(brotliCompress), root = process.argv[2], store = join(homedir(), "scratch-ref/sf-drive/work/br");
if (!root) { console.error("tools/brotli.mjs <folder>"); process.exit(2); }
await fs.mkdir(store, { recursive: true });
const all = (await fs.readdir(root, { recursive: true, withFileTypes: true })).filter((e) => e.isFile() && PACK.has(extname(e.name))).map((e) => join(e.parentPath, e.name));
let was = 0, is = 0, fresh = 0, n = 0; const used = new Set();
await Promise.all(Array.from({ length: 24 }, async () => {
  while (n < all.length) {
    const file = all[n++], b = await fs.readFile(file);
    if (b.length < 1024 || b.length > 60e6) continue;
    const key = createHash("sha256").update(b).digest("hex").slice(0, 40), at = join(store, key);
    used.add(key);
    if (!(await fs.stat(at).catch(() => null))) {
      const z = await pack(b, { params: { [C.BROTLI_PARAM_QUALITY]: 11, [C.BROTLI_PARAM_LGWIN]: 24, [C.BROTLI_PARAM_SIZE_HINT]: b.length } });
      const t = `${at}.${process.pid}.${n}.new`; await fs.writeFile(t, z); await fs.rename(t, at); fresh++;     // two files can be the same
    }
    const { size } = await fs.stat(at);
    await fs.rm(file + ".br", { force: true });
    if (size < b.length * 0.97) await fs.link(at, file + ".br");
    was += b.length; is += Math.min(size, b.length);
  }
}));
// what hasn't been in a copy for two weeks goes
for (const f of await fs.readdir(store)) if (!used.has(f)) { const s = await fs.stat(join(store, f)); if (Date.now() - s.mtimeMs > 14 * 864e5) await fs.rm(join(store, f)); }
console.log(`${all.length} files, ${fresh} packed anew: ${(was / 1e6).toFixed(0)} -> ${(is / 1e6).toFixed(0)} MB`);
