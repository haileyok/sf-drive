// Serves files from disk with gzip and ETags. Used by the dev server (vite.config.ts) and by tools/serve.mjs.
import { createReadStream, promises as fs } from "node:fs";
import { extname, join, normalize, resolve, sep } from "node:path";
import { promisify } from "node:util";
import { gzip } from "node:zlib";

const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".png": "image/png",
  ".jpg": "image/jpeg", ".webp": "image/webp", ".avif": "image/avif", ".glb": "model/gltf-binary", ".ktx2": "image/ktx2", ".svg": "image/svg+xml", ".wasm": "application/wasm", ".mp4": "video/mp4",
};
const PACK = new Set([".sfm", ".bin", ".z", ".json", ".js", ".html", ".css", ".wasm", ".glb"]);
const zip = promisify(gzip);
const cache = new Map(); // etag -> gzipped bytes
let held = 0;
const MAX = 600e6;

/** @returns (req, res, next) handler for files under `root`; calls next() when there's no such file. */
/** `fresh`: so many seconds nobody asks again about files that may change. A page that has asked for something early and needs it now finds it then without a question. */
export function files(root, { prefixes = null, spa = false, fresh = 0 } = {}) {
  const base = resolve(root);
  return async (req, res, next) => {
    try {
      if (req.method !== "GET" && req.method !== "HEAD") return next();
      let path = decodeURIComponent(new URL(req.url, "http://x").pathname);
      if (prefixes && !prefixes.some((p) => path.startsWith(p))) return next();
      if (path.endsWith("/")) path += "index.html";
      const file = normalize(join(base, path));
      if (!file.startsWith(base + sep)) return next();
      const st = await fs.stat(file).catch(() => null);
      if (!st?.isFile()) {
        if (!prefixes && !spa) return next();
        res.statusCode = 404;
        return res.end("not found");
      }
      const ext = extname(file), tag = `"${file.length}-${st.size}-${Math.round(st.mtimeMs)}"`;
      res.setHeader("Content-Type", TYPES[ext] ?? "application/octet-stream");
      res.setHeader("ETag", tag);
      // a name with a sum of its content never means anything else: such files are not even asked for again
      res.setHeader("Cache-Control", /[.-][0-9a-f]{8}\.(?:l\d\.)?\w+$|\/packs\/p-[0-9a-f]{12}\.bin$|\/tiles\/-?\d+_-?\d+\.[0-9a-f]{12}\.[\w.]+$|\/[0-9a-f]{32}\.avif$|^\/assets\/[\w.]+-[\w-]{8}\.(?:js|css|bin)$/.test(path) ? "private, max-age=31536000, immutable" : fresh && ext !== ".html" ? `private, max-age=${fresh}` : "no-cache");
      if (req.headers["if-none-match"] === tag) { res.statusCode = 304; return res.end(); }
      if (PACK.has(ext) && /\bbr\b/.test(req.headers["accept-encoding"] ?? "")) {              // packed beforehand (tools/brotli.mjs)
        const br = await fs.stat(file + ".br").catch(() => null);
        if (br) {
          res.setHeader("Content-Encoding", "br");
          res.setHeader("Vary", "Accept-Encoding");
          res.setHeader("Content-Length", br.size);
          if (req.method === "HEAD") return res.end();
          return void createReadStream(file + ".br").on("error", next).pipe(res);
        }
      }
      const piece = ext === ".bin" && /^bytes=\d+-\d+$/.test(req.headers.range ?? ""), packed = /\/packs\/|\/opening\w*\.bin$/.test(path);      // the engine's packs are small already, and it asks for the parts of them it needs
      if (!piece && !packed && PACK.has(ext) && st.size > 1024 && /\bgzip\b/.test(req.headers["accept-encoding"] ?? "")) {
        const key = file + tag;
        let z = cache.get(key);
        if (!z) {
          z = await zip(await fs.readFile(file), { level: 5 });
          cache.set(key, z);
          held += z.length;
          for (const [k, v] of cache) { if (held <= MAX) break; cache.delete(k); held -= v.length; }
        }
        res.setHeader("Content-Encoding", "gzip");
        res.setHeader("Vary", "Accept-Encoding");
        res.setHeader("Content-Length", z.length);
        return res.end(req.method === "HEAD" ? undefined : z);
      }
      const part = (ext === ".mp4" || piece) && /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? "");          // players ask for films piece by piece
      if (ext === ".mp4" || packed) res.setHeader("Accept-Ranges", "bytes");
      if (part && (part[1] || part[2])) {
        const from = part[1] ? Number(part[1]) : Math.max(0, st.size - Number(part[2])), to = part[1] && part[2] ? Math.min(st.size - 1, Number(part[2])) : st.size - 1;
        if (from > to) { res.statusCode = 416; res.setHeader("Content-Range", `bytes */${st.size}`); return res.end(); }
        res.statusCode = 206; res.setHeader("Content-Range", `bytes ${from}-${to}/${st.size}`); res.setHeader("Content-Length", to - from + 1);
        if (req.method === "HEAD") return res.end();
        return void createReadStream(file, { start: from, end: to }).on("error", next).pipe(res);
      }
      res.setHeader("Content-Length", st.size);
      if (req.method === "HEAD") return res.end();
      createReadStream(file).on("error", next).pipe(res);
    } catch (e) {
      next(e);
    }
  };
}
