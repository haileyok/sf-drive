import { createReadStream, statSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { defineConfig } from "vite";

const base = process.env.SF_ENGINE ?? join(homedir(), "scratch-ref/sf-drive/engine");
export default defineConfig({
  root: import.meta.dirname, base: "./", cacheDir: process.env.VITE_CACHE ?? join(import.meta.dirname, "../node_modules/.vite-engine"),
  plugins: [{
    name: "scene",                                            // the packed scenes lie outside the repository
    configureServer(server) {
      server.middlewares.use((q, r, next) => {
        const p = decodeURIComponent((q.url ?? "").split("?")[0]); const m = /^\/(scene|ship)\/(.+)$/.exec(p); if (!m || p.includes("..")) { next(); return; }
        try { const f = join(base, m[1], m[2]), s = statSync(f); const part = /^bytes=(\d+)-(\d+)$/.exec(String(q.headers.range ?? "")); if (part && Number(part[2]) < s.size) { r.statusCode = 206; r.setHeader("content-range", `bytes ${part[1]}-${part[2]}/${s.size}`); r.setHeader("content-length", Number(part[2]) - Number(part[1]) + 1); r.setHeader("content-type", "application/octet-stream"); createReadStream(f, { start: Number(part[1]), end: Number(part[2]) }).pipe(r); return; }      // the engine asks for parts of packs
          r.setHeader("content-length", s.size); r.setHeader("content-type", p.endsWith(".json") ? "application/json" : "application/octet-stream"); r.setHeader("cache-control", "no-cache"); if (q.method === "HEAD") r.end(); else createReadStream(f, { highWaterMark: 1 << 20 }).pipe(r); } catch { r.statusCode = 404; r.end(); }
      });
    },
  }],
  server: { hmr: false, host: "127.0.0.1", port: 5200, strictPort: true, fs: { allow: [join(import.meta.dirname, "..")] } },
  build: { target: "es2023", outDir: process.env.SF_OUT ?? "dist", emptyOutDir: true },
});
