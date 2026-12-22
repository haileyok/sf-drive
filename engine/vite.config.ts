import { createReadStream, existsSync, statSync } from "node:fs";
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
        try { let f = join(base, m[1], m[2]); const br = existsSync(`${f}.br`); if (br) f += ".br"; const s = statSync(f); r.setHeader("content-length", s.size); if (br) r.setHeader("content-encoding", "br"); r.setHeader("content-type", p.endsWith(".json") ? "application/json" : "application/octet-stream"); r.setHeader("cache-control", "no-cache"); if (q.method === "HEAD") r.end(); else createReadStream(f, { highWaterMark: 1 << 20 }).pipe(r); } catch { r.statusCode = 404; r.end(); }
      });
    },
  }],
  server: { hmr: false, host: "127.0.0.1", port: 5200, strictPort: true, fs: { allow: [join(import.meta.dirname, "..")] } },
  build: { target: "es2023", outDir: process.env.SF_OUT ?? "dist", emptyOutDir: true },
});
