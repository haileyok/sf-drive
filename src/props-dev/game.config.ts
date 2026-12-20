// The game with somebody's unfinished props laid over the shared ones:
//   PROPS=public/assets/_props_cars [OVERLAY=<folder>] npx vite --config src/props-dev/game.config.ts --port 5294 --strictPort
// OVERLAY holds sources to try out in place of the ones here, under the same path: <folder>/src/world/traffic/traffic.ts
import { join, relative, resolve } from "node:path";
import { tmpdir } from "node:os";
import { existsSync, readFileSync } from "node:fs";
import { defineConfig } from "vite";
import { files } from "../../tools/static.mjs";

const own = resolve(process.env.PROPS ?? "public/assets/props");
const mine = files(own), all = files("public", { prefixes: ["/data/", "/assets/"] });

export default defineConfig({
  root: join(import.meta.dirname, "../.."),
  cacheDir: join(tmpdir(), "sf-props-game-vite"),
  plugins: [{
    name: "overlay",
    enforce: "pre",
    load(id) {
      const f = process.env.OVERLAY && join(process.env.OVERLAY, relative(join(import.meta.dirname, "../.."), id.split("?")[0]));
      return f && /\.ts$/.test(f) && existsSync(f) ? readFileSync(f, "utf8") : null;
    },
  }, {
    name: "map-data",
    configureServer(s) {
      s.middlewares.use((req, res, next) => {
        const f = /^\/assets\/props\/([^?]+)/.exec(req.url ?? "")?.[1];
        if (!f || !existsSync(join(own, f))) return void all(req, res, next);
        req.url = `/${f}`;
        void mine(req, res, next);
      });
    },
  }],
  server: { host: "127.0.0.1", hmr: false, watch: { ignored: ["**/public/**", "**/pipeline/**", "**/blender/**"] } },
  optimizeDeps: { entries: ["index.html", "src/**/*.ts"] },
  worker: { format: "es" },
});
