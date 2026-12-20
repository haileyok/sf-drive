// The game with somebody's unfinished props laid over the shared ones:
//   PROPS=public/assets/_props_cars npx vite --config src/props-dev/game.config.ts --port 5294 --strictPort
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { existsSync } from "node:fs";
import { defineConfig } from "vite";
import { files } from "../../tools/static.mjs";

const own = resolve(process.env.PROPS ?? "public/assets/props");
const mine = files(own), all = files("public", { prefixes: ["/data/", "/assets/"] });

export default defineConfig({
  root: join(import.meta.dirname, "../.."),
  cacheDir: join(tmpdir(), "sf-props-game-vite"),
  plugins: [{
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
