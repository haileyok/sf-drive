// Own dev server for the props page, with its own dependency cache so that it does not disturb the game's server:
//   npx vite --config src/props-dev/vite.config.ts --port 5291 --strictPort      then http://127.0.0.1:5291/props.html
import { tmpdir } from "node:os";
import { join } from "node:path";
import { defineConfig } from "vite";
import { files } from "../../tools/static.mjs";

export default defineConfig({
  root: join(import.meta.dirname, "../.."),
  cacheDir: join(tmpdir(), "sf-props-vite"),
  // new files in public/ are only seen when they are read from disk, as in the game's own config
  plugins: [{ name: "map-data", configureServer(s) { s.middlewares.use(files("public", { prefixes: ["/data/", "/assets/"] })); } }],
  server: { host: "127.0.0.1", hmr: false, watch: { ignored: ["**/public/**", "**/pipeline/**", "**/blender/**"] } },
  optimizeDeps: { entries: ["props.html"] },
});
