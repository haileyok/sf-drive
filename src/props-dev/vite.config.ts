// Own dev server for the props page, with its own dependency cache so that it does not disturb the game's server:
//   npx vite --config src/props-dev/vite.config.ts --port 5291 --strictPort      then http://127.0.0.1:5291/props.html
import { tmpdir } from "node:os";
import { join } from "node:path";
import { defineConfig } from "vite";

export default defineConfig({
  root: join(import.meta.dirname, "../.."),
  cacheDir: join(tmpdir(), "sf-props-vite"),
  server: { host: "127.0.0.1", hmr: false, watch: { ignored: ["**/public/**", "**/pipeline/**", "**/blender/**"] } },
  optimizeDeps: { entries: ["props.html"] },
});
