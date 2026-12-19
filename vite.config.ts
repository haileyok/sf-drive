import { defineConfig } from "vite";
import { files } from "./tools/static.mjs";

export default defineConfig({
  // several dev servers can run side by side (--bypass-lock) when each has its own cache
  cacheDir: process.env.VITE_CACHE ?? "node_modules/.vite",
  plugins: [
    {
      // vite lists public/ once at start; the pipeline keeps adding files, so read them from disk
      name: "map-data",
      configureServer(server) {
        server.middlewares.use(files("public", { prefixes: ["/data/", "/assets/"] }));
      },
    },
  ],
  optimizeDeps: { entries: ["index.html", "src/**/*.ts"] },
  // several people edit at once: a reload in the middle of a screenshot helps nobody, so no hot updates
  server: { hmr: false, host: "127.0.0.1", port: 5173, strictPort: false, watch: { ignored: ["**/public/**", "**/pipeline/**", "**/blender/**"] } },
  worker: { format: "es" },
  build: { target: "es2022", chunkSizeWarningLimit: 8000, copyPublicDir: false },
});
