import { defineConfig } from "vite";

export default defineConfig({
  server: { host: "127.0.0.1", port: 5173, strictPort: false, watch: { ignored: ["**/public/**", "**/pipeline/**", "**/blender/**"] } },
  worker: { format: "es" },
  build: { target: "es2022", chunkSizeWarningLimit: 8000, copyPublicDir: false },
});
