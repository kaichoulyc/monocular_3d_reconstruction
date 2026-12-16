import { fileURLToPath, URL } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
      "mp4-muxer": fileURLToPath(new URL("./node_modules/mp4-muxer", import.meta.url)),
    },
  },
  build: { assetsDir: "ui" },
});
