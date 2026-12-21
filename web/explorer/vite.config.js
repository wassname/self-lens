// Builds the static explorer into outputs/self_lens/explorer/ next to its datasets/ (kept between builds).
// Serve that folder over HTTP (python3 -m http.server); relative paths also work on GitHub Pages. — PI/GPT-6.3 Astra
import { defineConfig } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import { pack } from "./pack.js";

export default defineConfig({
  plugins: [svelte(), { name: "lens-assets", writeBundle: ({ dir }) => pack(dir) }],
  base: "./",
  publicDir: false,
  build: { outDir: "../../outputs/self_lens/explorer", emptyOutDir: false, assetsDir: "assets" },
  server: { fs: { allow: ["../.."] } },
});
