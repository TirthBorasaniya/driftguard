import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The public demo: the review screen with made-up data, as files that any web server can hand out.
export default defineConfig({
  plugins: [react()],
  // GitHub Pages serves them below the name of the repository
  base: "./",
  publicDir: "../public",
  build: { assetsInlineLimit: 0 },
});
