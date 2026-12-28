import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// In production the review service serves this page itself; in development Vite asks it for these.
const API = ["/session", "/groups", "/status", "/rules"];

export default defineConfig({
  plugins: [react()],
  // the page may load files of its own only, so nothing is put into it as a data: address
  build: { assetsInlineLimit: 0 },
  server: { proxy: Object.fromEntries(API.map((path) => [path, "http://localhost:8002"])) },
  test: { environment: "jsdom", setupFiles: "./src/test-setup.ts", unstubGlobals: true },
});
