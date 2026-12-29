import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { Demo } from "./Demo";
import { answer } from "./service";
import "../src/styles.css";
import "./demo.css";

// the screen asks its service with fetch; here the page answers by itself
window.fetch = (path, options) => answer(String(path), options);

const root = document.getElementById("root");
if (root) {
  createRoot(root).render(
    <StrictMode>
      <Demo />
    </StrictMode>,
  );
}
