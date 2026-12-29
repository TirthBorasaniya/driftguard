import { App } from "../src/App";
import { VISITOR } from "./data";

/** The review screen as it is, below a line that says what this page is. */
export function Demo() {
  return (
    <>
      <aside className="demo" aria-label="Demo">
        <strong>Demo with made-up data, read-only.</strong>
        <span>Reviewers decide here about traffic that the model is not sure about.</span>
        <a href="https://github.com/TirthBorasaniya/driftguard">DriftGuard on GitHub</a>
      </aside>
      <App guest={VISITOR} />
    </>
  );
}
