import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";

/** What the page asks the browser and jsdom does not know. */
beforeEach(() => {
  // nothing has a size in jsdom, so nothing changes it
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  showWidth(1200);
  window.history.replaceState(null, "", "/");
  window.localStorage.clear();
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true;
  };
  HTMLDialogElement.prototype.close ??= function (this: HTMLDialogElement) {
    this.open = false;
    this.dispatchEvent(new Event("close"));
  };
});

afterEach(cleanup);

/** The page is this many pixels wide. */
export function showWidth(width: number): void {
  vi.stubGlobal("matchMedia", (query: string) => {
    const least = Number(/min-width: (\d+)px/.exec(query)?.[1] ?? 0);
    return { matches: width >= least, addEventListener: vi.fn(), removeEventListener: vi.fn() };
  });
}
