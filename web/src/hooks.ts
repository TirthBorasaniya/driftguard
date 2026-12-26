import { useCallback, useEffect, useRef, useState } from "react";

const PREFIX = "#/groups/";
// the width from which list and question stand next to each other, as in styles.css
const WIDE = "(min-width: 900px)";

function groupInAddress(): string | null {
  const { hash } = window.location;
  return hash.startsWith(PREFIX) ? decodeURIComponent(hash.slice(PREFIX.length)) : null;
}

export const linkTo = (id: string) => `${PREFIX}${encodeURIComponent(id)}`;

/** The question that is open. It is in the address, so links and the back button work. */
export function useOpenGroup(): [string | null, (id: string | null, replace?: boolean) => void] {
  const [id, setId] = useState(groupInAddress);
  useEffect(() => {
    const follow = () => setId(groupInAddress());
    window.addEventListener("hashchange", follow);
    window.addEventListener("popstate", follow);
    return () => {
      window.removeEventListener("hashchange", follow);
      window.removeEventListener("popstate", follow);
    };
  }, []);
  const open = useCallback((next: string | null, replace = false) => {
    const address = next === null ? window.location.pathname : linkTo(next);
    window.history[replace ? "replaceState" : "pushState"](null, "", address);
    setId(next);
  }, []);
  return [id, open];
}

/** Whether list and question are shown next to each other. */
export function useWide(): boolean {
  const [wide, setWide] = useState(() => window.matchMedia(WIDE).matches);
  useEffect(() => {
    const query = window.matchMedia(WIDE);
    const follow = () => setWide(query.matches);
    query.addEventListener("change", follow);
    return () => query.removeEventListener("change", follow);
  }, []);
  return wide;
}

/** Runs something now and again after each pause, but not while nobody looks at the page. */
export function usePolling(run: () => void, pauseMs: number): void {
  useEffect(() => {
    const look = () => {
      if (document.visibilityState === "visible") {
        run();
      }
    };
    look();
    const timer = window.setInterval(look, pauseMs);
    document.addEventListener("visibilitychange", look);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", look);
    };
  }, [run, pauseMs]);
}

/** Single keys, as long as nobody types into a field and no dialog is open. */
export function useKeys(on: boolean, actions: Record<string, () => void>): void {
  const newest = useRef(actions);
  useEffect(() => {
    newest.current = actions;
  });
  useEffect(() => {
    if (!on) {
      return;
    }
    const press = (event: KeyboardEvent) => {
      const elsewhere =
        event.target instanceof Element && event.target.closest("input, textarea, select, dialog");
      // a key that is held down must not answer one question after the other
      if (elsewhere || event.repeat || event.ctrlKey || event.metaKey || event.altKey) {
        return;
      }
      const action = newest.current[event.key.length === 1 ? event.key.toLowerCase() : event.key];
      if (action) {
        event.preventDefault();
        action();
      }
    };
    window.addEventListener("keydown", press);
    return () => window.removeEventListener("keydown", press);
  }, [on]);
}

/** A choice that this browser remembers. */
export function useChoice(name: string, start: boolean): [boolean, (value: boolean) => void] {
  const [value, setValue] = useState(() => {
    const saved = window.localStorage.getItem(name);
    return saved === null ? start : saved === "yes";
  });
  const choose = useCallback(
    (next: boolean) => {
      window.localStorage.setItem(name, next ? "yes" : "no");
      setValue(next);
    },
    [name],
  );
  return [value, choose];
}
