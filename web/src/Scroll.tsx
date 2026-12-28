import { type ReactNode, useEffect, useRef, useState } from "react";

interface Props {
  /** What a screen reader calls the box while it can be scrolled. */
  name: string;
  children: ReactNode;
}

/** Holds a table that can be wider than the screen; the keyboard reaches it as long as it is. */
export function Scroll({ name, children }: Props) {
  const box = useRef<HTMLElement>(null);
  const [wide, setWide] = useState(false);
  useEffect(() => {
    const own = box.current;
    if (own === null) {
      return;
    }
    const observer = new ResizeObserver(() => setWide(own.scrollWidth > own.clientWidth));
    for (const part of [own, ...own.children]) {
      observer.observe(part);
    }
    return () => observer.disconnect();
  }, []);
  return (
    <section
      ref={box}
      className="scroll"
      aria-label={wide ? name : undefined}
      // with the focus the arrow keys scroll it
      tabIndex={wide ? 0 : undefined}
    >
      {children}
    </section>
  );
}
