import type { ReactNode } from "react";
import type { SignedIn } from "./api-types";
import { RULES } from "./hooks";

interface Props {
  session: SignedIn;
  rules: boolean;
  onSignOut: () => void;
  children?: ReactNode;
}

/** The name of the page, the way to the other one, and who has signed in. */
export function Header({ session, rules, onSignOut, children }: Props) {
  const here = (page: boolean) => (page ? "page" : undefined);
  return (
    <header>
      <h1>
        DriftGuard <span>review</span>
      </h1>
      <nav className="pages" aria-label="Pages">
        <a href="#/" aria-current={here(!rules)}>
          Questions
        </a>
        <a href={RULES} aria-current={here(rules)}>
          Rules
        </a>
      </nav>
      <p>
        {session.name}, {session.role}
      </p>
      {children}
      <button type="button" onClick={onSignOut}>
        Sign out
      </button>
    </header>
  );
}
