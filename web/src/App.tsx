import { useCallback, useState } from "react";
import { ApiError, api, explain } from "./api";
import type { SignedIn } from "./api-types";
import { usePolling, useRulesPage } from "./hooks";
import { ReviewScreen } from "./ReviewScreen";
import { RuleScreen } from "./RuleScreen";
import { SignIn } from "./SignIn";

const RETRY_MS = 5000;

/** Asks who is signed in, again and again while the service does not answer. */
function Opening({ onKnown }: { onKnown: (session: SignedIn | null) => void }) {
  const [problem, setProblem] = useState("");
  const ask = useCallback(() => {
    api.session().then(onKnown, (error: unknown) => {
      if (error instanceof ApiError && error.status === 401) {
        onKnown(null);
      } else {
        setProblem(`${explain(error)} Trying again.`);
      }
    });
  }, [onKnown]);
  usePolling(ask, RETRY_MS);
  return (
    <main className="alone">
      <p role="status">{problem || "Opening the review screen."}</p>
    </main>
  );
}

interface Props {
  /** Who looks at a page on which nobody signs in or out, such as the demo. */
  guest?: SignedIn;
}

/** The page: questions or rules for somebody who has signed in, or the form to do so. */
export function App({ guest }: Props) {
  const [session, setSession] = useState<SignedIn | null | undefined>(guest);
  const [note, setNote] = useState("");
  const rules = useRulesPage();
  const leave = useCallback((why: string) => {
    setNote(why);
    setSession(null);
  }, []);
  if (session === undefined) {
    return <Opening onKnown={setSession} />;
  }
  if (session === null) {
    return <SignIn note={note} onSignedIn={setSession} />;
  }
  const Screen = rules ? RuleScreen : ReviewScreen;
  return <Screen session={session} onLeave={guest ? undefined : leave} />;
}
