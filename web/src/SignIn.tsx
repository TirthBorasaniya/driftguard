import { useRef, useState } from "react";
import { api, explain } from "./api";
import type { SignedIn } from "./api-types";

interface Props {
  /** Why nobody is signed in any more, for example because the session has ended. */
  note: string;
  onSignedIn: (session: SignedIn) => void;
}

/** Name and password. Accounts are made by a command in the stack, not here. */
export function SignIn({ note, onSignedIn }: Props) {
  const [problem, setProblem] = useState("");
  const [sending, setSending] = useState(false);
  const name = useRef<HTMLInputElement>(null);
  const password = useRef<HTMLInputElement>(null);

  async function send() {
    setSending(true);
    try {
      onSignedIn(await api.signIn(name.current?.value ?? "", password.current?.value ?? ""));
    } catch (error) {
      setProblem(explain(error));
      setSending(false);
      password.current?.select();
    }
  }

  return (
    <main className="alone">
      <h1>DriftGuard review</h1>
      <p>{note || "Sign in to see the traffic that waits for a person."}</p>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void send();
        }}
      >
        <label>
          Name
          <input
            ref={name}
            name="name"
            autoComplete="username"
            autoCapitalize="none"
            maxLength={64}
            required
          />
        </label>
        <label>
          Password
          <input
            ref={password}
            name="password"
            type="password"
            autoComplete="current-password"
            required
          />
        </label>
        <p className="problem" role="alert">
          {problem}
        </p>
        <button type="submit" disabled={sending}>
          Sign in
        </button>
      </form>
    </main>
  );
}
