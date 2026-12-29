import { useCallback, useEffect, useState } from "react";
import { ApiError, api, explain } from "./api";
import type { RuleDetail, RuleList, RuleOptions, RuleStep, SignedIn } from "./api-types";
import { Header } from "./Header";
import { linkToRule, useOpenRule, usePolling, useWide } from "./hooks";
import { RuleEditor } from "./RuleEditor";
import { RuleView } from "./RuleView";
import { present, standing } from "./words";

const REFRESH_MS = 10_000;
// stands for the number of the rule that somebody writes
const NEW = "new";

interface Props {
  session: SignedIn;
  /** Called with a reason when nobody is signed in any more; missing where nobody signs in. */
  onLeave?: (why: string) => void;
}

interface ListProps {
  list: RuleList;
  openId: string | null;
  reviewer: boolean;
}

/** Every rule with where it stands. */
function Rules({ list, openId, reviewer }: ListProps) {
  const n = list.rules.length;
  return (
    <nav className="queue" aria-label="Rules">
      <div className="head">
        <h2>{n === 0 ? "No rule yet" : n === 1 ? "1 rule" : `${n} rules`}</h2>
        {reviewer && (
          <a href={linkToRule(NEW)} aria-current={openId === NEW ? "true" : undefined}>
            Write a rule
          </a>
        )}
      </div>
      <ol>
        {list.rules.map(({ rule, versions }) => {
          const now = present(versions);
          return (
            <li key={rule}>
              <a
                href={linkToRule(rule)}
                aria-current={String(rule) === openId ? "true" : undefined}
              >
                <strong>{now?.name}</strong>
                <span className="amount">{now?.decision}</span>
                <span>{now && standing(now)}</span>
              </a>
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

/** The newest version of a rule, which an edit begins with. */
function newestOf({ rule, versions }: RuleDetail) {
  const version = versions.at(-1);
  return version && { rule, version };
}

/** The rules that reviewers have written, and the one that is open. */
export function RuleScreen({ session, onLeave }: Props) {
  const [options, setOptions] = useState<RuleOptions | null>(null);
  const [list, setList] = useState<RuleList | null>(null);
  const [rule, setRule] = useState<RuleDetail | null>(null);
  const [notice, setNotice] = useState("");
  const [problem, setProblem] = useState("");
  const [sending, setSending] = useState(false);
  const [editing, setEditing] = useState(false);
  const [openId, open] = useOpenRule();
  const reviewer = session.role === "reviewer";
  const wide = useWide();

  const fail = useCallback(
    (error: unknown) => {
      if (onLeave && error instanceof ApiError && error.status === 401) {
        onLeave("Your session has ended. Sign in again.");
      } else if (error instanceof ApiError && error.status > 0 && error.status < 500) {
        setNotice(explain(error));
      } else {
        setProblem(`${explain(error)} Trying again.`);
      }
    },
    [onLeave],
  );

  const refresh = useCallback(() => {
    Promise.all([api.rules(), api.ruleOptions()]).then(([rules, offered]) => {
      setList(rules);
      setOptions(offered);
      setProblem("");
    }, fail);
  }, [fail]);
  usePolling(refresh, REFRESH_MS);

  useEffect(() => {
    setRule(null);
    setEditing(false);
    if (openId === null || openId === NEW) {
      return;
    }
    let current = true;
    api.rule(openId).then(
      (found) => current && setRule(found),
      (error: unknown) => {
        if (current) {
          fail(error);
          open(null, true);
        }
      },
    );
    return () => {
      current = false;
    };
  }, [openId, fail, open]);

  // next to the list there is room for a rule from the start
  useEffect(() => {
    const first = list?.rules[0];
    if (wide && openId === null && first) {
      open(String(first.rule), true);
    }
  }, [wide, openId, list, open]);

  const step = (version: number, next: RuleStep) => {
    if (openId === null || sending) {
      return;
    }
    setSending(true);
    setNotice("");
    api.stepRule(openId, version, next).then(
      (found) => {
        setSending(false);
        setRule(found);
        const own = found.versions.find((one) => one.version === version);
        if (next.to === "live" && own?.share !== next.share) {
          setNotice("Your request is stored. A second reviewer has to agree.");
        }
        refresh();
      },
      (error: unknown) => {
        setSending(false);
        fail(error);
      },
    );
  };

  /** A rule was written: show it, and the list with it. */
  const kept = (written: RuleDetail) => {
    setNotice("The rule is kept as a draft. It decides nothing yet.");
    setEditing(false);
    setRule(written);
    open(String(written.rule), true);
    refresh();
  };

  const leave = () => {
    api.signOut().then(() => onLeave?.("You have signed out."), fail);
  };

  return (
    <div className={`screen ${openId === null ? "" : "opened"}`}>
      <Header session={session} rules={true} onSignOut={onLeave && leave} />
      <p className="notice" role="status">
        {notice}
      </p>
      <p className="problem" role="alert">
        {problem}
      </p>
      <main>
        {list && <Rules list={list} openId={openId} reviewer={reviewer} />}
        <section className="question" aria-label="Rule" aria-busy={openId !== null && !rule}>
          {openId !== null && (
            <button type="button" className="back" onClick={() => open(null)}>
              All rules
            </button>
          )}
          {openId === NEW && options && reviewer && (
            <RuleEditor options={options} onKept={kept} onCancel={() => open(null)} />
          )}
          {rule && options && editing && (
            <RuleEditor
              options={options}
              from={newestOf(rule)}
              onKept={kept}
              onCancel={() => setEditing(false)}
            />
          )}
          {rule && options && !editing && (
            <RuleView
              key={rule.rule}
              rule={rule}
              options={options}
              session={session}
              sending={sending}
              onStep={step}
              onEdit={() => setEditing(true)}
            />
          )}
          {openId === null && list?.rules.length === 0 && (
            <p className="nothing">
              Nobody has written a rule yet. A rule decides about events that the model does not
              know yet.
            </p>
          )}
        </section>
      </main>
    </div>
  );
}
