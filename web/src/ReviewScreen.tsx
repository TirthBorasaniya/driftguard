import { useCallback, useEffect, useRef, useState } from "react";
import { AnswerBar } from "./AnswerBar";
import { ApiError, api, explain, type Verdict } from "./api";
import type { GroupDetail, GroupList, SignedIn, Status } from "./api-types";
import { GroupView } from "./GroupView";
import { linkTo, useChoice, useKeys, useOpenGroup, usePolling, useWide } from "./hooks";
import { KeyHelp } from "./KeyHelp";
import { Queue } from "./Queue";
import { StatusBar } from "./StatusBar";
import { type Answered, done, KEYS } from "./words";

const REFRESH_MS = 10_000;
// nobody judges a question faster; this catches the second half of a double click
const SETTLE_MS = 400;
const REMEMBERED = 5;

interface Props {
  session: SignedIn;
  /** Called with a reason when nobody is signed in any more. */
  onLeave: (why: string) => void;
}

/** A line about what just happened, with a way back to the question. */
interface Notice {
  text: string;
  id?: string;
}

/** The question that comes after this one in the list, or else before it. */
function neighbour(list: GroupList | null, id: string | null, step: 1 | -1): string | null {
  const ids = list?.groups.map((group) => group.id) ?? [];
  const at = id === null ? -1 : ids.indexOf(id);
  if (at < 0) {
    return ids[0] ?? null;
  }
  return ids[at + step] ?? null;
}

/** The questions, the one that is open, and the state of the system around them. */
export function ReviewScreen({ session, onLeave }: Props) {
  const [status, setStatus] = useState<Status | null>(null);
  const [list, setList] = useState<GroupList | null>(null);
  const [group, setGroup] = useState<GroupDetail | null>(null);
  const [answered, setAnswered] = useState<Answered[]>([]);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [problem, setProblem] = useState("");
  const [changing, setChanging] = useState(false);
  const [sending, setSending] = useState(false);
  const [help, setHelp] = useState(false);
  const [keysOn, setKeysOn] = useChoice("keys", true);
  const [openId, open] = useOpenGroup();
  const [loads, setLoads] = useState(0);
  const newestRequest = useRef(0);
  const missing = useRef(false);
  const shownAt = useRef(0);
  const wide = useWide();
  const reviewer = session.role === "reviewer";

  const fail = useCallback(
    (error: unknown) => {
      if (error instanceof ApiError && error.status === 401) {
        onLeave("Your session has ended. Sign in again.");
      } else if (error instanceof ApiError && error.status > 0 && error.status < 500) {
        setNotice({ text: explain(error) });
      } else {
        setProblem(`${explain(error)} Trying again.`);
      }
    },
    [onLeave],
  );

  const refresh = useCallback(() => {
    // an answer that was given meanwhile must not be undone by what was asked before it
    newestRequest.current += 1;
    const request = newestRequest.current;
    Promise.all([api.status(), api.groups()]).then(([newStatus, newList]) => {
      if (request === newestRequest.current) {
        setStatus(newStatus);
        setList(newList);
        setProblem("");
        if (missing.current) {
          setLoads((times) => times + 1);
        }
      }
    }, fail);
  }, [fail]);
  usePolling(refresh, REFRESH_MS);

  useEffect(() => {
    setGroup(null);
    setChanging(false);
    missing.current = false;
    if (openId === null) {
      return;
    }
    let current = true;
    api.group(openId).then(
      (found) => {
        if (current) {
          shownAt.current = performance.now();
          setGroup(found);
        }
      },
      (error: unknown) => {
        if (current) {
          fail(error);
          if (error instanceof ApiError && error.status === 404) {
            open(null, true);
          }
          // asked for again as soon as the service answers
          missing.current = true;
        }
      },
    );
    return () => {
      current = false;
    };
  }, [openId, loads, fail, open]);

  // next to the list there is room for a question from the start
  useEffect(() => {
    const first = list?.groups[0];
    if (wide && openId === null && first) {
      open(first.id, true);
    }
  }, [wide, openId, list, open]);

  const answer = (verdict: Verdict) => {
    if (group === null || !reviewer || sending || (group.waiting === 0 && !changing)) {
      return;
    }
    if (performance.now() - shownAt.current < SETTLE_MS) {
      return;
    }
    const { id, question, segment } = group;
    const next = neighbour(list, id, 1) ?? neighbour(list, id, -1);
    setSending(true);
    api.answer(id, { verdict, question, change: changing }).then(
      ({ decided }) => {
        const given = { id, segment, verdict, decided };
        setSending(false);
        setAnswered((earlier) =>
          [given, ...earlier.filter((other) => other.id !== id)].slice(0, REMEMBERED),
        );
        setNotice({ text: done(given), id });
        setList(
          (old) =>
            old && {
              ...old,
              waiting: old.waiting - Number(old.groups.some((other) => other.id === id)),
              groups: old.groups.filter((other) => other.id !== id),
            },
        );
        if (changing) {
          setLoads((times) => times + 1);
        } else {
          open(next === id ? null : next, true);
        }
        refresh();
      },
      (error: unknown) => {
        setSending(false);
        fail(error);
        if (error instanceof ApiError && error.status === 409) {
          // the group has asked again or somebody else was faster: show what is true now
          setLoads((times) => times + 1);
          refresh();
        }
      },
    );
  };

  const move = (step: 1 | -1) => {
    const next = neighbour(list, openId, step);
    if (next !== null) {
      open(next, true);
    }
  };
  const actions: Record<string, () => void> = {
    j: () => move(1),
    k: () => move(-1),
    c: () => reviewer && group?.waiting === 0 && setChanging(true),
    "?": () => setHelp(true),
  };
  for (const [key, verdict] of KEYS) {
    actions[key] = () => answer(verdict);
  }
  useKeys(keysOn, actions);

  const leave = () => {
    api.signOut().then(() => onLeave("You have signed out."), fail);
  };

  return (
    <div className={`screen ${openId === null ? "" : "opened"}`}>
      <header>
        <h1>
          DriftGuard <span>review</span>
        </h1>
        <p>
          {session.name}, {session.role}
        </p>
        <button type="button" className="keys" onClick={() => setHelp(true)}>
          Keys
        </button>
        <button type="button" onClick={leave}>
          Sign out
        </button>
      </header>
      {status && <StatusBar status={status} />}
      <p className="notice" role="status">
        {notice?.text}
        {notice?.id && <a href={linkTo(notice.id)}>Open it again</a>}
      </p>
      <p className="problem" role="alert">
        {problem}
      </p>
      <main>
        {list && <Queue list={list} status={status} openId={openId} answered={answered} />}
        <section className="question" aria-label="Question" aria-busy={openId !== null && !group}>
          {openId !== null && (
            <button type="button" className="back" onClick={() => open(null)}>
              All questions
            </button>
          )}
          {group && (
            <>
              <GroupView
                key={`${group.id} ${loads}`}
                group={group}
                newest={status?.newest_event_ms ?? group.last_ms}
              />
              <AnswerBar
                group={group}
                reviewer={reviewer}
                sending={sending}
                changing={changing}
                showKeys={keysOn}
                onAnswer={answer}
                onChange={() => setChanging(true)}
              />
            </>
          )}
          {openId === null && list?.groups.length === 0 && (
            <p className="nothing">Nothing waits. New questions appear here by themselves.</p>
          )}
        </section>
      </main>
      {help && <KeyHelp keysOn={keysOn} onKeysOn={setKeysOn} onClose={() => setHelp(false)} />}
    </div>
  );
}
