import { type ReactNode, useEffect, useRef } from "react";
import type { Example, GroupDetail, Range } from "./api-types";
import {
  between,
  clock,
  compared,
  count,
  date,
  day,
  events,
  featureName,
  featureValue,
  score,
  span,
  usual,
} from "./format";
import { Scroll } from "./Scroll";
import { ACTIONS, ANSWERS, EXAMPLES, REASONS } from "./words";

/** What the model made of these events, and why they wait for a person. */
function Why({ group }: { group: GroupDetail }) {
  const { reason, threshold, review_threshold, model_decision } = group;
  const them = group.events === 1 ? "it" : "them";
  const scores =
    group.low_score === group.high_score
      ? `a score of ${score(group.low_score)}`
      : `scores from ${score(group.low_score)} to ${score(group.high_score)}`;
  const verdict =
    model_decision === "attack"
      ? `raised an alarm about ${them} with ${scores}`
      : `let ${them} pass with ${scores}`;
  const limit =
    review_threshold === null
      ? `An alarm begins at ${score(threshold)}.`
      : `An alarm begins at ${score(threshold)}, a review at ${score(review_threshold)}.`;
  return (
    <p>
      {REASONS[reason] ?? reason}. The model {verdict}. {limit}
    </p>
  );
}

/** The values of the events, next to the usual ones of normal traffic. */
function Values({ ranges, one }: { ranges: Range[]; one: boolean }) {
  if (ranges.length === 0) {
    return null;
  }
  const known = ranges.some((range) => usual(range) !== null);
  const title = one ? "Its values" : "What they have in common";
  return (
    <Scroll name={title}>
      <table>
        <caption>{title}</caption>
        <thead>
          <tr>
            <th scope="col">Input</th>
            <th scope="col">{one ? "Event" : "Group"}</th>
            {known && <th scope="col">Usual</th>}
            {known && <th scope="col">Compared</th>}
          </tr>
        </thead>
        <tbody>
          {ranges.map((range) => {
            const { name, low, high } = range;
            const shown = ([from, to]: [number, number]) =>
              between(featureValue(name, from), featureValue(name, to));
            const normal = usual(range);
            const difference = compared(range);
            return (
              <tr key={name}>
                <th scope="row">{featureName(name)}</th>
                <td>{shown([low, high])}</td>
                {known && <td>{normal && shown(normal)}</td>}
                {known && (
                  <td className={difference === "as usual" ? "quiet" : "loud"}>{difference}</td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="quiet">
        {known
          ? "Usual: 90% of the normal traffic from which the model has learned."
          : "The usual values of this model are not stored."}
      </p>
    </Scroll>
  );
}

/** A few events of the group side by side; the values of a single one are shown already. */
function Examples({ examples, newest }: { examples: Example[]; newest: number }) {
  const names = examples.length > 1 ? Object.keys(examples[0]?.values ?? {}) : [];
  const hosts = Object.keys(examples[0]?.hosts ?? {});
  const row = (title: string, show: (example: Example) => ReactNode) => (
    <tr key={title}>
      <th scope="row">{title}</th>
      {examples.map((example) => (
        <td key={example.event_id}>{show(example)}</td>
      ))}
    </tr>
  );
  const title = examples.length === 1 ? "The event" : "Examples";
  return (
    <Scroll name={title}>
      <table>
        <caption>{title}</caption>
        {examples.length > 1 && (
          <thead>
            <tr>
              <th scope="col">Event</th>
              {examples.map(({ event_id, why }) => (
                <th scope="col" key={event_id}>
                  {EXAMPLES[why] ?? why}
                </th>
              ))}
            </tr>
          </thead>
        )}
        <tbody>
          {row("Time", ({ event_time }) => span(event_time, event_time, newest))}
          {row("Score", (example) => score(example.score))}
          {names.map((name) =>
            row(featureName(name), ({ values }) => {
              const value = values[name];
              return value === undefined ? "" : featureValue(name, value);
            }),
          )}
          {hosts.map((kind) =>
            row(`${kind.charAt(0).toUpperCase()}${kind.slice(1)}`, (example) => (
              <code>{example.hosts[kind]}</code>
            )),
          )}
        </tbody>
      </table>
    </Scroll>
  );
}

interface Entry {
  key: string;
  at: number;
  when: string;
  what: ReactNode;
}

/** When the group asked, who answered, and what the system did in between. */
function History({ group }: { group: GroupDetail }) {
  let before = 0;
  const asked = group.questions.map(({ number, asked_ms, events: covered }): Entry => {
    const size = before;
    before += covered;
    const given = group.answers.filter(({ question }) => question === number);
    return {
      key: `question ${number}`,
      at: asked_ms,
      when: clock(asked_ms),
      what: (
        <>
          Question {number}, for{" "}
          {size > 0
            ? `the next ${count(covered)}`
            : covered === 1
              ? "this event"
              : `the first ${events(covered)}`}
          .
          {given.map(({ number: answer, reviewer, verdict, answered_at }) => (
            <span className="given" key={answer}>
              {reviewer}: <strong>{ANSWERS[verdict].toLowerCase()}</strong> ({date(answered_at)})
            </span>
          ))}
        </>
      ),
    };
  });
  const taken = group.actions.map(({ at_ms, kind, reason, evidence }, number): Entry => {
    const part = typeof evidence.part === "string" ? ` ${evidence.part}` : "";
    return {
      key: `action ${number}`,
      at: at_ms,
      when: day(at_ms),
      what: `${ACTIONS[kind] ?? kind}${part}: ${reason}.`,
    };
  });
  const entries = [...asked, ...taken].sort((one, other) => one.at - other.at);
  return (
    <section>
      <h3>What happened</h3>
      <ol className="history">
        {entries.map(({ key, at, when, what }) => (
          <li key={key}>
            <time dateTime={new Date(at).toISOString()}>{when}</time>
            <div>{what}</div>
          </li>
        ))}
      </ol>
    </section>
  );
}

/** Everything about one question. */
export function GroupView({ group, newest }: { group: GroupDetail; newest: number }) {
  const heading = useRef<HTMLHeadingElement>(null);
  // screen readers begin with the new question, and no button keeps the focus of the last one
  useEffect(() => heading.current?.focus(), []);
  const { waiting, hosts, examples } = group;
  const total = events(group.events);
  const machines = Object.entries(hosts).map(
    ([kind, n]) => `${n >= 20 ? "20 or more" : count(n)} ${kind}${n === 1 ? "" : "s"}`,
  );
  return (
    <article>
      <h2 ref={heading} tabIndex={-1}>
        {group.segment}:{" "}
        {waiting === 0
          ? `${total} decided`
          : `${events(waiting)} ${waiting === 1 ? "waits" : "wait"}`}
      </h2>
      <p className="quiet">
        {span(group.first_ms, group.last_ms, newest)} UTC
        {waiting > 0 && waiting < group.events && `, ${total} in the group`}
        {machines.length > 0 && `, ${machines.join(", ")}`}
      </p>
      <Why group={group} />
      <div className="columns">
        <Values ranges={group.common} one={group.events === 1} />
        <div>
          <History group={group} />
          <Examples examples={examples} newest={newest} />
        </div>
      </div>
    </article>
  );
}
