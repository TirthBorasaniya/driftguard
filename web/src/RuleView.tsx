import { useEffect, useRef } from "react";
import type {
  MeasuredVersion,
  RuleChange,
  RuleDetail,
  RuleOptions,
  RuleStep,
  SignedIn,
} from "./api-types";
import { date, day, percent } from "./format";
import { RuleMistakes, RuleNumbers } from "./RuleNumbers";
import { CHANGES, checks, present, standing } from "./words";

interface Props {
  rule: RuleDetail;
  options: RuleOptions;
  session: SignedIn;
  sending: boolean;
  onStep: (version: number, step: RuleStep) => void;
  onEdit: () => void;
}

/** What can happen to a version next, for a reviewer. */
function Steps({
  version: own,
  options,
  session,
  sending,
  onStep,
}: Props & { version: MeasuredVersion }) {
  const { version, state, share, asked, missing } = own;
  const step = (to: RuleStep["to"], wanted?: number) => () =>
    onStep(version, wanted === undefined ? { to } : { to, share: wanted });
  if (session.role !== "reviewer" || state === "ended") {
    return null;
  }
  const alone = `One reviewer can switch on up to ${percent(options.alone)}`;
  return (
    <div className="steps">
      {asked && (
        <p>
          {asked.person} wants it to decide {percent(asked.share)} of its hits.{" "}
          {asked.person === session.name ? (
            "This waits for a second reviewer."
          ) : (
            <button type="button" disabled={sending} onClick={step("live", asked.share)}>
              Agree to {percent(asked.share)}
            </button>
          )}
        </p>
      )}
      {state === "draft" ? (
        <button type="button" disabled={sending} onClick={step("silent")}>
          Check it silently
        </button>
      ) : (
        <>
          <fieldset disabled={sending}>
            <legend>Let it decide</legend>
            {options.shares.map((value) => (
              <button
                type="button"
                key={value}
                aria-pressed={value === share}
                disabled={value === share}
                onClick={step("live", value)}
              >
                {percent(value)}
              </button>
            ))}
          </fieldset>
          <p className="quiet">
            {missing.length > 0
              ? `${share > 0 ? "A larger" : "Every"} share takes a second reviewer, because the rule still lacks: ${missing.join("; ")}.`
              : `${alone}. More takes a second one.`}
          </p>
          <button type="button" disabled={sending} onClick={step("renewed")}>
            Let it go on for longer
          </button>
        </>
      )}
      <button type="button" disabled={sending} onClick={step("ended")}>
        End it
      </button>
    </div>
  );
}

function VersionView(props: Props & { version: MeasuredVersion }) {
  const { rule, options, version: own } = props;
  const { version, conditions, decision, state, since_ms, until_ms, record } = own;
  const several = rule.versions.length > 1;
  return (
    <section>
      <h3 className="standing">
        {several && `Version ${version}: `}
        {standing(own)}
        {since_ms !== null && `, on live traffic since ${day(since_ms)}`}
        {until_ms !== null && `, ${state === "ended" ? "ended" : "ends"} on ${day(until_ms)}`}
      </h3>
      <p>
        {checks(conditions, options.inputs)}: <strong>{decision}</strong>
      </p>
      {record && <RuleNumbers record={record} decision={decision} />}
      <Steps {...props} />
      {record && <RuleMistakes record={record} conditions={conditions} inputs={options.inputs} />}
    </section>
  );
}

/** One line of what happened to a rule. */
function happened({ kind, share, reason, person, version }: RuleChange): string {
  const what = CHANGES[kind] ?? kind;
  const part = share === null ? "" : ` ${percent(share)} of its hits`;
  const by = person === null ? "" : `, ${person}`;
  return `Version ${version}: ${what}${part}${by}${reason ? ` (${reason})` : ""}.`;
}

/** Everything about one rule: its versions that matter now, and what happened to it. */
export function RuleView(props: Props) {
  const { rule, session, onEdit } = props;
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus(), []);
  const newest = rule.versions.at(-1);
  const now = rule.versions.filter(
    (one) => one === newest || one.state === "live" || one.state === "silent",
  );
  return (
    <article>
      <div className="title">
        <h2 ref={heading} tabIndex={-1}>
          {present(rule.versions)?.name}
        </h2>
        {session.role === "reviewer" && (
          <button type="button" onClick={onEdit}>
            Write a new version
          </button>
        )}
      </div>
      {now.reverse().map((version) => (
        <VersionView key={version.version} {...props} version={version} />
      ))}
      <section>
        <h3>What happened</h3>
        <ol className="history">
          {rule.changes.map((change) => (
            <li key={`${change.version} ${change.kind} ${change.changed_at}`}>
              <time dateTime={new Date(change.event_ms).toISOString()}>{day(change.event_ms)}</time>
              <div title={`On ${date(change.changed_at)}`}>{happened(change)}</div>
            </li>
          ))}
        </ol>
      </section>
    </article>
  );
}
