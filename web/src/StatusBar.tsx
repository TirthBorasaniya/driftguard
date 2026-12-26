import type { ErrorRate, Errors, Status } from "./api-types";
import { date, day, percent, score } from "./format";

type Tone = "good" | "bad" | "plain";

/** A state in words; the sign in front of it repeats it for people who scan the line. */
function State({ tone, children }: { tone: Tone; children: string }) {
  const shape = tone === "good" ? "M3 8.5l3.2 3.2L13 4.8" : "M8 3v6.5M8 12.2v.6";
  return (
    <span className={`state ${tone}`}>
      {tone !== "plain" && (
        <svg viewBox="0 0 16 16" aria-hidden="true">
          <path d={shape} />
        </svg>
      )}
      {children}
    </span>
  );
}

function errorState({ false_alarms, missed }: Errors): [Tone, string] {
  const known = [false_alarms, missed].filter((rate) => rate !== null);
  if (known.length === 0) {
    return ["plain", "No labels yet"];
  }
  // the strategy acts once a whole interval lies above its limit
  if (known.some((rate) => rate.low > rate.limit)) {
    return ["bad", "Outside the limits"];
  }
  return known.some((rate) => rate.value > rate.limit)
    ? ["bad", "Near the limits"]
    : ["good", "Inside the limits"];
}

const rate = (name: string, value: ErrorRate | null) =>
  value && `${name} ${percent(value.value)} (limit ${percent(value.limit)})`;

/** What serves, how good it is, what drifts, and what is about to change. */
export function StatusBar({ status }: { status: Status }) {
  const { model, trial, held, errors, drift } = status;
  const [tone, state] = errorState(errors);
  const rates = [rate("False alarms", errors.false_alarms), rate("missed", errors.missed)];
  const newest = drift[0];
  return (
    <section className="status" aria-label="State of the system">
      <div>
        <h2>Model</h2>
        {model ? (
          <>
            <p>
              Version {model.version}, since {day(model.since_ms)}
            </p>
            <p>
              Alarm from {score(model.threshold)}
              {model.review_threshold !== null && `, review from ${score(model.review_threshold)}`}
            </p>
          </>
        ) : (
          <p>No model has been judged yet</p>
        )}
      </div>
      <div>
        <h2>Errors by labels</h2>
        <p>
          <State tone={tone}>{state}</State>
        </p>
        <p>{rates.filter(Boolean).join(", ")}</p>
      </div>
      <div>
        <h2>Drift signals</h2>
        <p>{newest ? <State tone="plain">{`${newest.severity} drift`}</State> : "None recorded"}</p>
        {newest && <p>{date(newest.detected_at)}</p>}
      </div>
      <div>
        <h2>Changes</h2>
        <p>
          {trial
            ? `Version ${trial.version} on ${trial.kind} since ${day(trial.since_ms)}`
            : "No trial running"}
        </p>
        <p>{held.length ? `Held: ${held.map(({ part }) => part).join("; ")}` : "Nothing held"}</p>
      </div>
    </section>
  );
}
