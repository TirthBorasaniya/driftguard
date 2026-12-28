import { type FormEvent, useEffect, useRef, useState } from "react";
import { api, explain } from "./api";
import type {
  RuleCondition,
  RuleDetail,
  RuleInput,
  RuleOptions,
  RuleRecord,
  RuleVersion,
} from "./api-types";
import { featureName, featureValue } from "./format";
import { RuleMistakes, RuleNumbers } from "./RuleNumbers";
import { TESTS } from "./words";

const MOST_CONDITIONS = 5;

/** A condition while somebody writes it; the value is what stands in the field. */
interface Line {
  key: number;
  input: string;
  test: RuleCondition["test"];
  value: string;
}

interface Props {
  options: RuleOptions;
  /** The version that is edited; a new rule begins without one. */
  from?: { rule: number; version: RuleVersion };
  onKept: (rule: RuleDetail) => void;
  onCancel: () => void;
}

/** The line as the service takes it, or null while it has no value. */
function conditionOf({ input, test, value }: Line): RuleCondition | null {
  const number = Number(value);
  return value.trim() === "" || !Number.isFinite(number) ? null : { input, test, value: number };
}

/** What helps to choose a value: the number with its unit, and what is usual. */
function hint(input: RuleInput | undefined, value: string): string {
  if (input === undefined || Object.keys(input.named).length > 0) {
    return "";
  }
  const number = Number(value);
  const shown = value.trim() === "" ? "" : featureValue(input.name, number);
  const parts = shown && shown !== value ? [`= ${shown}`] : [];
  if (input.usual_low !== null && input.usual_high !== null) {
    const [low, high] = [input.usual_low, input.usual_high];
    parts.push(`usual: ${featureValue(input.name, low)} to ${featureValue(input.name, high)}`);
  }
  return parts.join(", ");
}

interface LineProps {
  line: Line;
  number: number;
  inputs: RuleInput[];
  onChange: (line: Line) => void;
  onRemove?: () => void;
}

function ConditionLine({ line, number, inputs, onChange, onRemove }: LineProps) {
  const input = inputs.find(({ name }) => name === line.input);
  const named = Object.entries(input?.named ?? {});
  const change = (part: Partial<Line>) => onChange({ ...line, ...part });
  const choose = (name: string) => {
    const first = Object.values(inputs.find((other) => other.name === name)?.named ?? {})[0];
    // a value of another input says nothing about this one
    change({
      input: name,
      ...(first === undefined ? { value: "" } : { test: "=", value: String(first) }),
    });
  };
  return (
    <fieldset className="row condition">
      <legend>Condition {number}</legend>
      <select aria-label="Input" value={line.input} onChange={(e) => choose(e.target.value)}>
        {inputs.map(({ name }) => (
          <option key={name} value={name}>
            {featureName(name)}
          </option>
        ))}
      </select>
      <select
        aria-label="Comparison"
        value={line.test}
        onChange={(e) => change({ test: e.target.value as Line["test"] })}
      >
        {Object.entries(TESTS).map(([test, text]) => (
          <option key={test} value={test}>
            {text}
          </option>
        ))}
      </select>
      {named.length > 0 ? (
        <select
          aria-label="Value"
          value={line.value}
          onChange={(e) => change({ value: e.target.value })}
        >
          {named.map(([name, value]) => (
            <option key={name} value={String(value)}>
              {name}
            </option>
          ))}
        </select>
      ) : (
        <input
          aria-label="Value"
          type="number"
          step="any"
          required
          value={line.value}
          onChange={(e) => change({ value: e.target.value })}
        />
      )}
      {onRemove && (
        <button type="button" onClick={onRemove} aria-label={`Remove condition ${number}`}>
          Remove
        </button>
      )}
      <span className="quiet">{hint(input, line.value)}</span>
    </fieldset>
  );
}

/** Writes a rule or a new version of one, and shows what it would have done on past days. */
export function RuleEditor({ options, from, onKept, onCancel }: Props) {
  const { inputs } = options;
  const next = useRef(0);
  const line = (condition?: RuleCondition): Line => {
    next.current += 1;
    const { input = inputs[0]?.name ?? "", test = "=", value } = condition ?? {};
    const first = Object.values(inputs.find(({ name }) => name === input)?.named ?? {})[0];
    return { key: next.current, input, test, value: String(value ?? first ?? "") };
  };
  const [name, setName] = useState(from?.version.name ?? "");
  const [lines, setLines] = useState<Line[]>(() =>
    from ? from.version.conditions.map(line) : [line()],
  );
  const [decision, setDecision] = useState<RuleVersion["decision"]>(
    from?.version.decision ?? "attack",
  );
  const [days, setDays] = useState(String(options.past_days));
  const [found, setFound] = useState<{ record: RuleRecord; conditions: RuleCondition[] } | null>(
    null,
  );
  const [busy, setBusy] = useState("");
  const [problem, setProblem] = useState("");
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus(), []);

  const conditions = lines.map(conditionOf).filter((condition) => condition !== null);
  const complete = conditions.length === lines.length;

  /** A result belongs to the conditions with which it was asked for. */
  const edit = (change: () => void) => {
    setFound(null);
    setProblem("");
    change();
  };
  const run = () => {
    setBusy("Running over past traffic.");
    setProblem("");
    api.runPast({ conditions, decision, days: Number(days) }).then(
      (record) => {
        setBusy("");
        setFound({ record, conditions });
      },
      (error: unknown) => {
        setBusy("");
        setProblem(explain(error));
      },
    );
  };
  const keep = (event: FormEvent) => {
    event.preventDefault();
    setBusy("Keeping the rule.");
    api
      .writeRule({ name: name.trim(), conditions, decision, rule: from?.rule })
      .then(onKept, (error: unknown) => {
        setBusy("");
        setProblem(explain(error));
      });
  };

  return (
    <article>
      <h2 ref={heading} tabIndex={-1}>
        {from ? `A new version of ${from.version.name}` : "A new rule"}
      </h2>
      <form className="editor" onSubmit={keep}>
        <label>
          Name
          <input
            required
            maxLength={80}
            value={name}
            onChange={(event) => setName(event.target.value)}
          />
        </label>
        {lines.map((one, position) => (
          <ConditionLine
            key={one.key}
            line={one}
            number={position + 1}
            inputs={inputs}
            onChange={(changed) =>
              edit(() => setLines(lines.map((old) => (old.key === one.key ? changed : old))))
            }
            onRemove={
              lines.length > 1
                ? () => edit(() => setLines(lines.filter((old) => old.key !== one.key)))
                : undefined
            }
          />
        ))}
        <p className="row">
          <button
            type="button"
            disabled={lines.length >= MOST_CONDITIONS}
            onClick={() => edit(() => setLines([...lines, line()]))}
          >
            Add a condition
          </button>
          <span className="quiet">All of them have to hold, at most {MOST_CONDITIONS}.</span>
        </p>
        <fieldset className="row decision">
          <legend>Such an event is</legend>
          {(["attack", "normal"] as const).map((value) => (
            <label key={value}>
              <input
                type="radio"
                name="decision"
                checked={decision === value}
                onChange={() => edit(() => setDecision(value))}
              />
              {value === "attack" ? "an attack" : "normal traffic"}
            </label>
          ))}
        </fieldset>
        <p className="row run">
          <button type="button" disabled={!complete || busy !== ""} onClick={run}>
            Run it over the last days
          </button>
          <label>
            Days
            <input
              type="number"
              min={1}
              max={options.most_past_days}
              value={days}
              onChange={(event) => setDays(event.target.value)}
            />
          </label>
        </p>
        <p role="status" className="quiet">
          {busy}
        </p>
        <p role="alert" className="wrong">
          {problem}
        </p>
        {found && (
          <section aria-label="On past traffic">
            <RuleNumbers record={found.record} decision={decision} />
            <p className="quiet">
              You could see these days when you wrote the rule, so they flatter it. Only what it
              meets silently from now on counts for switching it on.
            </p>
            <RuleMistakes
              record={found.record}
              conditions={found.conditions}
              inputs={options.inputs}
            />
          </section>
        )}
        <p className="row">
          <button type="submit" disabled={!complete || busy !== ""}>
            Keep it as a draft
          </button>
          <button type="button" onClick={onCancel}>
            Cancel
          </button>
        </p>
      </form>
    </article>
  );
}
