import type { RuleCount, RuleInput, RuleRecord, RuleVersion } from "./api-types";
import { count, counted, day, events, featureName, score, span } from "./format";
import { Scroll } from "./Scroll";
import { valueText } from "./words";

type Decision = RuleVersion["decision"];

const MOST_VALUES = 6;

function Row({ title, hits, right, wrong, unknown }: RuleCount & { title: string }) {
  return (
    <tr>
      <th scope="row">{title}</th>
      <td>{count(hits)}</td>
      <td>{count(right)}</td>
      <td>{count(wrong)}</td>
      <td>{count(unknown)}</td>
    </tr>
  );
}

/** What a rule has met, next to what the model says about the same events. */
export function RuleNumbers({ record, decision }: { record: RuleRecord; decision: Decision }) {
  const { total, days } = record;
  const { changed, same, left } = total;
  const still =
    decision === "attack"
      ? `${counted(left, "attack", "attacks")} would still be missed`
      : `${counted(left, "false alarm", "false alarms")} would stay`;
  const met = days.filter((one) => one.changed.hits > 0);
  const [all, daily] = [
    "Hits, and whether they were right",
    `Per day, where only the rule says ${decision}`,
  ];
  return (
    <>
      <Scroll name={all}>
        <table className="numbers">
          <caption>{all}</caption>
          <thead>
            <tr>
              <td />
              <th scope="col">Hits</th>
              <th scope="col">Right</th>
              <th scope="col">Wrong</th>
              <th scope="col">Not known yet</th>
            </tr>
          </thead>
          <tbody>
            <Row title={`Only the rule says ${decision}`} {...changed} />
            <Row title="The model says it as well" {...same} />
          </tbody>
        </table>
      </Scroll>
      <p>
        If it decided all of its hits: <strong>{count(changed.right)}</strong>{" "}
        {changed.right === 1 ? "wrong decision" : "wrong decisions"} fewer,{" "}
        <strong>{count(changed.wrong)}</strong> more. {still}, in {events(total.events)}.
      </p>
      {met.length > 1 && (
        <Scroll name={daily}>
          <table className="numbers">
            <caption>{daily}</caption>
            <thead>
              <tr>
                <th scope="col">Day</th>
                <th scope="col">Hits</th>
                <th scope="col">Right</th>
                <th scope="col">Wrong</th>
                <th scope="col">Not known yet</th>
              </tr>
            </thead>
            <tbody>
              {met.map((one) => (
                <Row key={one.day_ms} title={day(one.day_ms)} {...one.changed} />
              ))}
            </tbody>
          </table>
        </Scroll>
      )}
    </>
  );
}

interface Mistakes {
  record: RuleRecord;
  conditions: RuleVersion["conditions"];
  inputs: RuleInput[];
}

/** The newest events that the rule decides wrongly, with the inputs that it reads first. */
export function RuleMistakes({ record, conditions, inputs }: Mistakes) {
  const { examples } = record;
  if (examples.length === 0) {
    return null;
  }
  const read = conditions.map(({ input }) => input);
  const names = [...new Set([...read, ...Object.keys(examples[0]?.values ?? {})])];
  const shown = names.slice(0, MOST_VALUES);
  const title = "Its newest mistakes";
  return (
    <Scroll name={title}>
      <table className="mistakes">
        <caption>{title}</caption>
        <thead>
          <tr>
            <th scope="col">Time</th>
            <th scope="col">Was</th>
            <th scope="col">Model</th>
            <th scope="col">Score</th>
            {shown.map((name) => (
              <th scope="col" key={name}>
                {featureName(name)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {examples.map(({ event_id, event_time, truth, model_decision, values, score: s }) => (
            <tr key={event_id}>
              <th scope="row">{span(event_time, event_time, 0)}</th>
              <td>{truth}</td>
              <td>{model_decision}</td>
              <td>{score(s)}</td>
              {shown.map((name) => {
                const value = values[name];
                return <td key={name}>{value !== undefined && valueText(inputs, name, value)}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </Scroll>
  );
}
