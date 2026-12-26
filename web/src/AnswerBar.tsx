import type { Verdict } from "./api";
import type { GroupDetail } from "./api-types";
import { ANSWERS, KEYS, reach } from "./words";

interface Props {
  group: GroupDetail;
  /** Whether the person may answer at all. */
  reviewer: boolean;
  sending: boolean;
  changing: boolean;
  showKeys: boolean;
  onAnswer: (verdict: Verdict) => void;
  onChange: () => void;
}

/** The three answers, or the one that was given. */
export function AnswerBar(props: Props) {
  const { group, reviewer, sending, changing, showKeys, onAnswer, onChange } = props;
  const last = group.answers.at(-1);
  const answered = group.waiting === 0 && last !== undefined;
  const given = answered && `${last.reviewer} answered: ${ANSWERS[last.verdict].toLowerCase()}.`;
  const question = changing
    ? "The new answer"
    : group.events === 1
      ? "What is it?"
      : "What are they?";
  if (!reviewer) {
    return (
      <footer className="answer">
        <p>{given || "This question waits for a reviewer. You can look at everything here."}</p>
      </footer>
    );
  }
  if (answered && !changing) {
    return (
      <footer className="answer">
        <p>{given}</p>
        <button
          type="button"
          onClick={onChange}
          aria-keyshortcuts={showKeys ? "c" : undefined}
          data-key={showKeys ? "C" : undefined}
        >
          Change the answer
        </button>
      </footer>
    );
  }
  return (
    <footer className="answer">
      <fieldset disabled={sending}>
        <legend>{question}</legend>
        {KEYS.map(([key, verdict]) => (
          <button
            type="button"
            key={verdict}
            onClick={() => onAnswer(verdict)}
            aria-keyshortcuts={showKeys ? key : undefined}
            data-key={showKeys ? key.toUpperCase() : undefined}
          >
            {ANSWERS[verdict]}
          </button>
        ))}
      </fieldset>
      <p>{changing ? "Replaces the last answer. The log keeps both." : reach(group)}</p>
    </footer>
  );
}
