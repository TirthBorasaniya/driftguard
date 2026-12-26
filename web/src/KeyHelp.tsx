import { useEffect, useRef } from "react";
import { ANSWERS, KEYS } from "./words";

interface Props {
  keysOn: boolean;
  onKeysOn: (on: boolean) => void;
  onClose: () => void;
}

const OTHERS: [string, string][] = [
  ["J", "Next question"],
  ["K", "Question before"],
  ["C", "Change an answer that was given"],
  ["?", "Show these keys"],
];

/** The single keys, and a way to switch them off for people whose software sends such keys. */
export function KeyHelp({ keysOn, onKeysOn, onClose }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => dialog.current?.showModal(), []);
  const rows = [...KEYS.map(([key, verdict]) => [key.toUpperCase(), ANSWERS[verdict]]), ...OTHERS];
  return (
    <dialog ref={dialog} onClose={onClose} aria-labelledby="keys">
      <h2 id="keys">Keys</h2>
      <dl>
        {rows.map(([key, what]) => (
          <div key={key}>
            <dt>
              <kbd>{key}</kbd>
            </dt>
            <dd>{what}</dd>
          </div>
        ))}
      </dl>
      <label className="choice">
        <input
          type="checkbox"
          checked={keysOn}
          onChange={(event) => onKeysOn(event.target.checked)}
        />
        Use these keys
      </label>
      <button type="button" onClick={() => dialog.current?.close()}>
        Close
      </button>
    </dialog>
  );
}
