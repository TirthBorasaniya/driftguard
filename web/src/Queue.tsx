import type { Group, GroupList, Status } from "./api-types";
import { count, events, span } from "./format";
import { linkTo } from "./hooks";
import { ANSWERS, type Answered, REASONS } from "./words";

interface Props {
  list: GroupList;
  status: Status | null;
  openId: string | null;
  answered: Answered[];
}

const why = ({ reason, question }: Group) =>
  `${REASONS[reason] ?? reason}${question > 1 ? ", asked again" : ""}`;

/** The questions that wait, the oldest first, and what was just answered. */
export function Queue({ list, status, openId, answered }: Props) {
  const { waiting, groups } = list;
  const { asked, room } = status?.questions ?? { asked: null, room: null };
  return (
    <nav className="queue" aria-label="Questions">
      <h2>{waiting === 1 ? "1 question waits" : `${count(waiting)} questions wait`}</h2>
      {asked !== null && room !== null && (
        <p>
          {count(asked)} asked today, room for {count(room)} more
        </p>
      )}
      {waiting > groups.length && <p>The oldest {count(groups.length)} are listed.</p>}
      <ol>
        {groups.map((group) => (
          <li key={group.id}>
            <a href={linkTo(group.id)} aria-current={group.id === openId ? "true" : undefined}>
              <strong>{group.segment}</strong>
              <span className="amount">{events(group.waiting)}</span>
              <span>{span(group.first_ms, group.last_ms, status?.newest_event_ms ?? 0)}</span>
              <span className="reason">{why(group)}</span>
            </a>
          </li>
        ))}
      </ol>
      {answered.length > 0 && (
        <>
          <h2>Just answered</h2>
          <ol>
            {answered.map(({ id, segment, verdict, decided }) => (
              <li key={id}>
                <a href={linkTo(id)} aria-current={id === openId ? "true" : undefined}>
                  <strong>{segment}</strong>
                  <span className="amount">{events(decided)}</span>
                  <span>{ANSWERS[verdict]}</span>
                </a>
              </li>
            ))}
          </ol>
        </>
      )}
    </nav>
  );
}
