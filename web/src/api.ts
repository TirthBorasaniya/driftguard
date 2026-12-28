import type {
  Answer,
  Answered,
  GroupDetail,
  GroupList,
  NewRule,
  PastRun,
  RuleDetail,
  RuleList,
  RuleOptions,
  RuleRecord,
  RuleStep,
  SignedIn,
  Status,
} from "./api-types";

export type Verdict = Answer["verdict"];

// more than fits on a screen; the number of all open questions comes with the list
const LISTED = 100;

/** The review service refused a request, or did not answer at all; `status` is 0 then. */
export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function problemOf(response: Response): Promise<string> {
  const body: unknown = await response.json().catch(() => null);
  if (body && typeof body === "object" && "detail" in body && typeof body.detail === "string") {
    return body.detail;
  }
  return `the review service answered with an error (${response.status})`;
}

async function request<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const options: RequestInit = { method };
  if (body !== undefined) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }
  let response: Response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError(0, "the review service does not answer");
  }
  if (!response.ok) {
    throw new ApiError(response.status, await problemOf(response));
  }
  return (response.status === 204 ? undefined : await response.json()) as T;
}

const groupPath = (id: string) => `/groups/${encodeURIComponent(id)}`;

/** The requests of the page; the browser adds the session cookie to each of them. */
export const api = {
  session: () => request<SignedIn>("/session"),
  signIn: (name: string, password: string) =>
    request<SignedIn>("/session", "POST", { name, password }),
  signOut: () => request<void>("/session", "DELETE"),
  status: () => request<Status>("/status"),
  groups: () => request<GroupList>(`/groups?limit=${LISTED}`),
  group: (id: string) => request<GroupDetail>(groupPath(id)),
  answer: (id: string, answer: Answer) =>
    request<Answered>(`${groupPath(id)}/answer`, "POST", answer),
  rules: () => request<RuleList>("/rules"),
  ruleOptions: () => request<RuleOptions>("/rules/options"),
  rule: (id: string) => request<RuleDetail>(`/rules/${encodeURIComponent(id)}`),
  runPast: (run: PastRun) => request<RuleRecord>("/rules/past", "POST", run),
  writeRule: (rule: NewRule) => request<RuleDetail>("/rules", "POST", rule),
  stepRule: (id: string, version: number, step: RuleStep) =>
    request<RuleDetail>(`/rules/${encodeURIComponent(id)}/versions/${version}`, "POST", step),
};

/** A refusal as a sentence for the screen. */
export function explain(error: unknown): string {
  const text = error instanceof Error ? error.message : String(error);
  return `${text.charAt(0).toUpperCase()}${text.slice(1)}${text.endsWith(".") ? "" : "."}`;
}
