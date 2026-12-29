import { DATASET, GROUPS, OPTIONS, RULES, STATUS } from "./data";

const FOUND = new Map<string, unknown>([
  ["/status", STATUS],
  ["/groups", { dataset: DATASET, waiting: GROUPS.length, groups: GROUPS }],
  ["/rules", { dataset: DATASET, rules: RULES }],
  ["/rules/options", OPTIONS],
]);
for (const group of GROUPS) {
  FOUND.set(`/groups/${group.id}`, group);
}
for (const rule of RULES) {
  FOUND.set(`/rules/${rule.rule}`, rule);
}

/** Takes the place of the review service: it looks up what the screen reads and changes nothing. */
export async function answer(path: string, options: RequestInit = {}): Promise<Response> {
  if ((options.method ?? "GET") !== "GET") {
    return Response.json({ detail: "the demo changes nothing" }, { status: 403 });
  }
  const found = FOUND.get(path.replace(/\?.*/, ""));
  return found === undefined
    ? Response.json({ detail: "the demo does not have this" }, { status: 404 })
    : Response.json(found);
}
