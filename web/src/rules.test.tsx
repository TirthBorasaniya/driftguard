import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import axe from "axe-core";
import { beforeEach, describe, expect, it } from "vitest";
import { App } from "./App";
import { FakeService, question, rule, silent, version } from "./fake-service";
import { showWidth } from "./test-setup";

const heading = (name: string | RegExp, level = 2) => screen.findByRole("heading", { level, name });
const press = async (name: string) => userEvent.click(await screen.findByRole("button", { name }));
const cellsOf = (table: HTMLElement) =>
  within(table)
    .getAllByRole("row")
    .map((row) => Array.from(row.children, (cell) => cell.textContent));

beforeEach(() => window.history.replaceState(null, "", "#/rules"));

/** The page about rules for a service that has these, as a reviewer sees it. */
function opened(...rules: ReturnType<typeof rule>[]) {
  const service = new FakeService(question("flood"));
  service.rules = rules;
  return { service, ...render(<App />) };
}

describe("the rules", () => {
  it("are listed with where they stand, and the first one is open", async () => {
    opened(rule(1, version()), rule(2, silent({ name: "scan", state: "live", share: 0.1 })));
    await heading("slow requests");
    const list = screen.getByRole("navigation", { name: "Rules" });
    const links = within(list).getAllByRole("link");
    expect(links.map((link) => link.textContent)).toEqual([
      "slow requestsattackDraft",
      "scanattackLive, 10% of its hits",
    ]);
    await userEvent.click(links[1] as HTMLElement);
    await heading("scan");
    expect(window.location.hash).toBe("#/rules/2");
    expect(
      await heading("Live, 10% of its hits, on live traffic since 15 Jul, ends on 29 Jul", 3),
    ).toBeInTheDocument();
  });

  it("show what they have met next to what the model says", async () => {
    opened(rule(1, silent()));
    await heading("slow requests");
    expect(screen.getByText(/protocol is tcp and Duration above 1 min/)).toBeInTheDocument();
    const numbers = screen.getByRole("table", { name: "Hits, and whether they were right" });
    expect(cellsOf(numbers)).toEqual([
      ["", "Hits", "Right", "Wrong", "Not known yet"],
      ["Only the rule says attack", "412", "371", "9", "32"],
      ["The model says it as well", "1,903", "1,880", "23", "0"],
    ]);
    expect(screen.getByText(/371/, { selector: "p strong" }).closest("p")).toHaveTextContent(
      "If it decided all of its hits: 371 wrong decisions fewer, 9 more. " +
        "57 attacks that both miss, in 3,000 events.",
    );
    const days = screen.getByRole("table", { name: "Per day, where only the rule says attack" });
    expect(cellsOf(days)[2]).toEqual(["16 Jul", "12", "6", "4", "2"]);
    const mistakes = screen.getByRole("table", { name: "Its newest mistakes" });
    expect(cellsOf(mistakes)[1]).toEqual([
      "16 Jul, 03:27",
      "normal",
      "normal",
      "0.120",
      "tcp",
      "1.5 min",
      "80",
    ]);
  });

  it("go from a draft to silent and to a share that one reviewer can switch on", async () => {
    const { service } = opened(rule(1, version()));
    await press("Check it silently");
    await heading(/^Silent, on live traffic since 15 Jul/, 3);
    expect(screen.getByText(/can switch on up to 10%/)).toBeInTheDocument();
    await press("10%");
    await heading(/^Live, 10% of its hits/, 3);
    expect(screen.getByRole("button", { name: "10%" })).toBeDisabled();
    expect(service.steps).toEqual([
      { rule: 1, version: 1, to: "silent" },
      { rule: 1, version: 1, to: "live", share: 0.1 },
    ]);
    await press("End it");
    await heading(/^Ended/, 3);
    expect(screen.queryByRole("button", { name: "End it" })).toBeNull();
  });

  it("wait for a second reviewer where one is not enough", async () => {
    const lacks = ["3 days on live traffic, so far 1.2"];
    const { service } = opened(rule(1, silent({ missing: lacks })));
    expect(await screen.findByText(/still lacks: 3 days on live traffic/)).toBeInTheDocument();
    await press("50%");
    expect(await screen.findByText(/A second reviewer has to agree/)).toBeInTheDocument();
    expect(screen.getByText(/ana wants it to decide 50%.*waits for a second/)).toBeInTheDocument();
    // somebody else looks at the same rule
    service.session = { name: "ben", role: "reviewer", expires_at: 0 };
    await userEvent.click(screen.getByRole("link", { name: "Questions" }));
    await userEvent.click(await screen.findByRole("link", { name: "Rules" }));
    expect(service.steps).toHaveLength(1);
  });

  it("are agreed to by the second reviewer", async () => {
    const asked = { share: 0.5, person: "ben", reason: null };
    const { service } = opened(rule(1, silent({ asked })));
    await press("Agree to 50%");
    await heading(/^Live, 50% of its hits/, 3);
    expect(service.steps).toEqual([{ rule: 1, version: 1, to: "live", share: 0.5 }]);
  });

  it("show every version that matters, and what happened", async () => {
    const live = silent({ state: "live", share: 0.1 });
    opened(rule(1, live, version({ version: 2, name: "slower requests" })));
    // the version that decides gives the rule its name
    await heading("slow requests");
    const titles = screen.getAllByRole("heading", { level: 3 }).map((title) => title.textContent);
    expect(titles[0]).toBe("Version 2: Draft");
    expect(titles[1]).toMatch(/^Version 1: Live, 10% of its hits/);
    const history = screen.getByRole("heading", { name: "What happened" }).parentElement;
    expect(history).toHaveTextContent("Version 1: Written, ana.");
  });

  it("can be read but not changed by a viewer", async () => {
    const service = new FakeService(question("flood"));
    service.rules = [rule(1, silent())];
    service.session = { name: "vic", role: "viewer", expires_at: 0 };
    render(<App />);
    await heading("slow requests");
    expect(screen.queryByRole("button", { name: "10%" })).toBeNull();
    expect(screen.queryByRole("button", { name: "End it" })).toBeNull();
  });

  it("say so when there is none, and lead back to the questions", async () => {
    opened();
    expect(await screen.findByText(/Nobody has written a rule yet/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("link", { name: "Questions" }));
    await heading(/1,191 events wait/);
  });

  it("are listed first on a small screen", async () => {
    showWidth(390);
    opened(rule(1, silent()));
    const list = await screen.findByRole("navigation", { name: "Rules" });
    expect(screen.queryByRole("heading", { name: "slow requests" })).toBeNull();
    await userEvent.click(within(list).getByRole("link"));
    await heading("slow requests");
    await press("All rules");
    expect(window.location.hash).toBe("#/rules");
  });

  it("have nothing that the accessibility rules of axe refuse", async () => {
    const { container } = opened(
      rule(1, silent({ missing: ["50 known hits"] })),
      rule(2, version()),
    );
    await heading("slow requests");
    const { violations } = await axe.run(container, {
      rules: { "color-contrast": { enabled: false } },
    });
    expect(violations.map(({ id, nodes }) => `${id}: ${nodes.map(({ html }) => html)}`)).toEqual(
      [],
    );
  });
});
