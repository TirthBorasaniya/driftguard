import type { Range } from "./api-types";

const COUNT = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const AMOUNT = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3 });
const PERCENT = new Intl.NumberFormat("en-US", { style: "percent", maximumSignificantDigits: 2 });
// events carry UTC times, and so does the log of the stack
const CLOCK = new Intl.DateTimeFormat("en-GB", {
  hour: "2-digit",
  minute: "2-digit",
  timeZone: "UTC",
});
const DAY = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
const YEAR = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
  year: "numeric",
  timeZone: "UTC",
});

export const count = (value: number) => COUNT.format(value);
/** A number with its noun, in the form that fits. */
export const counted = (value: number, one: string, many: string) =>
  `${count(value)} ${value === 1 ? one : many}`;
export const events = (value: number) => counted(value, "event", "events");
export const percent = (share: number) => PERCENT.format(share);
export const score = (value: number) => value.toFixed(3);
export const clock = (ms: number) => CLOCK.format(ms);
export const day = (ms: number) => DAY.format(ms);
export const date = (ms: number) => `${YEAR.format(ms)}, ${CLOCK.format(ms)}`;

/** Two texts as a range, or the only one if both are the same; a shared unit is named once. */
export function between(low: string, high: string): string {
  if (low === high) {
    return low;
  }
  const [value, unit] = low.split(" ");
  return unit !== undefined && high.endsWith(` ${unit}`)
    ? `${value} to ${high}`
    : `${low} to ${high}`;
}

/** When a group was seen; the day is named unless it is the newest one. */
export function span(first: number, last: number, newest: number): string {
  const [from, to, today] = [day(first), day(last), day(newest)];
  if (from !== to) {
    return `${from}, ${clock(first)} to ${to}, ${clock(last)}`;
  }
  const times = between(clock(first), clock(last));
  return from === today ? times : `${from}, ${times}`;
}

function amount(value: number): string {
  return Math.abs(value) >= 1000 ? count(value) : AMOUNT.format(value);
}

/** Length of a flow, which the traffic records in whole microseconds. */
function duration(microseconds: number): string {
  if (microseconds < 1000) {
    return `${count(microseconds)} µs`;
  }
  if (microseconds < 1e6) {
    return `${amount(microseconds / 1e3)} ms`;
  }
  return microseconds < 6e7
    ? `${amount(microseconds / 1e6)} s`
    : `${amount(microseconds / 6e7)} min`;
}

interface Feature {
  name: string;
  show?: (value: number) => string;
  /** The number is a name, such as a port, so it is neither high nor low. */
  label?: boolean;
}

const FEATURES: Record<string, Feature> = {
  flow_duration: { name: "Duration", show: duration },
  total_fwd_packet: { name: "Packets out", show: count },
  total_bwd_packets: { name: "Packets in", show: count },
  total_length_of_fwd_packet: { name: "Bytes out", show: count },
  total_length_of_bwd_packet: { name: "Bytes in", show: count },
  protocol: { name: "Protocol", label: true },
  dst_port: {
    name: "Destination port",
    show: (value) => String(Math.round(value)),
    label: true,
  },
  src_conn_count_10s: { name: "Flows of source in 10 s", show: count },
  src_conn_count_60s: { name: "Flows of source in 60 s", show: count },
  dst_conn_count_10s: { name: "Flows to destination in 10 s", show: count },
  src_unique_dst_ports_60s: { name: "Ports contacted in 60 s", show: count },
  src_unique_dst_hosts_60s: { name: "Hosts contacted in 60 s", show: count },
  src_mean_fwd_bytes_60s: { name: "Mean bytes out of source in 60 s" },
  src_syn_flow_share_60s: { name: "Flows of source with SYN in 60 s", show: percent },
};

/** Name of an input of the model as a reviewer reads it. */
export const featureName = (name: string) =>
  FEATURES[name]?.name ?? name.charAt(0).toUpperCase() + name.slice(1).replaceAll("_", " ");
export const featureValue = (name: string, value: number) =>
  (FEATURES[name]?.show ?? amount)(value);

/** The middle 90% of the normal events, if it is known and says something. */
export function usual({ name, usual_low, usual_high }: Range): [number, number] | null {
  const known = usual_low !== null && usual_high !== null && !FEATURES[name]?.label;
  return known ? [usual_low, usual_high] : null;
}

/** How the values of a group compare with the usual ones. */
export function compared(range: Range): string {
  const [usual_low, usual_high] = usual(range) ?? [null, null];
  const { low, high } = range;
  if (usual_low === null) {
    return "";
  }
  if (low > usual_high) {
    return "higher";
  }
  if (high < usual_low) {
    return "lower";
  }
  return low >= usual_low && high <= usual_high ? "as usual" : "partly outside";
}
