"""Render tables of the docs from results/*.json between `<!-- results:<name>:start/end -->`."""

import re
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from driftguard.common.results import load_results

# ============= Constants =============

MARKER_PATTERN = re.compile(
    r"(<!-- results:(?P<name>[a-z0-9_]+):start -->)(?P<body>.*?)(<!-- results:(?P=name):end -->)",
    re.DOTALL,
)

Renderer = Callable[[dict[str, Any]], str]


# ============= Formatting helpers =============


def fmt(value: Any, digits: int = 4) -> str:
    """Format a number for a markdown table; None renders as `n/a`."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(headers: list[str], rows: list[list[Any]], digits: int = 4) -> str:
    """Build a GitHub-flavored markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(fmt(cell, digits) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def provenance(doc: dict[str, Any]) -> str:
    """One-line provenance footer for a rendered table."""
    return (
        f"_Source: `results/{doc['run_id'].split('_', 1)[1]}.json`, run `{doc['run_id']}`, "
        f"git `{doc['git_sha']}`, hardware: {doc['environment'].get('hardware', 'n/a')}._"
    )


# ============= Renderers =============


PROTOCOL_LABELS = {
    "time_ordered": "Time-ordered (train Mon-Wed, test Thu-Fri)",
    "within_day": "Within-day temporal split",
    "random_stratified_upper_bound": "Random stratified (upper-bound reference only)",
}


def _protocol_row(label: str, result: dict[str, Any]) -> list[Any]:
    """One E1 table row from a protocol result."""
    test = result["test"]
    return [
        label,
        test["pr_auc"],
        test["roc_auc"],
        test["precision"],
        test["recall"],
        result["threshold"],
        result["test_at_validation_recall_0_99"]["precision"],
        result["test_at_validation_recall_0_99"]["recall"],
        test["oracle_precision_at_recall_0_99"],
        test["n"],
    ]


def render_e1_model_quality(doc: dict[str, Any]) -> str:
    """
    Render E1: protocols (time-ordered first), per-family recall, and ablations.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        Protocol table, per-family recall table, and ablation table.
    """
    metrics = doc["metrics"]
    headers = [
        "Protocol",
        "PR-AUC",
        "ROC-AUC",
        "Precision @ thr",
        "Recall @ thr",
        "Threshold",
        "Precision @ val-chosen recall-0.99 thr",
        "Recall @ val-chosen recall-0.99 thr",
        "Oracle precision @ recall 0.99 (threshold chosen on test labels)",
        "Test rows",
    ]
    rows = [
        _protocol_row(PROTOCOL_LABELS.get(name, name), result)
        for name, result in metrics["protocols"].items()
    ]
    parts = [table(headers, rows)]
    families = metrics["protocols"]["time_ordered"]["test"].get("per_family_recall", {})
    if families:
        parts += [
            "",
            "Per-family recall at the stored threshold (time-ordered test days):",
            "",
            table(
                ["Family", "Recall", "Test rows"],
                [[name, item["recall"], item["n"]] for name, item in families.items()],
            ),
        ]
    ablation_rows = []
    ablations = metrics.get("ablations", {})
    if "o_drop_dst_port" in ablations:
        ablation_rows.append(_protocol_row("Without dst_port", ablations["o_drop_dst_port"]))
    for policy, result in ablations.get("attempted_policy", {}).items():
        ablation_rows.append(_protocol_row(f"attempted_policy={policy}", result))
    stream = ablations.get("stream_features")
    if stream:
        ablation_rows.append(_protocol_row("CICFlowMeter only", stream["cicflowmeter_only"]))
        ablation_rows.append(
            _protocol_row("CICFlowMeter + behavioral", stream["cicflowmeter_plus_behavioral"])
        )
    if ablation_rows:
        parts += ["", "Ablations (time-ordered protocol):", "", table(headers, ablation_rows)]
    return "\n".join(parts)


def _headline_e1(doc: dict[str, Any]) -> str:
    test = doc["metrics"]["protocols"]["time_ordered"]["test"]
    return (
        f"time-ordered PR-AUC {fmt(test['pr_auc'])}, precision {fmt(test['precision'])} "
        f"at recall {fmt(test['recall'])} (target 0.95)"
    )


DETECTOR_ORDER = (
    "psi_max",
    "psi_share",
    "drift_share",
    "score_psi",
    "kswin_score",
    "adwin_error",
    "policy",
)


def render_e2_drift_detection(doc: dict[str, Any]) -> str:
    """
    Render E2: one table per dataset and label coverage, rows per shift and detector.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        One table per dataset and label coverage.
    """
    parts = []
    headers = [
        "Shift",
        "Detector",
        "Median delay (windows)",
        "IQR",
        "Miss rate",
        "False alarms / 100 windows",
    ]
    for dataset, block in doc["metrics"]["datasets"].items():
        for coverage, shifts in block["results"].items():
            rows = []
            for shift, result in shifts.items():
                for name in DETECTOR_ORDER:
                    item = result["detectors"].get(name)
                    if item is None:
                        continue
                    iqr = item["iqr_delay_windows"]
                    rows.append(
                        [
                            shift,
                            name,
                            item["median_delay_windows"],
                            f"{iqr[0]:g} to {iqr[1]:g}" if iqr else "n/a",
                            item["miss_rate"],
                            item["false_alarms_per_100_windows"],
                        ]
                    )
            gx_rows = [
                [
                    shift,
                    result["gx"]["failures_per_100_windows_before_onset"],
                    result["gx"]["share_of_windows_blocked_after_onset"],
                ]
                for shift, result in shifts.items()
                if "gx" in result
            ]
            parts += [f"**{dataset}, {coverage}**", "", table(headers, rows, digits=2), ""]
            if gx_rows:
                parts += [
                    "Data-quality gate (windows failing it never emit a drift event):",
                    "",
                    table(
                        [
                            "Shift",
                            "Clean-window failures / 100 windows",
                            "Share of post-onset windows blocked",
                        ],
                        gx_rows,
                        digits=2,
                    ),
                    "",
                ]
    return "\n".join(parts).rstrip()


def _headline_e2(doc: dict[str, Any]) -> str:
    items = []
    for dataset, block in doc["metrics"]["datasets"].items():
        full = block["results"].get("label_coverage=1.0", {})
        cov = next((v for k, v in full.items() if k.startswith("covariate:factor=1.5")), None)
        if cov:
            policy = cov["detectors"]["policy"]
            items.append(
                f"{dataset}: policy median delay {fmt(policy['median_delay_windows'], 1)} "
                f"windows, {fmt(policy['false_alarms_per_100_windows'], 2)} false alarms "
                "per 100 windows (covariate x1.5)"
            )
    return "; ".join(items) or "see table"


def render_e5_gate(doc: dict[str, Any]) -> str:
    """Render E5: decision, delta, and interval per synthetic challenger."""
    m = doc["metrics"]
    rows = [
        [
            name,
            r["expected"],
            r["decision"],
            r["delta_pr_auc"],
            f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]",
            r["matches_expected"],
        ]
        for name, r in m["challengers"].items()
    ]
    head = (
        f"{m['shadow_events']:,} shadow events ({m['shadow_positive']:,} attacks), "
        f"margin {next(iter(m['challengers'].values()))['margin']}, "
        f"{next(iter(m['challengers'].values()))['n_resamples']:,} paired resamples."
    )
    return (
        head
        + "\n\n"
        + table(["Challenger", "Expected", "Decision", "Delta PR-AUC", "95% CI", "Matches"], rows)
    )


def _headline_e5(doc: dict[str, Any]) -> str:
    decisions = ", ".join(f"{k}: {v['decision']}" for k, v in doc["metrics"]["challengers"].items())
    return f"{decisions} (all as expected: {fmt(doc['metrics']['all_match_expected'])})"


def render_e3_load(doc: dict[str, Any]) -> str:
    """
    Render E3: one row per run and rate step.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        One row per run and rate step with the saturation summary.
    """
    m = doc["metrics"]
    headers = [
        "Run",
        "Target eps",
        "Consumed eps",
        "Lag max",
        "Lag p95",
        "Round-trip p50 ms",
        "Round-trip p95 ms",
        "Round-trip p99 ms",
        "Model p99 ms",
        "Worst 30 s model p99 ms",
        "DLQ rate",
        "Redis peak MiB",
        "Saturated",
    ]
    rows = []
    for run, block in m["runs"].items():
        for step in block["steps"]:
            redis_peak = step["redis_peak_used_memory_bytes"]
            rows.append(
                [
                    run,
                    step["target_rate_eps"],
                    step["achieved_consumption_rate_eps"],
                    step["lag"]["max"],
                    step["lag"]["p95"],
                    step["latency_ms"]["roundtrip_p50"],
                    step["latency_ms"]["roundtrip_p95"],
                    step["latency_ms"]["roundtrip_p99"],
                    step["latency_ms"]["model_p99"],
                    step["latency_ms"]["worst_30s_model_p99"],
                    step["dlq_rate"],
                    redis_peak / 1024**2 if redis_peak else None,
                    step["saturated"],
                ]
            )
    saturation = "; ".join(
        f"{run}: {fmt(block['saturation_rate_eps'])}" for run, block in m["runs"].items()
    )
    return (
        f"{m['partitions']} partitions per topic. Saturation point (first rate whose lag "
        f"grows for the whole step): {saturation}.\n\n" + table(headers, rows, digits=1)
    )


def _headline_e3(doc: dict[str, Any]) -> str:
    runs = doc["metrics"]["runs"]
    parts = []
    for name in ("stream_features=on/idle", "stream_features=on/retraining"):
        steps = runs.get(name, {}).get("steps", [])
        sustained = [s for s in steps if not s["saturated"]]
        if sustained:
            top = sustained[-1]
            parts.append(
                f"{name.split('/')[1]}: {fmt(top['achieved_consumption_rate_eps'], 0)} "
                f"eps sustained, round-trip p99 {fmt(top['latency_ms']['roundtrip_p99'], 1)} ms"
            )
    return "; ".join(parts) or "see table"


def render_onnx_latency(doc: dict[str, Any]) -> str:
    """Render the ONNX Runtime versus native LightGBM latency table."""
    rows = [
        [
            r["batch_size"],
            r["native"]["p50_ms"],
            r["onnx"]["p50_ms"],
            r["native"]["p95_ms"],
            r["onnx"]["p95_ms"],
            r["speedup_p50"],
        ]
        for r in doc["metrics"]["rows"]
    ]
    return table(
        ["Batch", "Native p50 ms", "ONNX p50 ms", "Native p95 ms", "ONNX p95 ms", "Speedup (p50)"],
        rows,
    )


def render_e4_adaptation(doc: dict[str, Any]) -> str:
    """
    Render E4: Kyoto PR-AUC per year (static vs adaptive) and lifecycle counts per run.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        Kyoto PR-AUC per year, lifecycle counts, and figure links.
    """
    m = doc["metrics"]
    parts = []
    kyoto = m.get("kyoto")
    if kyoto:
        modes = list(kyoto["modes"])
        years = sorted({y for r in kyoto["modes"].values() for y in r["pr_auc_per_year"]})
        rows = [
            [year]
            + [
                kyoto["modes"][mode]["pr_auc_per_year"].get(year, {}).get("pr_auc")
                for mode in modes
            ]
            for year in years
        ]
        parts += [
            "Kyoto 2006+, PR-AUC per streamed year:",
            "",
            table(["Year"] + [f"{mode} PR-AUC" for mode in modes], rows),
            "",
        ]
        if kyoto.get("figure"):
            parts += [f"![Kyoto PR-AUC per year]({kyoto['figure']})", ""]
    rows = []
    for dataset, block in m.items():
        for mode, result in block["modes"].items():
            life = result["lifecycle"]
            rows.append(
                [
                    dataset,
                    mode,
                    life["drift_events"],
                    life["promoted_to_canary"],
                    life["promotions"],
                    life["declines"],
                    life["rollbacks"],
                ]
            )
    parts += [
        "Model lifecycle per run:",
        "",
        table(
            ["Dataset", "Mode", "Drift events", "To canary", "Promotions", "Declines", "Rollbacks"],
            rows,
        ),
    ]
    cic = m.get("cicids2017")
    if cic and cic.get("figure"):
        parts += ["", f"![CICIDS2017 rolling PR-AUC timeline]({cic['figure']})"]
    return "\n".join(parts)


def _headline_e4(doc: dict[str, Any]) -> str:
    kyoto = doc["metrics"].get("kyoto")
    if not kyoto or not {"static", "adaptive"} <= set(kyoto["modes"]):
        return "see E4 section"

    def mean(mode: str) -> float | None:
        """Mean of the non-null yearly PR-AUC values of one mode."""
        values = [
            v["pr_auc"]
            for v in kyoto["modes"][mode]["pr_auc_per_year"].values()
            if v["pr_auc"] is not None
        ]
        return sum(values) / len(values) if values else None

    return (
        f"Kyoto mean yearly PR-AUC: adaptive {fmt(mean('adaptive'))} versus static "
        f"{fmt(mean('static'))}"
    )


def render_e3b(doc: dict[str, Any]) -> str:
    """Render E3b: scaling timings and the duplicate and loss check."""
    m = doc["metrics"]
    s, c = m["scaling"], m["duplicate_and_loss_check"]
    rows = [
        [
            "Time from load step to first new consumer pod Ready (s)",
            s["time_to_first_new_pod_ready_s"],
        ],
        ["Peak consumer lag (messages)", s["peak_lag"]],
        ["Maximum replicas", s["max_replicas"]],
        [
            "Time to drain lag below 5,000 after the load drop (s)",
            s["time_to_drain_below_threshold_s"],
        ],
        ["Scale-in after the load drop (s)", s["scale_in_after_load_drop_s"]],
        ["Distinct event ids produced", c["produced_distinct"]],
        ["Distinct event ids predicted", c["predicted_distinct"]],
        ["Duplicate predictions", c["duplicates"]],
        ["Lost events", c["lost"]],
    ]
    phases = ", ".join(f"{p['rate_eps']:g} eps for {p['duration_s']:g} s" for p in m["phases"])
    out = f"kind, phases: {phases}.\n\n" + table(["Measure", "Value"], rows, digits=1)
    if m.get("figure"):
        out += f"\n\n![Consumer replicas over time]({m['figure']})"
    return out


def _headline_e3b(doc: dict[str, Any]) -> str:
    m = doc["metrics"]
    c = m["duplicate_and_loss_check"]
    return (
        f"1 to {m['scaling']['max_replicas']} consumers on lag, first new pod in "
        f"{fmt(m['scaling']['time_to_first_new_pod_ready_s'], 0)} s, "
        f"{fmt(c['duplicates'])} duplicates, {fmt(c['lost'])} lost (kind)"
    )


E6_RANKING = ("roc_auc", "recall_at_budget")
E6_SERVED = ("false_alarm_rate", "recall")
E6_ARMS = {
    "static": "Never retrain",
    "monthly": "Monthly, always deploy",
    "monthly_gated": "Monthly, ranking gate",
    "quarterly": "Quarterly, ranking gate",
    "error_triggered": "Error-triggered, ranking gate",
    "error_triggered_hold": "Error-triggered with segment hold",
    "drift_triggered": "Drift signals, PR-AUC gate",
    "policy": "Recovery policy",
    "policy_hold": "Recovery policy with segment hold",
}


def _interval(comparison: dict[str, Any]) -> str:
    """Difference with its interval and verdict."""
    return (
        f"{comparison['difference']:+.4f} [{comparison['low']:+.4f}, {comparison['high']:+.4f}], "
        f"{comparison['verdict']}"
    )


def _year_ms(year: int) -> int:
    """Start of a year in epoch milliseconds."""
    return int(datetime(int(year), 1, 1, tzinfo=UTC).timestamp() * 1000)


def _median_days(values: list[float | None]) -> str:
    """Median over the runs that got there, and how many did not."""
    days = sorted(value for value in values if value is not None)
    missing = len(values) - len(days)
    if not days:
        return "never"
    note = f" (never in {missing} of {len(values)})" if missing else ""
    return f"{days[len(days) // 2]:.0f}{note}"


def _e6_break_tables(
    breaks: dict[str, list[dict[str, dict[str, Any]]]], arms: list[str]
) -> list[str]:
    """One table per break: how long each arm needed, and its errors and reviews meanwhile."""
    parts = []
    for day in breaks[arms[0]][0]:
        rows = []
        for arm in arms:
            runs = [run[day] for run in breaks[arm]]
            counts = [
                f"{sum(run[name] for run in runs) / len(runs):,.0f} "
                f"({sum(run[f'{name}_rate'] or 0 for run in runs) / len(runs):.1%})"
                for name in ("false_alarms", "missed", "reviews")
            ]
            days = [
                _median_days([run[n] for run in runs])
                for n in ("first_useful_action", "recovery_days")
            ]
            rows.append([E6_ARMS[arm], *days, *counts])
        headers = [
            "Arm",
            "Days to the first useful action",
            "Days until ROC-AUC is back at the target",
            "False alarms",
            "Missed attacks",
            "Reviews",
        ]
        parts += [
            f"Break of {day}, errors and reviews in the first 30 days (share of normal events, "
            "attacks, and all events):",
            "",
            table(headers, rows),
            "",
        ]
    return parts


def _benefit_table(variants: dict[str, dict[str, dict[str, Any]]], titles: dict[str, str]) -> str:
    """What the reviews of the hold and of the baseline are worth on each source of events."""
    rows = []
    for source, title in titles.items():
        for name, by_source in variants.items():
            item = by_source[source]
            label = (
                "Same reviews nearest the threshold"
                if name == "nearest_threshold"
                else f"Hold, at most {float(name):.0%} reviewed"
            )
            found = item["review_yield"]
            rows.append(
                [
                    f"{label}, {title}",
                    f"{item['review_share']:.2%}",
                    "n/a" if found is None else f"{found:.0%}",
                    f"{item['errors_avoided'] / max(item['errors'], 1):.1%}",
                    f"{item['net_per_1000_events']:+.2f} [{item['low']:+.2f}, {item['high']:+.2f}]",
                ]
            )
    headers = [
        "",
        "Events reviewed",
        "Reviews that avoided a wrong decision",
        "Wrong decisions avoided",
        "Net wrong decisions avoided per 1,000 events",
    ]
    return table(headers, rows)


def _still_helps_table(
    still_helps: dict[str, dict[str, dict[str, Any]]], titles: dict[str, str]
) -> str:
    """Whether the hold helps for every kind of reviewers and price, with its net benefit."""
    prices = list(next(iter(still_helps.values())))
    rows = []
    for reviewers, by_price in still_helps.items():
        cells = []
        for item in by_price.values():
            values = " / ".join(f"{item[s]['net_per_1000_events']:+.1f}" for s in titles)
            cells.append(f"{'yes' if item['helps'] else 'no'} ({values})")
        rows.append([f"Reviewers {reviewers}", *cells])
    return table(["", *(f"Worth {price} reviews" for price in prices)], rows)


def _routes(started: int | None, routes: dict[str, dict[str, float]]) -> str:
    """What the holds that started without labels contributed, next to the labelled ones."""
    surge = routes["without_labels"]
    number = "" if started is None else f"{started} of them started without labels. They "
    return (
        f"{number or 'Holds that started without labels '}sent {surge['share_of_reviews']:.1%} of "
        f"the reviews and found {surge['share_of_avoided']:.1%} of the wrong decisions."
    )


def _e6_routes(events: list[dict[str, Any]], first_ms: int) -> str:
    """The same from the events of one run, for holds that started and ended from a day on."""
    started: dict[int, tuple[str, int]] = {}
    counts = {name: [0, 0, 0] for name in ("surge", "labels")}
    for event in events:
        if event["kind"] == "hold":
            started[event["part"]] = event["reason"], event["at_ms"]
        elif event["kind"] == "release":
            reason, at_ms = started.pop(event["part"])
            if at_ms >= first_ms:
                found = 1, event["evidence"]["reviews"], event["evidence"]["wrong"]
                counts[reason] = [a + b for a, b in zip(counts[reason], found, strict=True)]
    holds, reviews, wrong = (sum(side) for side in zip(*counts.values(), strict=True))
    surge = {
        "share_of_reviews": counts["surge"][1] / max(reviews, 1),
        "share_of_avoided": counts["surge"][2] / max(wrong, 1),
    }
    return f"With the first seed {holds} holds ended. " + _routes(
        counts["surge"][0], {"without_labels": surge}
    )


def _e6_setting(setting: dict[str, dict[str, Any]]) -> str:
    """One grid setting as text."""
    return ", ".join(f"{n} {v}" for values in setting.values() for n, v in values.items())


def render_e6_recovery(doc: dict[str, Any]) -> str:
    """
    Render E6 for the report years: arms, intervals against the references, and settings.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        One table each for the arms, every reference, every break, and the years, and a folded one
        with every setting of the grid.
    """
    m = doc["metrics"]
    report, budget = m["periods"]["report"], f"{m['budget']:.0%}"
    arms = [arm for arm in E6_ARMS if arm in report["arms"]]
    years, tuning = (
        f"{m['periods'][name]['years'][0]} to {m['periods'][name]['years'][-1]}"
        for name in ("report", "tuning")
    )
    main = [
        [
            E6_ARMS[arm],
            row["roc_auc"],
            row["recall_at_budget"],
            f"{row['false_alarm_rate']:.1%} ({row['false_alarms']:,.0f})",
            row["recall"],
            f"{row['months_below_target']['roc_auc']:.1f} / "
            f"{row['months_below_target']['recall_at_budget']:.1f}",
            f"{row['model_changes']:.1f} / {row['trainings']:.1f}",
            f"{row['threshold_resets']:.1f}",
            f"{row['labels_used']:,.0f} / {row['reviews']:,.0f}",
        ]
        for arm, row in ((arm, report["arms"][arm]) for arm in arms)
    ]
    ranking = ["ROC-AUC", f"Recall at {budget} false alarms"]
    served = ["False alarms served", "Recall served"]
    against = []
    for reference, compared in report["against"].items():
        rows = [
            [E6_ARMS[arm], *(_interval(compared[arm][v]) for v in (*E6_RANKING, *E6_SERVED))]
            for arm in arms
            if arm in compared
        ]
        against += [
            f"Difference from *{E6_ARMS[reference]}*, 95% interval over blocks of days and seeds:",
            "",
            table(["Arm", *ranking, *served], rows),
            "",
        ]
    pair = [arm for arm in ("monthly", "policy") if arm in arms]
    by_year = [
        [
            rows[0]["period"],
            f"{rows[0]['attack_share']:.0%}",
            *(row[value] for value in (*E6_RANKING, "auprc") for row in rows),
        ]
        for rows in zip(*(report["per_year"][arm] for arm in pair), strict=True)
    ]
    settings = [
        [
            E6_ARMS[arm],
            _e6_setting(row["setting"]),
            row["roc_auc"],
            row["recall_at_budget"],
            f"{row['model_changes']:.1f}",
        ]
        for arm, rows in m["sensitivity"].items()
        for row in rows
    ]
    return "\n".join(
        [
            f"{years}, mean over months and {len(m['seeds'])} seeds. Settings chosen on {tuning}: "
            f"{_e6_setting(m['settings'])}. Monthly targets: ROC-AUC "
            f"{m['targets']['roc_auc']:.3f}, recall {m['targets']['recall_at_budget']:.3f}.",
            "",
            table(
                [
                    "Arm",
                    *ranking,
                    "False alarms served: share of normal events (count)",
                    "Recall served",
                    "Months below target (ROC-AUC / recall)",
                    "Model changes / trainings",
                    "Threshold resets",
                    "Labels used / reviews",
                ],
                main,
                digits=3,
            ),
            "",
            *against,
            *_e6_break_tables(report["breaks"], arms),
            "What the reviews of the segment hold are worth when 5 of them cost as much as one "
            "wrong decision:",
            "",
            _benefit_table(report["hold"]["variants"], {"real_years": years}),
            "",
            _e6_routes(m["holds"], _year_ms(report["years"][0])),
            "",
            "Does the hold still help when a wrong decision is worth more or fewer reviews, or "
            "when reviewers are worse? Net wrong decisions avoided per 1,000 events:",
            "",
            _still_helps_table(report["hold"]["still_helps"], {"real_years": years}),
            "",
            "Per year. AUPRC depends on the attack share, so it is shown next to it:",
            "",
            table(
                ["Year", "Attack share"] + [f"{v}, {a}" for v in (*ranking, "AUPRC") for a in pair],
                by_year,
                digits=3,
            ),
            "",
            "<details><summary>Every setting of the grid</summary>",
            "",
            table(["Arm", "Setting", *ranking, "Model changes"], settings),
            "",
            "</details>",
        ]
    )


def render_e6_tradeoff(doc: dict[str, Any]) -> str:
    """
    Render what the recovery policy saves and costs against error-triggered retraining.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document of E6 with its `metrics` block.

    Returns
    -------
    markdown : str
        One table with a column per strategy.
    """
    m = doc["metrics"]
    report, budget = m["periods"]["report"], f"{m['budget']:.0%}"
    pair = ("error_triggered", "policy")
    ours, theirs = (report["arms"][arm] for arm in pair)
    against = report["against"]["error_triggered"]["policy"]
    rows = [
        ["Model changes", *(f"{row['model_changes']:.0f}" for row in (ours, theirs))],
        ["Trainings", *(f"{row['trainings']:.0f}" for row in (ours, theirs))],
        ["Labels used", *(f"{row['labels_used']:,.0f}" for row in (ours, theirs))],
        ["Attacks caught at the served threshold", *(f"{r['recall']:.1%}" for r in (ours, theirs))],
        [
            "Normal events that raised an alarm",
            *(f"{row['false_alarm_rate']:.1%}" for row in (ours, theirs)),
        ],
        ["ROC-AUC, difference", "", _interval(against["roc_auc"])],
        [
            f"Recall at {budget} false alarms, difference",
            "",
            _interval(against["recall_at_budget"]),
        ],
    ]
    for day in report["breaks"]["policy"][0]:
        runs = [[run[day] for run in report["breaks"][arm]] for arm in pair]
        wrong = [sum(r["false_alarms"] + r["missed"] for r in side) / len(side) for side in runs]
        rows.append(
            [f"Wrong decisions in the 30 days from {day}", *(f"{value:,.0f}" for value in wrong)]
        )
    years = f"{report['years'][0]} to {report['years'][-1]}"
    return table([years, "Error-triggered (default)", "Recovery policy"], rows)


def _headline_e6(doc: dict[str, Any], reference: str = "monthly") -> str:
    report = doc["metrics"]["periods"]["report"]
    against, arms = report["against"][reference]["policy"], report["arms"]
    return (
        f"Kyoto {report['years'][0]} to {report['years'][-1]}: ROC-AUC "
        f"{_interval(against['roc_auc'])}; recall at {doc['metrics']['budget']:.0%} false alarms "
        f"{_interval(against['recall_at_budget'])}; {arms['policy']['model_changes']:.0f} model "
        f"changes instead of {arms[reference]['model_changes']:.0f}"
    )


E7_KINDS = {
    "all": "All breaks",
    "remove": "Segment removed",
    "add": "Segment added",
    "shift": "Segment shifted",
}


def _percent(rate: dict[str, Any]) -> str:
    """A share with its interval."""
    if rate["value"] is None:
        return "n/a"
    return f"{rate['value']:.0%} [{rate['low']:.0%}, {rate['high']:.0%}]"


def _e7_cause(cause: dict[str, Any]) -> str:
    """How often a source named the right segment first, and its median delay."""
    text, delay = _percent(cause["right"]), cause["delay_days"]["median"]
    return text if delay is None else f"{text}, {delay:.1f} days"


def render_e7_injected_breaks(doc: dict[str, Any]) -> str:
    """
    Render E7: named causes, errors after a break, and the benefit of the segment hold.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        One table each for the reaction of the policy, the causes, the errors, the benefit of the
        hold, and its sensitivity, and the false-alarm rates.
    """
    m = doc["metrics"]
    kinds = [kind for kind in E7_KINDS if kind in m["causes"]]
    causes = []
    for kind in kinds:
        item = m["causes"][kind]
        first = item["first"]
        causes.append(
            [
                E7_KINDS[kind],
                first["right"]["n"],
                *(_e7_cause(item[name]) for name in ("without_labels", "hold", "policy", "first")),
                f"{first['wrong']} / {first['nothing_named']} ({first['harm_not_named']})",
            ]
        )
    errors = []
    for kind in kinds:
        for name, label in (
            ("before", "before the break"),
            ("policy", "after, policy"),
            ("policy_hold", "after, with hold"),
        ):
            row = m["after_break"][kind][name]
            action = row.get("first_useful_action")
            errors.append(
                [
                    E7_KINDS[kind],
                    label,
                    f"{row['false_alarms_per_day']:.1f}",
                    f"{row['missed_per_day']:.1f}",
                    f"{row['reviews_per_day']:.1f}",
                    ""
                    if action is None
                    else f"{fmt(action['median'], 1)} (in {action['acted']['value']:.0%})",
                ]
            )
    reactions = []
    for name, label in (
        ("previous", f"Earlier choice: {_e6_setting(m['previous_policy'])}"),
        ("policy", "Policy"),
        ("policy_hold", "Policy with segment hold"),
    ):
        item = m["reactions"][name]
        hidden = item["hidden_attacks"]["all"]
        reactions.append(
            [
                label,
                fmt(item["mean_days_to_useful_action"], 1),
                _percent(item["no_useful_action"]),
                _percent(hidden["no_action"]),
                _percent(hidden["no_useful_action"]),
                f"{item['quiet_actions_per_100_days']:.2f}",
            ]
        )
    titles = {"injected": "test scenarios", "real_years": "2008 to 2010"}
    alarms = m["false_alarms_per_100_days"]
    return "\n".join(
        [
            f"{sum(m['test_scenarios'].values())} test scenarios. Policy: "
            f"{_e6_setting(m['policy_setting'])}. Hold: {_e6_setting(m['hold_setting'])}.",
            "",
            f"How fast the policy acts on the {m['harmful']['all']} harmful breaks, how often it "
            f"does not act within {m['break_days']} days when attacks start to look like normal "
            f"traffic ({m['reactions']['policy']['hidden_attacks']['all']['no_action']['n']} "
            "breaks), and how often it resets the threshold or retrains on quiet days:",
            "",
            table(
                [
                    "",
                    f"Mean days to a useful action ({m['break_days']} if none)",
                    "No useful action",
                    "Hidden attacks: no action",
                    "Hidden attacks: no useful action",
                    "Resets and retrainings per 100 quiet days",
                ],
                reactions,
            ),
            "",
            f"Share of breaks whose cause was named rightly within {m['break_days']} days (95% "
            "interval), and the median delay:",
            "",
            table(
                [
                    "Break",
                    "Scenarios",
                    "Without labels",
                    "Hold started by labels",
                    "Policy, when it acts",
                    "Whichever came first",
                    "First cause wrong / none named (of these harmful)",
                ],
                causes,
            ),
            "",
            f"Per 100 days without a break ({m['quiet_days']:,.0f} days in total), "
            f"{alarms['without_labels']:.2f} causes are named without labels and "
            f"{alarms['policy']:.2f} by the policy. {alarms['holds']:.2f} holds start, of which "
            f"{alarms['useless_holds']:.2f} find too few wrong decisions to be useful.",
            "",
            f"Per day, over {m['break_days']} days:",
            "",
            table(
                [
                    "Break",
                    "",
                    "False alarms",
                    "Missed attacks",
                    "Reviews",
                    "Median days to a useful action (share of breaks)",
                ],
                errors,
            ),
            "",
            f"What the reviews are worth when {m['reviews_per_error']} of them cost as much as one "
            "wrong decision:",
            "",
            _benefit_table(m["variants"], titles),
            "",
            "Does the hold still help when a wrong decision is worth more or fewer reviews, or "
            "when reviewers are worse? Net wrong decisions avoided per 1,000 events, test "
            "scenarios / 2008 to 2010; yes only if both intervals lie above zero:",
            "",
            _still_helps_table(m["still_helps"], titles),
        ]
    )


def _headline_e7(doc: dict[str, Any]) -> str:
    m = doc["metrics"]
    right = m["causes"]["all"]["first"]["right"]
    without, with_hold = (
        fmt(m["reactions"][name]["mean_days_to_useful_action"], 1)
        for name in ("policy", "policy_hold")
    )
    return (
        f"Cause of {right['value']:.0%} of {right['n']} breaks named rightly; mean days to a "
        f"useful action on the {m['harmful']['all']} harmful ones ({m['break_days']} if none): "
        f"{with_hold} with the segment hold, {without} without"
    )


E8_ARMS = {
    "default": "Default",
    "recovery": "Recovery policy",
    "before_fix": "Default before the fix",
}
E8_HOW = {"with_hold": "with segment hold", "alone": "without hold"}


def _per_thousand(item: dict[str, float]) -> str:
    """Wrong decisions per 1,000 events with their interval."""
    return f"{item['wrong_per_1000_events']:.1f} [{item['low']:.1f}, {item['high']:.1f}]"


def _change(item: dict[str, Any]) -> str:
    """Difference per 1,000 events with its interval and verdict."""
    values = f"{item['difference']:+.1f} [{item['low']:+.1f}, {item['high']:+.1f}]"
    return f"{values}, {item['verdict']}"


def render_e8_default_strategy(doc: dict[str, Any]) -> str:
    """
    Render E8: the default strategy against the recovery policy and against itself before the fix.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        One table each for the errors after a break, the differences between the arms, their speed
        and cost, and the benefit of the segment hold with its sensitivity.
    """
    m = doc["metrics"]
    groups = {name: title for name, title in E7_KINDS.items() if name in m["after_break"]}
    errors, against = [], []
    for how, note in E8_HOW.items():
        for arm, title in E8_ARMS.items():
            items = [m["after_break"][name]["arms"][arm][how] for name in groups]
            errors.append([f"{title}, {note}", *(_per_thousand(item) for item in items)])
    for how, note in E8_HOW.items():
        for arm, title in E8_ARMS.items():
            if arm != m["default"]:
                items = [m["after_break"][name]["against"][arm][how] for name in groups]
                label = f"Default minus {title[0].lower()}{title[1:]}, both {note}"
                against.append([label, *(_change(item) for item in items)])
    holds = [m["after_break"][name]["hold_alone"] for name in groups]
    against.append(["Default with minus without segment hold", *(_change(item) for item in holds)])
    speed = []
    for arm, title in E8_ARMS.items():
        cost = m["costs"][arm]
        alone, held = (m["reactions"][arm][how] for how in ("alone", "with_hold"))
        missing = [f"{item['no_useful_action']['value']:.0%}" for item in (held, alone)]
        speed.append(
            [
                title,
                f"{fmt(held['mean_days_to_useful_action'], 1)} / "
                f"{fmt(alone['mean_days_to_useful_action'], 1)}",
                " / ".join(missing),
                f"{alone['quiet_actions_per_100_days']:.2f}",
                f"{cost['trainings']:.2f} / {cost['model_changes']:.2f}",
                f"{cost['labels_used']:,.0f}",
            ]
        )
    causes = m["causes"]
    harmful = m["reactions"][m["default"]]["alone"]["harmful_breaks"]
    columns = [f"{title} ({m['after_break'][name]['scenarios']})" for name, title in groups.items()]
    titles = {"injected": "test scenarios"}
    return "\n".join(
        [
            f"{sum(m['test_scenarios'].values())} scenarios with unused seeds. Wrong decisions "
            f"(false alarms and missed attacks) per 1,000 events in the {m['break_days']} days "
            "after the break, with a 95% interval over scenarios:",
            "",
            table(["", *columns], errors),
            "",
            "Differences on the same scenarios, per 1,000 events:",
            "",
            table(["", *columns], against),
            "",
            f"Speed on the {harmful} harmful breaks and cost per scenario of "
            f"{m['events_per_scenario']:,.0f} events:",
            "",
            table(
                [
                    "",
                    f"Mean days to a useful action ({m['break_days']} if none), with / without "
                    "hold",
                    "No useful action, with / without hold",
                    "Resets and retrainings per 100 quiet days",
                    "Trainings / model changes",
                    "Labels used",
                ],
                speed,
            ),
            "",
            f"The default names the changed segment first in {_percent(causes['first'])} of the "
            f"breaks: {_percent(causes['without_labels'])} without labels and "
            f"{_percent(causes['with_labels'])} by a labelled hold or at a retraining.",
            "",
            "What the reviews beside the default are worth when 5 of them cost as much as one "
            "wrong decision:",
            "",
            _benefit_table(m["variants"], titles),
            "",
            _routes(None, m["routes"]),
            "",
            "Does the hold still help when a wrong decision is worth more or fewer reviews, or "
            "when reviewers are worse? Net wrong decisions avoided per 1,000 events:",
            "",
            _still_helps_table(m["still_helps"], titles),
        ]
    )


def _headline_e8(doc: dict[str, Any]) -> str:
    m = doc["metrics"]
    every = m["after_break"]["all"]
    ours = every["arms"][m["default"]]["with_hold"]
    days = fmt(m["reactions"][m["default"]]["with_hold"]["mean_days_to_useful_action"], 1)
    return (
        f"{every['scenarios']} injected breaks with unused seeds: {_per_thousand(ours)} wrong "
        f"decisions per 1,000 events in the {m['break_days']} days after a break; compared with no "
        f"hold {_change(every['hold_alone'])}; compared with the recovery policy "
        f"{_change(every['against']['recovery']['with_hold'])}; {days} days to a useful action on "
        f"harmful breaks ({m['break_days']} if none)"
    )


def render_e8_diagnostic(doc: dict[str, Any]) -> str:
    """
    Render the replay of the seen years with the fixed strategies, marked as a diagnostic.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        One table for the arms, one for the differences, one per break, and one for the hold.
    """
    m = doc["metrics"]
    years, budget = f"{m['years'][0]} to {m['years'][-1]}", f"{m['budget']:.0%}"
    arms = [arm for arm in E6_ARMS if arm in m["arms"]]
    rows = [
        [
            E6_ARMS[arm],
            row["roc_auc"],
            row["recall_at_budget"],
            f"{row['false_alarm_rate']:.1%} ({row['false_alarms']:,.0f})",
            row["recall"],
            f"{row['model_changes']:.1f} / {row['trainings']:.1f}",
            f"{row['labels_used']:,.0f} / {row['reviews']:,.0f}",
        ]
        for arm, row in ((arm, m["arms"][arm]) for arm in arms)
    ]
    ranking = ["ROC-AUC", f"Recall at {budget} false alarms"]
    against = [
        [
            f"Error-triggered minus {E6_ARMS[reference].lower()}",
            *(_interval(compared[value]) for value in (*E6_RANKING, *E6_SERVED)),
        ]
        for reference, compared in m["against"].items()
    ]
    return "\n".join(
        [
            f"**Diagnostic, not a test.** {years} had been seen, and August 2014 suggested the "
            f"changes that are replayed here. Mean over months and {len(m['seeds'])} seeds:",
            "",
            table(
                [
                    "Arm",
                    *ranking,
                    "False alarms served: share of normal events (count)",
                    "Recall served",
                    "Model changes / trainings",
                    "Labels used / reviews",
                ],
                rows,
                digits=3,
            ),
            "",
            table(["", *ranking, "False alarms served", "Recall served"], against),
            "",
            *_e6_break_tables(m["breaks"], arms),
            "The segment hold beside error-triggered retraining:",
            "",
            _benefit_table(m["hold"]["variants"], {"real_years": years}),
            "",
            _routes(None, m["routes"]),
        ]
    )


E9_ARMS = {
    "classifier_alone": "Classifier alone",
    "nearest_same_time": "Same reviews nearest the threshold, same time",
    "nearest_evenly": "Same reviews nearest the threshold, spread evenly",
    "detector": "With detector",
}
E9_DETECTORS = {
    "both_parts": "Both parts (chosen)",
    "combination": "Unusual combination only",
    "extreme": "Extreme values only",
    "isolation_forest": "Isolation forest",
}
E9_CRITERIA = {
    "finds_more": "finds more than both kinds of reviews nearest the threshold",
    "not_one_attack": "still does without the attack that helps it most",
    "worth_the_reviews": "its reviews are worth their cost",
}


def _points(item: dict[str, Any]) -> str:
    """Difference of two shares in percentage points with its interval."""
    low, high = 100 * item["low"], 100 * item["high"]
    return f"{100 * item['difference']:+.1f} [{low:+.1f}, {high:+.1f}]"


def _e9_reviews(m: dict[str, Any]) -> str:
    """What the reviews of every arm hit and what they are worth."""
    rows = []
    for arm, title in E9_ARMS.items():
        if arm == "classifier_alone":
            continue
        one, worth = m["test"]["arms"][arm], m["test"]["benefit"][arm]
        hits = [
            f"{one['reviewed'][name]:,.0f}" for name in ("attacks", "attempted", "other_normal")
        ]
        rows.append(
            [
                title,
                f"{one['reviews']:,.0f} ({one['review_share']:.2%})",
                " / ".join(hits),
                f"{worth['net_per_1000_events']:+.2f} [{worth['low']:+.2f}, {worth['high']:+.2f}]",
                f"{one['quiet_review_share']:.2%}",
            ]
        )
    return table(
        [
            "",
            "Reviews (share of events)",
            "Attacks / attempted / other normal among them",
            "Net missed attacks avoided per 1,000 events",
            "Share of events reviewed while no attack runs",
        ],
        rows,
    )


def render_e9_unknown_attacks(doc: dict[str, Any]) -> str:
    """
    Render E9: unknown attacks found by the classifier, the detector, and other reviews.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        Tables for the share found per attack, the reviews, the time to the first find, the
        sensitivity, and the choice of the detector, and one line per criterion.
    """
    m = doc["metrics"]
    test, budgets = m["test"], m["budgets"]
    arms = test["arms"]
    days = " and ".join(day.capitalize() for day in m["days"]["test"])
    found, first = [], []
    for family, item in m["families"].items():
        each = [arms[arm]["families"][family] for arm in E9_ARMS]
        found.append([f"{family} ({item['events']:,})", *(f"{one['found']:.0%}" for one in each)])
        first.append([family, *(fmt(one["first_find_minutes"], 1) for one in each)])
    means = [arms[arm]["mean_share_found"] for arm in E9_ARMS]
    found.append(["**Mean over the attacks**", *(f"**{mean:.0%}**" for mean in means)])
    against = [
        [
            f"Detector minus {E9_ARMS[arm][0].lower()}{E9_ARMS[arm][1:]}",
            _points(item),
            f"{100 * item['without_one_family']['difference']:+.1f} "
            f"(without {item['without_one_family']['family']})",
        ]
        for arm, item in test["against"].items()
    ]
    variants = [
        [
            E9_DETECTORS[row["detector"]],
            f"{row['classifier_budget']:.1%}",
            f"{row['detector_budget']:.2%}",
            f"{row['cap']:.0%}",
            *(f"{row['mean_share_found'][arm]:.0%}" for arm in E9_ARMS),
            f"{row['review_share']:.2%}",
        ]
        for row in m["sensitivity"]
    ]
    choice = m["choice"]["detectors"]
    tuned = list(next(iter(choice.values()))["families"])
    chosen = [
        [
            title,
            f"{choice[name]['mean']:.0%}",
            *(f"{choice[name]['families'][family]:.0%}" for family in tuned),
            f"{choice[name]['normal_flagged']:.2%}",
            f"{m['flagged'][name]['mean']:.0%}",
        ]
        for name, title in E9_DETECTORS.items()
    ]
    verdicts = [
        f"- {text}: {'yes' if m['criteria'][name] else '**no**'}"
        for name, text in E9_CRITERIA.items()
    ]
    alone, both = (m["latency"][name] for name in ("classifier_alone", "detector"))
    return "\n".join(
        [
            f"**{days} had been seen before the detector existed**; it was developed without "
            f"them. {m['events']:,} events with {len(m['families'])} attacks of families that the "
            f"classifier has never seen, mean over {len(m['seeds']['test'])} seeds. The classifier "
            f"may flag {budgets['classifier']:.1%} of normal events, the detector "
            f"{budgets['detector']:.1%}, and at most {budgets['cap']:.0%} of a day goes to review. "
            "Share of the events of each attack that raise an alarm or go to review:",
            "",
            table(["Attack (events)", *E9_ARMS.values()], found),
            "",
            "Difference of the means in percentage points with a 95% interval over blocks of time "
            "and seeds, and what is left of it without one attack:",
            "",
            table(["", "Difference", "Smallest without one attack"], against),
            "",
            "What the reviews hit, and what they are worth when "
            "5 of them cost as much as one missed attack:",
            "",
            _e9_reviews(m),
            "",
            f"The classifier raises an alarm on {test['false_alarm_rate']:.2%} of the normal "
            "events of these days.",
            "",
            "The detector",
            "",
            *verdicts,
            "",
            "Minutes from the first event of an attack to the first one that is found:",
            "",
            table(["Attack", *E9_ARMS.values()], first),
            "",
            "Mean share found with other settings; each row changes one of them:",
            "",
            table(
                [
                    "Detector",
                    "Classifier may flag",
                    "Detector may flag",
                    "Cap",
                    *E9_ARMS.values(),
                    "Events reviewed",
                ],
                variants,
            ),
            "",
            "Choice of the detector on Tuesday and Wednesday, each unknown to models trained on "
            f"the other days: share of the attack events flagged at {m['choice']['budget']:.1%} "
            "of normal events. The last column has the same for the test days and had no part in "
            "the choice:",
            "",
            table(["Detector", "Mean", *tuned, "Normal events flagged", f"Mean on {days}"], chosen),
            "",
            f"Scoring {m['latency']['events']} events on one thread takes {alone['p50_ms']:.1f} ms "
            f"(p99 {alone['p99_ms']:.1f} ms) with the classifier alone and {both['p50_ms']:.1f} ms "
            f"(p99 {both['p99_ms']:.1f} ms) with the detector.",
        ]
    )


def _headline_e9(doc: dict[str, Any]) -> str:
    m = doc["metrics"]
    arms, against = m["test"]["arms"], m["test"]["against"]
    alone, ours = (arms[arm]["mean_share_found"] for arm in ("classifier_alone", "detector"))
    met = "all criteria met" if m["criteria"]["helps"] else "not every criterion met"
    return (
        f"{len(m['families'])} attacks on days that had been seen before: {ours:.0%} of their "
        f"events found on average, classifier alone {alone:.0%}; compared with the same reviews "
        f"nearest the threshold {_points(against['nearest_same_time'])} points at the same time "
        f"and {_points(against['nearest_evenly'])} spread evenly; {met}"
    )


E10_WAYS = {
    "alone": "Every event alone",
    "same_score": "Same score",
    "addresses": "Same addresses",
    "sizes": "Same sizes",
    "sizes_and_addresses": "Sizes and addresses",
}
E10_VARIANTS = {
    "range_factor": "a range spans a factor of {}",
    "pause_minutes": "a pause of {} minutes ends a group",
    "ask_again_at": "asks again at {} times the size",
}


def _spread(item: dict[str, float], form: str = ",.0f") -> str:
    """Value with its interval."""
    return f"{item['value']:{form}} [{item['low']:{form}}, {item['high']:{form}}]"


def _e10_limit(row: dict[str, Any]) -> str:
    """Name of a limit on reviews."""
    if row["kind"] == "classifier":
        return "Classifier alone"
    if row["kind"] == "events":
        return f"{row['value']:.0%} of the events, each alone"
    return f"One question per {1 / row['value']:,.0f} events"


def _e10_review_limit(m: dict[str, Any]) -> str:
    """Widths of the band below the threshold, each next to as many reviews spread evenly."""
    events = sum(m["events"].values())
    named = {
        "band": "Up to the score that {:.1%} of normal events reach",
        "evenly": "As many reviews, nearest the threshold and spread evenly",
        "newest": "The highest {:.0%} of the last ten minutes",
    }
    return table(
        [
            "Events that go to review, each alone",
            "Share of events",
            "Attacks among them",
            "Net missed attacks avoided per 1,000 events",
            "Mean share of an unknown attack found",
        ],
        [
            [
                named[row["kind"]].format(row["value"]),
                f"{row['decided'] / events:.2%}",
                f"{row['gain'] / max(row['decided'], 1):.0%}",
                _spread(row["net_per_1000_events"], "+.2f"),
                f"{row['mean_share_found']:.0%}",
            ]
            for row in m["review_limit"]
        ],
    )


def render_e10_review_groups(doc: dict[str, Any]) -> str:
    """
    Render E10: ways to group events in review, limits on questions, and their sensitivity.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        Tables for the ways, the limits, the attacks, other reviewers and values, and the band
        below the threshold, and one line per condition.
    """
    m = doc["metrics"]
    days = [day.capitalize() for day in m["days"]]
    ways = [
        [
            E10_WAYS[name] + (" (in use)" if name == m["in_use"] else ""),
            *(_spread(way["questions"][day]) for day in m["days"]),
            f"{way['events_per_question']:,.1f}",
            _spread(way["wrong"], ".2%"),
            f"{way['missed']:,.0f}",
        ]
        for name, way in m["ways"].items()
    ]
    limits = [
        [
            _e10_limit(row),
            " / ".join(f"{row['questions'][day]['value']:,.0f}" for day in m["days"]),
            f"{row['decided']:,.0f}",
            f"{row['mean_share_found']:.0%}",
            _points(row["against_events"]) if "against_events" in row else "",
            _spread(row["net_per_1000_events"], "+.2f"),
            f"{row['wrong']['value']:.2%}",
        ]
        for row in m["limits"]
    ]
    main = next(row for row in m["limits"] if row["value"] == m["rule"]["per_event"])
    alone, before = m["limits"][:2]
    families = [
        [f"{name} ({n:,})", *(f"{row['families'][name]:.0%}" for row in (alone, before, main))]
        for name, n in m["families"].items()
    ]
    wrong, reviewers = m["sensitivity"]["wrong_answers"], m["sensitivity"]["reviewers"]
    other = [
        [
            _e10_limit(row),
            f"{row['mean_share_found']:.0%} / {reviewers[kind]['mean_share_found']:.0%}",
            f"{row['wrong']['value']:.2%} / {reviewers[kind]['wrong']['value']:.2%}",
        ]
        for kind, row in (("events", before), ("questions", main))
    ]
    values = [["In use", m["ways"][m["chosen"]]]]
    for row in m["sensitivity"]["variants"]:
        text = E10_VARIANTS[row["setting"]].format(row["value"])
        values.append(["never asks again" if row["value"] is None else text, row])
    answers = {True: "yes", False: "**no**"}
    return "\n".join(
        [
            f"**Tuning days, not a test.** {sum(m['events'].values()):,} events of {days[0]} to "
            f"{days[-1]}, each day reviewed by models of the other two, mean over "
            f"{len(m['seeds'])} seeds. {sum(m['in_review'].values()):,.0f} events lie just below "
            "the threshold. Reviewers are right about the event that asks. Questions per day "
            "without a limit, with a 95% interval over blocks of time and seeds, and what a "
            "shared answer spoils:",
            "",
            table(
                [
                    "Near-identical events have in common",
                    *days,
                    "Events per question",
                    "Decided wrongly",
                    "Attacks answered as normal",
                ],
                ways,
            ),
            "",
            f"Chosen: {E10_WAYS[m['chosen']].lower()}, with the fewest questions among the ways "
            f"that decide at most {m['most_wrong']:.1%} of these events wrongly.",
            "",
            "What a limit on the work of a day leaves. With a limit in questions a day begins with "
            f"room for {m['rule']['at_start']}, and its events bring more:",
            "",
            table(
                [
                    "Limit",
                    f"Answers a day ({' / '.join(days)})",
                    "Events decided",
                    "Mean share of an unknown attack found",
                    "Difference to the limit in events (points)",
                    "Net missed attacks avoided per 1,000 events",
                    "Decided wrongly",
                ],
                limits,
            ),
            "",
            f"{_e10_limit(main)}, compared with the limit in events:",
            "",
            f"- needs fewer answers on every day: {answers[m['criteria']['fewer_answers']]}",
            f"- finds no less of the unknown attacks: {answers[m['criteria']['finds_no_less']]}",
            "",
            table(["Attack (events)", *(_e10_limit(r) for r in (alone, before, main))], families),
            "",
            f"Reviewers who are always right / wrong {wrong:.0%} of the time:",
            "",
            table(["Limit", "Mean share found", "Decided wrongly"], other),
            "",
            "Other values of the rule, one at a time and without a limit:",
            "",
            table(
                ["Rule", "Questions on all days", "Decided wrongly"],
                [
                    [
                        name[0].upper() + name[1:],
                        f"{row['questions_of_all_days']['value']:,.0f}",
                        f"{row['wrong']['value']:.2%}",
                    ]
                    for name, row in values
                ],
            ),
            "",
            f"Which events near the threshold go to review, when at most {before['value']:.0%} of "
            "a day do:",
            "",
            _e10_review_limit(m),
        ]
    )


def _headline_e10(doc: dict[str, Any]) -> str:
    m = doc["metrics"]
    before = m["limits"][1]
    main = next(row for row in m["limits"] if row["value"] == m["rule"]["per_event"])
    days = len(m["days"])
    ours, theirs = (row["questions_of_all_days"]["value"] / days for row in (main, before))
    return (
        f"tuning days, not a test: {ours:,.0f} answers a day instead of {theirs:,.0f}, "
        f"{main['wrong']['value']:.2%} of the events decided wrongly; share of an unknown attack "
        f"found {main['mean_share_found']:.0%} instead of {before['mean_share_found']:.0%}"
    )


E11_QUESTIONS = {
    "keeps_the_model_good": "1. Does retraining on labelled errors keep the model good?",
    "hold_is_worth_it": "2. Is the segment hold worth its reviews?",
    "near_threshold_is_worth_it": "3. Are reviews just below the threshold worth theirs?",
    "shared_answers_hold": "4. Does one answer for near-identical edits hold?",
}


def _bounds(item: dict[str, Any], digits: int = 4) -> str:
    """A difference with its interval."""
    form = f"+.{digits}f"
    return f"{item['difference']:{form}} [{item['low']:{form}}, {item['high']:{form}}]"


def _net(item: dict[str, Any]) -> str:
    """Net benefit of reviews with its interval, and how many there were."""
    found = item["review_yield"]
    share = "" if found is None else f", {found:.0%} of the reviews found a wrong decision"
    return (
        f"{item['net_per_1000_events']:+.2f} [{item['low']:+.2f}, {item['high']:+.2f}] wrong "
        f"decisions avoided per 1,000 edits, net of the reviews{share}"
    )


def _e11_answers(m: dict[str, Any]) -> str:
    """The four questions of the protocol with their verdicts and the numbers behind them."""
    main, against = m["answers"]["keeps_the_model_good"], m["against"]["people"]
    ranked = {
        name: ", ".join(
            f"{title} {_bounds(against[name][value])}"
            for value, title in (("roc_auc", "ROC-AUC"), ("recall_at_budget", "recall"))
        )
        for name in ("monthly", "static")
    }
    held = m["hold"]["variants"][str(m["hold_cap"])]["edits"]
    shared = m["shared_answers"]
    numbers = {
        "keeps_the_model_good": (
            f"Against every month: {ranked['monthly']}. Against never: {ranked['static']}"
        ),
        "hold_is_worth_it": _net(held),
        "near_threshold_is_worth_it": _net(m["near_threshold"]),
        "shared_answers_hold": (
            f"{shared['share_wrong']:.2%} of {shared['decided']:,.0f} edits decided wrongly, with "
            f"{shared['questions']:,.0f} answers"
        ),
    }
    rows = [
        [title, main["verdict"] if name == "keeps_the_model_good" else m["answers"][name]]
        + [numbers[name]]
        for name, title in E11_QUESTIONS.items()
    ]
    return table(["Question", "Answer", "Numbers"], rows)


def _e11_arms(arms: dict[str, dict[str, Any]], budget: str) -> str:
    """Every strategy with its monthly means."""
    rows = [
        [
            E6_ARMS[arm],
            row["roc_auc"],
            row["recall_at_budget"],
            f"{row['false_alarm_rate']:.2%}",
            f"{row['recall']:.1%}",
            f"{row['model_changes']:.1f} / {row['trainings']:.1f}",
            f"{row['labels_used']:,.0f} / {row['reviews']:,.0f}",
        ]
        for arm, row in arms.items()
    ]
    headers = [
        "Strategy",
        "ROC-AUC",
        f"Recall at {budget} false alarms",
        "Normal edits with an alarm",
        "Bad edits caught",
        "Model changes / trainings",
        "Labels used / reviews",
    ]
    return table(headers, rows, digits=3)


def render_e11_edits(doc: dict[str, Any]) -> str:
    """
    Render the replay of edits of a Wikipedia, as a rehearsal or as the test.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        The questions with their answers, then a table each for the strategies, their differences,
        the years, the reviews, and the traffic types.
    """
    m = doc["metrics"]
    budget, report, enough = f"{m['budget']:.0%}", m["report"], m["enough"]
    trial, months = enough["bad_in_a_trial"], enough["months"]
    edits, people, bots = (sum(one[n] for one in months) for n in ("edits", "people", "bots"))
    title = (
        "**Rehearsal, not a result.** It tries the evaluation on years that are not the test."
        if m["stage"] == "rehearsal"
        else "**Test on years that nobody had looked at, run once.**"
    )
    ours = m["against"]["people"]
    differences = [
        [
            f"Error-triggered minus {E6_ARMS[other][0].lower()}{E6_ARMS[other][1:]}",
            *(_interval(compared[value]) for value in (*E6_RANKING, *E6_SERVED)),
        ]
        for other, compared in ours.items()
    ]
    shown = [arm for arm in E6_ARMS if arm in m["per_year"] and not arm.endswith("_hold")]
    years = [row["period"] for row in m["per_year"][shown[0]]]
    per_year = [
        [E6_ARMS[arm], *(row["roc_auc"] for row in m["per_year"][arm])]
        + [row["recall_at_budget"] for row in m["per_year"][arm]]
        for arm in shown
    ]
    kinds = [
        [name, f"{item['share']:.1%}", f"{item['bad']:.1%}"]
        for name, item in sorted(m["segments"].items(), key=lambda one: -one[1]["share"])
    ]
    left = "; ".join(f"{reason}: {n:,}" for reason, n in report["left_out"].items() if n)
    period = years[0] if len(years) == 1 else f"{years[0]} to {years[-1]}"
    parts = [
        f"{title} {edits:,} edits from {m['period']['first']} until before {m['period']['end']}, "
        f"mean over {len(m['seeds'])} seeds. People reverted {people:,} of them "
        f"({people / edits:.1%}), and bots {bots:,}. In {trial['days']} days there were at least "
        f"{trial['fewest']:,} bad edits, and a trial of a new model needs {trial['needed']}.",
        "",
        _e11_answers(m),
        "",
        "Every strategy, measured on the edits that people reverted, as means over months:",
        "",
        _e11_arms(m["arms"]["people"], budget),
        "",
        table(
            [
                "",
                "ROC-AUC",
                f"Recall at {budget} false alarms",
                "False alarms served",
                "Recall served",
            ],
            differences,
        ),
        "",
        table(
            ["", *(f"ROC-AUC {year}" for year in years), *(f"Recall {year}" for year in years)],
            per_year,
            digits=3,
        ),
        "",
        "The segment hold beside retraining on labelled errors:",
        "",
        _benefit_table(m["hold"]["variants"], {"edits": period}),
        "",
        "Is the net benefit clearly above zero with other reviewers and other prices?",
        "",
        _still_helps_table(m["hold"]["still_helps"], {"edits": period}),
        "",
        table(["Traffic type", "Share of the edits", "Bad"], kinds),
        "",
        f"Left out of {report['revisions']:,} revisions since {m['period']['history']}: {left}.",
    ]
    if "bots" in m["arms"]:
        parts += [
            "",
            "The same strategies, measured on the edits that bots reverted:",
            "",
            _e11_arms(m["arms"]["bots"], budget),
        ]
    return "\n".join(parts)


def render_e11_revert_risk(doc: dict[str, Any]) -> str:
    """
    Render the comparison with Wikimedia's own model on the same edits.

    Parameters
    ----------
    doc : dict[str, Any]
        Results document (`results/<name>.json`) with its `metrics` block.

    Returns
    -------
    markdown : str
        One row for all months and one for the newest ones.
    """
    m, rows = doc["metrics"], []
    for name in ("all", "newest"):
        part = m[name]
        title = "All" if name == "all" else "Newest"
        for value, label in (("roc_auc", "ROC-AUC"), ("recall_at_budget", "recall")):
            rows.append(
                [
                    f"{title} {part['months']} months, {label}",
                    part["driftguard"][value],
                    part["revert_risk"][value],
                    _bounds(part["difference"][value], 3),
                ]
            )
    return "\n".join(
        [
            f"The same {m['all']['edits']:,} edits for both models, {m['all']['bad']:,} of them "
            f"reverted by people; {m['without_a_score']:,} more had no score. Wikimedia's model "
            "reads what an edit changed, and it knows what the author has done until today.",
            "",
            table(["", "DriftGuard", "Wikimedia's model", "Difference"], rows, digits=3),
        ]
    )


RENDERERS: dict[str, tuple[str, Renderer | None]] = {
    "e1_model_quality": ("make eval-e1", render_e1_model_quality),
    "e2_drift_detection": ("make benchmark-drift", render_e2_drift_detection),
    "e5_gate": ("make eval-e5", render_e5_gate),
    "e3_load": ("make loadtest", render_e3_load),
    "onnx_latency": ("make benchmark-onnx", render_onnx_latency),
    "e4_adaptation": ("make eval-e4", render_e4_adaptation),
    "e3b_k8s_autoscaling": ("make loadtest-k8s", render_e3b),
    "e6_recovery": ("make eval-e6", render_e6_recovery),
    "e6_tradeoff": ("make eval-e6", render_e6_tradeoff),
    "e7_injected_breaks": ("make eval-e7", render_e7_injected_breaks),
    "e8_default_strategy": ("make eval-e8", render_e8_default_strategy),
    "e8_diagnostic": ("make eval-e8-diagnostic", render_e8_diagnostic),
    "e9_unknown_attacks": ("make eval-e9", render_e9_unknown_attacks),
    "e10_review_groups": ("make eval-e10", render_e10_review_groups),
    "e11_rehearsal": ("make eval-e11-rehearsal", render_e11_edits),
    "e11_revert_risk_rehearsal": ("make eval-e11-rehearsal", render_e11_revert_risk),
    "e11_wikipedia": ("make eval-e11", render_e11_edits),
    "e11_revert_risk": ("make eval-e11", render_e11_revert_risk),
}


# blocks that show part of another results file
SOURCES = {"e6_tradeoff": "e6_recovery"}


# each headline row: (guarantee, results name, make target, extractor returning the value text)
def _headline_features(doc: dict[str, Any]) -> str:
    """Effect of the stream-computed behavioral features on time-ordered PR-AUC and recall."""
    stream = doc["metrics"].get("ablations", {}).get("stream_features")
    if not stream:
        return "ablation not part of this E1 run"
    base, plus = stream["cicflowmeter_only"]["test"], stream["cicflowmeter_plus_behavioral"]["test"]
    return (
        f"time-ordered PR-AUC {fmt(base['pr_auc'])} -> {fmt(plus['pr_auc'])}; "
        f"recall at the stored threshold {fmt(base['recall'])} -> {fmt(plus['recall'])}"
    )


HEADLINE_ROWS: list[tuple[str, str, str, Callable[[dict[str, Any]], str]]] = [
    (
        "Sustained ingestion and p99 latency, with and without retraining",
        "e3_load",
        "make loadtest",
        _headline_e3,
    ),
    (
        "Detection delay and false-alarm rate on injected shifts",
        "e2_drift_detection",
        "make benchmark-drift",
        _headline_e2,
    ),
    (
        "PR-AUC recovery through gated retraining versus a static model",
        "e4_adaptation",
        "make eval-e4",
        _headline_e4,
    ),
    (
        "Default retraining strategy with segment hold on unused injected breaks",
        "e8_default_strategy",
        "make eval-e8",
        _headline_e8,
    ),
    (
        "Unknown attacks found with a detector that learned normal traffic only",
        "e9_unknown_attacks",
        "make eval-e9",
        _headline_e9,
    ),
    (
        "Work of reviewers with one answer per group of near-identical events",
        "e10_review_groups",
        "make eval-e10",
        _headline_e10,
    ),
    (
        "Recovery policy versus monthly retraining",
        "e6_recovery",
        "make eval-e6",
        _headline_e6,
    ),
    (
        "Recovery policy versus error-triggered retraining",
        "e6_recovery",
        "make eval-e6",
        partial(_headline_e6, reference="error_triggered"),
    ),
    (
        "Named cause of a break and time to a useful action, injected breaks",
        "e7_injected_breaks",
        "make eval-e7",
        _headline_e7,
    ),
    (
        "Precision and recall at target recall, time-ordered",
        "e1_model_quality",
        "make eval-e1",
        _headline_e1,
    ),
    (
        "Effect of stream-computed behavioral features",
        "e1_model_quality",
        "make eval-e1",
        _headline_features,
    ),
    (
        "No model serves without passing the gate; promote, decline, rollback",
        "e5_gate",
        "make eval-e5",
        _headline_e5,
    ),
    (
        "Consumers scale on Kafka lag without duplicate or lost predictions",
        "e3b_k8s_autoscaling",
        "make loadtest-k8s",
        _headline_e3b,
    ),
]


def render_headline(results_dir: Path) -> str:
    """
    Render the headline section, one row per guarantee whose results file exists.

    Parameters
    ----------
    results_dir : Path
        Directory with results JSON files.

    Returns
    -------
    markdown : str
        Heading and table of guarantee, measured result, and evidence path; empty when no
        headline results file exists.
    """
    rows = []
    for claim, name, _make_target, extractor in HEADLINE_ROWS:
        doc = load_results(name, results_dir)
        if doc is not None:
            rows.append([claim, extractor(doc), f"`results/{name}.json`"])
    if not rows:
        return ""
    return "## Headline results\n\n" + table(["Guarantee", "Measured result", "Evidence"], rows)


# ============= README =============


# the hold may send this share of a day's events to review, as configs/segment_hold.yaml says
CAP = "0.05"


def _yields(variants: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    """Share of the reviews that found a wrong decision: of the hold, and nearest the threshold."""
    found = []
    for name in (CAP, "nearest_threshold"):
        (values,) = variants[name].values()
        found.append(f"{values['review_yield']:.0%}")
    return found


def _e10_pair(m: dict[str, Any]) -> list[dict[str, Any]]:
    """The limit in events and the limit in questions that is in use."""
    main = next(row for row in m["limits"] if row["value"] == m["rule"]["per_event"])
    return [m["limits"][1], main]


def _bare(comparison: dict[str, Any]) -> str:
    """Difference with its interval."""
    return f"{comparison['difference']:+.4f} [{comparison['low']:+.4f}, {comparison['high']:+.4f}]"


def _per_day(m: dict[str, Any], row: dict[str, Any]) -> str:
    """Answers that a limit of E10 costs on an average day."""
    return f"{row['questions_of_all_days']['value'] / len(m['days']):,.0f}"


def render_summary(docs: dict[str, dict[str, Any]]) -> str:
    """The main results in one table, one question per row."""
    e6, e7, e8, e10, e9 = (docs[name]["metrics"] for name in README_BLOCKS["summary"][0])
    report, budget = e6["periods"]["report"], f"{e6['budget']:.0%}"
    names = ("error_triggered", "static", "monthly")
    ours, frozen, monthly = (report["arms"][arm] for arm in names)
    hold, nearest = _yields(report["hold"]["variants"])
    events = report["hold"]["variants"][CAP]["real_years"]["events"]
    every = e8["after_break"]["all"]
    default, other = every["arms"][e8["default"]], e8["causes"]["first"]
    before, main = _e10_pair(e10)
    right, arms = e7["causes"]["all"]["first"]["right"], e9["test"]["arms"]
    detector, same = (arms[a]["mean_share_found"] for a in ("detector", "nearest_same_time"))
    gap = _points(e9["test"]["against"]["nearest_same_time"])
    years = f"{report['years'][0]} to {report['years'][-1]}"
    rows = [
        [
            "Does retraining on labelled errors keep the model useful?",
            f"Mean monthly ROC-AUC **{ours['roc_auc']:.3f}**, never retrained "
            f"**{frozen['roc_auc']:.3f}**, retrained every month {monthly['roc_auc']:.3f}. Recall "
            f"at {budget} false alarms **{ours['recall_at_budget']:.3f}**, "
            f"**{frozen['recall_at_budget']:.3f}**, and {monthly['recall_at_budget']:.3f}",
            f"E6: Kyoto {years}, {events / 1e6:.1f} million events, {len(e6['seeds'])} seeds",
        ],
        [
            "Do the reviews find real errors?",
            f"**{hold}** of the reviews that the segment hold asked for found a wrong decision, "
            f"**{nearest}** of as many reviews nearest the threshold",
            "E6: same events, recovery policy",
        ],
        [
            "Does it name the cause of a break?",
            f"The right traffic type in **{right['value']:.0%}** "
            f"[{right['low']:.0%}, {right['high']:.0%}] of {right['n']} injected breaks; with the "
            f"default strategy in {other['value']:.0%} [{other['low']:.0%}, {other['high']:.0%}] "
            f"of {other['n']} others",
            "E7: recovery policy; E8: default strategy",
        ],
        [
            "How does the default strategy do on breaks that no earlier run had used?",
            f"{default['with_hold']['wrong_per_1000_events']:.1f} wrong decisions per 1,000 events "
            f"in the {e8['break_days']} days after a break, "
            f"{default['alone']['wrong_per_1000_events']:.1f} without the segment hold "
            f"({_change(every['hold_alone']).rsplit(',', 1)[0]})",
            f"E8: {every['scenarios']} injected breaks with unused seeds",
        ],
        [
            "What does one answer for similar events save?",
            f"{_per_day(e10, main)} answers a day instead of {_per_day(e10, before)}, with "
            f"{main['wrong']['value']:.2%} of the events decided wrongly",
            "E10: CICIDS2017, Monday to Wednesday, the days on which the rule was made",
        ],
        [
            "Does a detector find more of the unknown attacks?",
            f"Not clearly: {detector:.0%} of their events, as many reviews nearest the threshold "
            f"{same:.0%} ({gap} points). It is switched off",
            "E9: CICIDS2017, Thursday and Friday",
        ],
    ]
    return table(["Question", "Result", "Experiment and data"], rows)


def render_strategies(docs: dict[str, dict[str, Any]]) -> str:
    """What each way to maintain the model achieves, and how the years differ."""
    e6, later = (docs[name]["metrics"] for name in README_BLOCKS["strategies"][0])
    report, budget = e6["periods"]["report"], f"{e6['budget']:.0%}"
    names = {
        "static": "Never retrained",
        "monthly": "Every month, always deployed",
        "error_triggered": "On labelled errors",
        "policy": "Recovery policy",
    }

    def row(name: str, arm: dict[str, float]) -> list[str]:
        return [
            name,
            f"{arm['roc_auc']:.3f}",
            f"{arm['recall_at_budget']:.3f}",
            f"{arm['false_alarm_rate']:.1%}",
            f"{arm['recall']:.1%}",
            f"{arm['model_changes']:.0f}",
        ]

    rows = [row(name, report["arms"][arm]) for arm, name in names.items()]
    fixed = row("On labelled errors, after the fix", later["arms"]["error_triggered"])
    pair = ("static", "error_triggered")
    per_year = [
        [names[arm], *(f"{year['roc_auc']:.3f}" for year in report["per_year"][arm])]
        for arm in pair
    ]
    monthly = report["against"]["monthly"]["error_triggered"]
    months = len(report["per_month"]["static"])
    return "\n".join(
        [
            table(
                [
                    "Retraining",
                    "ROC-AUC",
                    f"Recall at {budget} false alarms",
                    "Normal events with an alarm",
                    "Attacks caught",
                    "Model changes",
                ],
                [*rows, [f"_{fixed[0]} (diagnostic)_", *fixed[1:]]],
            ),
            "",
            f"Means of {months} monthly values over {len(e6['seeds'])} seeds, in the last row over "
            f"{len(later['seeds'])}. Alarms and caught attacks are those at the threshold in use. "
            "Compared with retraining every month, retraining on labelled errors differs by "
            f"{_bare(monthly['roc_auc'])} in ROC-AUC and {_bare(monthly['recall_at_budget'])} in "
            "recall, a tie by the margins of the protocol.",
            "",
            table(["ROC-AUC per year", *map(str, report["years"])], per_year),
        ]
    )


def render_reviews(docs: dict[str, dict[str, Any]]) -> str:
    """How many reviews found a wrong decision, for both strategies."""
    e6, later, e8 = (docs[name]["metrics"] for name in README_BLOCKS["reviews"][0])
    years = f"{later['years'][0]} to {later['years'][-1]}"
    scenarios = sum(e8["test_scenarios"].values())
    breaks = e8["after_break"]["all"]["scenarios"]
    rows = [
        [f"Recovery policy, {years} (E6)", *_yields(e6["periods"]["report"]["hold"]["variants"])],
        [
            f"Default strategy, {years} after the fix (diagnostic)",
            *_yields(later["hold"]["variants"]),
        ],
        [
            f"Default strategy, {scenarios} scenarios with unused seeds, {breaks} with a break "
            "(E8)",
            *_yields(e8["variants"]),
        ],
    ]
    headers = [
        "Reviews that found a wrong decision",
        "Segment hold",
        "As many nearest the threshold",
    ]
    return table(headers, rows)


def render_groups(docs: dict[str, dict[str, Any]]) -> str:
    """What one answer per group saves and spoils."""
    (m,) = (docs[name]["metrics"] for name in README_BLOCKS["groups"][0])
    before, main = _e10_pair(m)
    way, reviewers = m["ways"][m["chosen"]], m["sensitivity"]["reviewers"]
    names = {
        "events": f"{before['value']:.0%} of the events of a day, each with an answer of its own",
        "questions": f"One answer per group, one question per {1 / main['value']:,.0f} events",
    }
    rows = [
        [
            names[kind],
            _per_day(m, row),
            f"{row['mean_share_found']:.0%}",
            f"{row['wrong']['value']:.2%}",
            f"{reviewers[kind]['wrong']['value']:.1%}",
        ]
        for kind, row in (("events", before), ("questions", main))
    ]
    wrong = way["wrong"]
    return "\n".join(
        [
            table(
                [
                    "Limit on the work of reviewers",
                    "Answers a day",
                    "Share of an unknown attack found",
                    "Events decided wrongly",
                    f"The same if {m['sensitivity']['wrong_answers']:.0%} of the answers are wrong",
                ],
                rows,
            ),
            "",
            f"The share found differs by {_points(main['against_events'])} points. Without a limit "
            f"the rule needs one question for {way['events_per_question']:.0f} events and decides "
            f"{wrong['value']:.3%} of them wrongly [{wrong['low']:.2%}, {wrong['high']:.2%}]. The "
            f"protocol allows {m['most_wrong']:.1%}.",
        ]
    )


def render_detector(docs: dict[str, dict[str, Any]]) -> str:
    """What the detector for unknown attacks adds to the classifier."""
    (m,) = (docs[name]["metrics"] for name in README_BLOCKS["detector"][0])
    names = {
        "classifier_alone": "Nothing",
        "nearest_evenly": "As many reviews nearest the threshold, spread evenly over the day",
        "nearest_same_time": "As many reviews nearest the threshold, in the same minutes",
        "detector": "Reviews of what the detector flags",
    }
    arms = m["test"]["arms"]
    rows = [[name, f"{arms[arm]['mean_share_found']:.0%}"] for arm, name in names.items()]
    gap = _points(m["test"]["against"]["nearest_same_time"])
    return "\n".join(
        [
            table(["Added to the classifier", "Share of an unknown attack found"], rows),
            "",
            f"Mean over {len(m['families'])} attacks and {len(m['seeds']['test'])} seeds, "
            f"{m['events']:,} events. The detector is ahead of the reviews in the same minutes by "
            f"{gap} points, and that interval includes zero.",
        ]
    )


# blocks of the README with the results files that each of them needs
def render_wikipedia(docs: dict[str, dict[str, Any]]) -> str:
    """
    The questions of the test on Wikipedia edits, and how Wikimedia's own model does.

    Parameters
    ----------
    docs : dict
        Results documents by name.
    """
    m, risk = docs["e11_wikipedia"]["metrics"], docs["e11_revert_risk"]["metrics"]["all"]
    ours, theirs, change = (risk[name] for name in ("driftguard", "revert_risk", "difference"))
    auc, recall = "roc_auc", "recall_at_budget"
    return "\n".join(
        [
            _e11_answers(m),
            "",
            f"On the same {risk['edits']:,} edits of {risk['months']} months the default strategy "
            f"reaches a ROC-AUC of {ours[auc]:.3f} and a recall of {ours[recall]:.3f}. Wikimedia's "
            f"own model reaches {theirs[auc]:.3f} and {theirs[recall]:.3f}. The differences are "
            f"{_bounds(change[auc], 3)} and {_bounds(change[recall], 3)}.",
        ]
    )


README_BLOCKS: dict[str, tuple[tuple[str, ...], Callable[[dict[str, dict[str, Any]]], str]]] = {
    "summary": (
        (
            "e6_recovery",
            "e7_injected_breaks",
            "e8_default_strategy",
            "e10_review_groups",
            "e9_unknown_attacks",
        ),
        render_summary,
    ),
    "strategies": (("e6_recovery", "e8_diagnostic"), render_strategies),
    "reviews": (("e6_recovery", "e8_diagnostic", "e8_default_strategy"), render_reviews),
    "groups": (("e10_review_groups",), render_groups),
    "detector": (("e9_unknown_attacks",), render_detector),
    "wikipedia": (("e11_wikipedia", "e11_revert_risk"), render_wikipedia),
}


def render_readme_block(name: str, results_dir: Path) -> str:
    """
    One block of the README with its sources; empty if one of its results files is missing.

    Parameters
    ----------
    name : str
        Key of `README_BLOCKS`.
    results_dir : Path
        Directory with results JSON files.
    """
    names, compose = README_BLOCKS[name]
    docs = {source: load_results(source, results_dir) for source in names}
    if None in docs.values():
        return ""
    files = ", ".join(f"`results/{n}.json` (git `{doc['git_sha']}`)" for n, doc in docs.items())
    return f"{compose(docs)}\n\n_Source: {files}._"


def register(name: str, make_target: str, renderer: Renderer) -> None:
    """Register a renderer for a results name."""
    RENDERERS[name] = (make_target, renderer)


# ============= Rewriting =============


def render_block(name: str, results_dir: Path) -> str:
    """
    Render the markdown body for one marker.

    Parameters
    ----------
    name : str
        Results name.
    results_dir : Path
        Directory with results JSON files.

    Returns
    -------
    body : str
        Markdown placed between the markers; empty when the matching results file does not exist
        or has no renderer.
    """
    if name == "headline":
        return render_headline(results_dir)
    if name in README_BLOCKS:
        return render_readme_block(name, results_dir)
    _, renderer = RENDERERS.get(name, ("", None))
    doc = load_results(SOURCES.get(name, name), results_dir)
    if doc is None or renderer is None:
        return ""
    return renderer(doc) + "\n\n" + provenance(doc)


def render_readme(readme_text: str, results_dir: Path) -> str:
    """Return README text with every results marker block re-rendered (empty without results)."""

    def _sub(match: re.Match) -> str:
        body = render_block(match.group("name"), results_dir)
        middle = f"\n{body}" if body else ""
        return f"{match.group(1)}{middle}\n{match.group(4)}"

    return MARKER_PATTERN.sub(_sub, readme_text)
