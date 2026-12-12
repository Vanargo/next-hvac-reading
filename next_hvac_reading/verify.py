"""Independently verify the main metrics from saved predictions.

Independent recalculation: docs/development-handoff.md, verify command.
"""

import math
from collections import Counter, defaultdict
from fractions import Fraction

from . import PROTOCOL_VERSION, __version__
from .data import ARCHIVE_SHA256, CLASSES, EXTRA, FLAGGED_FILE, FLAGGED_MINUTE, SEASONS
from .io import InputError, read_json

METHODS = ("baseline", "fixed", "adaptive")
IDENTITY_KEYS = ("id", "source", "start", "day", "season", "class", "level")
EPSILON = 1e-12


def require(condition, message):
    if not condition:
        raise InputError(f"Verification failed: {message}")


def near(actual, expected, message):
    require(
        type(actual) in (float, int)
        and math.isclose(actual, float(expected), rel_tol=0, abs_tol=EPSILON),
        message,
    )


def quantify(rows, correct):
    """Average correct proportions across days, then classes, then seasons."""
    groups = {}
    for row in rows:
        day = row["source"], row["day"]
        classes = groups.setdefault(row["season"], {})
        days = classes.setdefault(row["class"], {})
        days.setdefault(day, Counter())[bool(correct(row))] += 1
    season_results = []
    for classes in groups.values():
        class_results = [
            sum(Fraction(c[True], c[True] + c[False]) for c in days.values()) / len(days)
            for days in classes.values()
        ]
        season_results.append(sum(class_results) / len(class_results))
    return sum(season_results) / len(season_results)


def check_slice(rows, summary):
    require(len(rows) == summary["intervals"], "interval count")
    require(len({(r["source"], r["day"]) for r in rows}) == summary["days"], "day count")
    rates = {}
    for method in METHODS:
        rates[method] = quantify(rows, lambda r: r["class"] == r[f"{method}_class"])
        near(summary["accuracy"][method], rates[method], f"{method} accuracy")
    delta = rates["adaptive"] - rates["fixed"]
    near(summary["difference"], delta, "paired difference")
    return delta


def check_counts(rows, summary):
    for method in METHODS:
        matrix = summary["confusion"][method]
        for actual in CLASSES:
            for reported in CLASSES:
                expected = sum(r["class"] == actual and r[f"{method}_class"] == reported for r in rows)
                require(matrix[actual][reported] == expected, f"confusion counts for {method}")
    for method in ("fixed", "adaptive"):
        correct_before = {r["id"] for r in rows if r["baseline_class"] == r["class"]}
        correct_after = {r["id"] for r in rows if r[f"{method}_class"] == r["class"]}
        require(summary["transitions"][method] == {
            "corrected": len(correct_after - correct_before),
            "spoiled": len(correct_before - correct_after),
        }, f"baseline transitions for {method}")
    require(summary["adaptive_channels"] == dict.fromkeys(EXTRA, 0) | dict(
        Counter(row["adaptive_channel"] for row in rows)
    ), "adaptive channel counts")


def verify_weights(rows):
    by_class = defaultdict(set)
    per_day = Counter()
    for row in rows:
        group = row["season"], row["class"]
        day = row["source"], row["day"]
        by_class[group].add(day)
        per_day[group, day] += 1
    require(set(by_class) == {(s, c) for s in SEASONS for c in CLASSES}, "season/class coverage")
    for row in rows:
        group = row["season"], row["class"]
        day = row["source"], row["day"]
        exact_weight = Fraction(1, len(SEASONS) * len(CLASSES) * len(by_class[group]) * per_day[group, day])
        near(row["weight"], exact_weight, f'interval weight {row["id"]}')


def verify_comparison(rows, summary, folds, identities):
    require(len(rows) == len(identities), "saved interval count")
    require(
        [{key: row[key] for key in IDENTITY_KEYS} for row in rows] == identities,
        "forecast intervals or their order differ from archive audit",
    )
    require(len({r["id"] for r in rows}) == len(rows), "duplicate interval ID")
    verify_weights(rows)
    require([fold["season"] for fold in folds] == list(SEASONS), "fold order")
    deltas = {}
    for fold in folds:
        season = fold["season"]
        members = [r for r in rows if r["season"] == season]
        recorded = summary["by_season"][season]
        train = [s for s in SEASONS if s != season]
        require(fold["training_seasons"] == train, "held-out season included in training")
        require(fold["internal_training_sets"] == {
            inner: [s for s in train if s != inner] for inner in train
        }, "incorrect inner season split")
        rates = fold["internal_fixed_accuracy"]
        expected_channel = next(c for c in EXTRA if max(rates.values()) - rates[c] <= EPSILON)
        require(fold["fixed_channel"] == recorded["fixed_channel"] == expected_channel, "fixed channel choice")
        for r in members:
            require(all(r[f"{method}_class"] in CLASSES for method in METHODS), "unknown predicted class")
            require(r["fixed_channel"] == expected_channel, "inconsistent fixed channel")
            gains = r["gain_estimates"]
            require(set(gains) == set(EXTRA), "missing or unknown channel scores")
            require(all(type(gains[c]) in (float, int) and math.isfinite(gains[c]) for c in EXTRA),
                    "invalid channel score")
            requested = next(c for c in EXTRA if max(gains.values()) - gains[c] <= EPSILON)
            require(r["adaptive_channel"] == requested, "adaptive channel choice")
            references = r["reference_classes"]
            require(set(references) == set(EXTRA) and set(references.values()) <= set(CLASSES),
                    "invalid reference classes")
            require(r["adaptive_class"] == references[requested], "adaptive diagnosis channel mismatch")
            require(r["fixed_class"] == references[expected_channel], "fixed diagnosis channel mismatch")
            threshold = fold["temperature_gap_median_degF"]
            gap_group = "above_median" if r["temperature_gap_degF"] > threshold else "at_or_below_median"
            require(r["gap_group"] == gap_group, "temperature gap group")
        deltas[season] = check_slice(members, recorded)
        check_counts(members, recorded)
        for label in CLASSES:
            check_slice([r for r in members if r["class"] == label], recorded["by_class"][label])
        for channel in EXTRA:
            exact = quantify(members, lambda r: r["class"] == r["reference_classes"][channel])
            near(summary["fixed_references"][season][channel], exact, "reference channel accuracy")

    overall = summary["overall"]
    total = check_slice(rows, overall)
    check_counts(rows, overall)
    require(overall["seasons"] == len(SEASONS) and overall["units"] == 1, "unit or season count")
    require(overall["different_channels"] == sum(r["adaptive_channel"] != r["fixed_channel"] for r in rows),
            "different channel count")
    require(overall["discordant_diagnoses"] == sum(r["adaptive_class"] != r["fixed_class"] for r in rows),
            "different diagnosis count")
    for label in CLASSES:
        check_slice([r for r in rows if r["class"] == label], overall["by_class"][label])

    for key, value in zip(("minimum", "maximum"), summary["robustness"]["seasonal_range"], strict=True):
        expected = min(deltas.values()) if key == "minimum" else max(deltas.values())
        near(value, expected, f"{key} seasonal difference")
    for season in SEASONS:
        expected = sum(value for s, value in deltas.items() if s != season) / 3
        near(summary["robustness"]["mean_omitting_each_season"][season], expected, "omitted-season mean")

    conditions = {
        "overall_at_least_five_points": total >= Fraction(1, 20),
        "positive_in_at_least_three_seasons": sum(value > 0 for value in deltas.values()) >= 3,
        "no_drop_over_five_points": min(deltas.values()) >= Fraction(-1, 20),
    }
    verdict = "practical_support" if all(conditions.values()) else "negative" if total <= 0 else "inconclusive"
    require(summary["decision"] == {"verdict": verdict, "conditions": conditions}, "hypothesis decision")


def verify_run(directory):
    settings = read_json(directory / "settings.json")
    audit = read_json(directory / "audit.json")
    forecasts = read_json(directory / "predictions.json")
    summary = read_json(directory / "summary.json")
    require(settings["program_version"] == __version__, "program version")
    require(settings["protocol_version"] == PROTOCOL_VERSION, "protocol version")
    require(settings["archive_sha256"] == audit["sha256"] == ARCHIVE_SHA256, "archive fingerprint")
    require(settings["thread_limit"] == 1, "thread limit")
    identities = audit["included"]
    primary = forecasts["primary"]
    sensitivity = forecasts["sensitivity"]
    require(len(primary) == audit["counts"]["primary"] == 1843, "main sample size")
    require(len(sensitivity) == audit["counts"]["sensitivity"] == 1844, "sensitivity sample size")
    flagged_start = FLAGGED_MINUTE.replace(minute=30).isoformat()
    flagged_id = f"{FLAGGED_FILE}#{flagged_start}"
    revised = [{key: row[key] for key in IDENTITY_KEYS} for row in sensitivity]
    added = [row for row in revised if row["id"] == flagged_id]
    require(len(added) == 1 and [row for row in revised if row["id"] != flagged_id] == identities,
            "sensitivity data must add only the flagged interval")
    verify_comparison(primary, summary["primary"], settings["folds"]["primary"], identities)
    verify_comparison(sensitivity, summary["sensitivity"], settings["folds"]["sensitivity"], revised)
    return {
        "verified": True, "primary_intervals": len(primary), "sensitivity_intervals": len(sensitivity),
        "verdict": summary["primary"]["decision"]["verdict"],
    }
