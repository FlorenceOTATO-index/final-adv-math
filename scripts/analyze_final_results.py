"""Describe the existing final results without training or selecting on test data.

Only Python's standard library is required. Source score files are read, never
rewritten. The CSVs contain rounded reported means, so deltas are descriptive
differences of those means, not estimates of statistical significance.

    python scripts/analyze_final_results.py --source-ref <pinned-commit>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Iterable


METRICS = (
    "knn_preservation", "trustworthiness", "distance_spearman",
    "triplet_accuracy", "celltype_accuracy",
)
STRUCTURE_METRICS = METRICS[:4]
BASELINES = frozenset(("pca", "tsne", "umap", "pacmap", "pumap"))
SOURCE_FILES = (
    "summary_test.csv", "summary_val_search_full.csv",
    "generalization_test.csv", "robustness_reference_val.csv",
)
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
MEAN_SD = re.compile(rf"\s*({NUMBER})\s*(?:(?:±|\+/-)\s*({NUMBER}))?\s*")
TRIAL = re.compile(r"(?:^|_)d(\d+)_s(\d+)(?:_|$)")


def parse_mean_sd(value: str) -> tuple[float, float | None]:
    """Parse a reported scalar or mean ± SD; reject missing/nonfinite values."""
    match = MEAN_SD.fullmatch(str(value))
    if not match:
        raise ValueError(f"Expected a number or mean ± SD, got {value!r}")
    mean = float(match.group(1))
    sd = None if match.group(2) is None else float(match.group(2))
    if not math.isfinite(mean) or (sd is not None and (not math.isfinite(sd) or sd < 0)):
        raise ValueError(f"Invalid mean or standard deviation: {value!r}")
    return mean, sd


def number(value: str) -> float:
    mean, sd = parse_mean_sd(value)
    if sd is not None:
        raise ValueError(f"Expected a single number, got {value!r}")
    return mean


def delta(after: float, before: float) -> float:
    return round(after - before, 6)


def parse_summary(rows: Iterable[dict]) -> list[dict]:
    out = []
    seen = set()
    for row in rows:
        key = (row["method"], int(row["d"]))
        if key in seen:
            raise ValueError(f"Duplicate final summary row: {key}")
        seen.add(key)
        means, sds = {}, {}
        for metric in METRICS:
            means[metric], sds[metric] = parse_mean_sd(row[metric])
        n_seeds = int(row["n_seeds"])
        if n_seeds < 1:
            raise ValueError(f"Invalid n_seeds for {key}: {n_seeds}")
        weights = {name: None if row.get(name) in (None, "") else number(row[name])
                   for name in ("lambda_local", "lambda_global")}
        out.append({"method": key[0], "d": key[1], "n_seeds": n_seeds,
                    **weights, "means": means, "sds": sds})
    return sorted(out, key=lambda r: (r["d"], r["method"]))


def matched_weight_deltas(rows: Iterable[dict], local_weight: float = 0.1,
                          global_weights=(0.0, 0.1, 1.0, 10.0),
                          dimension: int = 2, seed: int = 0) -> list[dict]:
    """Match local=0 to local=.1 at each *same* global coefficient.

    Missing endpoints remain explicit rows with empty values, never zero-filled.
    Dimension and seed are read from the trial ID rather than inferred from row
    order. The current source grid is 2-D / seed 0 / validation only.
    """
    candidates = {}
    for row in rows:
        match = TRIAL.search(row["trial"])
        if not match:
            raise ValueError(f"Cannot read dimension and seed from trial {row['trial']!r}")
        d, s = map(int, match.groups())
        if (d, s) != (dimension, seed):
            continue
        local, glob = number(row["lambda_local"]), number(row["lambda_global"])
        key = (local, glob)
        if key in candidates:
            raise ValueError(f"Duplicate grid setting for d={d}, seed={s}: {key}")
        candidates[key] = row
    out = []
    for glob in global_weights:
        before, after = candidates.get((0.0, glob)), candidates.get((local_weight, glob))
        missing = (["without_local"] if before is None else []) + (["with_local"] if after is None else [])
        record = {
            "split": "validation", "d": dimension, "seed": seed,
            "lambda_global": glob, "lambda_local_before": 0.0,
            "lambda_local_after": local_weight,
            "status": "matched" if not missing else "missing_" + "_and_".join(missing),
            "trial_before": None if before is None else before["trial"],
            "trial_after": None if after is None else after["trial"],
        }
        for metric in (*METRICS, "score"):
            b = None if before is None else number(before[metric])
            a = None if after is None else number(after[metric])
            record[f"{metric}_before"] = b
            record[f"{metric}_after"] = a
            record[f"{metric}_delta"] = None if b is None or a is None else delta(a, b)
        out.append(record)
    return out


def baseline_gains(summary: Iterable[dict], dimension: int = 10) -> list[dict]:
    """Compare SP-AE with each metric's best observed non-AE baseline mean."""
    summary = list(summary)
    targets = [r for r in summary if (r["method"], r["d"]) == ("spae", dimension)]
    if len(targets) != 1:
        raise ValueError(f"Expected one SP-AE d={dimension} final row")
    target = targets[0]
    baselines = [r for r in summary if r["d"] == dimension and r["method"] in BASELINES]
    if not baselines:
        raise ValueError(f"No non-AE baseline rows at d={dimension}")
    others = [r for r in summary if r["d"] == dimension and r["method"] != "spae"]
    out = []
    for metric in METRICS:
        best = min(baselines, key=lambda r: (-r["means"][metric], r["method"]))
        best_other = min(others, key=lambda r: (-r["means"][metric], r["method"]))
        b, a = best["means"][metric], target["means"][metric]
        out.append({
            "split": "test", "d": dimension, "metric": metric,
            "spae_mean": a, "spae_sd": target["sds"][metric],
            "spae_n_seeds": target["n_seeds"], "best_baseline": best["method"],
            "baseline_mean": b, "baseline_sd": best["sds"][metric],
            "baseline_n_seeds": best["n_seeds"], "delta_mean": delta(a, b),
            "tested_baselines": ";".join(sorted(r["method"] for r in baselines)),
            "spae_lambda_local": target["lambda_local"],
            "spae_lambda_global": target["lambda_global"],
            "best_other_any": best_other["method"],
            "other_any_mean": best_other["means"][metric],
            "other_any_sd": best_other["sds"][metric],
            "other_any_n_seeds": best_other["n_seeds"],
            "other_any_lambda_local": best_other["lambda_local"],
            "other_any_lambda_global": best_other["lambda_global"],
            "delta_vs_best_other_any": delta(a, best_other["means"][metric]),
        })
    return out


def pareto_frontier(summary: Iterable[dict]) -> list[dict]:
    """Return T/S Pareto membership separately within each output dimension.

    A point is dominated iff another has both means >= it and at least one
    strictly greater. Equal means do not dominate each other. No uncertainty
    inference or model selection is performed.
    """
    summary = list(summary)
    x, y = "trustworthiness", "distance_spearman"
    out = []
    for row in sorted(summary, key=lambda r: (r["d"], r["method"])):
        a, b = row["means"][x], row["means"][y]
        dominators = []
        for other in summary:
            if other["d"] != row["d"] or other is row:
                continue
            c, d = other["means"][x], other["means"][y]
            if c >= a and d >= b and (c > a or d > b):
                dominators.append(other["method"])
        out.append({"split": "test", "d": row["d"], "method": row["method"],
                    x: a, y: b, "is_frontier": not dominators,
                    "dominated_by": ";".join(sorted(dominators))})
    return out


def robustness_comparison(rows: Iterable[dict]) -> list[dict]:
    pairs = {}
    for row in rows:
        if row["method"] not in ("pca", "spae"):
            continue
        key = (int(row["d"]), int(row["seed"]), row["method"])
        if key in pairs:
            raise ValueError(f"Duplicate robustness row: {key}")
        pairs[key] = row
    out = []
    for dim, seed in sorted({(d, s) for d, s, _ in pairs}):
        pca, spae = pairs.get((dim, seed, "pca")), pairs.get((dim, seed, "spae"))
        if pca is None or spae is None:
            raise ValueError(f"Missing PCA/SP-AE robustness pair for d={dim}, seed={seed}")
        for metric in ("distance_spearman", "triplet_accuracy"):
            for reference in ("pcs", "genes"):
                column = f"{metric}_vs_{reference}"
                a, b = number(spae[column]), number(pca[column])
                out.append({"split": "validation", "d": dim, "seed": seed,
                            "metric": metric, "reference": reference,
                            "pca": b, "spae": a, "delta_spae_minus_pca": delta(a, b)})
    return out


def generalization_gaps(rows: Iterable[dict]) -> list[dict]:
    """Preserve reported test-minus-train gaps; expose positive/negative signs."""
    out, seen = [], set()
    for row in sorted(rows, key=lambda r: (int(r["d"]), r["method"])):
        key = (row["method"], int(row["d"]))
        if key in seen:
            raise ValueError(f"Duplicate generalization row: {key}")
        seen.add(key)
        for metric in STRUCTURE_METRICS:
            train, test = number(row[f"{metric}_train"]), number(row[f"{metric}_test"])
            change = number(row[f"{metric}_change"]) + 0.0  # normalize signed zero
            # All three columns were independently rounded to 4 decimals.
            if abs((test - train) - change) > 0.000151:
                raise ValueError(f"Inconsistent test-minus-train gap for {key}, {metric}")
            out.append({
                "method": key[0], "d": key[1], "n_seeds": int(row["n_seeds"]),
                "metric": metric, "train": train, "test": test,
                "delta_test_minus_train": change,
                "direction": "increase" if change > 0 else "decrease" if change < 0 else "unchanged",
                "reported_mean_abs_change": number(row["mean_abs_change"]),
            })
    return out


def make_analysis(sources: dict, source_ref: str | None = None) -> dict:
    summary = parse_summary(sources["summary_test.csv"])
    return {
        "analysis_version": 1,
        "source_ref": source_ref,
        "scopes": {
            "overall": "Descriptive analysis of existing scores; no training, test selection, or significance tests.",
            "selection": "10-D runs reuse weights selected on 2-D validation, seed 0. Final coefficients differ by version (AE + global: global=0.1; SP-AE: local=0.1, global=10), so final variant comparisons do not isolate the causal effect or synergy of individual terms.",
            "matched_weights": "Validation only, 2-D, seed 0. Local 0 to 0.1 at the same global weight. No inference about 10-D synergy.",
            "test_gains": "Reported 10-D test means vs tested non-AE baselines at 10-D only. No 10-D Parametric UMAP or t-SNE result is present.",
            "pareto": "Within-dimension dominance of reported test means on trustworthiness and distance Spearman only; not uncertainty-adjusted or biological superiority.",
            "robustness": "Validation only; observed seed(s) explicitly listed; two global metrics. No robustness claim about local metrics, other seeds, test cells, or donors.",
            "generalization": "Existing matched-size train/test evaluation (10,000 cells each). Positive gaps mean higher test score. Directions describe reported means, not statistical significance. Small gaps alone do not establish embedding quality.",
            "uncertainty": "Source SD describes variation across algorithm seeds, not independent donors or evaluation-cell sampling uncertainty. A missing PCA SD denotes its one deterministic run, not an estimated zero population SD.",
            "limitations": "One donor and fixed cell split; preprocessing used train plus validation. AE and PCA use 2,000 genes; other baselines use 50 PCs. Architectures, tuning budgets, and hardware differ.",
        },
        "final_configurations": summary,
        "matched_weight_validation": matched_weight_deltas(sources["summary_val_search_full.csv"]),
        "test_10d_gains": baseline_gains(summary),
        "pareto_test": pareto_frontier(summary),
        "robustness_reference_comparison": robustness_comparison(sources["robustness_reference_val.csv"]),
        "generalization_gaps": generalization_gaps(sources["generalization_test.csv"]),
    }


def display(value, places=4) -> str:
    return "—" if value is None else f"{value:.{places}f}"


def markdown_report(analysis: dict) -> str:
    lines = ["# Analysis of existing final results", "",
             "All comparisons below are descriptive. Models, weights and source score files were not changed.", ""]
    if analysis["source_ref"]:
        lines.extend([f"Source revision: `{analysis['source_ref']}`.", ""])
    lines.extend([analysis["scopes"]["selection"], ""])
    lines.extend(["## Matched-weight validation comparisons", "",
                  "2-D, seed 0; add local weight 0.1 while holding the global weight fixed. Deltas are after minus before.", "",
                  "| Global weight | Status | Δ trustworthiness | Δ distance Spearman | Δ k-NN | Δ triplet |",
                  "|---:|---|---:|---:|---:|---:|"])
    for row in analysis["matched_weight_validation"]:
        lines.append(f"| {row['lambda_global']:g} | {row['status']} | " + " | ".join(
            display(row[f"{m}_delta"]) for m in ("trustworthiness", "distance_spearman", "knn_preservation", "triplet_accuracy")) + " |")
    lines.extend(["", "This separates adding a local term from changing the global coefficient. It does not establish 10-D synergy.", "",
                  "## 10D differences", "",
                  "Each metric uses its own best observed non-AE baseline. These are differences of reported means, not significance tests.", "",
                  "| Metric | SP-AE | Best non-AE baseline | Baseline | Δ mean |",
                  "|---|---:|---|---:|---:|"])
    for row in analysis["test_10d_gains"]:
        lines.append(f"| {row['metric']} | {display(row['spae_mean'])} | {row['best_baseline']} | {display(row['baseline_mean'])} | {display(row['delta_mean'])} |")
    lines.extend(["", "Including other AE configurations changes the closest competitor for some metrics:", "",
                  "| Metric | Best other configuration | Other mean | Δ SP-AE |",
                  "|---|---|---:|---:|"])
    for row in analysis["test_10d_gains"]:
        lines.append(f"| {row['metric']} | {row['best_other_any']} | {display(row['other_any_mean'])} | {display(row['delta_vs_best_other_any'])} |")
    lines.extend(["", "## Trustworthiness / distance-Spearman Pareto frontiers", "",
                  "Frontiers use the two reported test means, with dimensions kept separate.", ""])
    for dim in sorted({r["d"] for r in analysis["pareto_test"]}):
        methods = [r["method"] for r in analysis["pareto_test"] if r["d"] == dim and r["is_frontier"]]
        lines.append(f"- {dim}-D: {', '.join(methods)}.")
    lines.extend(["", "Pareto membership is a result description, not a new test-based model selection rule.", "",
                  "## Alternate-reference check", "",
                  "Validation only, the seed listed below, and global metrics only. Δ is SP-AE minus PCA.", "",
                  "| d | Seed | Metric | Reference | PCA | SP-AE | Δ |",
                  "|---:|---:|---|---|---:|---:|---:|"])
    for row in analysis["robustness_reference_comparison"]:
        lines.append(f"| {row['d']} | {row['seed']} | {row['metric']} | {row['reference']} | {display(row['pca'])} | {display(row['spae'])} | {display(row['delta_spae_minus_pca'])} |")
    lines.extend(["", "## Generalization interpretation", "",
                  "The gap table preserves the source convention: test minus train. A positive change is an increase, not degradation. Directions describe reported means, not statistical significance. Both evaluations use 10,000 cells. Absolute held-out quality must be considered alongside each gap; a small gap can occur at low quality.", "",
                  "The source mean_abs_change averages absolute method-mean gaps across four metrics. It is not a calibrated utility score or an uncertainty measure. Cell-type accuracy is excluded because train and test classification settings differ.", "",
                  "## Claim boundaries", ""])
    for key in ("test_gains", "robustness", "uncertainty", "limitations"):
        lines.append(f"- {analysis['scopes'][key]}")
    lines.extend(["", "## Source checksums", "", "| Source | SHA-256 |", "|---|---|"])
    for path, digest in sorted(analysis.get("source_sha256", {}).items()):
        lines.append(f"| {path} | `{digest}` |")
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to create an empty analysis table: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--source-ref", default=None, help="Optional pinned source revision, recorded verbatim.")
    args = parser.parse_args(argv)
    sources, checksums = {}, {}
    try:
        for filename in SOURCE_FILES:
            content = (args.results_dir / filename).read_bytes()
            checksums[filename] = hashlib.sha256(content).hexdigest()
            sources[filename] = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
        analysis = make_analysis(sources, args.source_ref)
    except (OSError, KeyError, ValueError, UnicodeError) as error:
        parser.error(str(error))
    analysis["source_sha256"] = checksums
    out_dir = args.out_dir or args.results_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in ("matched_weight_validation", "test_10d_gains", "pareto_test",
                "robustness_reference_comparison", "generalization_gaps"):
        write_csv(out_dir / f"{key}.csv", analysis[key])
    (out_dir / "final_results_analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "final_results_analysis.md").write_text(markdown_report(analysis), encoding="utf-8")
    print(f"Wrote 5 CSVs, final_results_analysis.json and final_results_analysis.md to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
