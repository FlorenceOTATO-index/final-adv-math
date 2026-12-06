"""Checks for analysis choices that could otherwise misstate the research results."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.analyze_final_results import (
    METRICS, STRUCTURE_METRICS, baseline_gains, generalization_gaps,
    main, matched_weight_deltas, pareto_frontier, parse_mean_sd, parse_summary,
)


def summary_row(method, d, trust, spearman, accuracy=0.5, local=None, glob=None):
    row = {"method": method, "d": str(d), "n_seeds": "1" if method == "pca" else "5"}
    row.update(lambda_local="" if local is None else str(local),
               lambda_global="" if glob is None else str(glob))
    row.update({m: "0.5" for m in METRICS})
    row.update(trustworthiness=str(trust), distance_spearman=str(spearman),
               celltype_accuracy=str(accuracy))
    return row


def grid_row(local, glob, trust=0.8, spearman=0.7, d=2):
    method = "spae" if local and glob else "ae_local" if local else "ae_global" if glob else "ae"
    row = {"trial": f"{method}_d{d}_s0_ll{local}_lg{glob}", "version": method,
           "lambda_local": str(local), "lambda_global": str(glob), "score": str((trust + spearman) / 2)}
    row.update({m: "0.5" for m in METRICS})
    row.update(trustworthiness=str(trust), distance_spearman=str(spearman))
    return row


def gap_row(method="spae", d=10):
    row = {"method": method, "d": str(d), "n_seeds": "5", "mean_abs_change": "0.1"}
    for metric in STRUCTURE_METRICS:
        row.update({f"{metric}_train": "0.5", f"{metric}_test": "0.6", f"{metric}_change": "0.1"})
    return row


class AnalysisTests(unittest.TestCase):
    def test_mean_sd_parse_and_invalid_uncertainty(self):
        self.assertEqual(parse_mean_sd("0.9531 ± 0.0014"), (0.9531, 0.0014))
        self.assertEqual(parse_mean_sd(" 1e-2 +/- 2e-3 "), (0.01, 0.002))
        self.assertEqual(parse_mean_sd("0.9536"), (0.9536, None))
        for bad in ("nan", "inf", "0.5 ± -0.1", "", "0.5 trailing"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_mean_sd(bad)

    def test_matched_weights_hold_global_and_dimension_fixed(self):
        rows = [grid_row(0, 0.1, 0.8, 0.7), grid_row(0.1, 0.1, 0.82, 0.69),
                grid_row(0.1, 10, 0.99, 0.99), grid_row(0.1, 0.1, 0.1, 0.1, d=10)]
        result = matched_weight_deltas(rows, global_weights=(0.1,))[0]
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["trustworthiness_delta"], 0.02)
        self.assertEqual(result["distance_spearman_delta"], -0.01)
        self.assertEqual(result["lambda_global"], 0.1)

    def test_missing_pair_is_explicit_and_not_zero_filled(self):
        result = matched_weight_deltas([grid_row(0, 1)], global_weights=(1,))[0]
        self.assertEqual(result["status"], "missing_with_local")
        self.assertIsNone(result["trustworthiness_after"])
        self.assertIsNone(result["trustworthiness_delta"])
        self.assertIsNotNone(result["trustworthiness_before"])
        with self.assertRaises(ValueError):
            matched_weight_deltas([grid_row(0, 1), grid_row(0, 1)])

    def test_pareto_keeps_dimensions_separate_and_requires_strict_gain(self):
        rows = parse_summary([
            summary_row("pca", 2, 0.99, 0.99),
            summary_row("ae", 10, 0.8, 0.8),
            summary_row("spae", 10, 0.8, 0.8),
            summary_row("umap", 10, 0.7, 0.8),
        ])
        result = {(r["method"], r["d"]): r for r in pareto_frontier(rows)}
        self.assertTrue(result[("ae", 10)]["is_frontier"])
        self.assertTrue(result[("spae", 10)]["is_frontier"])
        self.assertEqual(result[("umap", 10)]["dominated_by"], "ae;spae")

    def test_best_baseline_is_metric_specific_and_dimension_matched(self):
        rows = parse_summary([
            summary_row("pca", 10, 0.8, 0.9, accuracy=0.7),
            summary_row("umap", 10, 0.85, 0.8, accuracy=0.5),
            summary_row("ae_local", 10, 0.88, 0.7, local=0.1, glob=0),
            summary_row("spae", 10, 0.9, 0.95, accuracy=0.6, local=0.1, glob=10),
            summary_row("pumap", 2, 0.99, 0.99, accuracy=0.99),
        ])
        result = {r["metric"]: r for r in baseline_gains(rows)}
        self.assertEqual(result["trustworthiness"]["best_baseline"], "umap")
        self.assertEqual(result["distance_spearman"]["best_baseline"], "pca")
        self.assertEqual(result["celltype_accuracy"]["delta_mean"], -0.1)
        self.assertEqual(result["trustworthiness"]["tested_baselines"], "pca;umap")
        trust = result["trustworthiness"]
        self.assertEqual(trust["best_other_any"], "ae_local")
        self.assertEqual(trust["delta_vs_best_other_any"], 0.02)
        self.assertEqual((trust["spae_lambda_local"], trust["spae_lambda_global"]), (0.1, 10))
        self.assertEqual((trust["other_any_lambda_local"], trust["other_any_lambda_global"]), (0.1, 0))
        self.assertIsNone(next(r for r in rows if r["method"] == "pca")["lambda_local"])

    def test_gap_sign_and_independent_source_rounding(self):
        row = gap_row()
        row.update(trustworthiness_train="0.8317", trustworthiness_test="0.8368",
                   trustworthiness_change="0.0052", distance_spearman_train="0.9",
                   distance_spearman_test="0.8", distance_spearman_change="-0.1")
        result = {r["metric"]: r for r in generalization_gaps([row])}
        self.assertEqual(result["trustworthiness"]["direction"], "increase")
        self.assertEqual(result["trustworthiness"]["delta_test_minus_train"], 0.0052)
        self.assertEqual(result["distance_spearman"]["direction"], "decrease")
        row["distance_spearman_change"] = "0.1"
        with self.assertRaises(ValueError):
            generalization_gaps([row])

    def test_signed_zero_is_reported_as_unchanged_positive_zero(self):
        row = gap_row()
        row.update(triplet_accuracy_train="0.8", triplet_accuracy_test="0.8",
                   triplet_accuracy_change="-0.0")
        result = next(r for r in generalization_gaps([row]) if r["metric"] == "triplet_accuracy")
        self.assertEqual(result["direction"], "unchanged")
        self.assertEqual(json.dumps(result["delta_test_minus_train"]), "0.0")

    def test_cli_is_deterministic_and_preserves_source_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            results = Path(temp)
            summary = [summary_row("pca", 10, 0.8, 0.9), summary_row("spae", 10, 0.9, 0.95)]
            grid = [grid_row(local, glob) for glob in (0, 0.1, 1, 10) for local in (0, 0.1)]
            robustness = [{"method": method, "d": "10", "seed": "0",
                           "distance_spearman_vs_pcs": "0.9", "distance_spearman_vs_genes": "0.8",
                           "triplet_accuracy_vs_pcs": "0.8", "triplet_accuracy_vs_genes": "0.7"}
                          for method in ("pca", "spae")]
            sources = {"summary_test.csv": summary, "summary_val_search_full.csv": grid,
                       "generalization_test.csv": [gap_row()], "robustness_reference_val.csv": robustness}
            for filename, rows in sources.items():
                with (results / filename).open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            before = {name: (results / name).read_bytes() for name in sources}
            arguments = ["--results-dir", str(results), "--source-ref", "test-snapshot"]
            self.assertEqual(main(arguments), 0)
            output = results / "analysis"
            first = {p.name: p.read_bytes() for p in output.iterdir()}
            self.assertEqual(len(first), 7)
            self.assertEqual(main(arguments), 0)
            self.assertEqual(first, {p.name: p.read_bytes() for p in output.iterdir()})
            self.assertEqual(before, {name: (results / name).read_bytes() for name in sources})
            manifest = json.loads((output / "final_results_analysis.json").read_text())
            self.assertEqual(manifest["source_sha256"], {
                name: hashlib.sha256(content).hexdigest() for name, content in before.items()})


if __name__ == "__main__":
    unittest.main()
