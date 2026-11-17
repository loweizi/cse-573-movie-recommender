"""Paired statistical tests for CSE 573 preference-ablation temporal evaluation.

Usage (from backend/):
 python experiments/test_preference_significance.py
 python experiments/test_preference_significance.py --resamples 10000 --seed 573

Requires: pandas, numpy. No model rerun required.
Supports legacy K=10 and multi-K detail CSVs. Holm correction within each model and K.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["precision", "recall", "ndcg", "genre_ild", "tag_ild", "decade_ild", "runtime_compatibility"]
EFFECTS = ["diversity", "runtime", "both"]


def paired_stats(a, b, rng, resamples):
    """Mean difference, percentile paired bootstrap CI, paired sign-flip p-value."""
    mask = np.isfinite(a) & np.isfinite(b)
    differences = (b[mask] - a[mask]).astype(float)
    n = len(differences)
    if n < 2:
        return n, np.nan, np.nan, np.nan, np.nan
    observed = float(differences.mean())
    if np.all(differences == 0):
        return n, observed, 0.0, 0.0, 1.0
    bootstrap = np.empty(resamples)
    null_means = np.empty(resamples)
    batch_size = max(1, min(250, 500000 // n))
    for start in range(0, resamples, batch_size):
        k = min(batch_size, resamples - start)
        idx = rng.integers(0, n, size=(k, n))
        bootstrap[start:start+k] = differences[idx].mean(axis=1)
        signs = rng.integers(0, 2, size=(k, n), dtype=np.int8) * 2 - 1
        null_means[start:start+k] = (differences * signs).mean(axis=1)
    ci_low, ci_high = np.percentile(bootstrap, [2.5, 97.5])
    p = (1 + np.count_nonzero(np.abs(null_means) >= abs(observed) - 1e-15)) / (resamples + 1)
    return n, observed, float(ci_low), float(ci_high), float(p)


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    result = np.full(pvalues.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(pvalues))
    if not len(valid):
        return result
    order = valid[np.argsort(pvalues[valid])]
    adjusted = np.maximum.accumulate(pvalues[order] * np.arange(len(order), 0, -1))
    result[order] = np.minimum(adjusted, 1.0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = Path(__file__).resolve().parents[1] / "ml_models/evaluation/temporal_results"
    parser.add_argument("--input", type=Path, default=default_dir / "preference_ablation_details_multi_k.csv")
    parser.add_argument("--output", type=Path, default=default_dir / "preference_ablation_significance_multi_k.csv")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=573)
    args = parser.parse_args()
    if args.resamples < 100:
        parser.error("--resamples must be at least 100")
    df = pd.read_csv(args.input)
    if "k" not in df.columns:
        df["k"] = 10
    df["k"] = pd.to_numeric(df["k"], errors="raise").astype(int)
    needed = {"user_id", "model", "effect", "k", *METRICS}
    missing = needed - set(df.columns)
    if missing:
        parser.error("Missing columns: " + ", ".join(sorted(missing)))
    if df.duplicated(["user_id", "model", "effect", "k"]).any():
        parser.error("Duplicate user/model/effect/k rows found")
    rng = np.random.default_rng(args.seed)
    results = []
    for (model, cutoff), group in df.groupby(["model", "k"], sort=True):
        for metric in METRICS:
            pivot = group.pivot(index="user_id", columns="effect", values=metric)
            if "baseline" not in pivot:
                parser.error("No baseline for " + model)
            for effect in EFFECTS:
                if effect not in pivot:
                    continue
                baseline = pd.to_numeric(pivot["baseline"], errors="coerce").to_numpy(dtype=float)
                changed = pd.to_numeric(pivot[effect], errors="coerce").to_numpy(dtype=float)
                n, delta, low, high, p = paired_stats(baseline, changed, rng, args.resamples)
                paired_mask = np.isfinite(baseline) & np.isfinite(changed)
                results.append({"model": model, "k": int(cutoff), "effect": effect, "metric": metric,
                                "paired_users": n, "baseline_mean": float(np.mean(baseline[paired_mask])) if n else np.nan,
                                "effect_mean": float(np.mean(changed[paired_mask])) if n else np.nan, "mean_difference": delta,
                                "ci95_low": low, "ci95_high": high, "p_value": p})
    result = pd.DataFrame(results)
    if result.empty:
        parser.error("No matched comparisons found")
    result["holm_p_value"] = np.nan
    for _, indices in result.groupby(["model", "k"]).groups.items():
        result.loc[indices, "holm_p_value"] = holm_adjust(result.loc[indices, "p_value"].to_numpy())
    result["significant_holm_0_05"] = result["holm_p_value"] < 0.05
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print("Saved:", args.output)
    print("Tests:", len(result), "(Holm correction within each model and K)")
    print("95% CIs are unadjusted percentile paired-bootstrap intervals; p-values use paired sign-flip permutation tests.")
    print("A significant p-value does not establish practical importance or causality.")
    print("\nItemKNN + GraphRAG vs baseline:")
    chosen = result[(result.model == "ItemKNN + GraphRAG") &
                    result.metric.isin(["ndcg", "genre_ild", "decade_ild", "runtime_compatibility"])]
    print(chosen[["k", "effect", "metric", "paired_users", "mean_difference", "ci95_low", "ci95_high", "p_value", "holm_p_value", "significant_holm_0_05"]].to_string(index=False))


if __name__ == "__main__":
    main()
