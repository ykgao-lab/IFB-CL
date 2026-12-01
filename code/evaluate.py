from __future__ import annotations

import argparse
import csv
import math
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats


SEEDS = {42, 142, 242}
MAIN = ("ce", "sigmix", "supcon", "dann", "coral", "ifbcl_shared", "ifbcl")
PAIRED_CANDIDATES = ("ifbcl_shared", "ifbcl")
PAIRED_BASELINES = ("ce", "sigmix", "supcon", "vfb_supcon", "dann", "coral")
METRICS = ("acc", "macro_f1", "nll", "brier", "aurc", "sel_acc@90", "coverage@risk10")
PROBES = (
    "tx_probe_mu_f",
    "tx_probe_mu_c",
    "rx_probe_mu_f",
    "rx_probe_mu_c",
    "pair_rx_probe_mu_f",
    "pair_rx_probe_mu_c",
    "kl_f_nats",
    "kl_c_nats",
    "projection_wc_wf_ratio",
    "exchange_sensitivity_delta",
    "source_mean_abs_cross_corr",
    "delta_in",
    "delta_out",
)


def result_method(payload, stored):
    """Read the explicit method ID or translate an older result."""
    if "method" in payload:
        if payload["method"] != stored:
            raise ValueError(f"Result method does not match its configuration: {stored}")
        return stored
    if stored == "ifbcl":
        return "ifbcl_shared"
    if stored == "ifbcl_crossrx":
        return "ifbcl_shared_crossrx"
    if stored == "ifbcl_decoupled" or stored.startswith("ifbcl_decoupled_"):
        return stored.replace("ifbcl_decoupled", "ifbcl", 1)
    return stored


def save_rows(path, rows):
    rows = list(rows)
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def moments(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
    }


def paired_statistics(candidate, baseline, bootstrap_indices):
    delta = np.asarray(candidate) - np.asarray(baseline)
    nonzero = delta[delta != 0]
    ranks = stats.rankdata(np.abs(nonzero))
    if len(ranks):
        distribution = np.asarray(list(itertools.product((-1, 1), repeat=len(ranks)))) @ ranks
        observed = abs(np.sign(nonzero) @ ranks)
        wilcoxon = float(np.mean(np.abs(distribution) >= observed - 1e-12))
    else:
        wilcoxon = 1.0
    if np.all(delta == delta[0]):
        # The t statistic is undefined for a zero-variance set of differences.
        t_p = None
    else:
        t_p = float(stats.ttest_rel(candidate, baseline).pvalue)
    left, right = np.quantile(delta[bootstrap_indices].mean(1), (0.025, 0.975))
    q1, median, q3 = np.quantile(delta, (0.25, 0.5, 0.75))
    return {
        "delta": float(delta.mean()),
        "ci_lo": float(left),
        "ci_hi": float(right),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "positive": int((delta > 0).sum()),
        "negative": int((delta < 0).sum()),
        "ties": int((delta == 0).sum()),
        "p_t": t_p,
        "p_wilcoxon": wilcoxon,
    }


def grouped_risk(confidence, errors):
    """Only allow thresholds that retain an entire equal-confidence group."""
    order = np.argsort(-confidence, kind="stable")
    score = confidence[order]
    endpoints = np.r_[np.flatnonzero(score[:-1] != score[1:]), len(score) - 1]
    counts = endpoints + 1
    risk = errors[order].cumsum()[endpoints] / counts
    return score[endpoints], counts, risk


def choose_threshold(confidence, errors, budget):
    thresholds, counts, risks = grouped_risk(confidence, errors)
    valid = np.flatnonzero(risks <= budget + 1e-12)
    if not len(valid):
        return np.inf, 0.0
    chosen = valid[-1]
    if counts[chosen] == len(confidence):
        return 0.0, 1.0
    return float(thresholds[chosen]), float(counts[chosen] / len(confidence))


def temperature_from_validation(logits, labels):
    true = logits[np.arange(len(labels)), labels]

    def nll(log_t):
        inverse = np.exp(-log_t)
        return float(np.mean(special.logsumexp(logits * inverse, axis=1) - true * inverse))

    optimizer = optimize.minimize_scalar(nll, bounds=(-4, 4), method="bounded")
    if not optimizer.success:
        raise RuntimeError("Validation temperature fit failed")
    return float(np.exp(optimizer.x))


def predictions(logits, labels, temperature=1.0):
    # Keep the classifier's tie rule fixed when applying temperature scaling.
    pred = logits.argmax(axis=1)
    confidence = special.softmax(logits / temperature, axis=1).max(axis=1)
    return confidence, pred != labels


def threshold_transfer(cache):
    with np.load(cache) as data:
        src_x, src_y = data["val_logits"].astype(float), data["val_labels"]
        dst_x, dst_y = data["test_logits"].astype(float), data["test_labels"]
    temperature = temperature_from_validation(src_x, src_y)
    for rule, scale in (("direct", 1.0), ("conservative", temperature)):
        src_conf, src_err = predictions(src_x, src_y, scale)
        dst_conf, dst_err = predictions(dst_x, dst_y, scale)
        for target, margin in ((0.02, 0.004), (0.05, 0.01), (0.10, 0.02)):
            budget = target if rule == "direct" else margin
            threshold, source_coverage = choose_threshold(src_conf, src_err, budget)
            keep = dst_conf >= threshold
            risk = float(dst_err[keep].mean()) if keep.any() else None
            _, oracle_coverage = choose_threshold(dst_conf, dst_err, target)
            yield {
                "rule": rule,
                "target": target,
                "source_budget": budget,
                "temperature": scale,
                "threshold": threshold if np.isfinite(threshold) else None,
                "source_coverage": source_coverage,
                "target_coverage": float(keep.mean()),
                "target_risk": risk,
                "violation": None if risk is None else int(risk > target + 1e-12),
                "excess_risk": None if risk is None else max(0.0, risk - target),
                "oracle_coverage": oracle_coverage,
            }


def read_wisig(roots, require_complete):
    from wisig import METHODS

    if isinstance(roots, (str, Path)):
        roots = [Path(roots)]
    grouped = defaultdict(dict)
    epochs = []
    caches = {}
    for root in roots:
        for path in sorted(root.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload["smoke"]:
                raise ValueError(f"Smoke result mixed into formal directory: {path}")
            cfg, summary = payload["config"], payload["summary"]
            hist = payload["history"]
            if (
                cfg.get("early_stop_patience") != 0
                or cfg.get("selection_min_delta") != 0
                or cfg.get("eval_test_every") != 0
                or [r["epoch"] for r in hist] != list(range(1, 51))
                or not all(np.isfinite(r["val_loss"]) for r in hist)
                or summary["best_epoch"] != min(hist, key=lambda r: r["val_loss"])["epoch"]
            ):
                raise ValueError(f"Not a verified fixed-50 minimum-validation run: {path}")
            stored, seed, fold = cfg["method_name"], cfg["seed"], summary["fold"]
            method = result_method(payload, stored)
            item = grouped[method, fold]
            if seed in item or seed not in SEEDS or method not in METHODS or cfg["epochs"] != 50:
                raise ValueError(f"Unexpected method, epoch limit, or duplicate run in {path}")
            if any(cfg.get(key) != value for key, value in METHODS[method].items()):
                raise ValueError(
                    f"Frozen method settings do not match the registered configuration: {path}"
                )
            if (
                len(summary["train_rx"]) != 10
                or len(set(summary["train_rx"] + summary["val_rx"] + summary["test_rx"])) != 12
            ):
                raise ValueError(f"Invalid receiver split in {path}")
            cache = root / "logits" / f"{stored}_s{seed}_{fold}.npz"
            if not cache.is_file():
                raise FileNotFoundError(f"Missing prediction cache: {cache}")
            verify_prediction_cache(cache, summary)
            item[seed] = {**summary, "method_name": method}
            caches[method, fold, seed] = cache
            for epoch in payload["history"]:
                epochs.append({"method": method, "seed": seed, "fold": fold, **epoch})

    folds = sorted({fold for _, fold in grouped})
    complete = {
        method
        for method in METHODS
        if len(folds) == 12 and all(set(grouped.get((method, fold), {})) == SEEDS for fold in folds)
    }
    incomplete = {method for method, _ in grouped} - complete
    if incomplete:
        raise ValueError(f"Missing receivers or seeds for: {sorted(incomplete)}")
    if require_complete and complete != set(METHODS):
        missing = sorted(set(METHODS) - complete)
        raise ValueError(
            f"WiSig matrix incomplete ({len(complete)}/{len(METHODS)} complete methods): {missing}"
        )
    return grouped, complete, folds, epochs, caches


def summarize_wisig(roots, out, require_complete):
    data, methods, folds, epochs, caches = read_wisig(roots, require_complete)
    save_rows(
        out / "wisig_runs.csv",
        (
            dict(method=method, seed=seed, **row)
            for (method, _), runs in data.items()
            for seed, row in sorted(runs.items())
        ),
    )
    save_rows(out / "wisig_epochs.csv", epochs)
    values = {}
    overall = []
    per_rx = []
    for method in sorted(methods):
        keys = [f"test_{key}" for key in METRICS] + list(PROBES)
        for metric in keys:
            if not all(
                metric in data[method, fold][seed]
                and data[method, fold][seed][metric] is not None
                and np.isfinite(data[method, fold][seed][metric])
                for seed in SEEDS
                for fold in folds
            ):
                continue
            scores = np.asarray(
                [[data[method, fold][seed][metric] for seed in sorted(SEEDS)] for fold in folds],
                dtype=float,
            )
            values[method, metric] = scores.mean(axis=1)
            overall.append(
                {
                    "method": method,
                    "metric": metric,
                    **moments(scores.mean(axis=1)),
                    "seed_sd": moments(scores.mean(axis=0))["sd"],
                }
            )
            if metric.startswith("test_"):
                for fold, group in zip(folds, scores):
                    per_rx.append(
                        {"method": method, "fold": fold, "metric": metric, **moments(group)}
                    )
    save_rows(out / "wisig_summary.csv", overall)
    save_rows(out / "wisig_by_receiver.csv", per_rx)

    if methods:
        bootstrap = np.random.default_rng(202607).integers(0, 12, size=(100000, 12))
        save_rows(
            out / "wisig_paired.csv",
            (
                {
                    "method": candidate,
                    "baseline": baseline,
                    "metric": metric,
                    **paired_statistics(
                        values[candidate, f"test_{metric}"],
                        values[baseline, f"test_{metric}"],
                        bootstrap,
                    ),
                }
                for candidate in PAIRED_CANDIDATES
                if candidate in methods
                for baseline in PAIRED_BASELINES
                if baseline in methods
                for metric in METRICS
            ),
        )

    threshold_rows = []
    for method in sorted(set(MAIN) & methods):
        for fold in folds:
            for seed in sorted(SEEDS):
                cache = caches[method, fold, seed]
                for row in threshold_transfer(cache):
                    threshold_rows.append({"method": method, "fold": fold, "seed": seed, **row})
    save_rows(out / "threshold_runs.csv", threshold_rows)
    by_rule = defaultdict(list)
    for row in threshold_rows:
        by_rule[row["method"], row["rule"], row["target"]].append(row)
    save_rows(
        out / "threshold_summary.csv",
        (
            {
                "method": method,
                "rule": rule,
                "target": target,
                "runs": len(rows),
                "mean_coverage": float(np.mean([row["target_coverage"] for row in rows])),
                "risk_defined_runs": sum(row["target_risk"] is not None for row in rows),
                "risk_mean": (
                    np.mean([row["target_risk"] for row in rows if row["target_risk"] is not None])
                    if any(row["target_risk"] is not None for row in rows)
                    else None
                ),
                "violations": sum(row["violation"] == 1 for row in rows),
                "mean_excess_risk": (
                    np.mean([row["excess_risk"] for row in rows if row["excess_risk"] is not None])
                    if any(row["excess_risk"] is not None for row in rows)
                    else None
                ),
                "rx_with_violation": len({row["fold"] for row in rows if row["violation"] == 1}),
                "zero_coverage": sum(row["target_coverage"] == 0.0 for row in rows),
                "source_kept_all": sum(row["source_coverage"] == 1.0 for row in rows),
                "mean_oracle_coverage": float(np.mean([row["oracle_coverage"] for row in rows])),
            }
            for (method, rule, target), rows in sorted(by_rule.items())
        ),
    )


def summarize_lora(root, out, require_complete):
    rows = []
    for path in sorted(root.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["smoke"]:
            raise ValueError(f"Smoke result mixed into formal directory: {path}")
        cfg = payload["cfg"]
        method_prefix = f"lora_{cfg['method_name'].split('_')[1]}_"
        method_name = result_method(payload, cfg["method_name"].removeprefix(method_prefix))
        for row in payload["summaries"]:
            rows.append(
                {
                    "dataset": cfg["dataset_name"],
                    "method": method_name,
                    "seed": cfg["seed"],
                    "regime": payload["regime"],
                    **row,
                }
            )
    save_rows(out / "lora_runs.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["regime"], row["method"], row["fold"]].append(row)
    if not rows:
        raise ValueError(f"No LoRa results in {root}")
    for group in groups.values():
        seeds = [r["seed"] for r in group]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate seed within a LoRa fold")
        if require_complete and set(seeds) != SEEDS:
            raise ValueError("Each LoRa fold requires all three evaluation seeds")
    day_groups = defaultdict(list)
    result = []
    for (dataset, regime, method, fold), group in sorted(groups.items()):
        if dataset.startswith("lora_days"):
            day_groups[dataset, regime, method].extend(group)
            continue
        if {row["seed"] for row in group} != SEEDS or any(
            row["status"] != "complete" for row in group
        ):
            continue
        result.append(lora_summary(dataset, regime, method, fold, group))
    for (dataset, regime, method), group in sorted(day_groups.items()):
        expected = {(f"test_Day{day}", seed) for day in range(1, 6) for seed in SEEDS}
        completed = {(r["fold"], r["seed"]) for r in group if r["status"] == "complete"}
        if completed == expected:
            result.append(lora_summary(dataset, regime, method, "five_days", group))
        elif require_complete:
            raise ValueError(f"{dataset}/{regime}/{method} requires all five days and three seeds")
    save_rows(out / "lora_summary.csv", result)


def lora_summary(dataset, regime, method, fold, group):
    row = {
        "dataset": dataset,
        "regime": regime,
        "method": method,
        "fold": fold,
        "n_runs": len(group),
    }
    for name in ("n_train", "n_val", "n_test"):
        values = {run[name] for run in group}
        row[name] = values.pop() if len(values) == 1 else None
    for metric in (*METRICS, "calibrated_nll", "calibrated_brier"):
        descriptive = moments([run[f"test_{metric}"] for run in group])
        row.update({f"{metric}_{key}": value for key, value in descriptive.items()})
    return row


def verify_prediction_cache(path, summary):
    # Replay order-independent scores. Tied confidence ranks can differ across devices.
    with np.load(path, allow_pickle=False) as saved:
        for split in ("val", "test"):
            logits = saved[f"{split}_logits"].astype(np.float64)
            y = saved[f"{split}_labels"]
            if (
                logits.ndim != 2
                or not len(y)
                or y.shape != (len(logits),)
                or not np.issubdtype(y.dtype, np.integer)
                or y.min() < 0
                or y.max() >= logits.shape[1]
                or not np.isfinite(logits).all()
            ):
                raise ValueError(f"Invalid {split} predictions in {path}")
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            true = p[np.arange(len(y)), y]
            pred = logits.argmax(1)
            cm = np.bincount(y * logits.shape[1] + pred, minlength=logits.shape[1] ** 2)
            cm = cm.reshape(logits.shape[1], logits.shape[1])
            denom = cm.sum(0) + cm.sum(1)
            observed = dict(
                acc=(pred == y).mean(),
                macro_f1=(2 * cm.diagonal()[denom > 0] / denom[denom > 0]).mean(),
                nll=-np.log(true).mean(),
                brier=(np.square(p).sum(1) - 2 * true + 1).mean(),
            )
            for key, value in observed.items():
                if not math.isclose(value, summary[f"{split}_{key}"], abs_tol=2e-6, rel_tol=2e-6):
                    raise ValueError(f"{path.name}: saved {split} {key} differs from logits")


def main():
    parser = argparse.ArgumentParser(description="Aggregate transfer metrics from completed runs.")
    parser.add_argument("dataset", choices=("wisig", "lora"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.runs.is_dir() or not any(args.runs.glob("*.json")):
        parser.error("The runs directory must contain completed folds")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.dataset == "wisig":
        summarize_wisig(args.runs, args.output, False)
    else:
        summarize_lora(args.runs, args.output, True)


if __name__ == "__main__":
    main()
