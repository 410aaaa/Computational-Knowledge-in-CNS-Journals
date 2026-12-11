"""Small replacement functions; no corpus/model execution or file mutation on import.

Audit estimators below require an SRS within each of two prediction strata.
Do not use for targeted oversamples without extending the survey weighting.
"""
from math import sqrt
import random


def selection_source(model_score, keyword_score, threshold):
    model_pass = model_score >= threshold
    keyword_pass = keyword_score >= threshold
    if model_pass and keyword_pass:
        return "both"
    if model_pass:
        return "model_only"
    if keyword_pass:
        return "keyword_only"
    return "neither"


def select_disciplines(scores, ratio=0.95, minimum=0.80):
    """Reproduce the legacy sequential rule, including forced first assignment."""
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return []
    selected = [ranked[0][0]]
    if len(ranked) > 1 and ranked[1][1] >= minimum and ranked[1][1] >= ratio * ranked[0][1]:
        selected.append(ranked[1][0])
    if len(ranked) > 2 and len(selected) == 2 and ranked[2][1] >= minimum and ranked[2][1] >= ratio * ranked[1][1]:
        selected.append(ranked[2][0])
    return selected


def reference_and_sensitivity(score_dicts, grid, ratio=0.95, minimum=0.80):
    """Independent outputs: the sweep cannot overwrite reference assignments."""
    reference = [select_disciplines(s, ratio, minimum) for s in score_dicts]
    sweep = []
    for r, m in grid:
        assignments = [select_disciplines(s, r, m) for s in score_dicts]
        rate = sum(len(a) > 1 for a in assignments) / len(assignments) if assignments else None
        sweep.append({"ratio": r, "minimum": m, "multiple_rate": rate})
    return reference, sweep


def wilson_interval(successes, trials, z=1.959963984540054):
    """Binomial Wilson interval; no finite population correction (conservative)."""
    if not 0 <= successes <= trials or trials <= 0:
        raise ValueError("Require 0 <= successes <= trials and trials > 0")
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half = z * sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def corpus_audit(N_positive, N_negative, positive_labels, negative_labels):
    """Estimate precision/recall for the sampled finite population only.

    labels: adjudicated binary relevance. N counts must refer to the same frame
    (e.g., exclude train/development records in both counts and samples).
    Recall bounds are a conservative envelope from simultaneous Wilson bounds
    using Bonferroni z=2.2414. They are not an exact design-based interval.
    Use survey methods for complex sampling or full-corpus aggregation with
    separately known labels. Zero observed misses retains a nonzero upper bound.
    """
    pos, neg = list(positive_labels), list(negative_labels)
    if not pos or not neg or N_positive < len(pos) or N_negative < len(neg):
        raise ValueError("Nonempty samples must fit their stratum populations")
    if any(v not in (0, 1) for v in pos + neg):
        raise ValueError("Labels must be binary adjudicated relevance")
    a, b = sum(pos) / len(pos), sum(neg) / len(neg)
    estimated_tp, estimated_fn = N_positive * a, N_negative * b
    denom = estimated_tp + estimated_fn
    a_lo, a_hi = wilson_interval(sum(pos), len(pos), z=2.241402727604947)
    b_lo, b_hi = wilson_interval(sum(neg), len(neg), z=2.241402727604947)
    lower = N_positive * a_lo / (N_positive * a_lo + N_negative * b_hi)
    upper_den = N_positive * a_hi + N_negative * b_lo
    upper = N_positive * a_hi / upper_den if upper_den else None
    return {
        "precision": a,
        "precision_interval": wilson_interval(sum(pos), len(pos)),
        "negative_relevance_rate": b,
        "estimated_true_positive_count": estimated_tp,
        "estimated_false_negative_count": estimated_fn,
        "recall": estimated_tp / denom if denom else None,
        "recall_conservative_envelope": (lower, upper),
        "interval_note": "Approximate Bonferroni-Wilson envelope; SRS within strata only",
    }


def sample_audit_ids(records, per_stratum, seed=42):
    """records are dicts with paper_id, predicted (0/1), and eligible (bool)."""
    records = list(records)
    ids = [r["paper_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("paper_id must be unique")
    rng = random.Random(seed)
    sampled, frame_sizes = [], {}
    for prediction in (0, 1):
        frame = sorted((r for r in records if r["eligible"] and r["predicted"] == prediction),
                       key=lambda r: str(r["paper_id"]))
        n = per_stratum[prediction]
        if not 0 < n <= len(frame):
            raise ValueError("Requested sample must fit each nonempty frame")
        frame_sizes[prediction] = len(frame)
        for record in rng.sample(frame, n):
            sampled.append({"paper_id": record["paper_id"], "prediction_stratum": prediction,
                            "N_h": len(frame), "n_h": n, "weight": len(frame) / n})
    return sampled, frame_sizes


def label_set_metrics(predicted, gold):
    """Unweighted sample metrics; externally weight if sampling was stratified."""
    if len(predicted) != len(gold):
      raise ValueError(
        f"predicted and gold must have the same length: "
        f"{len(predicted)} != {len(gold)}"
    )
    pairs = list(zip(predicted, gold))
    if not pairs:
        raise ValueError("No records")
    exact = jaccard = tp = fp = fn = 0
    for p, g in pairs:
        p, g = set(p), set(g)
        exact += p == g
        jaccard += len(p & g) / len(p | g) if p | g else 1
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    return {"exact_match": exact / len(pairs), "mean_jaccard": jaccard / len(pairs),
            "micro_precision": tp / (tp + fp) if tp + fp else None,
            "micro_recall": tp / (tp + fn) if tp + fn else None}
