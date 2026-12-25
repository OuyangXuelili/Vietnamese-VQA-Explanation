"""Final test and human-review numbers for the web Results page.

Everything is recomputed from locked files (test metrics, blind ratings, pair review) and
every source is recorded with its SHA-256, so the web page never carries hand-typed numbers.
"""

import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from vqa_explanation.evaluation.blind_review import (
    AGREEMENT_FIELDS,
    _rating_metrics,
    _validated_ratings,
    _verified_bundle,
    cohen_kappa,
)
from vqa_explanation.evaluation.comparison import EXPERIMENT_IDS, cluster_bootstrap
from vqa_explanation.utils.run_provenance import sha256_file

SCHEMA = "final_results_v1"
SOURCES = {
    "test_metrics": "artifacts/final_test_20261031/metrics_semantic_20261031/metrics.csv",
    "rater1_ratings": "artifacts/human_evaluation/ratings_20261210/rater1_test_ratings.jsonl",
    "rater2_ratings": "artifacts/human_evaluation/ratings_20261210/rater2_test_ratings.jsonl",
    "rater1_summary": "artifacts/human_evaluation/ratings_20261210/score_rater1.json",
    "pair_ratings": "artifacts/human_evaluation/ratings_20261210/pair_review_R1.csv",
    "pair_key": "reports/generated/feedback_20261208/pair_review/private/key.csv",
}
TEST_BUNDLE = "artifacts/human_evaluation/review_delivery_20261208/test"
OVERLAP_BUNDLE = "artifacts/human_evaluation/review_delivery_20261208/test_overlap_rater2_50"
METRICS = ("exact_match", "token_f1", "rouge_l", "bertscore_f1")
SEEDS = (42, 43, 44)
SHORT = dict(zip(EXPERIMENT_IDS, ("M0", "M1", "M2", "M3"), strict=True))
# (left, right): the pre-registered M3 − M2 contrast first, then descriptive ones.
CONTRASTS = (("M2_SFT_CHOSEN", "M3_DPO"), ("M1_SFT", "M2_SFT_CHOSEN"),
             ("M1_SFT", "M3_DPO"), ("M0_PRETRAINED", "M1_SFT"))


def _round(value, digits=4):
    return round(float(value), digits)


def _test_rows(path):
    rows = {r["identity"]: r for r in csv.DictReader(path.open(encoding="utf-8"))}
    out = []
    for model in ("m0", "m1", "m2", "m3"):
        runs = [rows[model]] if model in rows else [rows[f"{model}_seed{s}"] for s in SEEDS]
        values = {k: [100 * float(r[k]) for r in runs] for k in METRICS}
        out.append({
            "id": model.upper(),
            "seeds": len(runs),
            "mean": {k: _round(np.mean(v)) for k, v in values.items()},
            "sd": {k: _round(np.std(v, ddof=1)) if len(v) > 1 else None
                   for k, v in values.items()},
        })
    return out


def _measures(row):
    metrics = _rating_metrics(row)
    return {"correct_rate": float(row["answer_assessment"] == "correct"),
            "support": metrics["support"],
            "unsupported_yes_rate": metrics["unsupported_yes_rate"]}


def _human(root):
    bundle, _, key = _verified_bundle(root / TEST_BUNDLE)
    rater1, reviewers = _validated_ratings(bundle, "rater1", root / SOURCES["rater1_ratings"], key)
    overlap, _, overlap_key = _verified_bundle(root / OVERLAP_BUNDLE)
    rater2, reviewers2 = _validated_ratings(
        overlap, "rater2", root / SOURCES["rater2_ratings"], overlap_key)
    if len(reviewers) != 1 or len(reviewers2) != 1 or reviewers & reviewers2:
        raise ValueError("Each rating file needs one distinct independent reviewer")
    image_of = {r["question_id"]: r["image_id"] for r in key.values()}

    models = []
    for role in EXPERIMENT_IDS:
        rows = list(rater1[role].values())
        models.append({
            "id": SHORT[role],
            "n": len(rows),
            "correct": sum(r["answer_assessment"] == "correct" for r in rows),
            "mean_support": _round(np.mean([r["explanation_support"] for r in rows])),
            "correct_and_support2": sum(r["answer_assessment"] == "correct"
                                        and r["explanation_support"] == 2 for r in rows),
            "unsupported_yes": sum(r["unsupported_detail"] == "yes" for r in rows),
        })

    contrasts = []
    for left, right in CONTRASTS:
        ids = sorted(rater1[left])
        if ids != sorted(rater1[right]):
            raise ValueError("Paired contrast needs the same questions")
        a = [_measures(rater1[left][q]) for q in ids]
        b = [_measures(rater1[right][q]) for q in ids]
        deltas = {k: [y[k] - x[k] for x, y in zip(a, b, strict=True)] for k in a[0]}
        result = cluster_bootstrap(deltas, [image_of[q] for q in ids])
        contrasts.append({
            "label": f"{SHORT[right]} − {SHORT[left]}",
            "primary": (left, right) == CONTRASTS[0],
            "metrics": {k: {"delta": _round(v["delta_right_minus_left"]),
                            "ci95": [_round(x) for x in v["ci95"]]}
                        for k, v in result["metrics"].items()},
        })

    shared = [(role, q) for role in EXPERIMENT_IDS for q in sorted(rater2[role])]
    agreement = {}
    for field, labels in AGREEMENT_FIELDS.items():
        x = [rater1[role][q][field] for role, q in shared]
        y = [rater2[role][q][field] for role, q in shared]
        agreement[field] = {
            "kappa": _round(cohen_kappa(x, y, labels, quadratic=field == "explanation_support")),
            "raw_agreement": _round(np.mean([u == v for u, v in zip(x, y, strict=True)])),
        }
    second = []
    for role in EXPERIMENT_IDS:
        ids = sorted(rater2[role])
        second.append({
            "id": SHORT[role],
            "rater1_mean_support": _round(np.mean([rater1[role][q]["explanation_support"]
                                                   for q in ids])),
            "rater2_mean_support": _round(np.mean([rater2[role][q]["explanation_support"]
                                                   for q in ids])),
        })
    summary = json.loads((root / SOURCES["rater1_summary"]).read_text("utf-8"))["raters"]["rater1"]
    for row in models:
        role = next(r for r in EXPERIMENT_IDS if SHORT[r] == row["id"])
        if abs(summary[role]["mean_support"] - row["mean_support"]) > 1e-9:
            raise ValueError("Recomputed human scores differ from the locked summary")
    return {
        "split": "test",
        "n_images": len(rater1[EXPERIMENT_IDS[0]]),
        "overlap_images": len({image_of.get(q, q) for _, q in shared}),
        "models": models,
        "contrasts": contrasts,
        "agreement": agreement,
        "overlap_support": second,
    }


def _pairs(root):
    chosen_is_a = {r["pair_id"]: r["A_is_chosen"] == "1" for r in csv.DictReader(
        (root / SOURCES["pair_key"]).open(encoding="utf-8-sig"))}
    rows = list(csv.DictReader((root / SOURCES["pair_ratings"]).open(encoding="utf-8-sig")))
    if {r["pair_id"] for r in rows} != set(chosen_is_a) or len(rows) != len(chosen_is_a):
        raise ValueError("Pair ratings must cover every keyed pair exactly once")
    counts, chosen_scores, rejected_scores = Counter(), [], []
    for row in rows:
        a_chosen = chosen_is_a[row["pair_id"]]
        if row["pick"] not in {"A", "B", "hoà"}:
            raise ValueError("Unknown pair choice")
        counts["tie" if row["pick"] == "hoà" else
               "chosen" if (row["pick"] == "A") == a_chosen else "rejected"] += 1
        a, b = int(row["score_A"]), int(row["score_B"])
        chosen_scores.append(a if a_chosen else b)
        rejected_scores.append(b if a_chosen else a)
    n, p, z = len(rows), counts["chosen"] / len(rows), 1.959963984540054
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {
        "n": n, "total_pairs": 1000, "chosen": counts["chosen"],
        "rejected": counts["rejected"], "tie": counts["tie"],
        "wilson95": [_round(centre - half), _round(centre + half)],
        "mean_score_chosen": _round(np.mean(chosen_scores)),
        "mean_score_rejected": _round(np.mean(rejected_scores)),
    }


def build_final_results(root):
    """Recompute every number shown in the web 'Kết quả cuối' section."""
    root = Path(root)
    return {
        "schema": SCHEMA,
        "sources": {name: {"path": path, "sha256": sha256_file(root / path)}
                    for name, path in SOURCES.items()},
        "test": {"n_questions": 1968, "n_images": 1921, "scale": "x100",
                 "models": _test_rows(root / SOURCES["test_metrics"])},
        "human": _human(root),
        "pairs": _pairs(root),
    }
