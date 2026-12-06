"""Validate and score the frozen paired-image diagnostic."""

import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from vqa_explanation.evaluation.answer_metrics import normalize_answer
from vqa_explanation.inference.prompting import parse_prediction
from vqa_explanation.utils.run_provenance import sha256_file

ROLES = ("m1", "m2", "m3", "m4")
CATEGORIES = {"color": "Màu sắc", "count": "Số lượng", "presence": "Sự hiện diện"}
PROTOCOL_KEYS = (
    "min_pixels", "max_pixels", "max_new_tokens", "load_in_4bit", "compute_dtype",
    "model_loading", "prompt_sha256", "image_processor_sha256",
)



def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        staged = Path(temporary.name)
        try:
            json.dump(value, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        except BaseException:
            temporary.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def read_pairs(path, expected_sha256):
    if sha256_file(path) != expected_sha256:
        raise ValueError("Contrast manifest checksum mismatch")
    manifest = read_json(path)
    pairs = manifest["pairs"]
    if (manifest["schema"] != "vqa_contrast_pairs_v1"
            or Counter(pair["category"] for pair in pairs) != dict.fromkeys(CATEGORIES, 10)
            or len({pair["pair_id"] for pair in pairs}) != 30
            or len({pair["question"] for pair in pairs}) != 30):
        raise ValueError("Expected 30 unique pairs, 10 per category")
    all_ids, all_hashes = set(), set()
    for pair in pairs:
        if len(pair["views"]) != 2 or not pair["question"].strip():
            raise ValueError(f"Invalid pair: {pair['pair_id']}")
        alias_sets = []
        for view in pair["views"]:
            image = (path.parent / view["path"]).resolve()
            if (not image.is_relative_to(path.parent.resolve())
                    or sha256_file(image) != view["sha256"]
                    or view["image_id"] in all_ids or view["sha256"] in all_hashes):
                raise ValueError(f"Changed or repeated contrast image: {view['path']}")
            all_ids.add(view["image_id"])
            all_hashes.add(view["sha256"])
            aliases = {normalize_answer(alias) for alias in view["aliases"]}
            if not aliases or "" in aliases:
                raise ValueError(f"Empty answer in {pair['pair_id']}")
            alias_sets.append(aliases)
        if alias_sets[0] & alias_sets[1]:
            raise ValueError(f"Ambiguous answers in {pair['pair_id']}")
    return pairs


def ordered_views(pairs):
    return [(pair, side, view) for pair in pairs
            for side, view in zip(("A", "B"), pair["views"], strict=True)]


def validate_rows(rows, items):
    if len(rows) > len(items):
        raise ValueError("Too many contrast predictions")
    for row, (pair, side, view) in zip(rows, items, strict=False):
        expected = (pair["pair_id"], side, view["sha256"])
        if (row["pair_id"], row["side"], row["image_sha256"]) != expected:
            raise ValueError("Saved prediction does not match the frozen image order")
        if (row["status"] not in {"ok", "numerical_error"}
                or not isinstance(row["raw_output"], str)
                or (row["status"] == "numerical_error" and row["raw_output"])):
            raise ValueError("Invalid saved contrast prediction")


def score_rows(rows, pairs):
    counts = {group: Counter() for group in (*CATEGORIES, "all")}
    details = {}
    for index, pair in enumerate(pairs):
        results = []
        answers = []
        for row, view in zip(rows[index * 2:index * 2 + 2], pair["views"], strict=True):
            parsed = parse_prediction(row["raw_output"])
            correct = row["status"] == "ok" and normalize_answer(parsed.answer) in {
                normalize_answer(value) for value in view["aliases"]
            }
            answers.append(normalize_answer(parsed.answer))
            results.append((correct, parsed.format_valid, row["status"] != "ok"))
        both_correct = all(item[0] for item in results)
        changed = bool(all(answers) and answers[0] != answers[1])
        details[pair["pair_id"]] = {"both_correct": both_correct, "answer_changed": changed}
        for group in (pair["category"], "all"):
            counts[group].update({
                "pairs": 1, "both_correct": int(both_correct), "answer_changed": int(changed),
                "images": 2, "correct": sum(item[0] for item in results),
                "format_valid": sum(item[1] for item in results),
                "numerical_errors": sum(item[2] for item in results),
            })
    return {key: dict(value) for key, value in counts.items()}, details


def load_results(args, settings, pairs):
    items = ordered_views(pairs)
    config_hash = sha256_file(args.config)
    reference = None
    summary, details, hashes, predictions = {}, {}, {}, {}
    for role in ROLES:
        path = args.output / f"{role}.json"
        state = read_json(path)
        identity = state["identity"]
        protocol = state["protocol"]
        if (identity["role"] != role or identity["adapter"] != settings["adapters"][role]
                or identity["study_sha256"] != config_hash
                or identity["manifest_sha256"] != settings["manifest_sha256"]
                or any(protocol.get(k) != settings["protocol"][k] for k in PROTOCOL_KEYS)):
            raise ValueError(f"Run identity or protocol differs for {role}")
        common = {k: v for k, v in identity.items() if k not in {"role", "adapter"}}, protocol
        if reference is not None and reference != common:
            raise ValueError("The four runs use different source or generation settings")
        reference = common
        rows = state["predictions"]
        validate_rows(rows, items)
        if len(rows) != len(items):
            raise ValueError(f"Incomplete {role}: {len(rows)}/{len(items)}")
        summary[role], details[role] = score_rows(rows, pairs)
        hashes[role] = sha256_file(path)
        predictions[role] = rows
    result = {"prediction_sha256": hashes, "manifest_sha256": settings["manifest_sha256"],
              "study_sha256": config_hash, "results": summary, "pairs": details}
    return result, predictions


def score(args, settings, pairs):
    result, _ = load_results(args, settings, pairs)
    with (args.output / "scores.json").open("x", encoding="utf-8") as destination:
        json.dump(result, destination, ensure_ascii=False, indent=2)
    print(json.dumps(result["results"], ensure_ascii=False, indent=2))
