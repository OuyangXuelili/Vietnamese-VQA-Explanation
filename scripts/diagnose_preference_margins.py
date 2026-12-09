"""Score chosen, rejected and dataset-reference completions under one adapter (GPU).

Used to check what DPO changed: run once with M1 and once with M3 on the same locked
1,000 pairs, then compare the per-pair log-probabilities. Output is resumable line by line.
"""

import argparse
import json
from pathlib import Path

from vqa_explanation.data.io import read_jsonl
from vqa_explanation.inference.prompting import parse_prediction
from vqa_explanation.training.preference_data import reference_targets
from vqa_explanation.training.preference_launch import prepare_launch
from vqa_explanation.utils.artifact_identity import adapter_fingerprint
from vqa_explanation.utils.run_provenance import sha256_file, utc_now


def completion_rows(pairs, references):
    by_id = {row["question_id"]: row for row in references}
    for pair in pairs:
        rows = {}
        for side in ("chosen", "rejected"):
            parsed = parse_prediction(pair[side])
            if not parsed.format_valid:
                raise ValueError(f"{pair['pair_id']}: invalid {side} completion")
            rows[side] = {**pair, "question_id": pair["source_question_id"],
                          "answer": parsed.answer, "explanations": [parsed.explanation]}
        rows["reference"] = by_id[pair["source_question_id"]]
        yield pair, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-record", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--label", required=True, choices=("m1", "m2", "m3", "m4"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()

    from vqa_explanation.training.preference_data import prepare_stage

    _, stage_args = prepare_launch(args.launch_record, args.project_dir, "m3", "inspect")
    env, cfg, plan, pairs, chosen = prepare_stage(stage_args)
    references = reference_targets(chosen, list(read_jsonl(env["annotations"])))
    identity = {
        "schema": "preference_margin_diagnostic_v1",
        "label": args.label,
        "adapter": adapter_fingerprint(args.adapter),
        "plan_sha256": plan["sha256"],
        "launch_sha256": sha256_file(args.launch_record),
        "pairs": len(pairs),
        "pixels": [cfg["min_pixels"], cfg["max_pixels"]],
        "length_guard": cfg["preflight_max_length"],
    }
    meta = args.output.with_suffix(".meta.json")
    done = set()
    if args.output.exists():
        if not meta.is_file() or json.loads(meta.read_text("utf-8"))["identity"] != identity:
            raise ValueError("Existing diagnostic belongs to other inputs; use a new output")
        done = {row["pair_id"] for row in read_jsonl(args.output)}
    print(json.dumps({"status": "inputs_verified", "remaining": len(pairs) - len(done),
                      **identity}, ensure_ascii=False, indent=2), flush=True)
    if args.inspect:
        return

    import torch

    from vqa_explanation.training.preference import completion_logp, load_policy
    from vqa_explanation.training.sft_data import VQACollator

    processor, model, bf16 = load_policy(cfg, plan["model"], args.adapter, with_reference=False)
    model.eval()
    collator = VQACollator(processor, env["image_root"], max_length=cfg["preflight_max_length"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not meta.exists():
        meta.write_text(json.dumps({"identity": identity, "started_at_utc": utc_now(),
                                    "dtype": "bfloat16" if bf16 else "float16",
                                    "gpu": torch.cuda.get_device_name(0)}, indent=2), "utf-8")
    dtype = torch.bfloat16 if bf16 else torch.float16
    with (args.output.open("a", encoding="utf-8") as handle, torch.no_grad(),
          torch.autocast("cuda", dtype=dtype)):
        for index, (pair, rows) in enumerate(completion_rows(pairs, references), 1):
            if pair["pair_id"] in done:
                continue
            result = {"pair_id": pair["pair_id"], "question_id": pair["source_question_id"],
                      "label": args.label}
            for side, row in rows.items():
                batch = {key: value.to(model.device) if hasattr(value, "to") else value
                         for key, value in collator([row]).items()}
                logp = completion_logp(model, batch)
                if not torch.isfinite(logp):
                    raise ValueError(f"{pair['pair_id']}: non-finite {side} log-probability")
                tokens = int((batch["labels"][:, 1:] != -100).sum())
                result[side] = {"logp": float(logp), "tokens": tokens}
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 50 == 0:
                print(f"[{index}/{len(pairs)}]", flush=True)
    print(json.dumps({"status": "completed", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
