"""Run or score the frozen paired-image diagnostic for M1–M4."""

import argparse
from pathlib import Path

import yaml

from vqa_explanation.evaluation.contrast_pairs import (
    CATEGORIES,
    ROLES,
    load_results,
    read_pairs,
    score,
)
from vqa_explanation.evaluation.contrast_pairs import PROTOCOL_KEYS as PROTOCOL_KEYS
from vqa_explanation.evaluation.contrast_pairs import ordered_views as ordered_views
from vqa_explanation.evaluation.contrast_pairs import read_json as read_json
from vqa_explanation.evaluation.contrast_pairs import score_rows as score_rows
from vqa_explanation.evaluation.contrast_pairs import validate_rows as validate_rows
from vqa_explanation.evaluation.contrast_pairs import write_json as write_json
from vqa_explanation.evaluation.contrast_report import render_comparison
from vqa_explanation.inference.contrast_pairs import export_predictions as run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "run", "score", "render"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--adapter-root", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.command in {"run", "score"} and args.output is None:
        parser.error("--output is required")
    if args.command == "run" and (args.role is None or args.adapter_root is None):
        parser.error("run requires --role and --adapter-root")
    if args.command == "render" and args.report is None:
        parser.error("render requires --report")
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    pairs = read_pairs(args.manifest, settings["manifest_sha256"])
    if args.command == "run":
        run(args, settings, pairs)
    elif args.command == "score":
        score(args, settings, pairs)
    elif args.command == "render":
        predictions = load_results(args, settings, pairs)[1] if args.output else {}
        render_comparison(args.report, args.manifest.parent, pairs, predictions, CATEGORIES)
    else:
        print(f"Verified {len(pairs)} pairs, {len(ordered_views(pairs))} images")


if __name__ == "__main__":
    main()
