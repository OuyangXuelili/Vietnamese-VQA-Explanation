"""Write the verified final test and human-review numbers used by the web Results page."""

import argparse
import json
from pathlib import Path

from vqa_explanation.demo.final_results import build_final_results
from vqa_explanation.utils.environment import project_root

DEFAULT_OUTPUT = Path("web/src/lib/final-results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true",
                        help="only verify that the existing file matches the locked sources")
    args = parser.parse_args()
    root = project_root()
    output = args.output if args.output.is_absolute() else root / args.output
    text = json.dumps(build_final_results(root), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if output.read_text("utf-8") != text:
            raise SystemExit(f"{output} is out of date; rerun without --check")
        print(f"OK {output}")
        return
    output.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
