"""Export a verified comparison site for static hosting or the M1 web app."""

import argparse
import json
from pathlib import Path

from vqa_explanation.demo.comparison import package_comparison
from vqa_explanation.utils.environment import project_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=project_root() / "configs/demo/comparison.yaml"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--live-url", help="Optional temporary HTTPS link; never include a password"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            package_comparison(args.config, args.output_dir, live_url=args.live_url),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
