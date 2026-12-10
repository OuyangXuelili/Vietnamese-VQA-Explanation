"""Package the combined Gradio app without private weights or credentials."""

import argparse
import json
import re
import shutil
import zipfile
from pathlib import Path

from package_source import ARCHIVE_ROOT, verify_source_archive

from vqa_explanation.utils.environment import project_root
from vqa_explanation.utils.run_provenance import sha256_file, source_fingerprints

SPACE_FILES = (
    "app.py", "interface.py", "style.css", "README.md", "requirements.txt",
)
SHARED_FILES = (
    "app/static/theme.css",
    "app/static/demo.css",
    "app/static/comparison.css",
    "app/static/comparison.html",
    "app/static/comparison.js",
    "src/vqa_explanation/demo/comparison.py",
)


def package_space(source, revision, output, *, root=None, comparison_dir=None):
    root = Path(root or project_root())
    source, output = Path(source), Path(output)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Require an immutable Hub assets revision")
    if output.exists():
        raise FileExistsError(output)
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read(ARCHIVE_ROOT + "SOURCE_MANIFEST.json"))
        required = {
            *source_fingerprints(root),
            "src/vqa_explanation/demo/multi_model.py",
            "configs/demo/live_models.yaml",
            "scripts/bootstrap_cloud_source.py",
            *(f"app/space/{name}" for name in SPACE_FILES),
            *SHARED_FILES,
        }
        for name in sorted(required):
            if manifest.get(name) != sha256_file(root / name):
                raise ValueError(f"Source release differs from the app: {name}")
    verify_source_archive(source, manifest)
    comparison = None
    if comparison_dir is not None:
        from vqa_explanation.demo.comparison import ComparisonSite

        comparison = ComparisonSite(comparison_dir).inline_data()
    output.mkdir(parents=True)
    for name in SPACE_FILES:
        shutil.copyfile(root / "app/space" / name, output / name)
    shutil.copyfile(source, output / "source.zip")
    shutil.copyfile(
        root / "scripts/bootstrap_cloud_source.py", output / "bootstrap_cloud_source.py"
    )
    deployment = {
        "source_sha256": sha256_file(source),
        "assets_repo": "Ouyangxuelili/vietnamese-vqa-m1-demo-assets",
        "assets_revision": revision,
    }
    if comparison is not None:
        path = output / "comparison.json"
        path.write_text(json.dumps(comparison, ensure_ascii=False), encoding="utf-8")
        deployment["comparison_sha256"] = sha256_file(path)
    (output / "deployment.json").write_text(
        json.dumps(deployment, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "output": str(output),
        **deployment,
        "files": {p.name: sha256_file(p) for p in sorted(output.iterdir())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--assets-revision", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--comparison-dir", type=Path, help="Verified frozen results to include without an iframe"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            package_space(
                args.source,
                args.assets_revision,
                args.output_dir,
                comparison_dir=args.comparison_dir,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
