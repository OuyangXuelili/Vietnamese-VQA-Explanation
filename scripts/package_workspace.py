"""Bundle the exported React site, inference API and verified research examples."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from vqa_explanation.demo.comparison import ComparisonSite
from vqa_explanation.demo.multi_model import validate_model_assets
from vqa_explanation.utils.environment import project_root
from vqa_explanation.utils.run_provenance import sha256_file


def verify_assets_archive(path, registry):
    required = {f"{model}/{name}" for model in ("m1", "m2", "m3", "m4")
                for name in ("adapter_config.json", "adapter_model.safetensors",
                             "validation_manifest.json")} | {"m1/selection.json"}
    digest = sha256_file(path)
    with zipfile.ZipFile(path) as archive, TemporaryDirectory() as directory:
        entries = [entry for entry in archive.infolist() if not entry.is_dir()]
        if (len(entries) != len(required) or {entry.filename for entry in entries} != required
                or sum(entry.file_size for entry in entries) > 512 * 1024**2):
            raise ValueError("Assets ZIP must contain only the complete M1–M4 assets")
        for entry in entries:
            target = Path(directory) / entry.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)
        validate_model_assets(Path(directory), registry)
    if sha256_file(path) != digest:
        raise ValueError("Assets ZIP changed while it was being verified")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--assets-zip", type=Path, required=True,
                        help="Verified M1–M4 ZIP supplied with this release")
    args = parser.parse_args()
    root = project_root()
    notebook_path = args.output.with_name("15_demo_react.ipynb")
    if notebook_path.exists() or args.output.exists():
        parser.error("Choose an unused release directory for the notebook and ZIP")
    if args.output.name == args.assets_zip.name:
        parser.error("Web and assets ZIPs must have different filenames")
    site = ComparisonSite(args.comparison)
    web = root / "web/out"
    if not (web / "index.html").is_file() or not (web / "_next/static").is_dir():
        parser.error("Build web/out with VQA_STATIC_EXPORT=1 first")
    registry = yaml.safe_load((root / "configs/demo/live_models.yaml").read_text("utf-8"))
    assets_digest = verify_assets_archive(args.assets_zip, registry)
    files = [*sorted(web.rglob("*")), *sorted((root / "src/vqa_explanation").rglob("*.py")),
             root / "configs/demo/live_models.yaml", root / "scripts/run_workspace.py",
             root / "requirements-cloud-preference.txt", root / "requirements-cloud-demo.txt",
             root / "pyproject.toml", root / "README.md"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in files:
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    raise ValueError(f"Unexpected path in release: {path.name}")
                if path.is_file():
                    bundle.write(path, path.relative_to(root).as_posix())
            for name in sorted(site.files):
                bundle.writestr(f"comparison/{name}", site.file(name).read_bytes())
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    notebook = json.loads((root / "notebooks/15_demo_react.ipynb").read_text("utf-8"))
    cell = notebook["cells"][1]
    settings = {"WEB_ZIP": f"Path({('/content/' + args.output.name)!r})",
                "WEB_SHA256": repr(digest),
                "ASSETS_ZIP": f"Path({('/content/' + args.assets_zip.name)!r})",
                "ASSETS_SHA256": repr(assets_digest)}
    source = []
    for line in cell["source"]:
        name = line.partition(" = ")[0]
        source.append(f"{name} = {settings[name]}\n" if name in settings else line)
    cell["source"] = source
    with notebook_path.open("x", encoding="utf-8") as stream:
        json.dump(notebook, stream, ensure_ascii=False, indent=1)
    print(digest, args.output.name)


if __name__ == "__main__":
    main()
