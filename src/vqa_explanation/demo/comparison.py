"""Package frozen validation examples for the web without running a model."""

import base64
import json
import math
import re
import shutil
from pathlib import Path
from statistics import mean
from urllib.parse import urlsplit

import yaml
from PIL import Image, ImageOps

from vqa_explanation.data.io import read_jsonl
from vqa_explanation.evaluation.answer_metrics import exact_match, token_f1
from vqa_explanation.evaluation.explanation_metrics import rouge_l_f1
from vqa_explanation.evaluation.rubric_calibration import check_new_output
from vqa_explanation.evaluation.semantic_metrics import _validated_semantic_report
from vqa_explanation.inference.export import validate_saved_predictions
from vqa_explanation.utils.environment import project_root
from vqa_explanation.utils.run_provenance import sha256_file

SCHEMA = "vqa_comparison_site_v1"
METRICS = ("exact_match", "token_f1", "rouge_l", "bertscore")
STATIC_FILES = ("theme.css", "comparison.html", "comparison.js", "comparison.css", "demo.css")


def _read_source(root, entry, sources):
    path = (root / entry["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Comparison source is missing or outside the project")
    digest = sha256_file(path)
    if digest != entry["sha256"]:
        raise ValueError(f"Comparison source checksum mismatch: {entry['path']}")
    sources[path.relative_to(root).as_posix()] = digest
    return path


def _load_model(root, spec, annotations, sources):
    paths = {
        key: _read_source(root, spec[key], sources)
        for key in ("predictions", "manifest", "metrics")
    }
    rows = list(read_jsonl(paths["predictions"]))
    manifest = json.loads(paths["manifest"].read_text("utf-8"))
    if len(validate_saved_predictions(rows, annotations, manifest)) != len(annotations):
        raise ValueError("Comparison needs a complete prediction export")
    inputs, protocol = manifest["inputs"], manifest["protocol"]
    if inputs["split"] != "validation" or inputs["experiment_id"] != spec["experiment_id"]:
        raise ValueError("Comparison model or split differs from its config")
    report = json.loads(paths["metrics"].read_text("utf-8"))
    semantic, semantic_protocol = _validated_semantic_report(
        report,
        label=spec["id"],
        expected_predictions_sha256=sha256_file(paths["predictions"]),
        expected_split="validation",
    )
    indexed = {row["question_id"]: row for row in rows}
    if set(semantic) != set(indexed) or any(
        semantic[qid]["image_id"] != row["image_id"] for qid, row in indexed.items()
    ):
        raise ValueError("Semantic items differ from prediction IDs or images")
    per_item = {}
    for row in rows:
        qid = row["question_id"]
        per_item[qid] = {
            "exact_match": exact_match(row["prediction_answer"], row["reference_answer"]),
            "token_f1": token_f1(row["prediction_answer"], row["reference_answer"]),
            "rouge_l": rouge_l_f1(row["prediction_explanation"], row["reference_explanations"]),
            "bertscore": semantic[qid]["f1"],
        }
    aggregate = {key: mean(item[key] for item in per_item.values()) for key in METRICS}
    for stored, key in (
        ("exact_match", "exact_match"),
        ("token_f1", "token_f1"),
        ("explanation_rouge_l_f1", "rouge_l"),
    ):
        if not math.isclose(report[stored], aggregate[key], abs_tol=1e-12):
            raise ValueError("Stored metric differs from the complete prediction export")
    public = {key: spec[key] for key in ("id", "label", "method")}
    public.update(
        metrics=aggregate,
        identity={
            key: inputs[key] for key in ("experiment_id", "model_id", "model_revision", "seed")
        },
        protocol=protocol,
    )
    return public, indexed, per_item, semantic_protocol


def package_comparison(config_path, output, *, root=None, live_url=None, static_dir=None):
    root = (Path(root) if root else project_root()).resolve()
    static = Path(static_dir) if static_dir else root / "app/static"
    sources = {}
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text("utf-8"))
    if config.get("schema") != SCHEMA or not config.get("groups"):
        raise ValueError("Require a comparison-site config with study groups")
    if live_url:
        parsed = urlsplit(live_url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Live demo link must be HTTPS without credentials or query")
    annotations_path = _read_source(root, config["annotations"], sources)
    annotations = list(read_jsonl(annotations_path))
    records = {row["question_id"]: row for row in annotations}
    if (
        len(records) != len(annotations)
        or not records
        or any(row["split"] != "validation" for row in annotations)
    ):
        raise ValueError("Require unique validation annotations")
    sample_path = _read_source(root, config["sample"], sources)
    sample = json.loads(sample_path.read_text("utf-8"))
    ids = sample["question_ids"]
    if (
        sample.get("split") != "validation"
        or sample.get("count") != len(ids)
        or not 1 <= len(ids) <= 200
        or len(set(ids)) != len(ids)
        or not set(ids).issubset(records)
    ):
        raise ValueError("Invalid frozen comparison sample")
    image_root = (root / config["image_root"]).resolve()
    groups, image_sources = [], {}
    group_ids = set()
    for group in config["groups"]:
        if not re.fullmatch(r"[a-z0-9_]+", group["id"]) or group["id"] in group_ids:
            raise ValueError("Study groups need unique safe IDs")
        group_ids.add(group["id"])
        models, predictions, scores, common, semantic_common = [], {}, {}, None, None
        for spec in group["models"]:
            if not re.fullmatch(r"m[0-4]", spec["id"]) or spec["id"] in predictions:
                raise ValueError("Study models need unique M0–M4 IDs")
            public, rows, per_item, semantic_protocol = _load_model(
                root, spec, annotations, sources
            )
            comparison = {
                "protocol": public["protocol"],
                **{key: public["identity"][key] for key in ("model_id", "model_revision", "seed")},
            }
            if common is not None and comparison != common:
                raise ValueError("Do not mix inference protocols inside one study group")
            semantic_identity = {
                key: semantic_protocol.get(key)
                for key in (
                    "model_id",
                    "model_revision",
                    "num_layers",
                    "idf",
                    "rescale_with_baseline",
                    "use_fast_tokenizer",
                    "reference_aggregation",
                )
            }
            if semantic_common is not None and semantic_identity != semantic_common:
                raise ValueError("Do not mix semantic metric protocols")
            common, semantic_common = comparison, semantic_identity
            models.append(public)
            predictions[spec["id"]], scores[spec["id"]] = rows, per_item
        if len(models) < 2:
            raise ValueError("A study comparison needs at least two models")
        cases = []
        for qid in ids:
            record, outputs = records[qid], {}
            image_path = (image_root / record["image_path"]).resolve()
            if not image_path.is_relative_to(image_root) or not image_path.is_file():
                raise ValueError("Comparison image is missing or outside its root")
            digest = image_sources.get(image_path) or sha256_file(image_path)
            for model in models:
                mid = model["id"]
                row = predictions[mid][qid]
                if row["image_sha256"] != digest:
                    raise ValueError("Comparison image checksum mismatch")
                outputs[mid] = {
                    "answer": row["prediction_answer"],
                    "explanation": row["prediction_explanation"],
                    "raw_output": row["raw_output"],
                    "format_valid": row["format_valid"],
                    "latency_seconds": row["latency_seconds"],
                    "scores": scores[mid][qid],
                }
            image_sources[image_path] = digest
            cases.append(
                {
                    "question_id": qid,
                    "image_id": record["image_id"],
                    "question": record["question"],
                    "image": f"images/{digest}.jpg",
                    "reference_answer": record["answer"],
                    "reference_explanations": record["explanations"],
                    "outputs": outputs,
                }
            )
        groups.append(
            {key: group[key] for key in ("id", "title", "note")}
            | {
                "n": len(annotations),
                "n_images": len({r["image_id"] for r in annotations}),
                "models": models,
                "cases": cases,
            }
        )
    output = check_new_output(output, (config_path, image_root, *image_sources))
    staging = output.with_name(output.name + ".partial")
    if staging.exists():
        raise FileExistsError(staging)
    staging.mkdir(parents=True)
    (staging / "images").mkdir()
    (staging / "assets").mkdir()
    for path, digest in image_sources.items():
        with Image.open(path) as source:
            thumbnail = ImageOps.exif_transpose(source).convert("RGB")
            thumbnail.thumbnail((640, 480))
            thumbnail.save(staging / "images" / f"{digest}.jpg", quality=85)
    if any(sha256_file(root / name) != digest for name, digest in sources.items()):
        raise ValueError("Comparison inputs changed during packaging")
    if any(sha256_file(path) != digest for path, digest in image_sources.items()):
        raise ValueError("Comparison images changed during packaging")
    for name in STATIC_FILES:
        dest = staging / ("index.html" if name == "comparison.html" else f"assets/{name}")
        shutil.copyfile(static / name, dest)
    data = {
        "schema": SCHEMA,
        "sample": {key: sample[key] for key in ("count", "seed", "split")},
        "live_url": live_url,
        "groups": groups,
    }
    (staging / "data.json").write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    (staging / "Dockerfile").write_text(
        "FROM nginx:stable-alpine\n"
        "COPY standalone.html /usr/share/nginx/html/index.html\n"
        "EXPOSE 80\n",
        "utf-8",
    )
    provenance = {
        "schema": SCHEMA,
        "inputs": sources,
        "config_sha256": sha256_file(config_path),
        "images": {
            path.relative_to(image_root).as_posix(): digest
            for path, digest in image_sources.items()
        },
        "files": {
            p.relative_to(staging).as_posix(): sha256_file(p)
            for p in sorted(staging.rglob("*"))
            if p.is_file()
        },
    }
    offline = json.loads(json.dumps(data))
    offline["provenance"] = {
        key: provenance[key] for key in ("schema", "inputs", "config_sha256", "images")
    }
    for group in offline["groups"]:
        for case in group["cases"]:
            image = (staging / case["image"]).read_bytes()
            case["image"] = "data:image/jpeg;base64," + base64.b64encode(image).decode()
    html = (staging / "index.html").read_text("utf-8")
    for name in ("theme.css", "demo.css", "comparison.css"):
        html = html.replace(
            f'<link rel="stylesheet" href="assets/{name}">',
            "<style>" + (staging / "assets" / name).read_text("utf-8") + "</style>",
        )
    html = html.replace('<script src="assets/comparison.js" defer></script>', "")
    encoded = json.dumps(offline, ensure_ascii=False).replace("<", "\\u003c")
    encoded = encoded.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    scripts = (
        '<script type="application/json" id="comparison-data">'
        + encoded
        + "</script>"
        + "<script>"
        + (staging / "assets/comparison.js").read_text("utf-8")
        + "</script>"
    )
    (staging / "standalone.html").write_text(html.replace("</body>", scripts + "</body>"), "utf-8")
    provenance["files"]["standalone.html"] = sha256_file(staging / "standalone.html")
    (staging / "provenance.json").write_text(json.dumps(provenance, indent=2), "utf-8")
    (staging / "README.md").write_text(
        "---\ntitle: Vietnamese VQA\nsdk: static\napp_file: standalone.html\n---\n\n"
        "# Hỏi đáp ảnh tiếng Việt\n\n"
        "Kết quả validation đã lưu của M0–M4. Không huấn luyện hoặc suy luận trong trang này.\n\n"
        "Dữ liệu: ViVQA-X, ảnh COCO. Backbone: Qwen2.5-VL-3B-Instruct.\n"
        "Nguồn và checksum: provenance.json.\n",
        "utf-8",
    )
    staging.rename(output)
    return {
        "schema": SCHEMA,
        "output": str(output),
        "groups": len(groups),
        "examples_per_group": len(ids),
        "images": len(image_sources),
        "data_sha256": sha256_file(output / "data.json"),
    }


class ComparisonSite:
    """Serve only verified files from a prebuilt, read-only site."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        manifest = json.loads((self.folder / "provenance.json").read_text("utf-8"))
        if manifest.get("schema") != SCHEMA:
            raise ValueError("Unknown comparison site")
        self.files = dict(manifest["files"])
        self.files["provenance.json"] = sha256_file(self.folder / "provenance.json")
        required = {
            "index.html",
            "data.json",
            "assets/comparison.js",
            "assets/comparison.css",
            "assets/demo.css",
        }
        if not required.issubset(self.files):
            raise ValueError("Comparison site is incomplete")
        for name in self.files:
            self.file(name)

    def file(self, name):
        if name not in self.files:
            raise FileNotFoundError(name)
        path = (self.folder / name).resolve()
        if not path.is_relative_to(self.folder) or sha256_file(path) != self.files[name]:
            raise ValueError("Comparison site file changed or escapes its folder")
        return path

    def inline_data(self):
        """Read verified results and thumbnails for the embedded viewer."""
        data = json.loads(self.file("data.json").read_text("utf-8"))
        manifest = json.loads(self.file("provenance.json").read_text("utf-8"))
        data["provenance"] = {
            key: manifest[key] for key in ("schema", "inputs", "config_sha256", "images")
        }
        for group in data["groups"]:
            for case in group["cases"]:
                case["original_image_sha256"] = Path(case["image"]).stem
                case["image_is_preview"] = True
                image = self.file(case["image"]).read_bytes()
                case["image"] = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
        return data
