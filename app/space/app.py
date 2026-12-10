"""Run the shared M0–M4 interface from source or a verified Space package."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def source_tree(here):
    if (here / "deployment.json").is_file():
        from bootstrap_cloud_source import restore_source

        deployment = json.loads((here / "deployment.json").read_text("utf-8"))
        source = restore_source(here / "source.zip", deployment["source_sha256"], here / ".source")
        return source, deployment
    source = here.parents[1]
    if not (source / "src/vqa_explanation").is_dir():
        raise ValueError("Require a project checkout or a complete Space package")
    return source, None


def download_assets(registry, deployment, root, token):
    from huggingface_hub import hf_hub_download

    from vqa_explanation.utils.run_provenance import sha256_file

    for key, entry in registry["models"].items():
        if key == "m0":
            continue
        expected_files = {
            **entry["adapter_files"],
            "validation_manifest.json": entry["manifest_sha256"],
        }
        if key == "m1":
            expected_files["selection.json"] = registry["selection_sha256"]
        for name, expected in expected_files.items():
            remote = name if key == "m1" else f"{key}/{name}"
            cached = Path(
                hf_hub_download(
                    deployment["assets_repo"],
                    remote,
                    revision=deployment["assets_revision"],
                    token=token,
                )
            )
            if sha256_file(cached) != expected:
                raise ValueError(f"Asset checksum mismatch: {key}/{name}")
            target = root / key / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, target)


def launch_settings(host, port, password, *, live, hosted):
    host = host or ("0.0.0.0" if hosted else "127.0.0.1")
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    if password is not None and not password.strip():
        raise ValueError("Demo password must not be empty")
    if live and host not in {"127.0.0.1", "localhost", "::1"} and not password:
        raise ValueError("Public live inference requires VQA_DEMO_PASSWORD and HTTPS forwarding")
    return {
        "server_name": host,
        "server_port": port,
        "auth": ("demo", password) if password else None,
    }


def comparison_payload(here, directory, deployment):
    if directory:
        from vqa_explanation.demo.comparison import ComparisonSite

        return ComparisonSite(directory).inline_data()
    if deployment and deployment.get("comparison_sha256"):
        from vqa_explanation.utils.run_provenance import sha256_file

        path = here / "comparison.json"
        if not path.is_file() or sha256_file(path) != deployment["comparison_sha256"]:
            raise ValueError("Comparison payload checksum mismatch")
        return json.loads(path.read_text("utf-8"))
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--assets-dir", type=Path, help="Verified local M1–M4 assets; no Hub token")
    mode.add_argument("--download-assets", type=Path, help="Download pinned M1–M4 assets here")
    mode.add_argument("--results-only", action="store_true", help="Never load a model")
    parser.add_argument(
        "--inspect-assets", action="store_true", help="Check hashes and exit on CPU"
    )
    parser.add_argument(
        "--comparison-dir", type=Path, help="Verified saved-result site for the integrated viewer"
    )
    parser.add_argument("--host", help="Local default: 127.0.0.1; Space default: 0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Open a temporary Gradio HTTPS link")
    parser.add_argument("--colab-origin", help="Exact authenticated Colab proxy URL")
    parser.add_argument("--decoding-profile", choices=("original", "latin_script_v1"),
                        help="Override the demo-only decoding profile")
    args = parser.parse_args(argv)
    if args.inspect_assets and args.assets_dir is None:
        parser.error("--inspect-assets requires --assets-dir")
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    source, deployment = source_tree(here)
    sys.path.insert(0, str(source / "src"))

    import yaml

    from vqa_explanation.demo.gpu_status import exception_status, status_payload
    from vqa_explanation.demo.multi_model import load_multi_live_service, validate_model_assets

    registry = yaml.safe_load((source / "configs/demo/live_models.yaml").read_text("utf-8"))
    if args.decoding_profile:
        registry["demo_decoding_profile"] = args.decoding_profile
    if args.inspect_assets:
        manifests = validate_model_assets(args.assets_dir, registry)
        print(
            json.dumps(
                {
                    "status": "assets_verified",
                    "models": list(manifests),
                    "gpu_inference_verified": False,
                }
            )
        )
        return

    token, password = os.environ.get("VQA_M1_TOKEN"), os.environ.get("VQA_DEMO_PASSWORD")
    if args.share and not password:
        parser.error("--share requires VQA_DEMO_PASSWORD")
    root = (args.assets_dir or args.download_assets or (here / ".assets")).resolve()
    live = not args.results_only and bool(
        args.assets_dir or args.download_assets or (deployment and token and password))
    settings = launch_settings(args.host, args.port, password, live=live, hosted=bool(deployment))
    if args.colab_origin:
        from vqa_explanation.demo.colab import workspace_proxy_origin

        if settings["server_name"] not in {"127.0.0.1", "localhost", "::1"} or args.share:
            parser.error("Colab proxy mode requires loopback hosting without --share")
        settings["root_path"] = workspace_proxy_origin(args.colab_origin, args.port)
    comparison = comparison_payload(here, args.comparison_dir, deployment)
    service = None
    if deployment:
        import spaces

    if live:
        if not args.assets_dir:
            assets = deployment or registry["assets"]
            download_assets(registry, assets, root, token)
        service = load_multi_live_service(root, registry, decoding_profile=args.decoding_profile)
    else:
        print("Chỉ xem kết quả. Dùng --assets-dir trên máy GPU hoặc cấu hình Space secrets.")

    import gradio as gr
    from interface import create_interface, read_request, render_results, result_payload

    from vqa_explanation.demo.service import DemoError

    def run_on_gpu(data, question, selected):
        return service.predict_many(data, question, selected)

    if deployment:
        run_on_gpu = spaces.GPU(
            duration=lambda data, question, selected: min(180, max(30, 30 * len(selected))),
        )(run_on_gpu)

    runtime_state = status_payload(
        "live" if live else "configuration_missing",
        "service_ready" if live else "backend_not_configured",
        "GPU sẵn sàng để hỏi ảnh mới." if live
        else "GPU chưa được kích hoạt; chỉ xem kết quả đã lưu.",
    )

    def predict(image_path, question, selected):
        if service is None:
            runtime_state.update(status_payload(
                "configuration_missing", "backend_not_configured",
                "GPU chưa được kích hoạt; chỉ xem kết quả đã lưu.",
            ))
            raise gr.Error(runtime_state["message"])
        try:
            data, question, selected = read_request(image_path, question, selected)
            results = run_on_gpu(data, question, selected)
            runtime_state.update(status_payload(
                "live", "inference_succeeded", "GPU sẵn sàng để hỏi ảnh mới.",
            ))
            return render_results(results), result_payload(data, question, service, results)
        except DemoError as error:
            runtime_state.update(exception_status(error))
            raise gr.Error(str(error)) from error
        except Exception as error:
            runtime_state.update(exception_status(error))
            raise gr.Error(runtime_state["message"]) from error

    static = source / "app/static"
    demo = create_interface(
        predict, registry, ready=service is not None, comparison_data=comparison, static_dir=static,
        runtime_state=runtime_state,
    )
    styles = "\n".join(
        (static / name).read_text("utf-8") for name in ("theme.css", "comparison.css")
    )
    styles += "\n" + (here / "style.css").read_text("utf-8")
    demo.launch(
        **settings,
        share=args.share,
        max_file_size="6mb",
        show_error=False,
        footer_links=[],
        ssr_mode=False,
        css=styles,
        theme=gr.themes.Base(
            primary_hue="slate", neutral_hue="slate",
            font=[gr.themes.Font(name) for name in ("Segoe UI", "Arial", "sans-serif")]
        ),
        blocked_paths=[
            str(source),
            str(root),
            str(here / "source.zip"),
            str(here / "deployment.json"),
            str(here / "bootstrap_cloud_source.py"),
        ],
    )


if __name__ == "__main__":
    main()
