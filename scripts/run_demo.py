"""Serve saved validation examples locally, or M1 inference on a CUDA runtime."""

import argparse
import os
from pathlib import Path

import yaml

from vqa_explanation.demo.colab import proxy_policy
from vqa_explanation.demo.service import ReplayService, load_live_service
from vqa_explanation.utils.environment import load_environment, project_root
from vqa_explanation.utils.model_loading import validate_loading_profile


def resolve_path(value: str) -> Path:
    expanded = os.path.expandvars(value)
    if "$" in expanded or "%" in expanded:
        raise ValueError("Unresolved variable in demo path")
    path = Path(expanded)
    return path if path.is_absolute() else project_root() / path


def launch_settings(host: str, port: int, colab_origin: str | None = None,
                    colab_frame_origin: str | None = None) -> dict:
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    user, password = os.getenv("VQA_DEMO_USER"), os.getenv("VQA_DEMO_PASSWORD")
    if bool(user) != bool(password):
        raise ValueError("Set both VQA_DEMO_USER and VQA_DEMO_PASSWORD")
    if host not in {"127.0.0.1", "localhost", "::1"} and not user:
        raise ValueError("A non-loopback server requires demo authentication and HTTPS forwarding")
    settings = {"auth": (user, password) if user else None}
    if colab_origin:
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Colab proxy mode must listen on loopback only")
        settings["colab_origin"] = proxy_policy(colab_origin, port, colab_frame_origin)["origin"]
        settings["colab_frame_origin"] = colab_frame_origin
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("replay", "live"), default="replay")
    parser.add_argument("--config", type=Path, default=resolve_path("configs/demo/m1.yaml"))
    parser.add_argument("--environment", type=Path,
                        default=resolve_path("configs/environments/local_full.yaml"))
    parser.add_argument("--adapter", type=Path, help="M1 checkpoint directory in the GPU runtime")
    parser.add_argument("--loading-profile", type=Path,
                        help="Explicit deployment profile; keep benchmark evidence unchanged")
    parser.add_argument("--comparison-dir", type=Path,
                        default=os.getenv("VQA_COMPARISON_SITE"),
                        help="Verified saved-result site, separate from model assets")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--colab-origin", help="Exact private proxyPort HTTPS origin")
    parser.add_argument("--colab-frame-origin", help="Exact origin of the current output cell")
    args = parser.parse_args()
    if bool(args.colab_origin) != bool(args.colab_frame_origin):
        parser.error("Provide both the private Colab proxy and output-frame origins")
    if args.colab_origin and args.mode != "live":
        parser.error("Colab proxy mode requires live inference")
    if args.loading_profile and args.mode != "live":
        parser.error("A loading profile requires live inference")
    settings = launch_settings(args.host, args.port, args.colab_origin, args.colab_frame_origin)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    predictions = resolve_path(config["predictions"])
    manifest = resolve_path(config["manifest"])
    if args.mode == "replay":
        environment = load_environment(args.environment)
        service = ReplayService(predictions, manifest, resolve_path(config["annotations"]),
                                environment["image_root"], resolve_path(config["selection"]),
                                count=config["examples"])
    else:
        if args.adapter is None:
            parser.error("Live mode requires --adapter; never train/load on CPU implicitly")
        profile = (validate_loading_profile(yaml.safe_load(
            args.loading_profile.read_text(encoding="utf-8")))
                   if args.loading_profile else None)
        service = load_live_service(args.adapter, resolve_path(config["selection"]), manifest,
                                    loading_profile=profile)
    import uvicorn

    from vqa_explanation.demo.web import create_app

    print(f"Demo mode: {service.mode}; http://{args.host}:{args.port}; no training", flush=True)
    app = create_app(service, comparison_dir=args.comparison_dir, **settings)
    uvicorn.run(app, host=args.host, port=args.port, workers=1,
                access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
