"""Chạy API local cho giao diện web riêng."""

import argparse
import os
from pathlib import Path

import uvicorn
import yaml
from fastapi.staticfiles import StaticFiles

from vqa_explanation.demo.colab import workspace_proxy_policy
from vqa_explanation.demo.comparison import ComparisonSite
from vqa_explanation.demo.multi_model import load_multi_live_service
from vqa_explanation.demo.remote_workspace import RemoteWorkspace
from vqa_explanation.demo.workspace_api import create_workspace_api
from vqa_explanation.utils.environment import project_root


def main():
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=17881)
    parser.add_argument("--frontend-origin", help="Địa chỉ giao diện local")
    parser.add_argument("--serve-web", action="store_true", help="Phục vụ bản React trong web/out")
    parser.add_argument("--colab-origin", help="URL HTTPS do Colab cấp cho cổng web")
    parser.add_argument("--comparison", type=Path,
                        default=root / "artifacts/deployment_20261129/language_comparison")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--gpu-url", help="URL HTTPS của Space dự án hoặc phiên Gradio Colab")
    backend.add_argument("--assets", type=Path, help="Thư mục adapter M0–M4 đã kiểm checksum")
    parser.add_argument("--registry", type=Path, default=root / "configs/demo/live_models.yaml")
    args = parser.parse_args()
    if args.colab_origin and not args.serve_web:
        parser.error("--colab-origin requires --serve-web")
    proxy = workspace_proxy_policy(args.colab_origin, args.port) if args.colab_origin else None
    static = root / "web/out"
    if args.serve_web and not (static / "index.html").is_file():
        parser.error("Build the static React frontend before starting the web service")
    comparison = ComparisonSite(args.comparison)
    service = None
    remote = None
    if args.assets or args.gpu_url:
        registry = yaml.safe_load(args.registry.read_text("utf-8"))
    if args.gpu_url:
        remote = RemoteWorkspace(args.gpu_url, registry, os.getenv("VQA_DEMO_PASSWORD"))
    elif args.assets:
        service = load_multi_live_service(args.assets, registry)
    frontend_port = args.port if args.serve_web else 17880
    frontend_origin = args.frontend_origin or f"http://127.0.0.1:{frontend_port}"
    app = create_workspace_api(service, remote=remote, comparison=comparison,
                               frontend_origin=frontend_origin, colab_proxy=proxy)
    if args.serve_web:
        app.mount("/", StaticFiles(directory=static, html=True), name="web")
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
