"""Check that the authenticated demo serves the expected model and mode."""

import argparse
import base64
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def check_health(url, user, password, *, mode="live"):
    if not user or not password:
        raise ValueError("Demo health check requires both authentication variables")
    token = base64.b64encode(f"{user}:{password}".encode()).decode()
    request = Request(url, headers={"Authorization": "Basic " + token})
    with urlopen(request, timeout=5) as response:
        info = json.load(response)
    if (info.get("mode") != mode or info.get("experiment_id") != "M1_SFT"
            or info.get("model_id") != "Qwen/Qwen2.5-VL-3B-Instruct"
            or info.get("model_revision") != "66285546d2b821cf421d4f5eb2576359d3770cd3"):
        raise ValueError("Demo model, revision or mode differs from the selected M1")
    return {"status": "ready", "mode": mode, "experiment_id": "M1_SFT"}


def check_workspace_health(url, password, *, live=True):
    from gradio_client import Client

    from vqa_explanation.demo.multi_model import MODEL_IDS

    client = Client(url, auth=("demo", password) if password else None, verbose=False)
    info = client.predict(api_name="/health")
    if (info.get("schema") != "vqa_demo_health_v1"
            or info.get("mode") != ("live" if live else "results_only")
            or info.get("ready") is not live
            or set(info.get("models", [])) != set(MODEL_IDS)
            or info.get("model_id") != "Qwen/Qwen2.5-VL-3B-Instruct"
            or info.get("model_revision") != "66285546d2b821cf421d4f5eb2576359d3770cd3"):
        raise ValueError("Workspace model, revision or mode differs from M0–M4")
    return {"status": "ready", "mode": info["mode"], "models": info["models"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", action="store_true")
    parser.add_argument("--results-only", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    args = parser.parse_args()
    try:
        if args.workspace:
            result = check_workspace_health(args.url, os.getenv("VQA_DEMO_PASSWORD"),
                                            live=not args.results_only)
        else:
            result = check_health(args.url + "/api/info", os.getenv("VQA_DEMO_USER"),
                                  os.getenv("VQA_DEMO_PASSWORD"),
                                  mode=os.getenv("VQA_DEMO_MODE", "live"))
    except (ValueError, HTTPError, URLError, TimeoutError) as error:
        print(f"Demo is not ready: {type(error).__name__}")
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
