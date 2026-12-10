import asyncio
import base64
import hashlib
import io
import threading
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from vqa_explanation.demo.colab import workspace_proxy_policy
from vqa_explanation.demo.remote_workspace import PROJECT_HOST, RemoteWorkspace
from vqa_explanation.demo.service import DemoError
from vqa_explanation.demo.workspace_api import create_workspace_api


def client_for(*args, **kwargs):
    return TestClient(create_workspace_api(*args, **kwargs), base_url="http://127.0.0.1")


@pytest.fixture
def payload():
    image = io.BytesIO()
    Image.new("RGB", (8, 8), "green").save(image, format="PNG")
    return {"image_base64": base64.b64encode(image.getvalue()).decode(),
            "question": "  Trong ảnh có màu gì?  ", "models": ["m1", "m3"]}


class Service:
    def __init__(self):
        self.calls = []

    def info(self):
        return {"mode": "live", "models": {}, "model_revision": "frozen"}

    def predict_many(self, data, question, models):
        self.calls.append((data, question, models))
        return [{"model": key, "status": "ok", "raw_output": "Đáp án: xanh"} for key in models]


def test_private_react_site_accepts_its_own_colab_origin(payload):
    origin = "https://8780-gpu-t4-worker-b.us-west1.prod.r.colab.dev"
    policy = workspace_proxy_policy(origin, 8780)
    client = TestClient(create_workspace_api(Service(), colab_proxy=policy), base_url=origin)
    assert client.post("/api/predict", json=payload, headers={"Origin": origin}).status_code == 200
    assert client.post("/api/predict", json=payload,
                       headers={"Origin": "https://other.example"}).status_code == 403
    assert client.get("/api/health", headers={"Host": "other.example"}).status_code == 403


def test_live_api_preserves_original_bytes_question_and_model_order(payload):
    service = Service()
    client = client_for(service)
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    value = response.json()
    original = base64.b64decode(payload["image_base64"])
    assert service.calls == [(original, payload["question"].strip(), payload["models"])]
    assert value["image_sha256"] == hashlib.sha256(original).hexdigest()
    assert value["question"] == payload["question"].strip()
    assert value["models"] == ["m1", "m3"]
    assert value["runtime"]["model_revision"] == "frozen"


@pytest.mark.parametrize("change", [{"models": ["m9"]}, {"models": ["m1", "m1"]},
    {"question": " "}, {"image_base64": "!"}, {"image_base64": "YQ=="},
    {"question": "a" * 501}, {"extra": True}])
def test_invalid_request_never_reaches_gpu(payload, change):
    service = Service()
    client = client_for(service)
    assert client.post("/api/predict", json={**payload, **change}).status_code == 400
    assert not service.calls


def test_results_only_reports_unavailable_without_fabricated_answer(payload):
    client = client_for()
    health = client.get("/api/health").json()
    assert health["ready"] is False
    assert health["status"] == "configuration_missing"
    assert health["quota"]["status"] == "unknown"
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 503
    assert "GPU" in response.json()["detail"]
    assert "results" not in response.json()


def test_health_exposes_explicit_remote_quota_state():
    class QuotaRemote:
        def health(self):
            return {
                "status": "quota_exhausted",
                "reason": "provider_quota_exhausted",
                "message": "Đã hết hạn mức GPU của dịch vụ.",
                "checked_at": "2026-12-05T10:20:30Z",
                "quota": {"status": "exhausted", "reset_at": "2026-12-06T00:00:00Z"},
            }

    health = client_for(remote=QuotaRemote()).get("/api/health").json()
    assert health["ready"] is False
    assert health["status"] == "quota_exhausted"
    assert health["quota"]["reset_at"].endswith("Z")


def test_research_returns_verified_source_and_reports_mutation():
    class Comparison:
        def inline_data(self):
            if mutated[0]:
                raise ValueError("Hash mismatch")
            return {"schema": "fixture", "outputs": [{"raw_output": "unchanged"}]}
    mutated = [False]
    client = client_for(comparison=Comparison())
    assert client.get("/api/research").json()["outputs"][0]["raw_output"] == "unchanged"
    mutated[0] = True
    assert client.get("/api/research").status_code == 409


def test_origin_host_and_body_limits(payload):
    client = client_for(Service())
    assert client.post("/api/predict", json=payload,
                       headers={"Origin": "https://other.example"}).status_code == 403
    assert client.get("/api/health", headers={"Host": "other.example"}).status_code == 403
    assert client.post("/api/predict", content=b"a" * (9 * 1024 * 1024 + 1),
                       headers={"Content-Type": "application/json"}).status_code == 413
    assert client.post("/api/predict", content="x").status_code == 415


def test_frontend_origin_accepts_both_loopback_names_on_same_port(payload):
    client = client_for(Service())
    for origin in ("http://127.0.0.1:17880", "http://localhost:17880"):
        assert client.post("/api/predict", json=payload,
                           headers={"Origin": origin}).status_code == 200
    for origin in ("http://localhost:17881", "https://localhost:17880",
                   "http://127.0.0.2:17880"):
        assert client.post("/api/predict", json=payload,
                           headers={"Origin": origin}).status_code == 403


def test_service_error_and_timeout_do_not_release_inference_early(payload):
    entered, release = threading.Event(), threading.Event()
    class Waiting(Service):
        def predict_many(self, *_args):
            entered.set()
            release.wait(5)
            return []
    client = client_for(Waiting(), timeout_seconds=0.02)
    try:
        response = client.post("/api/predict", json=payload)
        assert entered.is_set()
        assert response.status_code == 504
        assert not release.is_set()
    finally:
        release.set()
    class Busy(Service):
        def predict_many(self, *_args):
            raise DemoError("GPU bận", 409)
    assert client_for(Busy()).post("/api/predict", json=payload).status_code == 409


def test_timeout_catches_python310_asyncio_exception(monkeypatch, payload):
    async def timeout(awaitable, *_args):
        awaitable.close()
        raise asyncio.TimeoutError()
    monkeypatch.setattr(asyncio, "wait_for", timeout)
    response = client_for(Service()).post("/api/predict", json=payload)
    assert response.status_code == 504

@pytest.fixture
def remote_app(monkeypatch):
    registry = yaml.safe_load(Path("configs/demo/live_models.yaml").read_text("utf8"))
    remote = RemoteWorkspace("https://" + PROJECT_HOST, registry)
    client = MagicMock()
    monkeypatch.setattr(remote, "_client", lambda: client)
    health = {"schema": "vqa_demo_health_v1", "mode": "live", "ready": True,
              **{key: registry[key] for key in ("model_revision", "model_id",
                                                "demo_decoding_profile")},
              "models": list(registry["models"])}
    runtime = {"mode": "live", "inference_protocol": {"max_new_tokens": 128},
               "demo_decoding": {"profile": registry["demo_decoding_profile"]},
               **{key: registry[key] for key in ("models", "model_id", "model_revision")}}
    observed = []
    def submit(*args, api_name):
        job = MagicMock()
        if api_name == "/health":
            job.result.return_value = health
        else:
            data = Path(args[0]["path"]).read_bytes()
            observed.append(data)
            question, models = args[1:]
            job.result.return_value = ("", {
                "question": question, "image_sha256": hashlib.sha256(data).hexdigest(),
                "runtime": runtime, "results": [{"model": key} for key in models],
            })
        return job
    client.submit.side_effect = submit
    return client_for(remote=remote), health, runtime, observed


def test_remote_gpu_keeps_same_image_and_runtime(remote_app, payload):
    api, _, runtime, observed = remote_app
    assert api.get("/api/health").json()["ready"]
    response = api.post("/api/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["runtime"] == runtime
    assert observed == [base64.b64decode(payload["image_base64"])]


def test_inactive_remote_never_receives_image(remote_app, payload):
    api, health, _, observed = remote_app
    health.update(mode="results_only", ready=False)
    assert not api.get("/api/health").json()["ready"]
    assert api.post("/api/predict", json=payload).status_code == 503
    assert not observed


def test_remote_gpu_rejects_different_adapter(remote_app, payload):
    api, _, runtime, _ = remote_app
    runtime["models"] = deepcopy(runtime["models"])
    runtime["models"]["m1"]["adapter_files"] = {}
    assert api.post("/api/predict", json=payload).status_code == 502


def test_cache_replays_real_output_and_marks_it(payload):
    service = Service()
    client = client_for(service)
    first = client.post("/api/predict", json=payload).json()
    second = client.post("/api/predict", json=payload).json()
    assert len(service.calls) == 1
    assert (first["cached"], second["cached"]) == (False, True)
    assert second["results"] == first["results"] and second["runtime"] == first["runtime"]
    assert second["request_id"] != first["request_id"]
    other = client.post("/api/predict", json={**payload, "models": ["m3", "m1"]}).json()
    assert other["cached"] is False and len(service.calls) == 2


def test_cache_skips_failed_results_and_changed_runtime(payload):
    class Failing(Service):
        def predict_many(self, data, question, models):
            self.calls.append(models)
            return [{"model": key, "status": "error", "error": "x"} for key in models]
    failing = Failing()
    client = client_for(failing)
    client.post("/api/predict", json=payload)
    client.post("/api/predict", json=payload)
    assert len(failing.calls) == 2
    service = Service()
    client = client_for(service)
    client.post("/api/predict", json=payload)
    service.info = lambda: {"mode": "live", "models": {}, "model_revision": "changed"}
    assert client.post("/api/predict", json=payload).json()["cached"] is False
    assert len(service.calls) == 2


def test_rate_limit_counts_only_gpu_requests(payload):
    service = Service()
    client = client_for(service, max_requests_per_minute=2)
    assert client.post("/api/predict", json=payload).status_code == 200
    assert client.post("/api/predict", json={**payload, "question": "Câu khác?"}
                       ).status_code == 200
    assert client.post("/api/predict", json=payload).json()["cached"] is True  # không tốn GPU
    response = client.post("/api/predict", json={**payload, "question": "Câu mới?"})
    assert response.status_code == 429 and "2 lượt" in response.json()["detail"]
    assert client.get("/api/health").json()["limits"]["requests_per_minute"] == 2


def test_health_reports_busy_while_worker_runs(payload):
    entered, release = threading.Event(), threading.Event()
    class Waiting(Service):
        def predict_many(self, data, question, models):
            entered.set()
            release.wait(5)
            return super().predict_many(data, question, models)
    client = client_for(Waiting())
    assert client.get("/api/health").json()["busy"] is False
    responses = []
    worker = threading.Thread(target=lambda: responses.append(
        client.post("/api/predict", json=payload)))
    worker.start()
    try:
        assert entered.wait(5)
        assert client.get("/api/health").json()["busy"] is True
        second = client.post("/api/predict", json={**payload, "question": "Khác?"})
        assert second.status_code == 409
    finally:
        release.set()
        worker.join(5)
    assert responses[0].status_code == 200
    assert client.get("/api/health").json()["busy"] is False


def test_gate_releases_ticket_cancelled_before_worker_starts():
    from vqa_explanation.demo.workspace_api import InferenceGate
    gate = InferenceGate(0)
    ticket = gate.enter()
    gate.abandon(ticket)
    assert not gate.busy
    with pytest.raises(DemoError):
        gate.run(ticket, lambda: "never")
    assert not gate.busy and gate.enter()
    with pytest.raises(ValueError):
        InferenceGate(-1)
