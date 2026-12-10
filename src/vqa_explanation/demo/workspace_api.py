"""API cho giao diện React, dùng chung dịch vụ suy luận M0–M4."""

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict, deque
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from vqa_explanation.demo.colab import proxy_host_allowed
from vqa_explanation.demo.gpu_status import exception_status, status_payload
from vqa_explanation.demo.multi_model import MODEL_IDS, validate_models
from vqa_explanation.demo.service import MAX_IMAGE_BYTES, DemoError, decode_image, validate_question

LOGGER = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 9 * 1024 * 1024
CACHE_ENTRIES = 64


class InferenceGate:
    """Đếm lượt suy luận đang chạy và giới hạn số lượt gửi GPU mỗi phút.

    Lượt chỉ được trả khi luồng suy luận thật sự kết thúc, kể cả khi API đã báo
    quá thời gian, nên /health không báo rảnh trong lúc GPU vẫn đang chạy.
    """

    def __init__(self, per_minute, clock=time.monotonic):
        if type(per_minute) is not int or per_minute < 0:
            raise ValueError("Rate limit must be a non-negative integer")
        self.per_minute, self.clock = per_minute, clock
        self.started = deque()
        self.running = 0
        self.lock = threading.Lock()

    @property
    def busy(self):
        return self.running > 0

    def enter(self):
        with self.lock:
            if self.running:
                raise DemoError("GPU đang xử lý câu hỏi khác. Hãy thử lại sau.", 409)
            now = self.clock()
            while self.started and now - self.started[0] >= 60:
                self.started.popleft()
            if self.per_minute and len(self.started) >= self.per_minute:
                wait = int(60 - (now - self.started[0])) + 1
                raise DemoError(f"Đã đạt {self.per_minute} lượt hỏi mỗi phút. "
                                f"Hãy thử lại sau khoảng {wait} giây.", 429)
            self.started.append(now)
            self.running += 1
            return {"started": False, "done": False}

    def _release(self, ticket):
        # Gọi dưới self.lock; mỗi vé chỉ trả một lần.
        if not ticket["done"]:
            ticket["done"] = True
            self.running -= 1

    def run(self, ticket, work, *args):
        with self.lock:
            if ticket["done"]:
                raise DemoError("Yêu cầu đã bị hủy trước khi chạy.", 504)
            ticket["started"] = True
        try:
            return work(*args)
        finally:
            with self.lock:
                self._release(ticket)

    def abandon(self, ticket):
        """Trả lượt nếu luồng suy luận chưa kịp bắt đầu (bị hủy khi còn chờ)."""
        with self.lock:
            if not ticket["started"]:
                self._release(ticket)


def runtime_key(service, remote):
    identity = remote.registry if remote is not None else service.info()
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str,
                                     ensure_ascii=False).encode()).hexdigest()


def create_workspace_api(service=None, *, remote=None, comparison=None, timeout_seconds=180,
                         frontend_origin="http://127.0.0.1:17880", colab_proxy=None,
                         max_requests_per_minute=10, cache_entries=CACHE_ENTRIES):
    if remote is not None and service is not None:
        raise ValueError("Choose a single inference backend")
    if timeout_seconds <= 0:
        raise ValueError("Timeout must be positive")
    parsed = urlsplit(frontend_origin)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.path or parsed.query or parsed.fragment or parsed.username):
        raise ValueError("Require an explicit localhost frontend origin")
    # Trình duyệt gửi Origin theo tên host người dùng gõ; localhost và 127.0.0.1 là cùng máy.
    port = f":{parsed.port}" if parsed.port else ""
    local_origins = {f"http://{host}{port}" for host in ("127.0.0.1", "localhost")}
    gate = InferenceGate(max_requests_per_minute)
    # Giải mã tham lam (do_sample=False) nên cùng ảnh, câu hỏi, mô hình và cấu hình cho cùng
    # đầu ra; chỉ lưu kết quả thật đã chạy xong, đánh dấu rõ khi trả lại từ bộ nhớ đệm.
    cache = OrderedDict()
    app = FastAPI(title="Vietnamese VQA workspace", docs_url=None,
                  redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def protect(request: Request, call_next):
        host_ok = request.url.hostname in {"127.0.0.1", "localhost", "::1"}
        allowed_origins = local_origins
        if colab_proxy:
            allowed_origins = {colab_proxy["origin"]}
            host_ok = host_ok or proxy_host_allowed(
                request.headers.get("host", ""), colab_proxy,
                request.client.host if request.client else "",
            )
        if not host_ok or request.headers.get("origin") not in {None, *allowed_origins}:
            return JSONResponse({"detail": "Nguồn truy cập không được phép."}, status_code=403)
        response = await call_next(request)
        response.headers.update({"Cache-Control": "no-store",
                                 "X-Content-Type-Options": "nosniff",
                                 "Referrer-Policy": "no-referrer"})
        return response

    @app.exception_handler(DemoError)
    async def demo_error(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=error.status_code)

    @app.get("/api/health")
    def health():
        if remote is not None:
            runtime = remote.health()
        elif service is not None:
            runtime = status_payload(
                "live", "local_service_ready", "GPU sẵn sàng để hỏi ảnh mới.",
                quota={"status": "unknown"},
            )
        else:
            runtime = status_payload(
                "configuration_missing", "backend_not_configured",
                "Chưa nối phiên GPU. Bạn vẫn có thể xem kết quả đã lưu.",
                quota={"status": "unknown"},
            )
        ready = runtime["status"] == "live"
        info = service.info() if service else {}
        if remote is not None and ready:
            info = remote.registry
        return {"schema": "vqa_workspace_v1", "ready": ready,
                "mode": "live" if ready else "results_only", **runtime,
                "models": [{"id": key, "experiment_id": experiment,
                            "label": info.get("models", {}).get(key, {}).get("label", key.upper())}
                           for key, experiment in MODEL_IDS.items()],
                "model_revision": info.get("model_revision"),
                "demo_decoding": info.get("demo_decoding"),
                "research_available": comparison is not None,
                "busy": gate.busy,
                "limits": {"requests_per_minute": max_requests_per_minute,
                           "timeout_seconds": timeout_seconds}}

    @app.get("/api/research")
    async def research():
        if comparison is None:
            raise DemoError("Chưa có bộ kết quả nghiên cứu trong phiên này.", 404)
        try:
            return await asyncio.to_thread(comparison.inline_data)
        except (OSError, ValueError, KeyError) as error:
            LOGGER.warning("Research data unavailable: %s", type(error).__name__)
            raise DemoError("Bộ kết quả đã đổi hoặc không đọc được; cần kiểm lại nguồn.",
                            409) from error

    @app.post("/api/predict")
    async def predict(request: Request):
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            raise DemoError("Yêu cầu phải dùng JSON.", 415)
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_REQUEST_BYTES:
                raise DemoError("Dữ liệu yêu cầu quá lớn.", 413)
        try:
            payload = json.loads(body)
            if (not isinstance(payload, dict)
                    or set(payload) != {"image_base64", "question", "models"}
                    or not isinstance(payload["image_base64"], str)):
                raise ValueError("Invalid fields")
            image = base64.b64decode(payload["image_base64"], validate=True)
        except (ValueError, UnicodeError, binascii.Error, RecursionError) as error:
            raise DemoError("Dữ liệu ảnh hoặc câu hỏi không hợp lệ.") from error
        if len(image) > MAX_IMAGE_BYTES:
            raise DemoError("Ảnh không quá 6 MB.", 413)
        question = validate_question(payload["question"])
        models = list(validate_models(payload["models"]))
        decode_image(image)
        if service is None and remote is None:
            raise DemoError("Chưa kết nối GPU. Bạn vẫn có thể xem các kết quả đã lưu.", 503)
        digest = hashlib.sha256(image).hexdigest()
        key = (digest, question, tuple(models), runtime_key(service, remote))
        if key in cache:
            cache.move_to_end(key)
            return {**cache[key], "request_id": uuid.uuid4().hex, "cached": True}
        ticket = gate.enter()
        work = (remote.predict if remote is not None else service.predict_many)
        try:
            output = await asyncio.wait_for(
                asyncio.to_thread(gate.run, ticket, work, image, question, models),
                timeout_seconds)
            runtime, results = output if remote is not None else (service.info(), output)
        except asyncio.TimeoutError as error:
            # Worker giữ khóa GPU cho đến khi suy luận thực sự kết thúc.
            raise DemoError("Quá thời gian chờ. GPU có thể vẫn đang xử lý; hãy đợi rồi thử lại.",
                            504) from error
        except DemoError:
            raise
        except Exception as error:
            LOGGER.warning("Workspace inference failed: %s", type(error).__name__)
            runtime = exception_status(error)
            code = 429 if runtime["status"] == "quota_exhausted" else 503
            raise DemoError(runtime["message"], code) from error
        finally:
            # Không có tác dụng nếu luồng đã chạy: luồng tự trả lượt khi xong.
            gate.abandon(ticket)
        response = {"schema": "vqa_workspace_prediction_v1", "question": question,
                    "image_sha256": digest, "models": models, "runtime": runtime,
                    "results": results}
        if cache_entries and results and all(r.get("status") == "ok" for r in results):
            cache[key] = response
            while len(cache) > cache_entries:
                cache.popitem(last=False)
        return {**response, "request_id": uuid.uuid4().hex, "cached": False}

    return app
