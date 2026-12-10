"""Connect the local workspace to the project's Gradio GPU service."""

import hashlib
import re
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from vqa_explanation.demo.gpu_status import exception_status, provider_status, status_payload
from vqa_explanation.demo.service import DemoError

PROJECT_HOST = "ouyangxuelili-vietnamese-vqa-live.hf.space"


class RemoteWorkspace:
    def __init__(self, url, registry, password=None):
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        temporary = re.fullmatch(r"[a-z0-9-]+\.gradio\.live", host)
        if (parsed.scheme != "https" or parsed.netloc != host or parsed.path not in ("", "/")
                or parsed.query or parsed.fragment or (host != PROJECT_HOST and not temporary)):
            raise ValueError("Use the project Space or the exact HTTPS share URL from Colab")
        if temporary and not password:
            raise ValueError("A shared Colab endpoint requires the demo password")
        self.url = f"https://{host}"
        self.auth = ("demo", password) if password else None
        self.registry = registry
        self.last_health = status_payload(
            "checking", "not_checked", "Đang kiểm tra phiên GPU."
        )

    def _client(self):
        from gradio_client import Client

        return Client(self.url, auth=self.auth, token=False, verbose=False, download_files=False,
                      analytics_enabled=False, httpx_kwargs={"timeout": 30})

    def _health(self, client):
        value = client.submit(api_name="/health").result(timeout=15)
        current = provider_status(value, expected_models=set(self.registry["models"]))
        if current["status"] != "live":
            return current
        identity_matches = (
            isinstance(value, dict)
            and value.get("schema") == "vqa_demo_health_v1"
            and value.get("mode") == "live"
            and value.get("model_id") == self.registry["model_id"]
            and value.get("model_revision") == self.registry["model_revision"]
            and value.get("demo_decoding_profile") == self.registry["demo_decoding_profile"]
            and set(value.get("models", [])) == set(self.registry["models"])
        )
        if not identity_matches:
            return status_payload(
                "error", "registry_mismatch", "Phiên GPU không khớp cấu hình mô hình của dự án."
            )
        return current

    def health(self):
        try:
            with closing(self._client()) as client:
                current = self._health(client)
        except Exception as error:
            current = exception_status(error)
        self.last_health = current
        return current

    def ready(self):
        return self.health()["status"] == "live"

    def predict(self, image, question, models):
        from gradio_client import handle_file

        try:
            with closing(self._client()) as client, TemporaryDirectory() as directory:
                current = self._health(client)
                self.last_health = current
                if current["status"] != "live":
                    code = 429 if current["status"] == "quota_exhausted" else 503
                    raise DemoError(current["message"], code)
                suffix = ".png" if image.startswith(b"\x89PNG") else ".jpg"
                path = Path(directory) / ("image" + suffix)
                path.write_bytes(image)
                _, value = client.submit(handle_file(str(path)), question, models,
                                         api_name="/compare").result(timeout=160)
        except DemoError:
            raise
        except Exception as error:
            current = exception_status(error)
            self.last_health = current
            code = 429 if current["status"] == "quota_exhausted" else 503
            raise DemoError(current["message"], code) from error
        runtime = value["runtime"]
        results = value["results"]
        if (value["image_sha256"] != hashlib.sha256(image).hexdigest()
                or value["question"] != question or [row["model"] for row in results] != models
                or runtime.get("mode") != "live" or not runtime.get("inference_protocol")
                or runtime.get("demo_decoding", {}).get("profile")
                != self.registry["demo_decoding_profile"]
                or any(runtime.get(key) != self.registry[key]
                       for key in ("model_id", "model_revision", "models"))):
            raise DemoError("Kết quả GPU không khớp ảnh, câu hỏi hoặc cấu hình mô hình.", 502)
        return runtime, results
