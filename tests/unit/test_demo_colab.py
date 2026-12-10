import ast
import base64
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from scripts import run_demo
from scripts.run_demo import launch_settings
from vqa_explanation.demo import colab
from vqa_explanation.demo.service import LiveService
from vqa_explanation.demo.web import create_app

ORIGIN = "https://session-1234-7860-colab.googleusercontent.com"
CURRENT_ORIGIN = "https://7860-gpu-t4-s-session-token-b.asia-southeast1.prod.r.colab.dev"
INTERNAL_AUTHORITY = (
    "gpu-t4-s-session-token.asia-southeast1-b.c.codatalab-user-runtimes.internal:8007"
)
FRAME = "https://different-cell-0-colab.googleusercontent.com"
IDENTITY = {"experiment_id": "M1_SFT", "model_id": "fixture", "model_revision": "revision",
            "adapter_sha256": "a" * 64}


def test_proxy_uses_exact_private_origin_and_frame_parents():
    policy = colab.proxy_policy(ORIGIN + "/", 7860)
    assert policy["origin"] == ORIGIN
    assert policy["host"] == ORIGIN.removeprefix("https://")
    assert "https://session-1234-0-colab.googleusercontent.com" in policy["frame_sources"]
    assert "*" not in policy["frame_sources"]
    frame = "https://different-cell-0-colab.googleusercontent.com"
    assert frame in colab.proxy_policy(ORIGIN, frame_origin=frame)["frame_sources"]
    for invalid in ("https://evil.test", ORIGIN, frame + "?token=test"):
        with pytest.raises(ValueError, match="frame"):
            colab.proxy_policy(ORIGIN, frame_origin=invalid)


def test_current_colab_proxy_requires_its_exact_frame_and_matching_port():
    policy = colab.proxy_policy(CURRENT_ORIGIN + "/", 7860, FRAME)
    assert policy["origin"] == CURRENT_ORIGIN
    assert policy["host"] == CURRENT_ORIGIN.removeprefix("https://")
    assert policy["internal_authority"] == INTERNAL_AUTHORITY
    assert FRAME in policy["frame_sources"] and "*" not in policy["frame_sources"]
    assert launch_settings("127.0.0.1", 7860, CURRENT_ORIGIN, FRAME)["colab_origin"] == (
        CURRENT_ORIGIN
    )
    with pytest.raises(ValueError, match="frame"):
        colab.proxy_policy(CURRENT_ORIGIN)
    with pytest.raises(ValueError, match="port"):
        colab.proxy_policy(CURRENT_ORIGIN, 8000, FRAME)


@pytest.mark.parametrize("host", [
    CURRENT_ORIGIN.removeprefix("https://") + ":443",
    CURRENT_ORIGIN.removeprefix("https://") + ":7860",
    INTERNAL_AUTHORITY,
])
def test_private_proxy_forwarding_retains_origin_checks(host):
    service = LiveService(None, IDENTITY)
    app = create_app(service, colab_origin=CURRENT_ORIGIN, colab_frame_origin=FRAME)
    api = TestClient(app, client=("127.0.0.1", 12345))
    assert api.get("/api/info", headers={"Host": host, "Origin": CURRENT_ORIGIN}).status_code == 200
    denied = api.get("/api/info", headers={"Host": host, "Origin": "https://evil.test"})
    assert denied.status_code == 403


@pytest.mark.parametrize("host", [
    "foreign.test:7860", "169.254.169.254:7860", "8.8.8.8:7860", "172.28.0.12:8000",
    "172.28.0.12:7860", "10.0.0.2:7860", "192.168.1.2:7860", "0.0.0.0:7860",
    "user:password@172.28.0.12:7860", "172.28.0.12:7860/path",
    CURRENT_ORIGIN.removeprefix("https://") + ":8000",
    INTERNAL_AUTHORITY.replace("session-token", "another-session"),
    INTERNAL_AUTHORITY.replace("southeast1-b", "southeast1-a"),
    INTERNAL_AUTHORITY.replace(":8007", ":8008"),
])
def test_proxy_does_not_trust_arbitrary_authorities(host):
    policy = colab.proxy_policy(CURRENT_ORIGIN, 7860, FRAME)
    assert not colab.proxy_host_allowed(host, policy, "127.0.0.1")


def test_internal_proxy_target_requires_a_real_loopback_peer():
    service = LiveService(None, IDENTITY)
    app = create_app(service, colab_origin=CURRENT_ORIGIN, colab_frame_origin=FRAME)
    api = TestClient(app, client=("203.0.113.10", 12345))
    assert api.get("/api/info", headers={
        "Host": INTERNAL_AUTHORITY, "X-Forwarded-For": "127.0.0.1",
        "X-Forwarded-Host": colab.proxy_policy(CURRENT_ORIGIN, 7860, FRAME)["host"],
    }).status_code == 403


def test_internal_authority_is_not_shared_with_a_different_proxy_session():
    policy = colab.proxy_policy(ORIGIN, 7860)
    assert not colab.proxy_host_allowed(INTERNAL_AUTHORITY, policy, "127.0.0.1")


def test_demo_server_does_not_trust_forwarded_peer_headers(monkeypatch):
    import uvicorn

    class Service:
        mode = "replay"
    calls = []
    monkeypatch.setattr(sys, "argv", ["run_demo.py", "--mode", "replay"])
    monkeypatch.setattr(run_demo, "ReplayService", lambda *args, **kwargs: Service())
    monkeypatch.setattr(run_demo, "load_environment", lambda *_: {"image_root": "."})
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: calls.append(kwargs))
    run_demo.main()
    assert calls[0]["proxy_headers"] is False


@pytest.mark.parametrize("origin", [
    "http://session-7860-colab.googleusercontent.com", "https://evil.test",
    "https://session-7860-colab.googleusercontent.com.evil.test",
    "https://user:password@session-7860-colab.googleusercontent.com",
    ORIGIN + ":443", ORIGIN + "/path", ORIGIN + "?token=test", ORIGIN + "#fragment",
    "https://session-0-colab.googleusercontent.com",
    "https://session-65536-colab.googleusercontent.com",
    CURRENT_ORIGIN + ".evil.test", CURRENT_ORIGIN + ":443", CURRENT_ORIGIN + "/path",
    CURRENT_ORIGIN + "?token=test", CURRENT_ORIGIN + "#fragment",
    CURRENT_ORIGIN.replace("https://", "https://user:password@"),
    CURRENT_ORIGIN.replace("https://", "http://"),
    CURRENT_ORIGIN.replace("7860-", "0-"), CURRENT_ORIGIN.replace("7860-", "65536-"),
    CURRENT_ORIGIN.replace(".prod.r.", ".other.r."),
])
def test_proxy_rejects_other_origins(origin):
    with pytest.raises(ValueError, match="Colab"):
        colab.proxy_policy(origin)


def test_colab_launch_cannot_expose_a_network_listener(monkeypatch):
    monkeypatch.delenv("VQA_DEMO_USER", raising=False)
    monkeypatch.delenv("VQA_DEMO_PASSWORD", raising=False)
    assert launch_settings("127.0.0.1", 7860, ORIGIN)["colab_origin"] == ORIGIN
    with pytest.raises(ValueError, match="port"):
        launch_settings("127.0.0.1", 8000, ORIGIN)
    monkeypatch.setenv("VQA_DEMO_USER", "test")
    monkeypatch.setenv("VQA_DEMO_PASSWORD", "fixture-password")
    with pytest.raises(ValueError, match="loopback"):
        launch_settings("0.0.0.0", 7860, ORIGIN)


@pytest.mark.parametrize("origin,frame", [(ORIGIN, None), (CURRENT_ORIGIN, FRAME)])
def test_colab_http_allows_private_proxy_but_not_foreign_hosts_or_origins(origin, frame):
    class Runner:
        def generate(self, *args, **kwargs):
            return "Đáp án: xanh\nGiải thích: ảnh có màu xanh"
    service = LiveService(Runner(), IDENTITY)
    policy = colab.proxy_policy(origin, frame_origin=frame)
    api = TestClient(create_app(service, colab_origin=origin, colab_frame_origin=frame),
                     base_url="http://127.0.0.1")
    response = api.get("/api/info", headers={"Origin": origin})
    assert response.status_code == 200 and response.json()["mode"] == "live"
    assert "x-frame-options" not in response.headers
    assert "https://colab.research.google.com" in response.headers["content-security-policy"]
    assert api.get("/", headers={"Host": policy["host"]}).status_code == 200
    denied_host = api.get("/", headers={"Host": "foreign.test"})
    assert denied_host.status_code == 403
    assert denied_host.json() == {"detail": "Unexpected proxy host"}
    denied_origin = api.get("/", headers={"Origin": "https://foreign.test"})
    assert denied_origin.status_code == 403
    assert denied_origin.json() == {"detail": "Unexpected proxy origin"}
    assert api.get("/", headers={"Origin": "null"}).status_code == 403
    assert api.get("/", headers={"Host": "foreign.test", "X-Forwarded-Host":
                                policy["host"]}).status_code == 403
    stream = io.BytesIO()
    Image.new("RGB", (16, 16), "green").save(stream, "PNG")
    response = api.post("/api/predict", headers={"Origin": origin}, json={
        "question": "Ảnh màu gì?", "image_base64": base64.b64encode(stream.getvalue()).decode(),
    })
    assert response.status_code == 200 and response.json()["answer"] == "xanh"


@pytest.fixture
def web_startup(tmp_path, monkeypatch):
    class Process:
        pid = 123
        stopped = False

        def poll(self):
            return 0 if self.stopped else None

        def terminate(self):
            self.stopped = True

        def wait(self, **kwargs):
            return 0
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, limit):
            return json.dumps({"mode": "live", **IDENTITY}).encode()
    process = Process()
    monkeypatch.setattr(colab.socket, "create_connection",
                        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("closed")))
    monkeypatch.setattr(colab.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(colab, "urlopen", lambda *args, **kwargs: Response())
    return process, {"command": ["fixture-python", "run_demo.py"], "cwd": tmp_path / "source",
                     "output_dir": tmp_path / "logs", "port": 7860,
                     "expected_identity": IDENTITY, "source_release": "source_fixture"}


def test_web_startup_records_identity_without_uploads_or_credentials(web_startup):
    process, arguments = web_startup
    actual, receipt = colab.start_web(**arguments)
    assert actual is process and receipt["status"] == "ready"
    assert receipt == json.loads((arguments["output_dir"] / "receipt.json").read_text())
    assert sorted(p.name for p in arguments["output_dir"].iterdir()) == [
        "receipt.json", "server.log",
    ]
    colab.stop_web(process)
    assert process.stopped
    with pytest.raises(FileExistsError):
        colab.start_web(**arguments)


def test_web_startup_authenticates_the_loopback_probe(web_startup, monkeypatch):
    _, arguments = web_startup
    monkeypatch.setenv("VQA_DEMO_USER", "fixture-user")
    monkeypatch.setenv("VQA_DEMO_PASSWORD", "fixture-password")
    respond = colab.urlopen

    def authenticate(request, *, timeout):
        assert request.full_url == "http://127.0.0.1:7860/api/info"
        expected = base64.b64encode(b"fixture-user:fixture-password").decode("ascii")
        assert request.unredirected_hdrs["Authorization"] == f"Basic {expected}"
        assert "Authorization" not in request.headers
        return respond(request, timeout=timeout)

    monkeypatch.setattr(colab, "urlopen", authenticate)
    _, receipt = colab.start_web(**arguments)
    assert receipt["status"] == "ready"
    assert "fixture-password" not in (arguments["output_dir"] / "receipt.json").read_text()


def test_wrong_backend_identity_is_stopped_and_failure_is_preserved(web_startup, monkeypatch):
    process, arguments = web_startup
    arguments["expected_identity"] = {**IDENTITY, "model_revision": "other"}
    with pytest.raises(RuntimeError, match="identity"):
        colab.start_web(**arguments)
    assert process.stopped
    assert json.loads((arguments["output_dir"] / "receipt.json").read_text())["status"] == "failed"


def test_web_startup_refuses_an_occupied_port_without_creating_a_run(web_startup, monkeypatch):
    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass
    _, arguments = web_startup
    monkeypatch.setattr(colab.socket, "create_connection", lambda *args, **kwargs: Connection())
    with pytest.raises(RuntimeError, match="already in use"):
        colab.start_web(**arguments)
    assert not arguments["output_dir"].exists()


def test_web_startup_timeout_stops_only_its_child(web_startup, monkeypatch):
    process, arguments = web_startup
    moments = iter([0, 1, 300])
    monkeypatch.setattr(colab.time, "monotonic", lambda: next(moments))
    monkeypatch.setattr(colab.time, "sleep", lambda _: None)
    monkeypatch.setattr(colab, "urlopen",
                        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("not ready")))
    with pytest.raises(TimeoutError, match="startup"):
        colab.start_web(**arguments)
    assert process.stopped


def test_stop_escalates_only_after_its_child_timeout(web_startup, monkeypatch):
    process, _ = web_startup
    calls = []

    def wait(**kwargs):
        if not calls:
            calls.append("timeout")
            raise subprocess.TimeoutExpired("fixture", 15)
    monkeypatch.setattr(process, "wait", wait)
    monkeypatch.setattr(process, "kill", lambda: calls.append("kill"), raising=False)
    colab.stop_web(process)
    assert calls == ["timeout", "kill"]


def test_web_notebook_is_separate_and_does_not_train_or_extract_the_dataset():
    root = Path(__file__).resolve().parents[2]
    notebook = json.loads((root / "notebooks/07_demo_web.ipynb").read_text("utf-8"))
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(notebook["cells"]) == 7 and len(cells) == 5
    for cell in cells:
        ast.parse("".join(cell["source"]))
        assert cell["outputs"] == [] and cell["execution_count"] is None
    config = {}
    exec("".join(cells[0]["source"]), config)
    assert config["RUN_WEB"] is False
    assert config["SOURCE_RELEASE"] == config["SOURCE_SHA256"] == ""
    combined = "\n".join("".join(cell["source"]) for cell in cells)
    assert "serve_kernel_port_as_iframe" in combined
    assert "serve_kernel_port_as_window" not in combined
    start = next(cell for cell in cells if cell["id"] == "web-start")
    assert "window.location.origin" in "".join(start["source"])
    assert "serve_kernel_port_as_iframe" in "".join(start["source"])
    for unused in ("verify_coco_bundle", "train_preference", "run_study_validation"):
        assert unused not in combined
    from scripts.package_source import source_files

    assert root / "notebooks/07_demo_web.ipynb" in source_files(root)


@pytest.fixture
def share_startup(tmp_path, monkeypatch):
    import hashlib
    from urllib.error import HTTPError

    class Process:
        pid = 456
        stopped = False

        def poll(self):
            return 0 if self.stopped else None

        def terminate(self):
            self.stopped = True

        def wait(self, **kwargs):
            return 0

    process = Process()
    expected = {'mode': 'live', **IDENTITY,
                'inference_protocol': {'compute_dtype': 'torch.float32'}}
    state = {'process': process, 'public_info': dict(expected), 'calls': [], 'launches': [],
             'log': 'https://fixture-demo.trycloudflare.com |', 'unauthenticated_status': 401}
    client = tmp_path / 'cloudflared'
    client.write_bytes(b'fixture-client')
    digest = hashlib.sha256(client.read_bytes()).hexdigest()
    monkeypatch.setattr(colab, 'SHARE_CLIENT_SHA256', digest)
    monkeypatch.setenv('VQA_DEMO_USER', 'fixture-user')
    monkeypatch.setenv('VQA_DEMO_PASSWORD', 'fixture-password')

    def launch(command, **kwargs):
        state['launches'].append((command, kwargs['env']))
        kwargs['stdout'].write(state['log'])
        return process

    def respond(request, **kwargs):
        if isinstance(request, str):
            if state['unauthenticated_status'] == 200:
                return io.BytesIO(b'{}')
            raise HTTPError(request, state['unauthenticated_status'], 'fixture', None, None)
        state['calls'].append(request.full_url)
        assert request.unredirected_hdrs.get('Authorization', '').startswith('Basic ')
        assert 'Authorization' not in request.headers
        local = request.full_url.startswith('http://127.0.0.1:')
        info = expected if local else state['public_info']
        return io.BytesIO(json.dumps(info).encode())

    monkeypatch.setattr(colab.subprocess, 'Popen', launch)
    monkeypatch.setattr(colab, 'urlopen', respond)
    monkeypatch.setattr(colab.time, 'sleep', lambda _: None)
    arguments = {'client': client, 'output_dir': tmp_path / 'share', 'port': 7860,
                 'auth': ('fixture-user', 'fixture-password'), 'expected_info': expected,
                 'source_release': 'source_fixture'}
    return state, arguments


def test_share_records_identity_and_withholds_credentials_from_client(share_startup):
    state, arguments = share_startup
    process, receipt = colab.start_share_tunnel(**arguments)
    assert process is state['process'] and receipt['status'] == 'ready'
    assert receipt['url'] == 'https://fixture-demo.trycloudflare.com'
    assert receipt['unauthenticated_status'] == 401
    saved = arguments['output_dir'] / 'receipt.json'
    assert json.loads(saved.read_text()) == receipt
    assert 'fixture-password' not in saved.read_text()
    command, environment = state['launches'][0]
    assert command[command.index('--url') + 1] == 'http://127.0.0.1:7860'
    assert 'VQA_DEMO_USER' not in environment and 'VQA_DEMO_PASSWORD' not in environment


def test_share_stops_wrong_public_identity_and_keeps_failure(share_startup):
    state, arguments = share_startup
    state['public_info']['model_revision'] = 'wrong'
    with pytest.raises(RuntimeError, match='Shared web differs'):
        colab.start_share_tunnel(**arguments)
    assert state['process'].stopped
    assert json.loads((arguments['output_dir'] / 'receipt.json').read_text())['status'] == 'failed'


@pytest.mark.parametrize('status', [200, 403])
def test_share_refuses_a_link_without_the_expected_password_gate(share_startup, status):
    state, arguments = share_startup
    state['unauthenticated_status'] = status
    with pytest.raises(RuntimeError):
        colab.start_share_tunnel(**arguments)
    assert state['process'].stopped


@pytest.mark.parametrize('log', ['', 'https://fixture-demo.trycloudflare.com.evil.test |',
                                  'https://evil.test |'])
def test_share_timeout_does_not_probe_unknown_domains(share_startup, monkeypatch, log):
    state, arguments = share_startup
    state['log'] = log
    moments = iter([0, 1, 100])
    monkeypatch.setattr(colab.time, 'monotonic', lambda: next(moments))
    with pytest.raises(TimeoutError, match='did not become ready'):
        colab.start_share_tunnel(**arguments)
    assert state['process'].stopped
    assert state['calls'] == ['http://127.0.0.1:7860/api/info']


def test_share_never_replaces_an_existing_attempt(share_startup):
    state, arguments = share_startup
    colab.start_share_tunnel(**arguments)
    saved = (arguments['output_dir'] / 'receipt.json').read_bytes()
    with pytest.raises(FileExistsError):
        colab.start_share_tunnel(**arguments)
    assert len(state['launches']) == 1 and not state['process'].stopped
    assert (arguments['output_dir'] / 'receipt.json').read_bytes() == saved


def test_failed_share_can_retry_in_a_new_attempt_directory(share_startup):
    state, arguments = share_startup
    expected = dict(state['public_info'])
    state['public_info']['model_revision'] = 'wrong'
    with pytest.raises(RuntimeError):
        colab.start_share_tunnel(**arguments)
    first = (arguments['output_dir'] / 'receipt.json').read_bytes()
    state['process'].stopped = False
    state['public_info'] = expected
    arguments['output_dir'] = arguments['output_dir'].parent / 'retry'
    _, receipt = colab.start_share_tunnel(**arguments)
    assert receipt['status'] == 'ready'
    assert (arguments['output_dir'].parent / 'share/receipt.json').read_bytes() == first


def test_share_stops_its_child_when_receipt_cannot_be_saved(share_startup, monkeypatch):
    state, arguments = share_startup
    original_open = Path.open

    def open_file(path, *args, **kwargs):
        if path.name == 'receipt.json':
            raise OSError('disk unavailable')
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', open_file)
    with pytest.raises(OSError, match='disk unavailable'):
        colab.start_share_tunnel(**arguments)
    assert state['process'].stopped


def test_share_rejects_modified_client_before_starting(share_startup):
    state, arguments = share_startup
    arguments['client'].write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        colab.start_share_tunnel(**arguments)
    assert not state['launches'] and not arguments['output_dir'].exists()


def test_share_client_download_is_pinned_and_reused(tmp_path, monkeypatch):
    import hashlib

    data = b'fixture-client'
    monkeypatch.setattr(colab, 'SHARE_CLIENT_SHA256', hashlib.sha256(data).hexdigest())
    calls = []

    def download(url, **kwargs):
        calls.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr(colab, 'urlopen', download)
    target = tmp_path / 'client'
    assert colab.prepare_share_client(target) == target
    assert colab.prepare_share_client(target) == target
    assert calls == [colab.SHARE_CLIENT_URL] and target.read_bytes() == data


def test_share_client_bad_download_is_not_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(colab, 'urlopen', lambda *args, **kwargs: io.BytesIO(b'invalid'))
    target = tmp_path / 'client'
    with pytest.raises(ValueError, match='checksum'):
        colab.prepare_share_client(target)
    assert not target.exists()



def test_share_notebook_is_clean_and_public_access_is_opt_in():
    root = Path(__file__).resolve().parents[2]
    notebook = json.loads((root / "notebooks/13_share_demo.ipynb").read_text("utf-8"))
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(notebook["cells"]) == 6 and len(cells) == 5
    for cell in cells:
        ast.parse("".join(cell["source"]))
        assert cell["outputs"] == [] and cell["execution_count"] is None
    config = {}
    with pytest.raises(ValueError, match="source release"):
        exec("".join(cells[0]["source"]), config)
    assert config["SHARE_LINK"] is False
    assert config["SOURCE_RELEASE"] == config["SOURCE_SHA256"] == ""
    exec("".join(cells[-1]["source"]), {"SHARE_LINK": False})


@pytest.fixture
def workspace_startup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    info = {"schema": "vqa_demo_health_v1", "mode": "live", "ready": True,
            "model_id": "model", "model_revision": "revision", "models": ["m0", "m1"]}
    state = {"busy": False, "launched": [], "stopped": False, "exit": None, "info": info}

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def settimeout(self, value):
            pass

        def connect_ex(self, target):
            return 0 if state["busy"] else 1

    class Process:
        pid = 123

        def poll(self):
            return state["exit"]

        def terminate(self):
            state["stopped"] = True

        def wait(self, **kwargs):
            return 0

    def popen(command, **kwargs):
        state["launched"].append((command, kwargs))
        return Process()

    monkeypatch.setattr(colab.socket, "socket", Socket)
    monkeypatch.setattr(colab.subprocess, "Popen", popen)
    monkeypatch.setattr(colab, "urlopen", lambda *a, **k: io.BytesIO(b"{}"))
    monkeypatch.setitem(sys.modules, "gradio_client", SimpleNamespace(
        Client=lambda *a, **k: SimpleNamespace(predict=lambda **kw: state["info"])))
    monkeypatch.delenv("VQA_DEMO_PASSWORD", raising=False)
    cwd = tmp_path / "source"
    cwd.mkdir()
    args = {"command": ["python", "app.py"], "cwd": cwd, "output_dir": tmp_path / "session",
            "port": 7860, "proxy_origin": CURRENT_ORIGIN, "source_sha256": "a" * 64,
            "expected_registry": {"model_id": "model", "model_revision": "revision",
                                  "models": {"m0": {}, "m1": {}}}}
    return state, args


def test_workspace_sets_proxy_before_launch_and_checks_live_registry(workspace_startup):
    state, args = workspace_startup
    process, receipt = colab.start_workspace(**args)
    assert process.pid == 123 and receipt["status"] == "ready"
    assert receipt["gpu_answer_verified"] is False
    assert state["launched"][0][1]["env"]["GRADIO_ROOT_PATH"] == CURRENT_ORIGIN
    saved = json.loads((args["output_dir"] / "receipt.json").read_text())
    assert saved["identity"] == state["info"]
    assert not state["stopped"]


def test_workspace_refuses_second_process_on_an_occupied_port(workspace_startup):
    state, args = workspace_startup
    state["busy"] = True
    with pytest.raises(RuntimeError, match="second model"):
        colab.start_workspace(**args)
    assert not state["launched"] and not args["output_dir"].exists()


def test_workspace_wrong_model_stops_only_its_child_and_records_failure(workspace_startup):
    state, args = workspace_startup
    state["info"]["model_revision"] = "wrong"
    with pytest.raises(RuntimeError, match="registry"):
        colab.start_workspace(**args)
    assert state["stopped"]
    assert json.loads((args["output_dir"] / "receipt.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("origin", [
    "http://localhost:7860", CURRENT_ORIGIN + "/fake", CURRENT_ORIGIN + "?key=secret",
    CURRENT_ORIGIN.replace("7860", "8000"),
])
def test_workspace_rejects_foreign_or_mismatched_proxy_before_launch(workspace_startup, origin):
    state, args = workspace_startup
    args["proxy_origin"] = origin
    with pytest.raises(ValueError, match="exact HTTPS"):
        colab.start_workspace(**args)
    assert not state["launched"] and not args["output_dir"].exists()


def test_workspace_timeout_stops_child_and_keeps_log(workspace_startup, monkeypatch):
    state, args = workspace_startup
    moments = iter([0, 0, 2])
    monkeypatch.setattr(colab.time, "monotonic", lambda: next(moments))
    monkeypatch.setattr(colab.time, "sleep", lambda _: None)
    def unavailable(*args, **kwargs):
        raise OSError("not listening")
    monkeypatch.setattr(colab, "urlopen", unavailable)
    args["timeout_seconds"] = 1
    with pytest.raises(TimeoutError, match="timed out"):
        colab.start_workspace(**args)
    assert state["stopped"] and (args["output_dir"] / "server.log").exists()
