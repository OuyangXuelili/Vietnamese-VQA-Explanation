"""Colab web startup, private proxy policy and authenticated link sharing."""

import ipaddress
import json
import os
import re
import socket
import subprocess
import time
from base64 import b64encode
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def workspace_proxy_policy(origin, port=None):
    parsed = urlsplit(origin)
    hostname = parsed.hostname or ""
    legacy = re.fullmatch(r"([a-z0-9-]+)-(\d+)-colab\.googleusercontent\.com", hostname)
    current = re.fullmatch(
        r"(\d+)-([a-z0-9]+(?:-[a-z0-9]+)*)-([a-z])\.([a-z][a-z0-9-]*)"
        r"\.prod\.r\.colab\.dev",
        hostname,
    )
    if (not (legacy or current) or parsed.scheme != "https" or parsed.netloc != hostname
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        raise ValueError("Use the exact HTTPS origin returned by Colab proxyPort")
    actual_port = int(legacy[2] if legacy else current[1])
    if not 1 <= actual_port <= 65535 or (port is not None and actual_port != port):
        raise ValueError("Colab proxy port differs from the web server port")
    internal = (f"{current[2]}.{current[4]}-{current[3]}"
                ".c.codatalab-user-runtimes.internal:8007") if current else None
    return {"origin": f"https://{hostname}", "host": hostname, "port": actual_port,
            "internal_authority": internal}


def proxy_policy(origin, port=None, frame_origin=None):
    policy = workspace_proxy_policy(origin, port)
    if not frame_origin and policy["internal_authority"]:
        raise ValueError("Provide the exact Colab output-frame origin")
    prefix = policy["host"].removesuffix(f"-{policy['port']}-colab.googleusercontent.com")
    frame = urlsplit(frame_origin or f"https://{prefix}-0-colab.googleusercontent.com")
    if (frame.scheme != "https" or frame.netloc != frame.hostname
            or not re.fullmatch(r"[a-z0-9-]+-0-colab\.googleusercontent\.com",
                                frame.hostname or "")
            or frame.path not in {"", "/"} or frame.query or frame.fragment):
        raise ValueError("Use the exact Colab output-frame origin")
    return {**policy,
            "frame_sources": ("'self' https://colab.research.google.com "
                              f"https://{frame.hostname}")}


def proxy_host_allowed(host, policy, peer):
    """Accept the public proxy or this runtime's exact internal forwarding authority."""
    try:
        authority = urlsplit("//" + host)
        if (authority.username is not None or authority.password is not None
                or authority.path or authority.query or authority.fragment):
            return False
        if authority.hostname == policy["host"]:
            return authority.port in {None, 443, policy["port"]}
        return (authority.netloc == policy.get("internal_authority")
                and ipaddress.ip_address(peer).is_loopback)
    except (TypeError, ValueError):
        return False


def stop_web(process):
    """Stop only the child process returned by start_web."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def start_web(command, *, cwd, output_dir, port, expected_identity, source_release,
              timeout_seconds=240):
    if not isinstance(command, list) or not command or timeout_seconds <= 0:
        raise ValueError("Provide an argument list and a positive startup timeout")
    if not 1 <= port <= 65535:
        raise ValueError("Invalid web port")
    if set(expected_identity) != {
        "experiment_id", "model_id", "model_revision", "adapter_sha256",
    } or not all(expected_identity.values()):
        raise ValueError("Provide the complete frozen M1 identity")
    cwd, output_dir = Path(cwd).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(cwd) or cwd.is_relative_to(output_dir):
        raise ValueError("Web logs must not overlap the source checkout")
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            raise RuntimeError("Web port is already in use; do not start a second model")
    except OSError:
        pass
    environment = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    environment.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    user, password = environment.get("VQA_DEMO_USER"), environment.get("VQA_DEMO_PASSWORD")
    if bool(user) != bool(password):
        raise ValueError("Set both VQA_DEMO_USER and VQA_DEMO_PASSWORD")
    probe = Request(f"http://127.0.0.1:{port}/api/info")
    if user and password:
        encoded = b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
        probe.add_unredirected_header("Authorization", f"Basic {encoded}")

    output_dir.mkdir(parents=True, exist_ok=False)
    receipt = {"schema": "demo_web_session_v1", "status": "failed", "port": port,
               "source_release": source_release, "expected_identity": expected_identity,
               "started_at": datetime.now(timezone.utc).isoformat()}
    process = None
    try:
        with (output_dir / "server.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen([str(part) for part in command], cwd=cwd, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
        receipt["pid"] = process.pid
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("Web process stopped; read server.log")
            try:
                with urlopen(probe, timeout=2) as response:
                    info = json.loads(response.read(65536))
            except (URLError, OSError, ValueError):
                time.sleep(1)
                continue
            if info.get("mode") != "live" or any(
                info.get(key) != value for key, value in expected_identity.items()
            ):
                raise RuntimeError("Web backend differs from the frozen M1 identity")
            receipt.update(status="ready", identity=info)
            return process, receipt
        raise TimeoutError("Model startup timed out; read server.log before retrying")
    except BaseException as error:
        receipt["error"] = {"type": type(error).__name__, "message": str(error)}
        if process is not None:
            stop_web(process)
        raise
    finally:
        receipt["checked_at"] = datetime.now(timezone.utc).isoformat()
        with (output_dir / "receipt.json").open("x", encoding="utf-8") as saved:
            json.dump(receipt, saved, ensure_ascii=False, indent=2)


SHARE_CLIENT_VERSION = "2026.11.1"
SHARE_CLIENT_SHA256 = "97bb3b02d23a5980fc9c15a1a270e692da1923f103f920d5b16d4931d5ab55e7"
SHARE_CLIENT_URL = ("https://github.com/cloudflare/cloudflared/releases/download/"
                    + SHARE_CLIENT_VERSION + "/cloudflared-linux-amd64")


def _verified_share_client(path):
    import hashlib

    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular sharing-client file")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHARE_CLIENT_SHA256:
        raise ValueError("Sharing-client checksum mismatch")
    return path


def prepare_share_client(path):
    """Download the pinned Linux client and verify it before use."""
    import hashlib

    path = Path(path)
    if not path.exists() and not path.is_symlink():
        with urlopen(SHARE_CLIENT_URL, timeout=60) as response:
            data = response.read(64 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != SHARE_CLIENT_SHA256:
            raise ValueError("Downloaded sharing-client checksum mismatch")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as saved:
            saved.write(data)
    path = _verified_share_client(path)
    path.chmod(0o700)
    return path


def _share_info(url, auth, *, timeout=5):
    token = b64encode(f"{auth[0]}:{auth[1]}".encode()).decode()
    request = Request(url.rstrip("/") + "/api/info")
    request.add_unredirected_header("Authorization", "Basic " + token)
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read(65536))


def start_share_tunnel(client, *, output_dir, port, auth, expected_info,
                      source_release, timeout_seconds=90):
    """Share only the authenticated web port and record each attempt separately."""
    from urllib.error import HTTPError

    if (type(port) is not int or not 1 <= port <= 65535 or timeout_seconds <= 0
            or not isinstance(auth, tuple) or len(auth) != 2
            or not all(isinstance(value, str) and value for value in auth)):
        raise ValueError("Provide a valid port, timeout and demo credentials")
    if (not isinstance(expected_info, dict) or expected_info.get("mode") != "live"
            or expected_info.get("experiment_id") != "M1_SFT"
            or not all(expected_info.get(key) for key in
                       ("model_id", "model_revision", "adapter_sha256"))
            or not isinstance(source_release, str)
            or not re.fullmatch(r"source_[A-Za-z0-9_]+", source_release)):
        raise ValueError("Provide the running M1 identity and its source release")
    client = _verified_share_client(client)
    base_url = f"http://127.0.0.1:{port}"
    if _share_info(base_url, auth) != expected_info:
        raise RuntimeError("Local web differs from the expected live backend")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    log_path = output_dir / "tunnel.log"
    receipt = {"schema": "demo_share_session_v1", "status": "failed", "port": port,
               "source_release": source_release, "identity": expected_info,
               "client_version": SHARE_CLIENT_VERSION, "client_sha256": SHARE_CLIENT_SHA256,
               "started_at": datetime.now(timezone.utc).isoformat()}
    process = None
    try:
        environment = {key: value for key, value in os.environ.items()
                       if key not in {"VQA_DEMO_USER", "VQA_DEMO_PASSWORD"}}
        with log_path.open("x", encoding="utf-8") as log:
            process = subprocess.Popen(
                [str(client), "tunnel", "--url", base_url, "--no-autoupdate",
                 "--protocol", "http2"], env=environment, stdout=log, stderr=subprocess.STDOUT)
        receipt["pid"] = process.pid
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("Sharing client stopped; read tunnel.log")
            match = re.search(r"https://[a-z0-9]+(?:-[a-z0-9]+)*\.trycloudflare\.com(?=[\s|]|$)",
                              log_path.read_text(encoding="utf-8"))
            if not match:
                time.sleep(1)
                continue
            origin = match.group()
            try:
                remaining = max(.1, deadline - time.monotonic())
                actual = _share_info(origin, auth, timeout=min(5, remaining))
            except (OSError, ValueError):
                time.sleep(1)
                continue
            if actual != expected_info:
                raise RuntimeError("Shared web differs from the expected live backend")
            try:
                with urlopen(origin + "/api/info", timeout=5):
                    raise RuntimeError("Shared web must require the demo password")
            except HTTPError as error:
                if error.code != 401:
                    raise RuntimeError("Unexpected unauthenticated web response") from error
            receipt.update(status="ready", url=origin, unauthenticated_status=401)
            return process, receipt
        raise TimeoutError("Sharing link did not become ready")
    except BaseException as error:
        receipt["error"] = {"type": type(error).__name__, "message": str(error)}
        if process is not None:
            stop_web(process)
        raise
    finally:
        receipt["checked_at"] = datetime.now(timezone.utc).isoformat()
        try:
            with (output_dir / "receipt.json").open("x", encoding="utf-8") as saved:
                json.dump(receipt, saved, ensure_ascii=False, indent=2)
        except BaseException:
            if process is not None:
                stop_web(process)
            raise


def workspace_proxy_origin(origin, port):
    """Validate the authenticated Colab proxy without configuring an iframe."""
    parsed = urlsplit(origin)
    hostname = parsed.hostname or ""
    match = re.fullmatch(
        r"(\d+)-[a-z0-9]+(?:-[a-z0-9]+)*-[a-z]\.[a-z][a-z0-9-]*\.prod\.r\.colab\.dev",
        hostname,
    )
    legacy = re.fullmatch(r"[a-z0-9-]+-(\d+)-colab\.googleusercontent\.com", hostname)
    if (not (match or legacy) or parsed.scheme != "https" or parsed.netloc != hostname
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment
            or int((match or legacy)[1]) != port or not 1 <= port <= 65535):
        raise ValueError("Use the exact HTTPS origin and port returned by Colab proxyPort")
    return "https://" + hostname


def start_workspace(command, *, cwd, output_dir, port, expected_registry, source_sha256,
                    proxy_origin=None, timeout_seconds=300):
    """Start one Gradio workspace and verify its live model registry."""
    from gradio_client import Client

    if (not isinstance(command, list) or not command or timeout_seconds <= 0
            or not 1 <= port <= 65535 or not re.fullmatch(r"[0-9a-f]{64}", source_sha256)):
        raise ValueError("Provide a command, port, positive timeout and source SHA-256")
    expected = {"schema": "vqa_demo_health_v1", "mode": "live", "ready": True,
                "model_id": expected_registry["model_id"],
                "model_revision": expected_registry["model_revision"]}
    models = set(expected_registry["models"])
    cwd, output_dir = Path(cwd).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(cwd) or cwd.is_relative_to(output_dir):
        raise ValueError("Workspace logs must not overlap the source directory")
    origin = workspace_proxy_origin(proxy_origin, port) if proxy_origin else None
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError("Web port is already in use; do not start a second model")
    output_dir.mkdir(parents=True, exist_ok=False)
    environment = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    environment.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    if origin:
        environment["GRADIO_ROOT_PATH"] = origin
    password = environment.get("VQA_DEMO_PASSWORD")
    auth = ("demo", password) if password else None
    receipt = {"schema": "vqa_workspace_session_v1", "status": "failed", "port": port,
               "source_sha256": source_sha256, "proxy_origin": origin,
               "started_at": datetime.now(timezone.utc).isoformat(),
               "gpu_answer_verified": False}
    process = None
    try:
        with (output_dir / "server.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen([str(part) for part in command], cwd=cwd, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
        receipt["pid"] = process.pid
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("Workspace stopped; read server.log")
            try:
                with urlopen(f"http://127.0.0.1:{port}/config", timeout=2):
                    pass
            except (OSError, ValueError) as error:
                if not (auth and getattr(error, "code", None) == 401):
                    time.sleep(1)
                    continue
            client = Client(f"http://127.0.0.1:{port}", auth=auth, verbose=False)
            info = client.predict(api_name="/health")
            if (any(info.get(key) != value for key, value in expected.items())
                    or set(info.get("models", [])) != models):
                raise RuntimeError("Workspace differs from the expected live model registry")
            receipt.update(status="ready", identity=info)
            return process, receipt
        raise TimeoutError("Workspace startup timed out; read server.log")
    except BaseException as error:
        receipt["error"] = {"type": type(error).__name__, "message": str(error)}
        if process is not None:
            stop_web(process)
        raise
    finally:
        receipt["checked_at"] = datetime.now(timezone.utc).isoformat()
        try:
            with (output_dir / "receipt.json").open("x", encoding="utf-8") as saved:
                json.dump(receipt, saved, ensure_ascii=False, indent=2)
        except BaseException:
            if process is not None:
                stop_web(process)
            raise
