"""Smoke-test a native GlosSub binary with no provider or downloads."""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def check(app, tag):
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        env = {k: v for k, v in os.environ.items()
               if k.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "PATHEXT", "COMSPEC",
                                "TMPDIR", "TMP", "TEMP", "LANG", "SYSTEMDRIVE"}}
        env.update(GLOSSUB_HOME=tmp, HOME=tmp, USERPROFILE=tmp, LOCALAPPDATA=tmp,
                   APPDATA=tmp, CODEX_HOME=str(home / "codex"))
        version = subprocess.check_output([app, "--version"], cwd=tmp, env=env,
                                          text=True, timeout=15).strip()
        if version != "glossub " + tag.removeprefix("v"):
            raise RuntimeError(f"Unexpected binary version {version}")
        with subprocess.Popen([app, "serve", "--host", "127.0.0.1", "--port", "0"],
                              cwd=tmp, env=env) as server:
            try:
                deadline = time.monotonic() + 30
                client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                while time.monotonic() < deadline:
                    if server.poll() is not None:
                        raise RuntimeError("GlosSub exited before it became ready")
                    try:
                        info = json.loads((home / "server.json").read_bytes())
                        base = f"http://127.0.0.1:{info['port']}"
                        with client.open(base + "/api/health", timeout=3) as response:
                            status = json.load(response)
                        break
                    except (OSError, json.JSONDecodeError):
                        time.sleep(0.2)
                else:
                    raise TimeoutError("Local health check failed")
                if not (status["ok"] and status["instance_id"] == info["instance_id"]
                        and status["version"] == tag.removeprefix("v")):
                    raise RuntimeError("Incorrect instance")
                with client.open(base, timeout=5) as response:
                    if b"glossub" not in response.read().lower():
                        raise RuntimeError("Missing embedded web interface")
                if list((home / "models").glob("*.bin*")):
                    raise RuntimeError("Unexpected model download during startup")
                print(f"{version} started with an empty profile ({status['gpu_accel']})")
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        server.kill()


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(), sys.argv[2])
