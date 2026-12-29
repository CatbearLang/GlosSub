"""Adaptador de demostración. Solo japonés → español, clips cortos, sin servicios externos."""
import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "bin" / "engine"
MODEL = "ggml-large-v3-turbo-q5_0.bin"
LOCK = threading.Lock()


class EngineError(Exception):
    """Only short, safe diagnostics go into an HTTP error or the terminal."""


def generate(kind, text):
    try:
        with LOCK:
            output = subprocess.run([ENGINE, kind], input=text, encoding="utf-8",
                                    capture_output=True, timeout=12 if kind == "align" else 24)
    except subprocess.TimeoutExpired as exc:
        raise EngineError("tiempo de espera agotado") from exc
    except OSError as exc:
        raise EngineError("no se pudo iniciar el motor local") from exc
    if output.returncode == 2:
        raise EngineError("el filtro de Apple rechazó el fragmento")
    if output.returncode == 3:
        raise EngineError("no hay un traductor ja → es instalado en este Mac")
    if output.returncode:
        raise EngineError("falló el motor local de Apple")
    try:
        result = json.loads(output.stdout)
    except ValueError as exc:
        raise EngineError("respuesta ilegible") from exc
    if not isinstance(result, dict):
        raise EngineError("respuesta inválida")
    return result


def translate(cue_id, source):
    # Only this cue needs a second engine. Never mark a refusal as music.
    errors = []
    for mode in ("translate", "translate-installed"):
        try:
            value = generate(mode, source).get("t")
            if not isinstance(value, str) or not value.strip():
                raise EngineError("traducción vacía")
            value = " ".join(value.split())
            if len(value) > max(60, 6 * len(source)) or (len(source) <= 2 and len(value) > 25):
                raise EngineError("traducción demasiado larga")
            if errors:
                print(f"Fragmento {cue_id}: {errors[0]}. Traducido con Apple Translation local.",
                      file=sys.stderr)
            return value
        except EngineError as exc:
            errors.append(str(exc))
    raise EngineError(f"Fragmento {cue_id}: {errors[0]}. Apple Translation: {errors[1]}.")


def complete(kind, text):
    if kind == "connection_ping":
        return {"ok": True}
    if kind == "translation_subtitle_batch":
        batch = text.split("TARGET_CUES:\n", 1)[1].split("\n\n", 1)[0].splitlines()
        items = []
        for line in batch:
            i, _, source = line.split("|", 2)
            try:
                value = translate(int(i), source.removeprefix("split|"))
                items.append(dict(i=int(i), t=value, n=None))
            except EngineError as exc:
                if len(batch) == 1:
                    raise
                # Rust retries only missing IDs and checkpoints successful ones.
                print(exc, file=sys.stderr)
        return {"items": items}
    if kind == "align_subtitle_batch":
        cues = []
        for i, src, tgt in re.findall(r"id=(\d+)\nsrc: (.+)\ntgt: (.+)", text):
            try:
                groups = generate("align", "Japonés: " + src + "\nEspañol: " + tgt).get("g")
                if isinstance(groups, list):
                    cues.append(dict(i=int(i), g=groups))
            except EngineError as exc:
                # A failed optional alignment must not discard the other cues.
                print(f"Fragmento {i} sin alineación: {exc}", file=sys.stderr)
        return {"cues": cues}
    if kind == "gloss_explanation":
        surface = re.search(r"CLICKED_EXPRESSION: (.+)", text)[1]
        sentence = re.search(r"SENTENCE_SRC: (.+)", text)[1]
        result = generate("gloss", "Expresión: " + surface + "\nOración: " + sentence)
        result["surface"] = surface
        return result
    raise ValueError("La demo solo admite traducción en dos pasos y glosas.")


class Adapter(BaseHTTPRequestHandler):
    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/v1/models":
            return self.send_error(404)
        self.send_json({"data": [{"id": "apple-local"}]})

    def do_POST(self):
        if self.path != "/v1/chat/completions" or self.headers.get("Origin"):
            return self.send_error(403)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= 262144:
            return self.send_error(413)
        try:
            data = json.loads(self.rfile.read(size))
            schema = data.get("response_format", {}).get("json_schema", {})
            if not schema.get("name"):
                return self.send_json({"error": {"message": "Se requiere un esquema con nombre."}}, 400)
            content = complete(schema["name"], data["messages"][-1]["content"])
            self.send_json({"model": "apple-local", "choices": [
                {"message": {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)}}]})
        except EngineError as exc:
            print("Error del adaptador:", exc, file=sys.stderr)
            self.send_json({"error": {"code": "local_generation_failed", "message": str(exc)}}, 422)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            self.send_json({"error": {"message": "Petición de demo inválida o no admitida."}}, 400)


if __name__ == "__main__":
    os.umask(0o077)
    data = Path(os.environ.get("DEMO_DATA", ROOT / "datos-locales"))
    (data / "models").mkdir(parents=True, exist_ok=True)
    original = Path.home() / ".glossub" / "models" / MODEL
    target = data / "models" / MODEL
    if not target.exists() and original.is_file():
        target.symlink_to(original)
    with ThreadingHTTPServer(("127.0.0.1", 0), Adapter) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        config = f"""
[server]
allowed_roots = [{json.dumps(str(ROOT / 'ejemplos'), ensure_ascii=False)}]
[translation]
default_provider_id = "apple-local"
default_source_lang = "ja"
default_target_lang = "es"
default_layout = "aligned"
two_pass_mode = true
enable_show_bible = false
batch_size = 3
concurrency = 1
[[providers]]
id = "apple-local"
kind = "open_ai_compat"
display_name = "Apple Intelligence · ja → es"
model = "apple-local"
base_url = "http://127.0.0.1:{server.server_port}/v1"
"""
        (data / "config.toml").write_text(config)
        binary = os.environ.get("DEMO_BIN", ROOT / "bin" / "glossub")
        args = [binary, "serve", "--host", "127.0.0.1", "--port", "0"]
        if "--no-open" not in sys.argv:
            args.append("--open")
        print("GlosSub · Japonés → Español · Ctrl+C para cerrar", flush=True)
        try:
            subprocess.run(args, env={"GLOSSUB_HOME": str(data), "HOME": str(data),
                "PATH": os.environ["PATH"]}, check=True)
        except KeyboardInterrupt:
            pass
