from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import unquote

try:
    from api.analyzer import ExerciseAnalyzer
except ImportError:
    from analyzer import ExerciseAnalyzer

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
ANALYZERS = {
    "pushup": ExerciseAnalyzer("pushup"),
    "squat": ExerciseAnalyzer("squat"),
}


class PushupHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Filename, X-Exercise")
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = STATIC_INDEX.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path == "/api/health":
            self._send_json(200, {
                "status": "ok",
                "models": [
                    "models/pushup_model/pushup_world_ensemble.pkl",
                    "models/squat_model/squat_world_ensemble.pkl",
                ],
            })
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/api/analyze":
            self._send_json(404, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return

        if length <= 0:
            self._send_json(400, {"error": "Empty request body"})
            return

        raw_body = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "")
        filename = unquote(self.headers.get("X-Filename", "upload.mp4"))
        exercise = self.headers.get("X-Exercise", "pushup").strip().lower()
        video_bytes = raw_body

        if exercise not in ANALYZERS:
            self._send_json(400, {"error": f"Unsupported exercise '{exercise}'. Use 'pushup' or 'squat'."})
            return

        # Support standard multipart/form-data as well as raw binary uploads
        if content_type.startswith("multipart/form-data"):
            msg_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + raw_body
            msg = BytesParser(policy=email_default_policy).parsebytes(msg_bytes)
            found = False
            for part in msg.iter_parts():
                part_filename = part.get_filename()
                if part_filename or part.get_param("name", header="content-disposition") == "video":
                    filename = part_filename or filename
                    video_bytes = part.get_payload(decode=True)
                    found = True
                    break
            if not found:
                self._send_json(400, {"error": "No video file found in multipart payload"})
                return

        suffix = Path(filename).suffix.lower()
        if suffix not in {".mp4", ".mov", ".avi", ".webm"}:
            suffix = ".mp4"

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(video_bytes)
                tmp_path = Path(tmp.name)

            result = ANALYZERS[exercise].analyze(tmp_path)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


handler = PushupHandler


def main():
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), PushupHandler)
    print(f"SportsTalent AI server listening at http://{host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
