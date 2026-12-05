"""
principia.web.server
====================
Zero-dependency HTTP server serving the interactive PRINCIPIA Live Observatory
(`http://127.0.0.1:8780`), exposing:
  - Interactive zoomable 5-biome Archipelago terrain & 256-player sprite viewport,
  - Live `FormalGen` green/pale-yellow/gold String-Diagram SVG inspector for every
    discovered mechanism in the Royal Academy Registry, and
  - Compiled `Lean 4` certificate & 5-arm Dual-LoRA benchmark comparison telemetry.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

OBSERVATORY_HTML_PATH = Path(__file__).resolve().parent / "observatory.html"


def serve_observatory(host: str = "127.0.0.1", port: int = 8780, trace_path: str = "") -> None:
    repo_root = Path(__file__).resolve().parents[2]
    resolved_trace = (repo_root / trace_path) if trace_path else (repo_root / "results/benchmark_5arm/1_dual_lora_lean.json")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/trace"):
                payload = {}
                if resolved_trace.exists():
                    payload = json.loads(resolved_trace.read_text(encoding="utf-8"))
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            html = OBSERVATORY_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    srv = HTTPServer((host, port), Handler)
    print(f"PRINCIPIA Observatory live at http://{host}:{port} (serving trace: {resolved_trace})")
    srv.serve_forever()
