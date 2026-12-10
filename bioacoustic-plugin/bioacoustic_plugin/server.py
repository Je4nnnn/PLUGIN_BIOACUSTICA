"""Servidor HTTP local (127.0.0.1:8765) con CORS para integración con EMBox v3 (Joaquín)."""

from __future__ import annotations

import json
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import API_PREFIX, DEFAULT_HOST, DEFAULT_PORT, PLUGIN_NAME, __version__
from .embox_adapter import export_analysis_bundle
from .models import BioacousticError, dumps_strict
from .store import BioacousticSessionStore


CONSOLE_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>bioacoustic-plugin · Consola API Local (EMBox v3)</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
    --ok: #22c55e; --warn: #f59e0b; --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }
  .wrap { max-width: 1120px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px; }
  h1 { margin: 0; font-size: 20px; letter-spacing: 0.2px; }
  .badge { background: rgba(34,197,94,0.16); color: var(--ok); border: 1px solid rgba(34,197,94,0.4); padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .card h2 { margin: 0 0 10px; font-size: 14px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.6px; }
  .ep { display: flex; gap: 8px; align-items: center; padding: 6px 0; border-bottom: 1px solid rgba(51,65,85,0.6); font-size: 13px; }
  .ep:last-child { border-bottom: none; }
  .m { font-family: Consolas, monospace; font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 5px; min-width: 46px; text-align: center; }
  .GET { background: rgba(56,189,248,0.18); color: #38bdf8; }
  .POST { background: rgba(245,158,11,0.18); color: #fbbf24; }
  code { font-family: Consolas, monospace; font-size: 12px; color: #e2e8f0; }
  .btn { background: #0284c7; color: #fff; border: none; border-radius: 7px; padding: 7px 12px; font-size: 12px; cursor: pointer; font-weight: 600; }
  .btn:hover { background: #0369a1; }
  .btn-sec { background: #334155; }
  .btn-sec:hover { background: #475569; }
  .row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  textarea, pre { width: 100%; background: #0b1220; color: #e2e8f0; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-family: Consolas, monospace; font-size: 12px; overflow: auto; }
  textarea { min-height: 150px; resize: vertical; }
  pre { min-height: 220px; max-height: 420px; margin: 0; white-space: pre-wrap; }
  .note { font-size: 12px; color: var(--muted); margin-top: 14px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>bioacoustic-plugin · Servidor HTTP Local para EMBox v3</h1>
      <div style="color:#94a3b8;font-size:13px;margin-top:4px;">Base URL: <code>http://127.0.0.1:8765/api/v1/bioacoustic</code> · CORS habilitado · 100 % local</div>
    </div>
    <span class="badge">● ACTIVO v1.0.0</span>
  </header>

  <div class="grid">
    <div class="card">
      <h2>Endpoints GET / POST disponibles</h2>
      <div class="ep"><span class="m GET">GET</span><code>/api/v1/bioacoustic/health</code></div>
      <div class="ep"><span class="m GET">GET</span><code>/api/v1/bioacoustic/state</code></div>
      <div class="ep"><span class="m GET">GET</span><code>/api/v1/bioacoustic/baselines</code></div>
      <div class="ep"><span class="m POST">POST</span><code>/api/v1/bioacoustic/baseline</code></div>
      <div class="ep"><span class="m POST">POST</span><code>/api/v1/bioacoustic/baseline/suggest</code></div>
      <div class="ep"><span class="m POST">POST</span><code>/api/v1/bioacoustic/analyze</code></div>
      <div class="ep"><span class="m GET">GET</span><code>/api/v1/bioacoustic/alerts</code></div>
      <div class="ep"><span class="m POST">POST</span><code>/api/v1/bioacoustic/segments/adjust</code></div>
      <div class="ep"><span class="m GET">GET</span><code>/api/v1/bioacoustic/segments/{id}/history</code></div>
      <div class="ep"><span class="m GET">GET</span><code>/api/v1/bioacoustic/ambient-events</code></div>
      <div class="ep"><span class="m POST">POST</span><code>/api/v1/bioacoustic/ambient-events</code></div>
      <div class="ep"><span class="m GET">GET</span><code>/api/v1/bioacoustic/history</code></div>
      <div class="ep"><span class="m GET">GET</span><code>/api/v1/bioacoustic/waveform</code></div>
      <div class="ep"><span class="m POST">POST</span><code>/api/v1/bioacoustic/viewer/open</code></div>
      <div class="ep"><span class="m POST">POST</span><code>/api/v1/bioacoustic/export/embox</code></div>
    </div>

    <div class="card">
      <h2>Probador rápido (Joaquín / EMBox v3)</h2>
      <div class="row">
        <button class="btn" onclick="callGet('/health')">GET /health</button>
        <button class="btn btn-sec" onclick="callGet('/state')">GET /state</button>
        <button class="btn btn-sec" onclick="callGet('/baselines')">GET /baselines</button>
        <button class="btn btn-sec" onclick="callGet('/alerts')">GET /alerts</button>
        <button class="btn btn-sec" onclick="callGet('/history')">GET /history</button>
      </div>
      <div style="font-size:12px;color:#94a3b8;margin-bottom:6px;">POST personalizado (ruta relativa a <code>/api/v1/bioacoustic</code>):</div>
      <div class="row">
        <input id="ep" value="/baseline" style="flex:1;background:#0b1220;color:#fff;border:1px solid #334155;border-radius:6px;padding:6px 10px;font-family:Consolas,monospace;" />
        <button class="btn" onclick="callPost()">Enviar POST</button>
      </div>
      <textarea id="body">{
  "ranges_ms": [
    { "initTimeInMS": 14500, "lengthInMS": 6500 }
  ],
  "author": "Joaquín / Prueba EMBox",
  "reason": "Tramo calmado seleccionado desde línea de tiempo"
}</textarea>
      <div style="font-size:12px;color:#94a3b8;margin:10px 0 6px;">Respuesta JSON:</div>
      <pre id="out">Pulse un botón para probar la API local...</pre>
    </div>
  </div>
  <div class="note">Herramienta de apoyo bioacústico trazable (SCAnS / EMBox). No constituye detector automático de engaño ni diagnóstico emocional.</div>
</div>
<script>
const BASE = '/api/v1/bioacoustic';
async function callGet(path) {
  const res = await fetch(BASE + path);
  const txt = await res.text();
  document.getElementById('out').textContent = `HTTP ${res.status}\\n` + txt;
}
async function callPost() {
  const path = document.getElementById('ep').value.trim();
  const body = document.getElementById('body').value;
  const res = await fetch(BASE + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body
  });
  const txt = await res.text();
  document.getElementById('out').textContent = `HTTP ${res.status}\\n` + txt;
}
</script>
</body>
</html>
"""


def _make_handler(store: BioacousticSessionStore, default_export_root: Path):
    class BioacousticHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Mantener consola limpia en modo GUI; los errores se informan vía JSON.
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With")
            self.send_header("Cache-Control", "no-store")

        def _send_json(self, status_code: int, payload: Any) -> None:
            raw = (dumps_strict(payload, indent=2) + "\n").encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, status_code: int, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length_str = self.headers.get("Content-Length")
            if not length_str:
                return {}
            try:
                length = int(length_str)
            except ValueError as exc:
                raise BioacousticError("Content-Length inválido.", error_code="INVALID_JSON", http_status=400) from exc
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise BioacousticError(f"JSON mal formado: {exc}", error_code="INVALID_JSON", http_status=400) from exc
            if not isinstance(parsed, dict):
                raise BioacousticError("El cuerpo de la petición debe ser un objeto JSON.", error_code="INVALID_JSON", http_status=400)
            return parsed

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path in ("/", "/docs", "/console"):
                    self._send_html(200, CONSOLE_HTML)
                    return

                if not path.startswith(API_PREFIX):
                    self._send_json(404, {"status": "error", "error_code": "NOT_FOUND", "message": f"Ruta no encontrada: {path}"})
                    return

                sub = path[len(API_PREFIX) :] or "/"

                if sub == "/health":
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "plugin": PLUGIN_NAME,
                            "version": __version__,
                            "capabilities": [
                                "calm_baseline",
                                "5_families",
                                "4_indicators",
                                "versioned_revisions",
                                "ambient_events",
                                "verbal_turns_correlation",
                                "embox_export",
                            ],
                        },
                    )
                    return

                if sub == "/state":
                    self._send_json(200, store.get_state_snapshot())
                    return

                if sub == "/baselines":
                    self._send_json(200, {"baselines": store.get_baselines(), "latest_baseline_id": store.latest_baseline_id})
                    return

                if sub.startswith("/baselines/"):
                    bid = sub.split("/", 2)[2]
                    self._send_json(200, store.get_baseline(bid))
                    return

                if sub == "/analyses":
                    items = []
                    for aid in store.analysis_order:
                        an = store.analyses[aid]
                        items.append(
                            {
                                "analysis_id": aid,
                                "created_at": an["created_at"],
                                "baseline_id": an["baseline_id"],
                                "baseline_version": an["baseline_version"],
                                "sensitivity": an["sensitivity"],
                                "alerts_count": len(an["alerts"]),
                            }
                        )
                    self._send_json(200, {"analyses": items, "latest_analysis_id": store.latest_analysis_id})
                    return

                if sub.startswith("/analyses/"):
                    aid = sub.split("/", 2)[2]
                    an = store.get_analysis(aid)
                    if qs.get("compact", ["false"])[0].lower() in ("1", "true"):
                        an.pop("windows", None)
                        an.pop("f0_contour", None)
                        an.pop("waveform_preview", None)
                    self._send_json(200, an)
                    return

                if sub == "/alerts":
                    aid = qs.get("analysis_id", [None])[0]
                    alerts = store.get_alerts(aid)
                    state_filter = qs.get("state", [None])[0]
                    if state_filter:
                        alerts = [a for a in alerts if a["state"] == state_filter]
                    self._send_json(
                        200,
                        {
                            "analysis_id": aid or store.latest_analysis_id,
                            "count": len(alerts),
                            "alerts": alerts,
                        },
                    )
                    return

                if sub.startswith("/segments/"):
                    parts = sub.strip("/").split("/")
                    if len(parts) == 2:
                        seg = store.get_segment(parts[1])
                        self._send_json(200, seg)
                        return
                    if len(parts) == 3 and parts[2] == "history":
                        seg = store.get_segment(parts[1])
                        self._send_json(
                            200,
                            {
                                "candidate_id": seg["candidate_id"],
                                "current_version": seg["revision_version"],
                                "state": seg["state"],
                                "revision_history": seg["revision_history"],
                            },
                        )
                        return

                if sub == "/ambient-events":
                    self._send_json(200, {"ambient_events": store.get_ambient_events()})
                    return

                if sub == "/history":
                    self._send_json(200, {"history": store.get_history()})
                    return

                if sub in ("/waveform", "/series"):
                    self._send_json(200, store.get_waveform_and_series())
                    return

                self._send_json(404, {"status": "error", "error_code": "NOT_FOUND", "message": f"Endpoint GET no encontrado: {sub}"})
            except BioacousticError as exc:
                self._send_json(exc.http_status, exc.to_payload())
            except Exception as exc:
                self._send_json(500, {"status": "error", "error_code": "INTERNAL_ERROR", "message": str(exc)})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"

            try:
                if not path.startswith(API_PREFIX):
                    self._send_json(404, {"status": "error", "error_code": "NOT_FOUND", "message": f"Ruta no encontrada: {path}"})
                    return

                sub = path[len(API_PREFIX) :] or "/"
                body = self._read_json_body()

                if sub == "/audio/load":
                    audio_path = body.get("audio_path")
                    if not audio_path:
                        raise BioacousticError("Falta 'audio_path'.", error_code="INVALID_REQUEST", http_status=400)
                    meta = store.ensure_audio_loaded(
                        audio_path,
                        channel=int(body.get("channel", 0)),
                        audio_origin=str(body.get("audio_origin", "original")),
                        parent_sha256=body.get("parent_sha256"),
                        project_id=body.get("project_id"),
                        recording_id=body.get("recording_id"),
                    )
                    turns = None
                    if body.get("turns_verbal") is not None:
                        turns = store.load_turns(body["turns_verbal"])
                    elif body.get("turns_verbal_path"):
                        turns = store.load_turns(body["turns_verbal_path"])
                    self._send_json(200, {"status": "loaded", "audio": meta, "turns_loaded": turns is not None})
                    return

                if sub == "/baseline/suggest":
                    suggestions = store.suggest_calm_baseline(
                        audio_path=body.get("audio_path"),
                        audio_origin=str(body.get("audio_origin", "original")),
                        turns_verbal_path=body.get("turns_verbal_path"),
                        turns_verbal=body.get("turns_verbal"),
                        subject_id=body.get("subject_id"),
                        min_duration_ms=int(body.get("min_duration_ms", 4000)),
                        top_k=int(body.get("top_k", 5)),
                    )
                    self._send_json(200, {"status": "ok", "candidates": suggestions})
                    return

                if sub == "/baseline":
                    ranges = body.get("ranges_ms")
                    # También permitir rango único directo en la raíz por comodidad de pruebas
                    if ranges is None and ("initTimeInMS" in body or "start_ms" in body):
                        ranges = [body]
                    res = store.calibrate_baseline(
                        ranges_ms=ranges,
                        audio_path=body.get("audio_path"),
                        audio_origin=str(body.get("audio_origin", "original")),
                        parent_sha256=body.get("parent_sha256"),
                        project_id=body.get("project_id"),
                        recording_id=body.get("recording_id"),
                        subject_id=body.get("subject_id"),
                        turns_verbal_path=body.get("turns_verbal_path"),
                        turns_verbal=body.get("turns_verbal"),
                        author=str(body.get("author", "Especialista")),
                        reason=str(body.get("reason", "Tramo calmado seleccionado en línea de tiempo")),
                        channel=int(body.get("channel", 0)),
                    )
                    # Respuesta fiel al contrato 3.2
                    self._send_json(200, res)
                    return

                if sub == "/analyze":
                    report = store.run_analysis(
                        audio_path=body.get("audio_path"),
                        audio_origin=str(body.get("audio_origin", "original")),
                        parent_sha256=body.get("parent_sha256"),
                        project_id=body.get("project_id"),
                        recording_id=body.get("recording_id"),
                        baseline_id=body.get("baseline_id"),
                        baseline_version=body.get("baseline_version"),
                        sensitivity=str(body.get("sensitivity", "media")),
                        preserve_pitch_preference=bool(body.get("preserve_pitch_preference", True)),
                        turns_verbal_path=body.get("turns_verbal_path"),
                        turns_verbal=body.get("turns_verbal"),
                        subject_id=body.get("subject_id"),
                        channel=int(body.get("channel", 0)),
                    )
                    # Devolver estructura del contrato 3.3 (compacta y rápida para la línea de tiempo)
                    resp = {
                        "status": "completed",
                        "analysis_id": report["analysis_id"],
                        "project_id": report["project_id"],
                        "recording_id": report["recording_id"],
                        "baseline_id": report["baseline_id"],
                        "baseline_version": report["baseline_version"],
                        "sensitivity": report["sensitivity"],
                        "audio_origin": report["audio_origin"],
                        "subject_id": report["subject_id"],
                        "alerts_count": len(report["alerts"]),
                        "alerts": report["alerts"],
                        "affective_supervised_port": report["affective_supervised_port"],
                        "limitations": report["limitations"],
                    }
                    self._send_json(200, resp)
                    return

                if sub == "/segments/adjust":
                    cid = body.get("candidate_id")
                    if not cid:
                        raise BioacousticError("Falta 'candidate_id'.", error_code="INVALID_REQUEST", http_status=400)
                    res = store.adjust_segment(
                        candidate_id=str(cid),
                        new_interval_ms=body.get("new_interval_ms"),
                        new_state=body.get("new_state"),
                        author=str(body.get("author", "")),
                        reason=str(body.get("reason", "")),
                        analysis_id=body.get("analysis_id"),
                    )
                    self._send_json(200, res)
                    return

                if sub == "/segments/manual":
                    iv = body.get("interval_ms") or body
                    seg = store.add_manual_segment(
                        interval_ms=iv,
                        state=str(body.get("state", "segmento")),
                        author=str(body.get("author", "Especialista")),
                        reason=str(body.get("reason", "Segmento manual desde línea de tiempo")),
                        analysis_id=body.get("analysis_id"),
                    )
                    self._send_json(200, {"status": "created", "segment": seg})
                    return

                if sub == "/ambient-events":
                    ev = store.add_ambient_event(
                        interval_ms=body,
                        label=str(body.get("label", "")),
                        recording_id=body.get("recording_id"),
                        source=str(body.get("source", "original")),
                        author=str(body.get("author", "Especialista")),
                        notes=str(body.get("notes", "")),
                    )
                    self._send_json(200, {"status": "recorded", "event": ev})
                    return

                if sub == "/viewer/open":
                    res = store.request_open_viewer(body)
                    self._send_json(200, res)
                    return

                if sub == "/export/embox":
                    aid = body.get("analysis_id")
                    report = store.get_analysis(aid) if aid else store.get_latest_analysis(include_heavy=True)
                    if report is None:
                        raise BioacousticError("No hay análisis completado para exportar.", error_code="ANALYSIS_NOT_FOUND", http_status=404)
                    out_dir = Path(body["output_dir"]) if body.get("output_dir") else (default_export_root / f"export_{report['analysis_id']}")
                    exp = export_analysis_bundle(
                        report,
                        out_dir,
                        ambient_events=store.get_ambient_events(),
                        baselines_history=store.get_baselines(),
                        history_log=store.get_history(),
                        include_unconfirmed=bool(body.get("include_unconfirmed", True)),
                        export_embox_v05=bool(body.get("export_embox_v05", True)),
                    )
                    self._send_json(200, {"status": "exported", **exp})
                    return

                self._send_json(404, {"status": "error", "error_code": "NOT_FOUND", "message": f"Endpoint POST no encontrado: {sub}"})
            except BioacousticError as exc:
                self._send_json(exc.http_status, exc.to_payload())
            except Exception as exc:
                self._send_json(500, {"status": "error", "error_code": "INTERNAL_ERROR", "message": str(exc)})

    return BioacousticHandler


class BioacousticHTTPServer:
    """Controlador de ciclo de vida del servidor HTTP local 127.0.0.1:8765."""

    def __init__(
        self,
        store: BioacousticSessionStore,
        *,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        export_root: str | Path | None = None,
    ) -> None:
        self.store = store
        self.host = host
        self.port = port
        self.export_root = Path(export_root) if export_root else (Path.cwd() / "salidas")
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        port = self._httpd.server_address[1] if self._httpd else self.port
        return f"http://{self.host}:{port}{API_PREFIX}"

    @property
    def root_url(self) -> str:
        port = self._httpd.server_address[1] if self._httpd else self.port
        return f"http://{self.host}:{port}"

    def start_background(self) -> str:
        handler_cls = _make_handler(self.store, self.export_root)
        self._httpd = ThreadingHTTPServer((self.host, self.port), handler_cls)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="bioacoustic-http", daemon=True)
        self._thread.start()
        return self.base_url

    def serve_forever(self) -> None:
        handler_cls = _make_handler(self.store, self.export_root)
        self._httpd = ThreadingHTTPServer((self.host, self.port), handler_cls)
        print(f"[{PLUGIN_NAME} v{__version__}] Servidor HTTP local escuchando en {self.root_url}")
        print(f"  Consola interactiva : {self.root_url}/")
        print(f"  Base API EMBox v3   : {self.base_url}")
        print("  Presione Ctrl+C para detener.")
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
