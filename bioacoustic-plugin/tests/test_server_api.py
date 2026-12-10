"""Pruebas end-to-end del servidor HTTP local (GET/POST/CORS) para integración con Joaquín."""

from __future__ import annotations

from pathlib import Path

import pytest
import requests

from bioacoustic_plugin.demo_data import generate_demo_interview
from bioacoustic_plugin.server import BioacousticHTTPServer
from bioacoustic_plugin.store import BioacousticSessionStore


@pytest.fixture()
def live_server(tmp_path: Path):
    demo = generate_demo_interview(tmp_path / "data")
    store = BioacousticSessionStore(state_dir=tmp_path / "state")
    srv = BioacousticHTTPServer(store, host="127.0.0.1", port=0, export_root=tmp_path / "salidas")
    base_url = srv.start_background()
    yield base_url, srv.root_url, demo, store
    srv.stop()


def test_cors_preflight_and_health(live_server) -> None:
    base_url, root_url, _, _ = live_server
    opt = requests.options(f"{base_url}/baseline", timeout=5)
    assert opt.status_code == 204
    assert opt.headers.get("Access-Control-Allow-Origin") == "*"
    assert "POST" in opt.headers.get("Access-Control-Allow-Methods", "")

    h = requests.get(f"{base_url}/health", timeout=5)
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["plugin"] == "bioacoustic-plugin"
    assert "calm_baseline" in body["capabilities"]

    console = requests.get(f"{root_url}/", timeout=5)
    assert console.status_code == 200
    assert "bioacoustic-plugin" in console.text


def test_full_joaquin_http_workflow(live_server) -> None:
    base_url, _, demo, _ = live_server

    # 1. Error controlado 422 si duración < 4000 ms
    r_err = requests.post(
        f"{base_url}/baseline",
        json={
            "audio_path": demo["wav_path"],
            "turns_verbal_path": demo["turns_path"],
            "subject_id": "P",
            "ranges_ms": [{"initTimeInMS": 14400, "lengthInMS": 2000}],
        },
        timeout=20,
    )
    assert r_err.status_code == 422
    assert r_err.json()["error_code"] == "INSUFFICIENT_DURATION"

    # 2. POST /baseline válido (formato start_ms / end_ms también aceptado)
    r_bl = requests.post(
        f"{base_url}/baseline",
        json={
            "project_id": "Entrevistas_2026",
            "recording_id": "demo_entrevista_pericial",
            "audio_path": demo["wav_path"],
            "audio_origin": "original",
            "subject_id": "P",
            "ranges_ms": [{"start_ms": 14400, "end_ms": 21400}],
            "turns_verbal_path": demo["turns_path"],
            "author": "Joaquín",
            "reason": "Tramo calmado T04",
        },
        timeout=20,
    )
    assert r_bl.status_code == 200
    bl = r_bl.json()
    assert bl["status"] == "calibrated"
    assert bl["baseline_id"] == "BL-0001"
    assert bl["baseline_version"] == 1
    assert bl["quality"] == "ALTA"

    # 3. POST /analyze
    r_an = requests.post(
        f"{base_url}/analyze",
        json={"baseline_id": "BL-0001", "sensitivity": "media", "preserve_pitch_preference": True},
        timeout=30,
    )
    assert r_an.status_code == 200
    an = r_an.json()
    assert an["status"] == "completed"
    assert len(an["alerts"]) >= 2
    first = an["alerts"][0]
    for k in ("initTimeInMS", "lengthInMS", "start_ms", "end_ms", "indicators", "summary_for_popover"):
        assert k in first

    # 4. GET /alerts & GET /waveform & GET /state
    assert requests.get(f"{base_url}/alerts", timeout=5).json()["count"] == len(an["alerts"])
    wf = requests.get(f"{base_url}/waveform", timeout=5).json()
    assert len(wf["waveform_preview"]["times_ms"]) > 50
    assert requests.get(f"{base_url}/state", timeout=5).json()["latest_baseline_id"] == "BL-0001"

    # 5. POST /segments/adjust (trazabilidad versionada 5-10s -> 5-11s)
    r_adj = requests.post(
        f"{base_url}/segments/adjust",
        json={
            "candidate_id": first["candidate_id"],
            "new_interval_ms": {"initTimeInMS": first["initTimeInMS"], "lengthInMS": first["lengthInMS"] + 1000},
            "new_state": "segmento",
            "author": "María González",
            "reason": "Ampliación de 1 segundo para cierre",
        },
        timeout=20,
    )
    assert r_adj.status_code == 200
    adj = r_adj.json()
    assert adj["current_version"] == 2
    assert adj["revision_history"][1]["delta_from_prev"]["length_ms"] == 1000

    # 6. GET /segments/{id}/history
    hist_seg = requests.get(f"{base_url}/segments/{first['candidate_id']}/history", timeout=5).json()
    assert len(hist_seg["revision_history"]) == 2

    # 7. POST /ambient-events & GET /ambient-events
    r_amb = requests.post(
        f"{base_url}/ambient-events",
        json={
            "recording_id": "demo_entrevista_pericial",
            "initTimeInMS": 33000,
            "lengthInMS": 1800,
            "label": "Canto de ave en fondo exterior",
            "source": "original",
            "author": "María González",
        },
        timeout=10,
    )
    assert r_amb.status_code == 200
    assert len(requests.get(f"{base_url}/ambient-events", timeout=5).json()["ambient_events"]) == 1

    # 8. POST /viewer/open & POST /export/embox & GET /history
    r_open = requests.post(
        f"{base_url}/viewer/open",
        json={"candidate_id": first["candidate_id"], "initTimeInMS": first["initTimeInMS"], "lengthInMS": first["lengthInMS"]},
        timeout=5,
    )
    assert r_open.status_code == 200
    r_exp = requests.post(f"{base_url}/export/embox", json={}, timeout=20)
    assert r_exp.status_code == 200
    assert r_exp.json()["status"] == "exported"
    assert len(requests.get(f"{base_url}/history", timeout=5).json()["history"]) >= 4
