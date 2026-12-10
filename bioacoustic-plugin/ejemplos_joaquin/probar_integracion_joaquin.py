"""Simulador de cliente EMBox v3 (Joaquín) que prueba todo el flujo HTTP GET/POST."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8765/api/v1/bioacoustic"
ROOT = Path(__file__).resolve().parent.parent


def pretty(title: str, resp: requests.Response) -> dict:
    print(f"\n=== {title} [HTTP {resp.status_code}] ===")
    data = resp.json()
    print(json.dumps(data, ensure_ascii=False, indent=2)[:1200])
    return data


def main() -> int:
    # 1. Health check
    try:
        r = requests.get(f"{BASE}/health", timeout=5)
    except requests.ConnectionError:
        print("ERROR: El servidor no está corriendo en http://127.0.0.1:8765.")
        print("Inicie primero Iniciar_Plugin.cmd o Iniciar_Servidor_Solo_API.cmd")
        return 1
    pretty("1. GET /health", r)
    assert r.status_code == 200

    wav = str((ROOT / "data" / "demo_entrevista_pericial.wav").resolve())
    turns = str((ROOT / "data" / "demo_turns_verbal.json").resolve())

    # 2. Sugerir tramos calmados
    r = requests.post(
        f"{BASE}/baseline/suggest",
        json={"audio_path": wav, "turns_verbal_path": turns, "subject_id": "P"},
        timeout=30,
    )
    pretty("2. POST /baseline/suggest", r)
    assert r.status_code == 200

    # 3. Calibrar línea base v1 (1 rango calmado)
    r = requests.post(
        f"{BASE}/baseline",
        json={
            "project_id": "Entrevistas_2026_Demo",
            "recording_id": "demo_entrevista_pericial",
            "audio_path": wav,
            "audio_origin": "original",
            "subject_id": "P",
            "ranges_ms": [{"initTimeInMS": 14400, "lengthInMS": 7000}],
            "turns_verbal_path": turns,
            "author": "Joaquín Torres (Prueba)",
            "reason": "Tramo calmado T04 seleccionado en línea de tiempo",
        },
        timeout=30,
    )
    bl1 = pretty("3. POST /baseline (v1 · 1 rango)", r)
    assert r.status_code == 200

    # 4. Cambiar línea base v2 (2 rangos dentro de T04) sin sobrescribir v1
    r = requests.post(
        f"{BASE}/baseline",
        json={
            "ranges_ms": [
                {"initTimeInMS": 14500, "lengthInMS": 2500},
                {"initTimeInMS": 17500, "lengthInMS": 3500},
            ],
            "author": "Joaquín Torres (Prueba)",
            "reason": "Ajuste multi-rango desde preferencias de audio",
        },
        timeout=30,
    )
    bl2 = pretty("4. POST /baseline (v2 · multi-rango)", r)
    assert r.status_code == 200 and bl2["baseline_version"] == bl1["baseline_version"] + 1

    # 5. Ejecutar análisis con sensibilidad media
    r = requests.post(
        f"{BASE}/analyze",
        json={
            "baseline_id": bl2["baseline_id"],
            "sensitivity": "media",
            "preserve_pitch_preference": True,
        },
        timeout=60,
    )
    an = pretty("5. POST /analyze", r)
    assert r.status_code == 200 and len(an["alerts"]) >= 1

    # 6. Ajustar intervalo de la primera alerta (versionado 5-10s -> 5-11s sin sobrescribir)
    first = an["alerts"][0]
    r = requests.post(
        f"{BASE}/segments/adjust",
        json={
            "candidate_id": first["candidate_id"],
            "new_interval_ms": {
                "initTimeInMS": first["initTimeInMS"],
                "lengthInMS": first["lengthInMS"] + 1000,
            },
            "new_state": "segmento",
            "author": "María González",
            "reason": "Ampliación +1000 ms para incluir cierre de frase",
        },
        timeout=30,
    )
    adj = pretty("6. POST /segments/adjust (v1 -> v2)", r)
    assert r.status_code == 200 and adj["current_version"] == 2

    # 7. Registrar evento de entorno acústico exterior
    r = requests.post(
        f"{BASE}/ambient-events",
        json={
            "recording_id": "demo_entrevista_pericial",
            "initTimeInMS": 33000,
            "lengthInMS": 1800,
            "label": "Canto de ave en fondo exterior",
            "source": "original",
            "author": "María González",
        },
        timeout=15,
    )
    pretty("7. POST /ambient-events", r)
    assert r.status_code == 200

    # 8. Abrir/enfocar Viewer Especializado + consultar historial y exportación
    r = requests.post(
        f"{BASE}/viewer/open",
        json={"candidate_id": first["candidate_id"], "initTimeInMS": first["initTimeInMS"], "lengthInMS": first["lengthInMS"]},
        timeout=10,
    )
    pretty("8. POST /viewer/open", r)
    assert r.status_code == 200

    r = requests.get(f"{BASE}/history", timeout=10)
    pretty("9. GET /history (7.1 Historial de cambios)", r)
    assert r.status_code == 200

    print("\n[OK] Integración completa EMBox v3 <-> bioacoustic-plugin verificada con éxito.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
