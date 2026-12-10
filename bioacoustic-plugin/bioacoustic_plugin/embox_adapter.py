"""Adaptador de exportación para EMBox v3 (JSON contratos) y EMBOX_LOCAL v0.5 (project.json)."""

from __future__ import annotations

import csv
import hashlib
import shutil
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any

from .engine import FEATURE_SPECS
from .models import (
    BioacousticError,
    STATE_TO_EMBOX_LABEL,
    dumps_strict,
    local_now_iso,
    sha256_file,
    write_json_strict,
)

EMBOX_CHANNEL_NAME = "Audio PlugIn"
SERVICE_META = "META-INF/services/com.emcoders.scansembox.Models.CanalModel"
AUDIO_PROVIDER = "com.emcoders.audioplugin.AudioController"


def _is_audio_jar(jar_path: Path) -> bool:
    try:
        with zipfile.ZipFile(jar_path) as zf:
            lines = zf.read(SERVICE_META).decode("utf-8").splitlines()
            return AUDIO_PROVIDER in [ln.split("#", 1)[0].strip() for ln in lines]
    except Exception:
        return False


def discover_embox_audio_jar(anchor: Path) -> Path | None:
    roots = list(anchor.resolve().parents) + list(Path(__file__).resolve().parents) + [Path.cwd().resolve()]
    for root in dict.fromkeys(roots):
        pdir = root / "EMBOX_LOCAL" / "app" / "plugins"
        if pdir.is_dir():
            for jar in sorted(pdir.glob("*.jar")):
                if _is_audio_jar(jar):
                    return jar.resolve()
    return None


def export_analysis_bundle(
    report: dict[str, Any],
    output_dir: str | Path,
    *,
    ambient_events: list[dict[str, Any]] | None = None,
    baselines_history: list[dict[str, Any]] | None = None,
    history_log: list[dict[str, Any]] | None = None,
    include_unconfirmed: bool = True,
    export_embox_v05: bool = True,
) -> dict[str, Any]:
    """Exporta paquete completo reproducible para peritaje, EMBox v3 (Joaquín) y EMBOX_LOCAL v0.5."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    full_report = deepcopy(report)
    full_report["ambient_events"] = deepcopy(ambient_events or [])
    full_report["baselines_history"] = deepcopy(baselines_history or [report.get("baseline")])
    full_report["history_log"] = deepcopy(history_log or [])

    # 1. Reporte bioacústico completo (trazabilidad científica y pericial)
    report_path = write_json_strict(out / "reporte_bioacustico.json", full_report)

    # 2. Tabla CSV de ventanas (auditoría cuantitativa)
    csv_path = out / "mediciones_ventanas.csv"
    fields = [
        "id",
        "start_ms",
        "end_ms",
        "speaker_id",
        "is_baseline",
        "quality_level",
        "convergence_families",
        "arousal_z",
        "vocal_tension_z",
        "interactional_fluency_z",
    ] + list(FEATURE_SPECS.keys())
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for w in report.get("windows", []):
            ind = w["comparison"]["indicators"]
            row = {
                "id": w["id"],
                "start_ms": w["start_ms"],
                "end_ms": w["end_ms"],
                "speaker_id": w["speaker_id"],
                "is_baseline": w["is_baseline"],
                "quality_level": w["quality"]["level"],
                "convergence_families": ind.get("convergence_families"),
                "arousal_z": ind.get("arousal_z"),
                "vocal_tension_z": ind.get("vocal_tension_z"),
                "interactional_fluency_z": ind.get("interactional_fluency_z"),
                **w["measures"],
            }
            writer.writerow(row)

    # 3. Contrato EMBox v3 para Joaquín (alerts + baseline + ambient_events + history)
    v3_payload = {
        "schema_version": "embox-v3-bioacoustic-export/1.0",
        "exported_at": local_now_iso(),
        "project_id": report.get("project_id"),
        "recording_id": report.get("recording_id"),
        "analysis_id": report.get("analysis_id"),
        "source": report.get("source"),
        "baseline": report.get("baseline"),
        "baselines_history": deepcopy(baselines_history or [report.get("baseline")]),
        "alerts": deepcopy(report.get("alerts", [])),
        "ambient_events": deepcopy(ambient_events or []),
        "history_log": deepcopy(history_log or []),
    }
    v3_path = write_json_strict(out / "embox_v3_timeline.json", v3_payload)

    result: dict[str, Any] = {
        "output_dir": str(out),
        "report_path": str(report_path),
        "csv_path": str(csv_path),
        "embox_v3_path": str(v3_path),
        "embox_v05_exported": False,
    }

    # 4. Compatibilidad hacia EMBOX_LOCAL v0.5 (project.json + tags_embox.json + procedencia)
    if export_embox_v05:
        src = report.get("source") or {}
        src_path = Path(src["path"]) if src.get("path") else None
        if src_path and src_path.is_file() and src_path.suffix.lower() == ".wav":
            actual_sha = sha256_file(src_path)
            if actual_sha != src.get("sha256"):
                raise BioacousticError(
                    "El SHA-256 del archivo WAV original cambió respecto del reporte.",
                    error_code="HASH_MISMATCH",
                    http_status=409,
                )
            embox_dir = out / "embox_v05_proyecto"
            embox_dir.mkdir(parents=True, exist_ok=True)
            copied_wav = embox_dir / f"audio_{actual_sha[:16]}.wav"
            if not copied_wav.exists():
                shutil.copy2(src_path, copied_wav)
            if sha256_file(copied_wav) != actual_sha:
                raise BioacousticError("Error de integridad al copiar el WAV para EMBox.", error_code="HASH_MISMATCH", http_status=500)

            tags: list[dict[str, Any]] = []
            for alert in report.get("alerts", []):
                state = alert.get("state", "alerta")
                if state == "descartado":
                    continue
                if not include_unconfirmed and state != "pin":
                    continue
                label = STATE_TO_EMBOX_LABEL.get(state, "ALERTA BIOACUSTICA")
                tags.append(
                    {
                        "canal": EMBOX_CHANNEL_NAME,
                        "source": str(copied_wav),
                        "code": f"{label} {alert['candidate_id']}",
                        "desc": (
                            f"{alert.get('summary_for_popover', '')} | "
                            f"Estado: {state} (v{alert.get('revision_version', 1)}). "
                            "Propuesta bioacústica descriptiva; no constituye diagnóstico emocional ni detección de engaño."
                        ),
                        "initTimeInMS": int(alert["initTimeInMS"]),
                        "lengthInMS": int(alert["lengthInMS"]),
                    }
                )

            jar = discover_embox_audio_jar(src_path)
            project_json = {
                "name": f"EMBox Bioacústica — {report.get('recording_id', 'sesion')}",
                "channels": [str(jar)] if jar else [],
                "sources": [{"canal": EMBOX_CHANNEL_NAME, "pathToSource": str(copied_wav)}],
                "tags": tags,
            }
            proj_path = write_json_strict(embox_dir / "project.json", project_json)
            tags_path = write_json_strict(embox_dir / "tags_embox.json", tags)
            prov_path = write_json_strict(
                embox_dir / "procedencia_embox.json",
                {
                    "schema_version": "bioacoustic-embox-provenance/1.0",
                    "generated_at": local_now_iso(),
                    "source_path": str(src_path),
                    "source_sha256": actual_sha,
                    "audio_origin": src.get("audio_origin", "original"),
                    "report_sha256": hashlib.sha256(dumps_strict(full_report).encode("utf-8")).hexdigest(),
                    "exported_tags_count": len(tags),
                    "include_unconfirmed": include_unconfirmed,
                },
            )
            result.update(
                {
                    "embox_v05_exported": True,
                    "embox_project_path": str(proj_path),
                    "embox_tags_path": str(tags_path),
                    "embox_provenance_path": str(prov_path),
                    "exported_tags_count": len(tags),
                }
            )

    return result
