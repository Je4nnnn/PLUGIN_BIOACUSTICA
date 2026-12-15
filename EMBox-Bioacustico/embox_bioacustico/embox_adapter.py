"""Adaptador y contrato de interoperabilidad futura con EMBox (y compatibilidad EMBOX_LOCAL v0.5)."""

from __future__ import annotations

import csv
import shutil
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import FUTURE_EMBOX_CONTRACT_VERSION, PLUGIN_NAME, __version__
from .engine import FEATURE_SPECS
from .models import (
    STATE_TO_EMBOX_LABEL,
    BioacousticError,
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
    """Exporta reporte completo y contrato desacoplado para futura integración en EMBox."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    full_report = deepcopy(report)
    full_report["ambient_events"] = deepcopy(ambient_events or [])
    full_report["baselines_history"] = deepcopy(baselines_history or [report.get("baseline")])
    full_report["history_log"] = deepcopy(history_log or [])

    # 1. Reporte bioacústico completo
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

    # 3. Contrato futuro de integración con EMBox (meta de Trabajo de Título)
    future_contract = {
        "schema_version": FUTURE_EMBOX_CONTRACT_VERSION,
        "integration_status": "standalone_ready_for_future_embox_adapter",
        "plugin": PLUGIN_NAME,
        "plugin_version": __version__,
        "exported_at": local_now_iso(),
        "time_origin": "decoded_audio_zero",
        "time_unit": "ms",
        "polymorphic_events_spec": ["onPlay", "onStop", "onSeek", "onResize", "onAnalyze", "onPromotePIN"],
        "project_id": report.get("project_id"),
        "recording_id": report.get("recording_id"),
        "analysis_id": report.get("analysis_id"),
        "source": report.get("source"),
        "baseline": report.get("baseline"),
        "baselines_history": deepcopy(baselines_history or [report.get("baseline")]),
        "candidates": deepcopy(report.get("alerts", [])),
        "ambient_events": deepcopy(ambient_events or []),
        "history_log": deepcopy(history_log or []),
    }
    future_path = write_json_strict(out / "embox_future_contract.json", future_contract)

    result: dict[str, Any] = {
        "output_dir": str(out),
        "report_path": str(report_path),
        "csv_path": str(csv_path),
        "future_contract_path": str(future_path),
        "embox_v05_exported": False,
    }

    # 4. Paquete de interoperabilidad verificada hacia EMBOX_LOCAL v0.5
    if export_embox_v05:
        src = report.get("source") or {}
        src_path = Path(src["path"]) if src.get("path") else None
        if src_path and src_path.is_file() and src_path.suffix.lower() == ".wav":
            actual_sha = sha256_file(src_path)
            if actual_sha != src.get("sha256"):
                raise BioacousticError(
                    "El SHA-256 del archivo WAV original cambió respecto del reporte.",
                    error_code="HASH_MISMATCH",
                )
            embox_dir = out / "embox_v05_proyecto"
            embox_dir.mkdir(parents=True, exist_ok=True)
            copied_wav = embox_dir / f"audio_{actual_sha[:16]}.wav"
            if not copied_wav.exists():
                shutil.copy2(src_path, copied_wav)
            if sha256_file(copied_wav) != actual_sha:
                raise BioacousticError("Error de integridad al copiar el WAV para EMBox.", error_code="HASH_MISMATCH")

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
                        "desc": alert.get("summary") or label,
                        "initTimeInMS": int(alert["initTimeInMS"]),
                        "lengthInMS": int(alert["lengthInMS"]),
                    }
                )

            jar_path = discover_embox_audio_jar(src_path)
            channels = [str(jar_path)] if jar_path else ["plugins/audioplugin-1.0-SNAPSHOT.jar"]
            project_json = {
                "name": str(report.get("project_id") or "EMBox_Bioacustico"),
                "channels": channels,
                "sources": [{"pathToSource": str(copied_wav), "canal": EMBOX_CHANNEL_NAME}],
                "tags": tags,
            }
            pj_path = write_json_strict(embox_dir / "project.json", project_json)
            tags_path = write_json_strict(embox_dir / "tags_embox.json", tags)
            prov_path = write_json_strict(
                embox_dir / "procedencia_embox.json",
                {
                    "schema_version": FUTURE_EMBOX_CONTRACT_VERSION,
                    "source_sha256": actual_sha,
                    "copied_wav": str(copied_wav),
                    "tags_count": len(tags),
                },
            )
            result.update(
                {
                    "embox_v05_exported": True,
                    "embox_project_dir": str(embox_dir),
                    "embox_project_json": str(pj_path),
                    "embox_tags_json": str(tags_path),
                    "embox_provenance_json": str(prov_path),
                    "embox_tags_count": len(tags),
                }
            )
    return result
