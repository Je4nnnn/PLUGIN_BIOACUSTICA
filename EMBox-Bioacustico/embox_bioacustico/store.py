"""Gestión inmutable y persistente de la sesión bioacústica del perito."""

from __future__ import annotations

import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import PLUGIN_NAME, __version__
from .engine import (
    adjust_segment_versioned,
    build_baseline,
    compute_global_f0_contour,
    compute_waveform_preview,
    load_audio,
    run_analysis,
    suggest_calm_windows,
)
from .models import (
    SCANS_CBCA_GUIDE,
    AnalysisConfig,
    BioacousticError,
    local_now_iso,
    load_turns_file,
    normalize_interval_ms,
    write_json_strict,
)


class BioacousticSessionStore:
    """Estado de sesión del especialista con historial versionado y persistencia JSON."""

    def __init__(self, output_dir: str | Path = "salidas") -> None:
        self._lock = threading.RLock()
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_path = self.output_dir / "session_snapshot.json"

        self.project_id: str = "EMBox_Bioacustico"
        self.recording_id: str | None = None
        self.config = AnalysisConfig()
        self.preserve_pitch_preference: bool = True

        self.y = None
        self.sr: int | None = None
        self.audio_meta: dict[str, Any] | None = None
        self.waveform_preview: dict[str, Any] | None = None
        self.f0_contour: dict[str, Any] | None = None

        self.turns_data: dict[str, Any] | None = None
        self.selected_subject_id: str | None = None

        self.baselines: list[dict[str, Any]] = []
        self.analyses: list[dict[str, Any]] = []
        self.ambient_events: list[dict[str, Any]] = []
        self.history_log: list[dict[str, Any]] = []

    def _log(self, action: str, summary: str, extra: dict[str, Any] | None = None) -> None:
        self.history_log.append(
            {
                "seq": len(self.history_log) + 1,
                "timestamp": local_now_iso(),
                "action": action,
                "summary": summary,
                "details": deepcopy(extra or {}),
            }
        )

    def _persist(self) -> None:
        payload = self.build_session_snapshot()
        write_json_strict(self.snapshot_path, payload)

    def load_audio_file(
        self,
        path: str | Path,
        *,
        channel: int = 0,
        audio_origin: str = "original",
        parent_sha256: str | None = None,
        project_id: str | None = None,
        recording_id: str | None = None,
    ) -> dict[str, Any]:
        y, sr, meta = load_audio(path, channel=channel, audio_origin=audio_origin, parent_sha256=parent_sha256)
        wf = compute_waveform_preview(y, sr)
        f0c = compute_global_f0_contour(y, sr, self.config, step_sec=0.02)
        with self._lock:
            self.y = y
            self.sr = sr
            self.audio_meta = meta
            self.waveform_preview = wf
            self.f0_contour = f0c
            if project_id:
                self.project_id = project_id.strip()
            self.recording_id = (recording_id or Path(meta["path"]).stem).strip()
            self.baselines.clear()
            self.analyses.clear()
            self.ambient_events.clear()
            self._log(
                "Audio cargado",
                f"{meta['filename']} ({meta['duration_ms']} ms, {sr} Hz, origen={audio_origin})",
                {"sha256": meta["sha256"], "audio_origin": audio_origin},
            )
            self._persist()
            return deepcopy(meta)

    def load_turns(self, path: str | Path, *, subject_id: str | None = None) -> dict[str, Any]:
        data = load_turns_file(path)
        with self._lock:
            self.turns_data = data
            if subject_id and subject_id.strip():
                self.selected_subject_id = subject_id.strip()
            elif data.get("subject_ids"):
                self.selected_subject_id = data["subject_ids"][0]
            else:
                self.selected_subject_id = None
            self._log(
                "Turnos verbales cargados",
                f"{len(data['turns'])} turnos, sujeto={self.selected_subject_id or 'no definido'}",
                {"path": data["source_path"], "sha256": data["source_sha256"]},
            )
            self._persist()
            return {
                "turn_count": len(data["turns"]),
                "subject_ids": list(data.get("subject_ids", [])),
                "selected_subject_id": self.selected_subject_id,
                "sha256": data["source_sha256"],
            }

    def clear_turns(self) -> None:
        with self._lock:
            self.turns_data = None
            self.selected_subject_id = None
            self._log("Turnos limpiados", "Modo monohablante declarado activado")
            self._persist()

    def set_subject(self, subject_id: str | None) -> None:
        with self._lock:
            self.selected_subject_id = subject_id.strip() if subject_id and subject_id.strip() else None
            self._persist()

    def set_audio_origin(self, audio_origin: str, parent_sha256: str | None = None) -> dict[str, Any]:
        with self._lock:
            if not self.audio_meta:
                raise BioacousticError("No hay audio cargado.", error_code="NO_AUDIO_LOADED")
            if audio_origin not in ("original", "eq_derived"):
                raise BioacousticError("audio_origin debe ser 'original' o 'eq_derived'.", error_code="INVALID_AUDIO_ORIGIN")
            self.audio_meta["audio_origin"] = audio_origin
            self.audio_meta["parent_sha256"] = parent_sha256 if audio_origin == "eq_derived" else None
            self._log("Origen de audio actualizado", f"audio_origin={audio_origin}")
            self._persist()
            return deepcopy(self.audio_meta)

    def _require_audio(self) -> None:
        if self.y is None or self.sr is None or self.audio_meta is None:
            raise BioacousticError("Debe cargar primero un archivo de audio válido.", error_code="NO_AUDIO_LOADED")

    def suggest_calm(self, candidate_sec: float = 4.0) -> list[dict[str, Any]]:
        with self._lock:
            self._require_audio()
            return suggest_calm_windows(
                self.y,
                self.sr,
                self.config,
                turns_data=self.turns_data,
                subject_id=self.selected_subject_id,
                candidate_sec=candidate_sec,
            )

    def create_or_update_baseline(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._require_audio()
            ranges_raw = payload.get("ranges_ms")
            if not ranges_raw and ("initTimeInMS" in payload or "start_ms" in payload):
                ranges_raw = [payload]
            if not isinstance(ranges_raw, list) or not ranges_raw:
                raise BioacousticError("Envíe 'ranges_ms' con al menos un rango calmado.", error_code="EMPTY_BASELINE")

            subject_id = payload.get("subject_id") or self.selected_subject_id
            confirmed_by = str(payload.get("confirmed_by") or "Especialista").strip()
            note = str(payload.get("confirmation_note") or "Tramo en estado calmado confirmado manualmente").strip()

            next_ver = len(self.baselines) + 1
            bl_id = f"BL-{next_ver:04d}"
            bl = build_baseline(
                self.y,
                self.sr,
                self.config,
                ranges_raw,
                audio_meta=self.audio_meta,
                turns_data=self.turns_data,
                subject_id=subject_id,
                confirmed_by=confirmed_by,
                confirmation_note=note,
                baseline_id=bl_id,
                baseline_version=next_ver,
            )
            self.baselines.append(bl)
            self._log(
                f"Línea base calmada {bl_id} (v{next_ver})",
                f"F0={bl['statistics']['f0_median_hz']['median']:.1f} Hz · duración={bl['total_duration_ms']} ms · autor={confirmed_by}",
                {"baseline_id": bl_id, "ranges_ms": bl["ranges_ms"]},
            )
            self._persist()
            return deepcopy(bl)

    def latest_baseline(self) -> dict[str, Any] | None:
        with self._lock:
            return deepcopy(self.baselines[-1]) if self.baselines else None

    def latest_analysis(self) -> dict[str, Any] | None:
        with self._lock:
            return deepcopy(self.analyses[-1]) if self.analyses else None

    def run_full_analysis(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload or {}
        with self._lock:
            self._require_audio()
            if not self.baselines:
                raise BioacousticError(
                    "Debe calibrar una línea base calmada (>= 4000 ms) antes de analizar.",
                    error_code="BASELINE_REQUIRED",
                )

            bl_id = payload.get("baseline_id")
            if bl_id:
                bl = next((b for b in reversed(self.baselines) if b["baseline_id"] == bl_id), None)
                if bl is None:
                    raise BioacousticError(f"Línea base '{bl_id}' no encontrada.", error_code="BASELINE_NOT_FOUND")
            else:
                bl = self.baselines[-1]

            sensitivity = str(payload.get("sensitivity") or self.config.sensitivity).lower()
            self.config.sensitivity = sensitivity
            self.config.effective_threshold()
            if "preserve_pitch_preference" in payload:
                self.preserve_pitch_preference = bool(payload["preserve_pitch_preference"])

            next_an = len(self.analyses) + 1
            an_id = f"AN-{next_an:04d}"
            report = run_analysis(
                self.y,
                self.sr,
                self.config,
                bl,
                audio_meta=self.audio_meta,
                turns_data=self.turns_data,
                subject_id=payload.get("subject_id") or self.selected_subject_id,
                analysis_id=an_id,
                project_id=str(payload.get("project_id") or self.project_id),
                recording_id=str(payload.get("recording_id") or self.recording_id or "registro"),
                preserve_pitch_preference=self.preserve_pitch_preference,
            )
            self.analyses.append(report)
            self._log(
                f"Análisis {an_id} ejecutado",
                f"Sensibilidad={sensitivity} · candidatos={len(report['alerts'])} · línea base={bl['baseline_id']}",
                {"analysis_id": an_id, "baseline_id": bl["baseline_id"], "alerts_count": len(report["alerts"])},
            )
            self._persist()
            return deepcopy(report)

    def adjust_candidate(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._require_audio()
            if not self.analyses:
                raise BioacousticError("Debe ejecutar un análisis antes de ajustar segmentos.", error_code="ANALYSIS_REQUIRED")
            an = self.analyses[-1]
            cand_id = str(payload.get("candidate_id") or "").strip()
            idx = next((i for i, a in enumerate(an["alerts"]) if a["candidate_id"] == cand_id), None)
            if idx is None:
                raise BioacousticError(f"Candidato '{cand_id}' no encontrado.", error_code="CANDIDATE_NOT_FOUND")

            cand = an["alerts"][idx]
            bl = next((b for b in self.baselines if b["baseline_id"] == an["baseline_id"]), self.baselines[-1])
            new_iv = None
            if any(k in payload for k in ("initTimeInMS", "start_ms", "start_sec")):
                new_iv = {
                    k: payload[k]
                    for k in ("initTimeInMS", "lengthInMS", "start_ms", "end_ms", "start_sec", "end_sec")
                    if k in payload
                }

            updated = adjust_segment_versioned(
                self.y,
                self.sr,
                self.config,
                bl,
                cand,
                audio_meta=self.audio_meta,
                new_interval_raw=new_iv,
                new_state=payload.get("new_state"),
                author=str(payload.get("author") or ""),
                reason=str(payload.get("reason") or ""),
                turns_data=self.turns_data,
            )
            an["alerts"][idx] = updated
            last_v = updated["revision_history"][-1]
            self._log(
                f"Ajuste {cand_id} v{updated['revision_version']}",
                f"[{updated['start_ms']}..{updated['end_ms']} ms] · estado={updated['state']} · autor={last_v['author']}",
                {
                    "candidate_id": cand_id,
                    "version": updated["revision_version"],
                    "delta_from_prev": last_v["delta_from_prev"],
                },
            )
            self._persist()
            return deepcopy(updated)

    def update_human_checklist(
        self,
        candidate_id: str,
        checked_codes: list[str],
        note: str,
        author: str,
    ) -> dict[str, Any]:
        """Registra manualmente criterios SCAnS / Aldert Vrij CBCA (Anexo A) sobre un candidato."""
        valid_codes = {item["code"] for item in SCANS_CBCA_GUIDE}
        clean_codes = sorted({c for c in checked_codes if c in valid_codes})
        with self._lock:
            if not self.analyses:
                raise BioacousticError("Debe ejecutar un análisis antes de anotar criterios.", error_code="ANALYSIS_REQUIRED")
            if not author.strip():
                raise BioacousticError("Debe indicar el nombre del especialista.", error_code="MISSING_AUTHOR")
            an = self.analyses[-1]
            idx = next((i for i, a in enumerate(an["alerts"]) if a["candidate_id"] == candidate_id), None)
            if idx is None:
                raise BioacousticError(f"Candidato '{candidate_id}' no encontrado.", error_code="CANDIDATE_NOT_FOUND")
            cand = an["alerts"][idx]
            cand["human_checklist"] = {
                "checked_codes": clean_codes,
                "note": note.strip(),
                "updated_by": author.strip(),
                "updated_at": local_now_iso(),
            }
            self._log(
                f"Revisión SCAnS/CBCA {candidate_id}",
                f"Criterios={', '.join(clean_codes) if clean_codes else 'ninguno'} · autor={author.strip()}",
            )
            self._persist()
            return deepcopy(cand)

    def add_ambient_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._require_audio()
            iv = normalize_interval_ms(payload, duration_ms=self.audio_meta["duration_ms"])
            label = str(payload.get("label") or "").strip()
            if not label:
                raise BioacousticError("Debe indicar la descripción ('label') del sonido exterior.", error_code="MISSING_LABEL")
            author = str(payload.get("author") or "Especialista").strip()
            note = str(payload.get("note") or "").strip()

            ev_id = f"AMB-{len(self.ambient_events) + 1:04d}"
            ev = {
                "event_id": ev_id,
                "channel": "acoustic_environment",
                "initTimeInMS": iv["initTimeInMS"],
                "lengthInMS": iv["lengthInMS"],
                "start_ms": iv["start_ms"],
                "end_ms": iv["end_ms"],
                "label": label,
                "note": note,
                "author": author,
                "audio_sha256": self.audio_meta["sha256"],
                "created_at": local_now_iso(),
            }
            self.ambient_events.append(ev)
            self._log(
                f"Entorno exterior {ev_id}",
                f"[{ev['start_ms']}..{ev['end_ms']} ms] {label} · autor={author}",
                ev,
            )
            self._persist()
            return deepcopy(ev)

    def build_session_snapshot(self) -> dict[str, Any]:
        latest_an = self.analyses[-1] if self.analyses else None
        return {
            "plugin": PLUGIN_NAME,
            "version": __version__,
            "updated_at": local_now_iso(),
            "project_id": self.project_id,
            "recording_id": self.recording_id,
            "sensitivity": self.config.sensitivity,
            "preserve_pitch_preference": self.preserve_pitch_preference,
            "audio_meta": deepcopy(self.audio_meta),
            "waveform_preview": deepcopy(self.waveform_preview),
            "f0_contour": deepcopy(self.f0_contour),
            "turns_loaded": self.turns_data is not None,
            "turns": deepcopy(self.turns_data["turns"]) if self.turns_data else [],
            "subject_ids": deepcopy(self.turns_data.get("subject_ids", [])) if self.turns_data else [],
            "selected_subject_id": self.selected_subject_id,
            "baselines": deepcopy(self.baselines),
            "latest_baseline": deepcopy(self.baselines[-1]) if self.baselines else None,
            "latest_analysis_id": latest_an["analysis_id"] if latest_an else None,
            "alerts": deepcopy(latest_an["alerts"]) if latest_an else [],
            "sustained_series": deepcopy(latest_an["sustained_series"]) if latest_an else [],
            "ambient_events": deepcopy(self.ambient_events),
            "history_log": deepcopy(self.history_log),
            "limitations": deepcopy(latest_an["limitations"]) if latest_an else [],
        }
