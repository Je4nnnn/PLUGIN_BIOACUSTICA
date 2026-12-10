"""Gestor de estado de sesión thread-safe compartido entre el servidor HTTP y el Viewer GUI."""

from __future__ import annotations

import threading
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .engine import (
    adjust_segment_versioned,
    calibrate_baseline,
    compute_global_f0_contour,
    compute_waveform_preview,
    create_manual_segment,
    load_audio,
    run_analysis,
    suggest_calm_candidates,
)
from .models import (
    AnalysisConfig,
    BioacousticError,
    local_now_iso,
    load_turns_verbal,
    normalize_interval_ms,
    write_json_strict,
)


class BioacousticSessionStore:
    """Almacén en memoria (con respaldo JSON opcional) para calibraciones, análisis y revisiones."""

    def __init__(self, state_dir: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self.state_dir = Path(state_dir) if state_dir else None

        self.project_id: str = "Entrevistas_2026"
        self.recording_id: str = ""

        # Audio activo cargado en memoria
        self._audio_y: np.ndarray | None = None
        self._audio_sr: int | None = None
        self.audio_meta: dict[str, Any] | None = None
        self.waveform_preview: dict[str, Any] | None = None
        self.f0_contour: dict[str, Any] | None = None

        # Turnos verbales (contrato Matías)
        self.turns_data: dict[str, Any] | None = None

        # Historial versionado de líneas base, análisis, eventos ambientales y cambios
        self.baselines: dict[str, dict[str, Any]] = {}
        self.baseline_order: list[str] = []
        self.latest_baseline_id: str | None = None

        self.analyses: dict[str, dict[str, Any]] = {}
        self.analysis_order: list[str] = []
        self.latest_analysis_id: str | None = None

        self.ambient_events: list[dict[str, Any]] = []
        self.history_log: list[dict[str, Any]] = []

        self._listeners: list[Callable[[str, dict[str, Any]], None]] = []

    def add_listener(self, callback: Callable[[str, dict[str, Any]], None]) -> None:
        with self._lock:
            self._listeners.append(callback)

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(event_type, payload)
            except Exception:
                pass

    def _append_history(self, entry: dict[str, Any]) -> dict[str, Any]:
        rec = dict(entry)
        rec["seq"] = len(self.history_log) + 1
        rec.setdefault("timestamp", local_now_iso())
        self.history_log.append(rec)
        return rec

    def get_audio_buffers(self) -> tuple[np.ndarray | None, int | None, dict[str, Any] | None]:
        with self._lock:
            return self._audio_y, self._audio_sr, deepcopy(self.audio_meta)

    def _resolve_input_path(self, raw: str | Path) -> Path:
        p = Path(raw)
        if p.is_file():
            return p.resolve()
        if not p.is_absolute():
            plugin_root = Path(__file__).resolve().parent.parent
            cand = plugin_root / p
            if cand.is_file():
                return cand.resolve()
        return p

    def ensure_audio_loaded(
        self,
        audio_path: str | Path,
        *,
        channel: int = 0,
        audio_origin: str = "original",
        parent_sha256: str | None = None,
        project_id: str | None = None,
        recording_id: str | None = None,
    ) -> dict[str, Any]:
        """Carga el audio en memoria si no está cargado o cambió su ruta/canal/origen."""
        p = self._resolve_input_path(audio_path)
        if not p.is_file():
            raise BioacousticError(
                f"No existe el archivo de audio: {p}",
                error_code="FILE_NOT_FOUND",
                http_status=404,
            )
        resolved = str(p.resolve())
        with self._lock:
            if (
                self.audio_meta is not None
                and self.audio_meta["path"] == resolved
                and self.audio_meta["selected_channel"] == channel
                and self.audio_meta["audio_origin"] == audio_origin
                and self._audio_y is not None
                and self._audio_sr is not None
            ):
                if project_id:
                    self.project_id = project_id
                if recording_id:
                    self.recording_id = recording_id
                return deepcopy(self.audio_meta)

        y, sr, meta = load_audio(
            resolved,
            channel=channel,
            audio_origin=audio_origin,
            parent_sha256=parent_sha256,
        )
        cfg_preview = AnalysisConfig(channel=channel)
        wf = compute_waveform_preview(y, sr)
        f0c = compute_global_f0_contour(y, sr, cfg_preview, step_sec=0.02)

        with self._lock:
            same_file = self.audio_meta is not None and self.audio_meta["sha256"] == meta["sha256"]
            self._audio_y = y
            self._audio_sr = sr
            self.audio_meta = meta
            self.waveform_preview = wf
            self.f0_contour = f0c
            if project_id:
                self.project_id = project_id
            self.recording_id = recording_id or Path(resolved).stem
            if not same_file:
                self._append_history(
                    {
                        "action": "Audio cargado",
                        "detail": f"{meta['filename']} ({meta['duration_ms'] / 1000.0:.2f} s · {meta['sample_rate_hz']} Hz · {audio_origin})",
                        "author": "Sistema",
                        "reason": f"SHA-256 {meta['sha256'][:12]}…",
                    }
                )
        self._emit("audio_loaded", {"audio_meta": deepcopy(meta)})
        return deepcopy(meta)

    def load_turns(self, source: str | Path | dict[str, Any] | None) -> dict[str, Any] | None:
        with self._lock:
            dur_ms = self.audio_meta["duration_ms"] if self.audio_meta else None
        resolved_source = self._resolve_input_path(source) if isinstance(source, (str, Path)) and str(source).strip() else source
        turns = load_turns_verbal(resolved_source, duration_ms=dur_ms)
        with self._lock:
            self.turns_data = turns
            if turns is not None:
                self._append_history(
                    {
                        "action": "Turnos verbales cargados (Matías)",
                        "detail": f"{len(turns['turns'])} turnos · Sujeto(s): {', '.join(turns['subject_ids']) or 'sin rol'}",
                        "author": "Sistema",
                        "reason": turns.get("source_path") or "Payload JSON inline",
                    }
                )
        self._emit("turns_loaded", {"turns_data": deepcopy(turns)})
        return deepcopy(turns)

    def suggest_calm_baseline(
        self,
        *,
        audio_path: str | None = None,
        audio_origin: str = "original",
        turns_verbal_path: str | None = None,
        turns_verbal: dict[str, Any] | None = None,
        subject_id: str | None = None,
        min_duration_ms: int = 4000,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if audio_path:
            self.ensure_audio_loaded(audio_path, audio_origin=audio_origin)
        if turns_verbal is not None:
            self.load_turns(turns_verbal)
        elif turns_verbal_path:
            self.load_turns(turns_verbal_path)

        with self._lock:
            if self._audio_y is None or self._audio_sr is None or self.audio_meta is None:
                raise BioacousticError("No hay ningún audio cargado para sugerir línea base.", error_code="NO_AUDIO_LOADED", http_status=422)
            y = self._audio_y
            sr = self._audio_sr
            meta = deepcopy(self.audio_meta)
            turns = deepcopy(self.turns_data)

        cfg = AnalysisConfig(channel=meta["selected_channel"])
        return suggest_calm_candidates(
            y,
            sr,
            cfg,
            audio_origin=meta["audio_origin"],
            turns_data=turns,
            subject_id=subject_id,
            min_duration_ms=min_duration_ms,
            top_k=top_k,
        )

    def calibrate_baseline(
        self,
        *,
        ranges_ms: list[dict[str, Any]],
        audio_path: str | None = None,
        audio_origin: str = "original",
        parent_sha256: str | None = None,
        project_id: str | None = None,
        recording_id: str | None = None,
        subject_id: str | None = None,
        turns_verbal_path: str | None = None,
        turns_verbal: dict[str, Any] | None = None,
        author: str = "Especialista",
        reason: str = "Tramo calmado seleccionado",
        channel: int = 0,
    ) -> dict[str, Any]:
        if audio_path:
            self.ensure_audio_loaded(
                audio_path,
                channel=channel,
                audio_origin=audio_origin,
                parent_sha256=parent_sha256,
                project_id=project_id,
                recording_id=recording_id,
            )
        if turns_verbal is not None:
            self.load_turns(turns_verbal)
        elif turns_verbal_path:
            self.load_turns(turns_verbal_path)

        with self._lock:
            if self._audio_y is None or self._audio_sr is None or self.audio_meta is None:
                raise BioacousticError(
                    "Debe cargar o especificar 'audio_path' antes de calibrar la línea base.",
                    error_code="NO_AUDIO_LOADED",
                    http_status=422,
                )
            y = self._audio_y
            sr = self._audio_sr
            meta = deepcopy(self.audio_meta)
            turns = deepcopy(self.turns_data)
            next_version = len(self.baseline_order) + 1
            prev_version = next_version - 1 if next_version > 1 else None
            baseline_id = f"BL-{next_version:04d}"

        cfg = AnalysisConfig(channel=meta["selected_channel"])
        bl = calibrate_baseline(
            y,
            sr,
            cfg,
            ranges_ms,
            audio_meta=meta,
            turns_data=turns,
            subject_id=subject_id,
            author=author,
            reason=reason,
            baseline_id=baseline_id,
            baseline_version=next_version,
            previous_baseline_version=prev_version,
        )

        with self._lock:
            self.baselines[baseline_id] = bl
            self.baseline_order.append(baseline_id)
            self.latest_baseline_id = baseline_id
            self._append_history(bl["history_entry"])
            self._persist_snapshot()

        self._emit("baseline_calibrated", {"baseline": deepcopy(bl)})
        return deepcopy(bl)

    def run_analysis(
        self,
        *,
        audio_path: str | None = None,
        audio_origin: str = "original",
        parent_sha256: str | None = None,
        project_id: str | None = None,
        recording_id: str | None = None,
        baseline_id: str | None = None,
        baseline_version: int | None = None,
        sensitivity: str = "media",
        preserve_pitch_preference: bool = True,
        turns_verbal_path: str | None = None,
        turns_verbal: dict[str, Any] | None = None,
        subject_id: str | None = None,
        channel: int = 0,
        progress: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        if audio_path:
            self.ensure_audio_loaded(
                audio_path,
                channel=channel,
                audio_origin=audio_origin,
                parent_sha256=parent_sha256,
                project_id=project_id,
                recording_id=recording_id,
            )
        if turns_verbal is not None:
            self.load_turns(turns_verbal)
        elif turns_verbal_path:
            self.load_turns(turns_verbal_path)

        with self._lock:
            if self._audio_y is None or self._audio_sr is None or self.audio_meta is None:
                raise BioacousticError(
                    "Debe cargar un archivo de audio antes de ejecutar el análisis.",
                    error_code="NO_AUDIO_LOADED",
                    http_status=422,
                )
            bl = self._resolve_baseline_locked(baseline_id, baseline_version)
            y = self._audio_y
            sr = self._audio_sr
            meta = deepcopy(self.audio_meta)
            turns = deepcopy(self.turns_data)
            proj_id = project_id or self.project_id
            rec_id = recording_id or self.recording_id
            analysis_id = f"AN-{len(self.analysis_order) + 1:04d}"

        cfg = AnalysisConfig(sensitivity=sensitivity, channel=meta["selected_channel"])
        report = run_analysis(
            y,
            sr,
            cfg,
            bl,
            audio_meta=meta,
            turns_data=turns,
            subject_id=subject_id,
            analysis_id=analysis_id,
            project_id=proj_id,
            recording_id=rec_id,
            preserve_pitch_preference=preserve_pitch_preference,
            progress=progress,
        )

        with self._lock:
            self.analyses[analysis_id] = report
            self.analysis_order.append(analysis_id)
            self.latest_analysis_id = analysis_id
            self._append_history(
                {
                    "action": f"Análisis bioacústico completado ({analysis_id})",
                    "detail": (
                        f"Línea base {bl['baseline_id']} (v{bl['baseline_version']}) · "
                        f"Sensibilidad {sensitivity} · {len(report['alerts'])} alertas candidatas"
                    ),
                    "author": "Sistema",
                    "reason": "Análisis multi-familia (5 familias, 4 indicadores)",
                }
            )
            self._persist_snapshot()

        self._emit("analysis_completed", {"analysis_id": analysis_id, "alert_count": len(report["alerts"])})
        return deepcopy(report)

    def _resolve_baseline_locked(self, baseline_id: str | None, baseline_version: int | None) -> dict[str, Any]:
        if baseline_id and baseline_id in self.baselines:
            return deepcopy(self.baselines[baseline_id])
        if baseline_version is not None:
            for bid in reversed(self.baseline_order):
                if self.baselines[bid]["baseline_version"] == baseline_version:
                    return deepcopy(self.baselines[bid])
        if self.latest_baseline_id and self.latest_baseline_id in self.baselines:
            return deepcopy(self.baselines[self.latest_baseline_id])
        raise BioacousticError(
            "No existe ninguna línea base calibrada. Calibre primero un tramo calmado (>= 4000 ms) con POST /baseline.",
            error_code="BASELINE_NOT_FOUND",
            http_status=422,
        )

    def adjust_segment(
        self,
        *,
        candidate_id: str,
        new_interval_ms: dict[str, Any] | None = None,
        new_state: str | None = None,
        author: str = "",
        reason: str = "",
        analysis_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._audio_y is None or self._audio_sr is None or self.audio_meta is None:
                raise BioacousticError("No hay audio cargado.", error_code="NO_AUDIO_LOADED", http_status=422)
            report = self._resolve_analysis_locked(analysis_id)
            candidate = next((a for a in report["alerts"] if a["candidate_id"] == candidate_id), None)
            if candidate is None:
                raise BioacousticError(
                    f"No existe el candidato/segmento '{candidate_id}' en el análisis actual.",
                    error_code="CANDIDATE_NOT_FOUND",
                    http_status=404,
                )
            cfg = AnalysisConfig(
                sensitivity=report.get("sensitivity", "media"),
                channel=self.audio_meta["selected_channel"],
            )
            res = adjust_segment_versioned(
                self._audio_y,
                self._audio_sr,
                cfg,
                report["baseline"],
                candidate,
                audio_meta=self.audio_meta,
                new_interval_raw=new_interval_ms,
                new_state=new_state,
                author=author,
                reason=reason,
                turns_data=self.turns_data,
            )
            self._append_history(res["history_entry"])
            self._persist_snapshot()

        self._emit("segment_adjusted", {"candidate_id": candidate_id, "version": res["current_version"]})
        return res

    def add_manual_segment(
        self,
        *,
        interval_ms: dict[str, Any],
        state: str = "segmento",
        author: str = "Especialista",
        reason: str = "Segmento creado manualmente por el especialista",
        analysis_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._audio_y is None or self._audio_sr is None or self.audio_meta is None:
                raise BioacousticError("No hay audio cargado.", error_code="NO_AUDIO_LOADED", http_status=422)
            report = self._resolve_analysis_locked(analysis_id)
            cfg = AnalysisConfig(
                sensitivity=report.get("sensitivity", "media"),
                channel=self.audio_meta["selected_channel"],
            )
            next_num = len(report["alerts"]) + 1
            cid = f"C{next_num:04d}"
            while any(a["candidate_id"] == cid for a in report["alerts"]):
                next_num += 1
                cid = f"C{next_num:04d}"
            seg = create_manual_segment(
                self._audio_y,
                self._audio_sr,
                cfg,
                report["baseline"],
                interval_ms,
                candidate_id=cid,
                audio_meta=self.audio_meta,
                state=state,
                author=author,
                reason=reason,
                turns_data=self.turns_data,
                subject_id=report.get("subject_id"),
            )
            report["alerts"].append(seg)
            report["alerts"].sort(key=lambda a: (a["start_ms"], a["end_ms"]))
            self._append_history(
                {
                    "action": f"Segmento manual creado ({cid})",
                    "detail": f"[{seg['start_ms']}–{seg['end_ms']} ms] · estado {seg['state']}",
                    "author": author.strip() or "Especialista",
                    "reason": reason.strip() or "Selección manual",
                }
            )
            self._persist_snapshot()
        self._emit("segment_adjusted", {"candidate_id": cid, "version": 1})
        return deepcopy(seg)

    def add_ambient_event(
        self,
        *,
        interval_ms: dict[str, Any],
        label: str,
        recording_id: str | None = None,
        source: str = "original",
        author: str = "Especialista",
        notes: str = "",
    ) -> dict[str, Any]:
        if not str(label or "").strip():
            raise BioacousticError("El evento ambiental requiere 'label' no vacío.", error_code="INVALID_REQUEST", http_status=400)
        with self._lock:
            dur_ms = self.audio_meta["duration_ms"] if self.audio_meta else None
            iv = normalize_interval_ms(interval_ms, duration_ms=dur_ms, label="evento ambiental")
            ev_id = f"AMB-{len(self.ambient_events) + 1:04d}"
            ts = local_now_iso()
            event = {
                "event_id": ev_id,
                "recording_id": recording_id or self.recording_id or "audio_actual",
                "initTimeInMS": iv["initTimeInMS"],
                "lengthInMS": iv["lengthInMS"],
                "start_ms": iv["start_ms"],
                "end_ms": iv["end_ms"],
                "label": label.strip(),
                "notes": notes.strip(),
                "source": source or "original",
                "original_sha256": self.audio_meta["original_sha256"] if self.audio_meta else None,
                "author": author.strip() or "Especialista",
                "timestamp": ts,
            }
            self.ambient_events.append(event)
            self.ambient_events.sort(key=lambda x: (x["start_ms"], x["end_ms"]))
            self._append_history(
                {
                    "action": f"Entorno acústico registrado ({ev_id})",
                    "detail": f"{event['label']} [{iv['start_ms']}–{iv['end_ms']} ms] · fuente {event['source']}",
                    "author": event["author"],
                    "reason": "Perfilamiento del entorno acústico exterior (Maher, 2018)",
                    "timestamp": ts,
                }
            )
            self._persist_snapshot()

        self._emit("ambient_added", {"event": deepcopy(event)})
        return deepcopy(event)

    def request_open_viewer(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Notifica al Viewer Especializado que enfoque un candidato o intervalo exacto en ms."""
        req = dict(payload)
        self._emit("viewer_open_requested", req)
        return {
            "status": "viewer_focus_requested",
            "candidate_id": req.get("candidate_id"),
            "initTimeInMS": req.get("initTimeInMS", req.get("start_ms")),
            "lengthInMS": req.get("lengthInMS"),
            "timestamp": local_now_iso(),
        }

    def _resolve_analysis_locked(self, analysis_id: str | None) -> dict[str, Any]:
        if analysis_id and analysis_id in self.analyses:
            return self.analyses[analysis_id]
        if self.latest_analysis_id and self.latest_analysis_id in self.analyses:
            return self.analyses[self.latest_analysis_id]
        raise BioacousticError(
            "No existe ningún análisis bioacústico ejecutado todavía. Ejecute POST /analyze primero.",
            error_code="ANALYSIS_NOT_FOUND",
            http_status=404,
        )

    def get_latest_analysis(self, *, include_heavy: bool = True) -> dict[str, Any] | None:
        with self._lock:
            if not self.latest_analysis_id or self.latest_analysis_id not in self.analyses:
                return None
            rep = deepcopy(self.analyses[self.latest_analysis_id])
            if not include_heavy:
                rep.pop("windows", None)
                rep.pop("f0_contour", None)
                rep.pop("waveform_preview", None)
            return rep

    def get_analysis(self, analysis_id: str) -> dict[str, Any]:
        with self._lock:
            if analysis_id not in self.analyses:
                raise BioacousticError(f"No existe el análisis '{analysis_id}'.", error_code="ANALYSIS_NOT_FOUND", http_status=404)
            return deepcopy(self.analyses[analysis_id])

    def get_alerts(self, analysis_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if not self.latest_analysis_id and not analysis_id:
                return []
            rep = self._resolve_analysis_locked(analysis_id)
            return deepcopy(rep["alerts"])

    def get_segment(self, candidate_id: str, analysis_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            rep = self._resolve_analysis_locked(analysis_id)
            cand = next((a for a in rep["alerts"] if a["candidate_id"] == candidate_id), None)
            if cand is None:
                raise BioacousticError(f"No existe el segmento '{candidate_id}'.", error_code="CANDIDATE_NOT_FOUND", http_status=404)
            return deepcopy(cand)

    def get_baselines(self) -> list[dict[str, Any]]:
        with self._lock:
            return [deepcopy(self.baselines[bid]) for bid in self.baseline_order]

    def get_baseline(self, baseline_id: str) -> dict[str, Any]:
        with self._lock:
            if baseline_id not in self.baselines:
                raise BioacousticError(f"No existe la línea base '{baseline_id}'.", error_code="BASELINE_NOT_FOUND", http_status=404)
            return deepcopy(self.baselines[baseline_id])

    def get_ambient_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return deepcopy(self.ambient_events)

    def get_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return deepcopy(self.history_log)

    def get_state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            latest_an = self.analyses.get(self.latest_analysis_id) if self.latest_analysis_id else None
            latest_bl = self.baselines.get(self.latest_baseline_id) if self.latest_baseline_id else None
            return {
                "project_id": self.project_id,
                "recording_id": self.recording_id,
                "audio": deepcopy(self.audio_meta),
                "turns_loaded": self.turns_data is not None,
                "speakers": deepcopy(self.turns_data["speakers"]) if self.turns_data else [],
                "turns_count": len(self.turns_data["turns"]) if self.turns_data else 0,
                "latest_baseline_id": self.latest_baseline_id,
                "baseline_versions_count": len(self.baseline_order),
                "latest_baseline": deepcopy(latest_bl),
                "latest_analysis_id": self.latest_analysis_id,
                "alerts_count": len(latest_an["alerts"]) if latest_an else 0,
                "alerts": deepcopy(latest_an["alerts"]) if latest_an else [],
                "ambient_events": deepcopy(self.ambient_events),
                "history_count": len(self.history_log),
            }

    def get_waveform_and_series(self) -> dict[str, Any]:
        with self._lock:
            latest_an = self.analyses.get(self.latest_analysis_id) if self.latest_analysis_id else None
            return {
                "audio": deepcopy(self.audio_meta),
                "waveform_preview": deepcopy(self.waveform_preview),
                "f0_contour": deepcopy(self.f0_contour),
                "mood_series": deepcopy(latest_an["mood_series"]) if latest_an else [],
                "baseline_ranges_ms": deepcopy(self.baselines[self.latest_baseline_id]["ranges_ms"])
                if self.latest_baseline_id and self.latest_baseline_id in self.baselines
                else [],
            }

    def _persist_snapshot(self) -> None:
        if not self.state_dir:
            return
        try:
            snap = self.get_state_snapshot()
            snap["baselines"] = [self.baselines[bid] for bid in self.baseline_order]
            snap["history_log"] = self.history_log
            write_json_strict(self.state_dir / "session_snapshot.json", snap)
        except Exception:
            pass
