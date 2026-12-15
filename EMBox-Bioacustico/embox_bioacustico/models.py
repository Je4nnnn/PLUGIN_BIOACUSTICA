"""Modelos de datos, validación de contratos JSON/CSV, normalización y guía SCAnS/CBCA."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import SCHEMA_VERSION

VERBAL_SCHEMA_VERSION = "embox-verbal-turns/1.0"

SENSITIVITY_THRESHOLDS: dict[str, float] = {
    "baja": 3.0,
    "media": 2.4,
    "alta": 1.8,
}

VALID_STATES = ("alerta", "segmento", "pin", "descartado")
STATE_TO_COLOR: dict[str, str] = {
    "alerta": "amarillo",
    "segmento": "naranja",
    "pin": "rojo",
    "descartado": "gris",
}
STATE_TO_HEX: dict[str, str] = {
    "alerta": "#F59E0B",
    "segmento": "#F97316",
    "pin": "#EF4444",
    "descartado": "#64748B",
}
STATE_TO_EMBOX_LABEL: dict[str, str] = {
    "alerta": "ALERTA BIOACUSTICA",
    "segmento": "SEGMENTO EN REVISION",
    "pin": "PIN CONFIRMADO",
    "descartado": "DESCARTADO",
}

AUDIO_ORIGINS = ("original", "eq_derived")

# Catálogo de revisión humana basado en Anexo A (Tabla A1 del Informe 2).
# Uso estrictamente manual por el especialista; nunca automático.
SCANS_CBCA_GUIDE: list[dict[str, str]] = [
    {
        "code": "SCAnS-C1",
        "group": "Lenguaje y Tiempos (SCAnS)",
        "label": "Cambio anómalo de tiempo verbal",
        "description": "Paso abrupto de pasado a presente o condicional evasivo frente a un hecho clave.",
    },
    {
        "code": "SCAnS-C2",
        "group": "Lenguaje y Tiempos (SCAnS)",
        "label": "Distanciamiento pronominal / despersonalización",
        "description": "Omisión del 'yo' o uso de 'esa persona/eso' para tomar distancia del relato.",
    },
    {
        "code": "SCAnS-C4",
        "group": "Lenguaje y Tiempos (SCAnS)",
        "label": "Desliz verbal o autocorrección abrupta",
        "description": "Tropiezo verbal seguido de rectificación inmediata ante pregunta crítica.",
    },
    {
        "code": "CBCA-01",
        "group": "Criterios CBCA (Vrij, guía humana)",
        "label": "Coherencia lógica y reproducción no estructurada",
        "description": "Consistencia global del relato aunque surja de forma no cronológica (Vrij, 2005, 2008).",
    },
    {
        "code": "CBCA-02",
        "group": "Criterios CBCA (Vrij, guía humana)",
        "label": "Cantidad de detalles y anclaje contextual",
        "description": "Ubicación concreta en tiempo, espacio, objetos o rutinas específicas.",
    },
    {
        "code": "CBCA-03",
        "group": "Criterios CBCA (Vrij, guía humana)",
        "label": "Descripción de interacciones y complicaciones inesperadas",
        "description": "Diálogos reproducidos e imprevistos plausibles dentro de la narración.",
    },
    {
        "code": "CBCA-04",
        "group": "Criterios CBCA (Vrij, guía humana)",
        "label": "Correcciones espontáneas y admisión de fallos de memoria",
        "description": "Rectificaciones genuinas o reconocimiento natural de no recordar un detalle.",
    },
]


class BioacousticError(ValueError):
    """Error controlado del motor con código estructurado y recuperable."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "INVALID_REQUEST",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": "rejected",
            "error_code": self.error_code,
            "message": self.message,
        }
        if self.details:
            payload["details"] = self.details
        return payload


def local_now_iso() -> str:
    """Marca temporal ISO-8601 con zona horaria local."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: str | Path) -> str:
    """Calcula huella criptográfica SHA-256 de un archivo local."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_or_none(value: Any, digits: int = 4) -> float | None:
    """Convierte a float redondeado sólo si es finito; jamás sustituye fallos por 0.0."""
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, digits)


def sanitize_json(obj: Any) -> Any:
    """Elimina recursivamente numpy scalars y garantiza cero NaN/Infinity."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def dumps_strict(data: Any, *, indent: int | None = 2) -> str:
    """Serializa a JSON estándar prohibiendo estrictamente NaN e Infinity."""
    clean = sanitize_json(data)
    return json.dumps(clean, ensure_ascii=False, indent=indent, allow_nan=False)


def write_json_strict(path: str | Path, data: Any) -> Path:
    """Escribe archivo JSON de forma atómica con allow_nan=False."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = (dumps_strict(data, indent=2) + "\n").encode("utf-8")
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(target)
    return target


def _require_int_ms(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BioacousticError(
            f"El campo '{field_name}' debe ser numérico en milisegundos.",
            error_code="INVALID_INTERVAL",
        )
    if not math.isfinite(val):
        raise BioacousticError(
            f"El campo '{field_name}' no puede ser NaN ni infinito.",
            error_code="INVALID_INTERVAL",
        )
    return int(round(val))


def normalize_interval_ms(raw: dict[str, Any], duration_ms: int | None = None) -> dict[str, int]:
    """Convierte intervalo en ms (initTimeInMS+lengthInMS o start_ms+end_ms) a representación unificada."""
    if not isinstance(raw, dict):
        raise BioacousticError("El intervalo debe ser un objeto JSON.", error_code="INVALID_INTERVAL")

    if "start_ms" in raw and "end_ms" in raw:
        start_ms = _require_int_ms(raw["start_ms"], "start_ms")
        end_ms = _require_int_ms(raw["end_ms"], "end_ms")
        length_ms = end_ms - start_ms
    elif "initTimeInMS" in raw and "lengthInMS" in raw:
        start_ms = _require_int_ms(raw["initTimeInMS"], "initTimeInMS")
        length_ms = _require_int_ms(raw["lengthInMS"], "lengthInMS")
        end_ms = start_ms + length_ms
    elif "start_sec" in raw and "end_sec" in raw:
        start_ms = _require_int_ms(float(raw["start_sec"]) * 1000.0, "start_sec")
        end_ms = _require_int_ms(float(raw["end_sec"]) * 1000.0, "end_sec")
        length_ms = end_ms - start_ms
    else:
        raise BioacousticError(
            "Intervalo inválido: indique 'initTimeInMS'+'lengthInMS' o 'start_ms'+'end_ms'.",
            error_code="INVALID_INTERVAL",
        )

    if start_ms < 0:
        raise BioacousticError("start_ms no puede ser negativo.", error_code="INVALID_INTERVAL")
    if length_ms <= 0 or end_ms <= start_ms:
        raise BioacousticError(
            "El intervalo debe tener duración positiva (end_ms > start_ms).",
            error_code="INVALID_INTERVAL",
        )
    if duration_ms is not None:
        if start_ms >= duration_ms:
            raise BioacousticError(
                f"El inicio del intervalo ({start_ms} ms) excede la duración del audio ({duration_ms} ms).",
                error_code="INTERVAL_OUT_OF_RANGE",
            )
        end_ms = min(end_ms, duration_ms)
        length_ms = end_ms - start_ms
        if length_ms <= 0:
            raise BioacousticError("Intervalo vacío tras ajustar a la duración del audio.", error_code="INVALID_INTERVAL")

    return {
        "initTimeInMS": start_ms,
        "lengthInMS": length_ms,
        "length_ms": length_ms,
        "start_ms": start_ms,
        "end_ms": end_ms,
    }


@dataclass(slots=True)
class AnalysisConfig:
    """Parámetros reproducibles del motor bioacústico."""

    sensitivity: str = "media"
    threshold_z: float | None = None
    window_sec: float = 2.0
    step_sec: float = 0.5
    frame_sec: float = 0.01
    pitch_floor_hz: float = 75.0
    pitch_ceiling_hz: float = 450.0
    silence_dbfs: float = -45.0
    pause_min_ms: int = 250
    clipping_limit: float = 0.01
    minimum_voiced_ratio: float = 0.25
    perturbation_min_voiced_ratio: float = 0.80
    formant_min_voiced_ratio: float = 0.65
    formant_max_hz: float = 5500.0
    baseline_min_total_ms: int = 4000
    mood_rolling_windows: int = 12

    def effective_threshold(self) -> float:
        if self.threshold_z is not None:
            return float(self.threshold_z)
        key = self.sensitivity.strip().lower()
        if key not in SENSITIVITY_THRESHOLDS:
            raise BioacousticError(
                f"Sensibilidad inválida '{self.sensitivity}'. Use: baja, media o alta.",
                error_code="INVALID_SENSITIVITY",
            )
        return SENSITIVITY_THRESHOLDS[key]

    def validate(self, sr: int | None = None) -> None:
        _ = self.effective_threshold()
        if self.window_sec < 0.5 or self.step_sec <= 0.0:
            raise BioacousticError("window_sec >= 0.5 y step_sec > 0 requeridos.", error_code="INVALID_CONFIG")
        if self.pitch_floor_hz < 40.0 or self.pitch_ceiling_hz <= self.pitch_floor_hz:
            raise BioacousticError("Rango de F0 inválido.", error_code="INVALID_CONFIG")
        if sr is not None and self.pitch_ceiling_hz >= sr / 2.0:
            raise BioacousticError("pitch_ceiling_hz supera frecuencia de Nyquist.", error_code="INVALID_CONFIG")
        if self.baseline_min_total_ms < 2000:
            raise BioacousticError("La línea base calmada requiere al menos 2000 ms (recomendado 4000 ms).", error_code="INVALID_CONFIG")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["effective_threshold_z"] = self.effective_threshold()
        return data


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "si", "sí", "yes", "y"}


def estimate_spanish_syllables(text: str) -> int:
    """Estimador auxiliar ligero de sílabas en español cuando la transcripción no entrega syllable_count."""
    vowels = set("aeiouáéíóúü")
    total = 0
    for token in text.lower().split():
        word = "".join(ch for ch in token if ch.isalpha())
        if not word:
            continue
        count = 0
        prev_v = False
        for ch in word:
            is_v = ch in vowels
            if is_v and not prev_v:
                count += 1
            prev_v = is_v
        total += max(1, count)
    return total


def load_turns_file(path: str | Path) -> dict[str, Any]:
    """Carga transcripción/turnos desde JSON estructurado (turns_verbal) o CSV."""
    p = Path(path)
    if not p.is_file():
        raise BioacousticError(f"No existe el archivo de turnos: {p}", error_code="FILE_NOT_FOUND")

    ext = p.suffix.lower()
    turns_raw: list[dict[str, Any]] = []
    recording_id: str | None = None
    source_sha256: str | None = sha256_file(p)
    subject_ids: list[str] = []

    if ext == ".json":
        payload = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict):
            recording_id = payload.get("recording_id")
            if isinstance(payload.get("subject_ids"), list):
                subject_ids = [str(s) for s in payload["subject_ids"]]
            elif payload.get("subject_of_interest"):
                subject_ids = [str(payload["subject_of_interest"])]
            turns_raw = payload.get("turns") or payload.get("segments") or []
        elif isinstance(payload, list):
            turns_raw = payload
        else:
            raise BioacousticError("Formato JSON de turnos no reconocido.", error_code="INVALID_TURNS_FILE")
    elif ext == ".csv":
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                turns_raw.append(dict(row))
    else:
        raise BioacousticError(
            f"Extensión no soportada para turnos: {ext}. Use .json o .csv.",
            error_code="INVALID_TURNS_FILE",
        )

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(turns_raw, start=1):
        start_ms = item.get("start_ms")
        end_ms = item.get("end_ms")
        if start_ms is None and "start_sec" in item:
            start_ms = float(item["start_sec"]) * 1000.0
        if end_ms is None and "end_sec" in item:
            end_ms = float(item["end_sec"]) * 1000.0
        if start_ms is None and "start" in item:
            start_ms = float(item["start"]) * 1000.0
        if end_ms is None and "end" in item:
            end_ms = float(item["end"]) * 1000.0

        s_ms = _require_int_ms(float(start_ms), f"turns[{idx}].start_ms")
        e_ms = _require_int_ms(float(end_ms), f"turns[{idx}].end_ms")
        if e_ms <= s_ms:
            raise BioacousticError(f"Turno {idx} tiene end_ms <= start_ms.", error_code="INVALID_TURNS_FILE")

        speaker_id = str(item.get("speaker_id") or item.get("speaker") or "hablante_1").strip()
        role = str(item.get("speaker_role") or item.get("role") or "unknown").strip().lower()
        turn_type = str(item.get("turn_type") or ("question" if role == "interviewer" else "answer")).strip().lower()
        text = str(item.get("text") or "").strip()

        wc_raw = item.get("word_count")
        word_count = int(wc_raw) if wc_raw not in (None, "") else (len(text.split()) if text else 0)
        sc_raw = item.get("syllable_count")
        syllable_count = int(sc_raw) if sc_raw not in (None, "") else (estimate_spanish_syllables(text) if text else 0)

        disf = item.get("disfluencies")
        if not isinstance(disf, list):
            disf = []

        if role in {"subject_of_interest", "interviewee", "sujeto_de_interes", "sdi"} and speaker_id not in subject_ids:
            subject_ids.append(speaker_id)

        normalized.append(
            {
                "turn_id": str(item.get("turn_id") or f"T{idx:03d}"),
                "speaker_id": speaker_id,
                "role": role,
                "turn_type": turn_type,
                "parent_question_id": item.get("parent_question_id"),
                "start_ms": s_ms,
                "end_ms": e_ms,
                "overlap": _parse_bool(item.get("overlap", False)),
                "text": text,
                "word_count": word_count,
                "syllable_count": syllable_count,
                "disfluencies": disf,
                "content_note": item.get("content_note"),
                "interaction_note": item.get("interaction_note"),
            }
        )

    normalized.sort(key=lambda t: (t["start_ms"], t["end_ms"]))

    return {
        "schema_version": VERBAL_SCHEMA_VERSION,
        "source_path": str(p.resolve()),
        "source_sha256": source_sha256,
        "recording_id": recording_id,
        "subject_ids": subject_ids,
        "turns": normalized,
    }
