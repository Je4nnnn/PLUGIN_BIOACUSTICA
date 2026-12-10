"""Modelos de datos, validación estricta de contratos JSON y normalización temporal."""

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

SCHEMA_VERSION = "embox-bioacoustic/1.0"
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


class BioacousticError(ValueError):
    """Error controlado del motor o API con código estándar del contrato."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "INVALID_REQUEST",
        http_status: int = 422,
        recoverable: bool = True,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.http_status = http_status
        self.recoverable = recoverable
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": "rejected",
            "error_code": self.error_code,
            "message": self.message,
            "recoverable": self.recoverable,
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
    """Elimina recursivamente numpy scalars y asegura cero NaN/Infinity."""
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
    """Escribe archivo JSON de forma atómica y con allow_nan=False."""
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
            http_status=400,
        )
    if not math.isfinite(val):
        raise BioacousticError(
            f"El campo '{field_name}' debe ser finito.",
            error_code="INVALID_INTERVAL",
            http_status=400,
        )
    return int(round(float(val)))


def normalize_interval_ms(
    raw: dict[str, Any],
    *,
    duration_ms: int | None = None,
    label: str = "intervalo",
) -> dict[str, int]:
    """Acepta {initTimeInMS, lengthInMS} y/o {start_ms, end_ms} y devuelve forma canónica.

    Regla del contrato: si vienen ambos pares deben ser consistentes (tolerancia 1 ms).
    Siempre retorna las cuatro claves: initTimeInMS, lengthInMS, start_ms, end_ms.
    """
    if not isinstance(raw, dict):
        raise BioacousticError(
            f"El {label} debe ser un objeto JSON con tiempos en milisegundos.",
            error_code="INVALID_INTERVAL",
            http_status=400,
        )

    has_embox = "initTimeInMS" in raw and "lengthInMS" in raw
    has_bounds = "start_ms" in raw and "end_ms" in raw

    if not has_embox and not has_bounds:
        raise BioacousticError(
            f"El {label} requiere (initTimeInMS, lengthInMS) o (start_ms, end_ms).",
            error_code="INVALID_INTERVAL",
            http_status=400,
        )

    start_ms: int
    end_ms: int

    if has_embox:
        init_ms = _require_int_ms(raw["initTimeInMS"], "initTimeInMS")
        length_ms = _require_int_ms(raw["lengthInMS"], "lengthInMS")
        start_ms = init_ms
        end_ms = init_ms + length_ms
        if has_bounds:
            s2 = _require_int_ms(raw["start_ms"], "start_ms")
            e2 = _require_int_ms(raw["end_ms"], "end_ms")
            if abs(s2 - start_ms) > 1 or abs(e2 - end_ms) > 1:
                raise BioacousticError(
                    f"Inconsistencia en {label}: initTimeInMS+lengthInMS no coincide con start_ms/end_ms.",
                    error_code="INVALID_INTERVAL",
                    http_status=400,
                )
    else:
        start_ms = _require_int_ms(raw["start_ms"], "start_ms")
        end_ms = _require_int_ms(raw["end_ms"], "end_ms")

    if start_ms < 0 or end_ms <= start_ms:
        raise BioacousticError(
            f"El {label} [{start_ms}, {end_ms}] ms es inválido (se exige 0 <= start_ms < end_ms).",
            error_code="INVALID_INTERVAL",
            http_status=422,
        )

    if duration_ms is not None and end_ms > duration_ms + 5:
        raise BioacousticError(
            f"El {label} termina en {end_ms} ms, superando la duración del audio ({duration_ms} ms).",
            error_code="INVALID_INTERVAL",
            http_status=422,
        )
    if duration_ms is not None and end_ms > duration_ms:
        end_ms = duration_ms

    length_ms = end_ms - start_ms
    if length_ms <= 0:
        raise BioacousticError(
            f"La duración del {label} debe ser positiva.",
            error_code="INVALID_INTERVAL",
            http_status=422,
        )

    return {
        "initTimeInMS": start_ms,
        "lengthInMS": length_ms,
        "start_ms": start_ms,
        "end_ms": end_ms,
    }


@dataclass
class AnalysisConfig:
    """Parámetros técnicos explícitos del motor bioacústico."""

    window_sec: float = 2.0
    step_sec: float = 0.5
    frame_sec: float = 0.01
    pitch_floor_hz: float = 65.0
    pitch_ceiling_hz: float = 500.0
    silence_dbfs: float = -45.0
    minimum_voiced_ratio: float = 0.45
    perturbation_min_voiced_ratio: float = 0.80
    clipping_limit: float = 0.01
    pause_min_ms: int = 250
    sensitivity: str = "media"
    robust_threshold: float | None = None
    channel: int = 0
    mood_rolling_windows: int = 12

    def effective_threshold(self) -> float:
        if self.robust_threshold is not None:
            return float(self.robust_threshold)
        key = str(self.sensitivity or "media").strip().lower()
        return SENSITIVITY_THRESHOLDS.get(key, SENSITIVITY_THRESHOLDS["media"])

    def validate(self, sample_rate: int) -> None:
        if not 0.5 <= self.window_sec <= 30.0:
            raise BioacousticError("window_sec debe estar entre 0.5 y 30 s.", error_code="INVALID_CONFIG")
        if not 0.05 <= self.step_sec <= self.window_sec:
            raise BioacousticError("step_sec debe estar entre 0.05 s y window_sec.", error_code="INVALID_CONFIG")
        if not 0.005 <= self.frame_sec <= 0.05:
            raise BioacousticError("frame_sec debe estar entre 0.005 y 0.05 s.", error_code="INVALID_CONFIG")
        if not 30.0 <= self.pitch_floor_hz < self.pitch_ceiling_hz < sample_rate / 2.0:
            raise BioacousticError(
                "Rango F0 inválido para la frecuencia de muestreo del audio.",
                error_code="INVALID_CONFIG",
            )
        if self.sensitivity not in SENSITIVITY_THRESHOLDS and self.robust_threshold is None:
            raise BioacousticError(
                f"Sensibilidad inválida '{self.sensitivity}'. Use: baja, media o alta.",
                error_code="INVALID_CONFIG",
                http_status=400,
            )
        if not isinstance(self.channel, int) or self.channel < 0:
            raise BioacousticError("channel debe ser un entero >= 0.", error_code="INVALID_CONFIG")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["effective_threshold"] = self.effective_threshold()
        return d


def load_turns_verbal(
    source: str | Path | dict[str, Any] | None,
    *,
    duration_ms: int | None = None,
) -> dict[str, Any] | None:
    """Carga contrato turns_verbal.json (Matías) o CSV/JSON de turnos compatible.

    Retorna diccionario normalizado con:
    - schema_version, source_path, source_sha256
    - audio_original, audio_derived
    - speakers: [{speaker_id, role, label, manual_verified}]
    - subject_ids: lista de speaker_id con role == 'subject_of_interest'
    - turns: [{turn_id, speaker_id, role, turn_type, parent_question_id,
               start_ms, end_ms, initTimeInMS, lengthInMS, overlap,
               text, word_count, syllable_count, disfluencies}]
    """
    if source is None or (isinstance(source, str) and not source.strip()):
        return None

    source_path_str: str | None = None
    source_sha: str | None = None

    if isinstance(source, dict):
        data = source
    else:
        p = Path(source)
        if not p.is_file():
            raise BioacousticError(
                f"No se encuentra el archivo de turnos verbales: {p}",
                error_code="FILE_NOT_FOUND",
                http_status=404,
            )
        source_path_str = str(p.resolve())
        source_sha = sha256_file(p)
        if p.suffix.lower() == ".csv":
            return _load_turns_csv(p, source_sha, duration_ms=duration_ms)
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise BioacousticError(
                f"No se pudo leer JSON de turnos verbales ({p.name}): {exc}",
                error_code="INVALID_TURNS_FILE",
                http_status=400,
            ) from exc

    if isinstance(data, list):
        data = {"turns": data}
    if not isinstance(data, dict):
        raise BioacousticError(
            "El archivo de turnos verbales debe ser un objeto JSON o lista de turnos.",
            error_code="INVALID_TURNS_FILE",
            http_status=400,
        )

    raw_speakers = data.get("speakers") or []
    speakers: list[dict[str, Any]] = []
    role_by_speaker: dict[str, str] = {}
    for sp in raw_speakers:
        if not isinstance(sp, dict):
            continue
        sid = str(sp.get("speaker_id") or sp.get("id") or "").strip()
        if not sid:
            continue
        role = str(sp.get("role") or "unknown").strip().lower()
        if role not in ("interviewer", "subject_of_interest", "unknown"):
            role = "unknown"
        role_by_speaker[sid] = role
        speakers.append(
            {
                "speaker_id": sid,
                "role": role,
                "label": str(sp.get("label") or sid),
                "manual_verified": bool(sp.get("manual_verified", False)),
            }
        )

    raw_turns = data.get("turns")
    if raw_turns is None:
        raw_turns = data.get("segments", [])
    if not isinstance(raw_turns, list):
        raise BioacousticError(
            "turns_verbal debe contener el arreglo 'turns' o 'segments'.",
            error_code="INVALID_TURNS_FILE",
            http_status=400,
        )

    turns: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_turns, start=1):
        if not isinstance(row, dict):
            continue
        if "start_ms" in row or "initTimeInMS" in row:
            iv = normalize_interval_ms(row, duration_ms=duration_ms, label=f"turno #{idx}")
        elif "start" in row and "end" in row:
            iv = normalize_interval_ms(
                {"start_ms": round(float(row["start"]) * 1000), "end_ms": round(float(row["end"]) * 1000)},
                duration_ms=duration_ms,
                label=f"turno #{idx}",
            )
        else:
            raise BioacousticError(
                f"El turno #{idx} no tiene marcas temporales válidas (start_ms/end_ms o start/end).",
                error_code="INVALID_TURNS_FILE",
                http_status=400,
            )

        sid = str(row.get("speaker_id") or row.get("speaker") or "sin_identificar").strip()
        role = str(row.get("role") or role_by_speaker.get(sid) or "unknown").strip().lower()
        if role not in ("interviewer", "subject_of_interest", "unknown"):
            role = "unknown"
        if sid not in role_by_speaker and sid != "sin_identificar":
            role_by_speaker[sid] = role
            speakers.append(
                {
                    "speaker_id": sid,
                    "role": role,
                    "label": sid,
                    "manual_verified": False,
                }
            )

        text = str(row.get("text") or "").strip()
        word_count = row.get("word_count")
        if word_count is None and text:
            word_count = len([w for w in text.split() if w.strip()])
        syllable_count = row.get("syllable_count")
        if syllable_count is None and text:
            syllable_count = estimate_spanish_syllables(text)

        disfluencies = row.get("disfluencies") if isinstance(row.get("disfluencies"), list) else []

        turns.append(
            {
                "turn_id": str(row.get("turn_id") or row.get("id") or f"T{idx:02d}"),
                "speaker_id": sid,
                "role": role,
                "turn_type": str(row.get("turn_type") or ("question" if role == "interviewer" else "answer")),
                "parent_question_id": row.get("parent_question_id"),
                "start_ms": iv["start_ms"],
                "end_ms": iv["end_ms"],
                "initTimeInMS": iv["initTimeInMS"],
                "lengthInMS": iv["lengthInMS"],
                "overlap": _as_bool(row.get("overlap", False)),
                "text": text,
                "word_count": int(word_count) if word_count is not None else None,
                "syllable_count": int(syllable_count) if syllable_count is not None else None,
                "disfluencies": disfluencies,
            }
        )

    turns.sort(key=lambda t: (t["start_ms"], t["end_ms"]))
    subject_ids = [s["speaker_id"] for s in speakers if s["role"] == "subject_of_interest"]
    if not subject_ids:
        # Fallback: si no viene rol explícito, dejar lista vacía para que el experto confirme.
        subject_ids = [t["speaker_id"] for t in turns if t["role"] == "subject_of_interest"]
        subject_ids = list(dict.fromkeys(subject_ids))

    return {
        "schema_version": str(data.get("schema_version") or VERBAL_SCHEMA_VERSION),
        "project_id": data.get("project_id"),
        "recording_id": data.get("recording_id"),
        "time_origin": str(data.get("time_origin") or "decoded_audio_zero"),
        "source_path": source_path_str,
        "source_sha256": source_sha,
        "audio_original": data.get("audio_original"),
        "audio_derived": data.get("audio_derived"),
        "speakers": speakers,
        "subject_ids": subject_ids,
        "turns": turns,
    }


def _load_turns_csv(path: Path, source_sha: str, *, duration_ms: int | None = None) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    turns_raw = []
    for idx, row in enumerate(rows, start=1):
        turns_raw.append(
            {
                "turn_id": row.get("turn_id") or row.get("id") or f"T{idx:02d}",
                "speaker_id": row.get("speaker_id") or row.get("speaker") or "sin_identificar",
                "role": row.get("role") or "unknown",
                "turn_type": row.get("turn_type") or "statement",
                "parent_question_id": row.get("parent_question_id") or None,
                "start": float(row["start"]),
                "end": float(row["end"]),
                "overlap": _as_bool(row.get("overlap", False)),
                "text": row.get("text", ""),
            }
        )
    loaded = load_turns_verbal({"turns": turns_raw}, duration_ms=duration_ms)
    assert loaded is not None
    loaded["source_path"] = str(path.resolve())
    loaded["source_sha256"] = source_sha
    return loaded


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "si", "sí", "yes")


def estimate_spanish_syllables(text: str) -> int:
    """Estimador auxiliar ligero de sílabas en español solo cuando Matías no envía syllable_count."""
    vowels = set("aeiouáéíóúüAEIOUÁÉÍÓÚÜ")
    total = 0
    for token in text.split():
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
