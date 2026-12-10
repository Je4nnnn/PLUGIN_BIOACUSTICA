"""Motor bioacústico especializado (5 familias, 4 indicadores compuestos, calibración calmada y trazabilidad)."""

from __future__ import annotations

import math
import platform
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import numpy as np
import parselmouth
import soundfile as sf
from parselmouth.praat import call
from scipy.signal import stft

from . import PLUGIN_NAME, __version__
from .models import (
    AUDIO_ORIGINS,
    SCHEMA_VERSION,
    STATE_TO_COLOR,
    VALID_STATES,
    AnalysisConfig,
    BioacousticError,
    finite_or_none,
    local_now_iso,
    normalize_interval_ms,
    sha256_file,
)

# Diccionario de las 5 familias bioacústicas
FEATURE_SPECS: dict[str, tuple[str, str, str]] = {
    # (unidad, familia, descripcion)
    "f0_median_hz": ("Hz", "prosodia", "Mediana de frecuencia fundamental F0 en cuadros periódicos"),
    "f0_range_st": ("semitonos", "prosodia", "Rango tonal robusto 12·log2(p90/p10) en semitonos"),
    "f0_slope_st_sec": ("semitonos/s", "prosodia", "Pendiente lineal del contorno F0 sonoro sin interpolar huecos"),
    "f0_iqr_hz": ("Hz", "prosodia", "Rango intercuartílico (p75-p25) de F0 en cuadros periódicos"),
    "rms_dbfs": ("dBFS", "energia", "Nivel digital relativo 20·log10(RMS); no es dB SPL calibrado"),
    "rms_variability_db": ("dB", "energia", "Dispersión robusta (IQR) del nivel RMS en cuadros activos"),
    "hnr_db": ("dB", "calidad", "Relación armónico-ruido (HNR CC) en cuadros sonoros"),
    "cpp_db": ("dB", "calidad", "Prominencia del pico cepstral suavizada (CPPS, Praat)"),
    "jitter_local_pct": ("%", "calidad", "Perturbación local de períodos (condicionada a voiced_ratio >= 0.80)"),
    "shimmer_local_pct": ("%", "calidad", "Perturbación local de amplitudes (condicionada a voiced_ratio >= 0.80)"),
    "centroid_hz": ("Hz", "espectro", "Centroide espectral mediano STFT en cuadros activos"),
    "spectral_tilt_db_oct": ("dB/octava", "espectro", "Pendiente espectral log2(f) en banda 500–4000 Hz"),
    "low_high_db": ("dB", "espectro", "Balance espectral 50–1000 Hz vs. 1000–5000 Hz"),
    "low_energy_ratio": ("proporcion", "temporalidad", "Proporción de cuadros bajo umbral de energía digital"),
    "voiced_ratio": ("proporcion", "temporalidad", "Proporción de cuadros con periodicidad vocal detectada"),
    "pause_ratio": ("proporcion", "temporalidad", "Fracción temporal en pausas intra-habla >= umbral τ"),
}

# Pisos de escala para evitar z-scores artificiales cuando MAD ≈ 0 (no son umbrales clínicos)
SCALE_FLOORS: dict[str, float] = {
    "f0_median_hz": 8.0,
    "f0_range_st": 1.0,
    "rms_dbfs": 3.0,
    "rms_variability_db": 1.5,
    "hnr_db": 3.0,
    "cpp_db": 1.5,
    "jitter_local_pct": 0.5,
    "shimmer_local_pct": 2.0,
    "centroid_hz": 200.0,
    "spectral_tilt_db_oct": 2.0,
    "low_high_db": 3.0,
    "low_energy_ratio": 0.10,
    "pause_ratio": 0.08,
}

# Límites interpretativos obligatorios en todo reporte
STANDARD_LIMITATIONS: list[str] = [
    "Herramienta de apoyo bioacústico trazable para especialistas humanos; no es detector de mentiras ni diagnóstico emocional.",
    "Los índices compuestos (Activación, Tensión vocal, Fluidez y Convergencia) son descriptivos/exploratorios respecto de la referencia individual, nunca probabilidades de emoción.",
    "El nivel digital se expresa estrictamente en dBFS relativo y no equivale a presión sonora calibrada (dB SPL).",
    "Jitter y shimmer en habla conectada se condicionan a voiced_ratio >= 0.80 y deben interpretarse con cautela fonética.",
    "Toda medición inválida o indefinida se conserva como null con motivo explícito, jamás sustituida por 0.0.",
    "La valencia afectiva tiene baja confiabilidad sólo en audio y exige cruce multicanal con el canal verbal y facial en EMBox.",
]


def load_audio(
    path: str | Path,
    *,
    channel: int = 0,
    audio_origin: str = "original",
    parent_sha256: str | None = None,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Decodifica audio conservando ganancia y muestreo sin mezclar canales silenciosamente."""
    if audio_origin not in AUDIO_ORIGINS:
        raise BioacousticError(
            f"audio_origin inválido '{audio_origin}'. Use 'original' o 'eq_derived'.",
            error_code="INVALID_AUDIO_ORIGIN",
            http_status=400,
        )
    p = Path(path)
    if not p.is_file():
        raise BioacousticError(
            f"No existe el archivo de audio: {p}",
            error_code="FILE_NOT_FOUND",
            http_status=404,
        )
    p = p.resolve()
    decoder = "libsndfile"
    try:
        values, sr = sf.read(str(p), dtype="float64", always_2d=True)
    except (RuntimeError, sf.LibsndfileError):
        with tempfile.TemporaryDirectory(prefix="bioacoustic_") as tmp:
            decoded = Path(tmp) / "decoded.wav"
            try:
                proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-i",
                        str(p),
                        "-map",
                        "0:a:0",
                        "-c:a",
                        "pcm_f32le",
                        str(decoded),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=300,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except FileNotFoundError as exc:
                raise BioacousticError(
                    "Formato de audio no soportado por libsndfile y FFmpeg no está instalado.",
                    error_code="UNSUPPORTED_AUDIO_FORMAT",
                    http_status=422,
                ) from exc
            if proc.returncode != 0:
                raise BioacousticError(
                    f"FFmpeg no pudo decodificar el audio: {proc.stderr[-300:]}",
                    error_code="DECODE_FAILED",
                    http_status=422,
                )
            values, sr = sf.read(str(decoded), dtype="float64", always_2d=True)
            decoder = "ffmpeg_pcm_f32le_unnormalized"

    if channel < 0 or channel >= values.shape[1]:
        raise BioacousticError(
            f"El audio tiene {values.shape[1]} canal(es); canal solicitado ({channel}) fuera de rango.",
            error_code="INVALID_CHANNEL",
            http_status=400,
        )
    if sr < 8000 or len(values) < int(sr * 0.5):
        raise BioacousticError(
            "El audio debe tener al menos 0.5 s de duración y muestreo >= 8000 Hz.",
            error_code="AUDIO_TOO_SHORT",
            http_status=422,
        )
    if not np.isfinite(values).all():
        raise BioacousticError(
            "El archivo contiene muestras no finitas (NaN/Inf).",
            error_code="CORRUPT_AUDIO",
            http_status=422,
        )

    duration_sec = len(values) / float(sr)
    duration_ms = int(round(duration_sec * 1000.0))
    file_hash = sha256_file(p)
    meta: dict[str, Any] = {
        "path": str(p),
        "filename": p.name,
        "sha256": file_hash,
        "original_sha256": parent_sha256 if (audio_origin == "eq_derived" and parent_sha256) else file_hash,
        "parent_sha256": parent_sha256 if audio_origin == "eq_derived" else None,
        "audio_origin": audio_origin,
        "time_origin": "decoded_audio_zero",
        "sample_rate_hz": int(sr),
        "channels": int(values.shape[1]),
        "selected_channel": int(channel),
        "sample_count": int(len(values)),
        "duration_sec": finite_or_none(duration_sec, 6),
        "duration_ms": duration_ms,
        "decoder": decoder,
        "normalization": "ninguna",
    }
    return values[:, channel].copy(), int(sr), meta


def detect_intra_pauses(
    frame_db: np.ndarray,
    frame_step_sec: float,
    silence_dbfs: float,
    pause_min_ms: int,
    offset_ms: int = 0,
) -> dict[str, Any]:
    """Detecta pausas intra-habla >= pause_min_ms excluyendo silencios de borde."""
    n = len(frame_db)
    if n == 0:
        return {"pause_count": 0, "pause_total_ms": 0, "pause_ratio": None, "pause_intervals_ms": []}

    active_mask = frame_db >= silence_dbfs
    active_idx = np.flatnonzero(active_mask)
    if len(active_idx) < 2:
        return {"pause_count": 0, "pause_total_ms": 0, "pause_ratio": 0.0, "pause_intervals_ms": []}

    first_act = int(active_idx[0])
    last_act = int(active_idx[-1])
    span_frames = max(1, last_act - first_act + 1)

    pauses: list[dict[str, int]] = []
    run_start: int | None = None
    for i in range(first_act, last_act + 1):
        if not active_mask[i]:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None:
                dur_ms = int(round((i - run_start) * frame_step_sec * 1000.0))
                if dur_ms >= pause_min_ms:
                    s_ms = offset_ms + int(round(run_start * frame_step_sec * 1000.0))
                    e_ms = s_ms + dur_ms
                    pauses.append({"start_ms": s_ms, "end_ms": e_ms, "length_ms": dur_ms})
                run_start = None

    total_pause_ms = sum(p["length_ms"] for p in pauses)
    span_ms = span_frames * frame_step_sec * 1000.0
    pause_ratio = finite_or_none(total_pause_ms / span_ms, 4) if span_ms > 0 else None
    return {
        "pause_count": len(pauses),
        "pause_total_ms": int(total_pause_ms),
        "pause_ratio": pause_ratio,
        "pause_intervals_ms": pauses,
    }


def _compute_cpps_praat(sound: parselmouth.Sound, cfg: AnalysisConfig) -> tuple[float | None, str | None]:
    """Calcula CPPS (Cepstral Peak Prominence Smoothed) vía Praat PowerCepstrogram."""
    try:
        cepstrogram = call(
            sound,
            "To PowerCepstrogram",
            cfg.pitch_floor_hz,
            0.002,
            5000.0,
            50.0,
        )
        cpps = call(
            cepstrogram,
            "Get CPPS",
            False,
            0.02,
            0.0005,
            cfg.pitch_floor_hz,
            min(cfg.pitch_ceiling_hz, 330.0),
            0.05,
            "Parabolic",
            0.001,
            0.0,
            "Straight",
            "Robust",
        )
        val = finite_or_none(cpps, 4)
        if val is None:
            return None, "CPPS no finito devuelto por Praat."
        return val, None
    except parselmouth.PraatError as exc:
        # Intento con firma alternativa de Praat (versiones antiguas/nuevas)
        try:
            cepstrogram = call(
                sound,
                "To PowerCepstrogram",
                cfg.pitch_floor_hz,
                0.002,
                5000.0,
                50.0,
            )
            cpps = call(
                cepstrogram,
                "Get CPPS",
                "no",
                0.02,
                0.0005,
                cfg.pitch_floor_hz,
                min(cfg.pitch_ceiling_hz, 330.0),
                0.05,
                "Parabolic",
                0.001,
                0.0,
                "Straight",
                "Robust",
            )
            val = finite_or_none(cpps, 4)
            return (val, None) if val is not None else (None, "CPPS indefinido.")
        except parselmouth.PraatError:
            return None, f"CPPS no disponible en segmento: {str(exc).strip()[:120]}"


def extract_segment(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
    *,
    audio_origin: str = "original",
    offset_ms: int = 0,
    return_contour: bool = False,
) -> dict[str, Any]:
    """Extrae las 5 familias bioacústicas y evalúa confiabilidad/calidad del segmento."""
    cfg.validate(sr)
    duration_sec = len(y) / float(sr)
    measures: dict[str, float | None] = {k: None for k in FEATURE_SPECS}
    invalid_reasons: dict[str, str] = {}
    warnings: list[str] = []

    if len(y) < max(32, int(0.05 * sr)):
        for k in measures:
            invalid_reasons[k] = "Segmento demasiado corto para extracción acústica."
        return {
            "measures": measures,
            "invalid_reasons": invalid_reasons,
            "pauses": {"pause_count": 0, "pause_total_ms": 0, "pause_ratio": None, "pause_intervals_ms": []},
            "quality": {
                "eligible": False,
                "level": "INSUFICIENTE",
                "clipping_ratio": None,
                "voiced_ratio": None,
                "non_null_coverage": 0.0,
                "audio_origin": audio_origin,
                "warnings": ["SEGMENTO_MUY_CORTO"],
            },
        }

    clip_ratio = float(np.mean(np.abs(y) >= 0.999))
    rms = float(np.sqrt(np.mean(y * y)))
    measures["rms_dbfs"] = finite_or_none(20.0 * np.log10(rms), 4) if rms > 0.0 else None

    width = max(1, int(round(0.025 * sr)))
    hop = max(1, int(round(cfg.frame_sec * sr)))
    if len(y) >= width:
        frames = np.lib.stride_tricks.sliding_window_view(y, width)[::hop]
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-15))
        measures["low_energy_ratio"] = finite_or_none(np.mean(frame_db < cfg.silence_dbfs), 4)
        active_db = frame_db[frame_db >= cfg.silence_dbfs]
        if len(active_db) >= 4:
            q25, q75 = np.percentile(active_db, [25, 75])
            measures["rms_variability_db"] = finite_or_none(q75 - q25, 4)
        else:
            invalid_reasons["rms_variability_db"] = "Menos de 4 cuadros activos sobre umbral de energía."
        pauses_info = detect_intra_pauses(frame_db, cfg.frame_sec, cfg.silence_dbfs, cfg.pause_min_ms, offset_ms)
        measures["pause_ratio"] = pauses_info["pause_ratio"]
    else:
        frame_db = np.array([], dtype=np.float64)
        pauses_info = {"pause_count": 0, "pause_total_ms": 0, "pause_ratio": None, "pause_intervals_ms": []}
        invalid_reasons["low_energy_ratio"] = "Ventana inferior a 25 ms."
        invalid_reasons["rms_variability_db"] = "Ventana inferior a 25 ms."
        invalid_reasons["pause_ratio"] = "Ventana inferior a 25 ms."

    sound = parselmouth.Sound(y, sampling_frequency=sr)
    all_f0 = np.array([], dtype=np.float64)
    pitch_xs = np.array([], dtype=np.float64)
    f0 = np.array([], dtype=np.float64)
    f0_times = np.array([], dtype=np.float64)

    try:
        pitch = sound.to_pitch_cc(
            time_step=cfg.frame_sec,
            pitch_floor=cfg.pitch_floor_hz,
            pitch_ceiling=cfg.pitch_ceiling_hz,
        )
        all_f0 = pitch.selected_array["frequency"]
        pitch_xs = pitch.xs()
        mask = all_f0 > 0.0
        f0 = all_f0[mask]
        f0_times = pitch_xs[mask]
        measures["voiced_ratio"] = finite_or_none(np.mean(mask), 4) if len(mask) else 0.0
    except parselmouth.PraatError as exc:
        invalid_reasons["voiced_ratio"] = str(exc).strip()

    voiced_ratio = measures["voiced_ratio"] or 0.0
    rms_floor_lin = 10.0 ** (cfg.silence_dbfs / 20.0)
    eligible = (
        len(f0) >= 8
        and voiced_ratio >= cfg.minimum_voiced_ratio
        and rms >= rms_floor_lin
        and clip_ratio < cfg.clipping_limit
    )

    if clip_ratio >= cfg.clipping_limit:
        warnings.append("CLIPPING: saturación digital supera umbral permitido")
    if audio_origin == "eq_derived":
        warnings.append("AUDIO_ECUALIZADO: audio derivado (eq_derived); medidas espectrales/HNR pueden variar frente al original")
    if not eligible:
        warnings.append("COBERTURA_INSUFICIENTE: sonoridad baja, silencio o saturación")

    if eligible:
        measures["f0_median_hz"] = finite_or_none(np.median(f0), 3)
        p10, p25, p75, p90 = np.percentile(f0, [10, 25, 75, 90])
        measures["f0_range_st"] = finite_or_none(12.0 * np.log2(p90 / p10), 4) if p10 > 0 else None
        measures["f0_iqr_hz"] = finite_or_none(p75 - p25, 3)
        if len(f0_times) >= 2 and float(np.ptp(f0_times)) > 1e-6:
            slope = np.polyfit(f0_times, 12.0 * np.log2(f0 / 100.0), 1)[0]
            measures["f0_slope_st_sec"] = finite_or_none(slope, 4)
        else:
            invalid_reasons["f0_slope_st_sec"] = "Soporte temporal insuficiente para regresión F0."

        # HNR en cuadros periódicos
        try:
            harmonicity = sound.to_harmonicity_cc(time_step=cfg.frame_sec, minimum_pitch=cfg.pitch_floor_hz)
            htimes = harmonicity.xs()
            hv = harmonicity.values[0]
            nearest = np.searchsorted(pitch_xs, htimes).clip(0, len(all_f0) - 1)
            good = np.isfinite(hv) & (hv > -199.0) & (all_f0[nearest] > 0.0)
            measures["hnr_db"] = finite_or_none(np.median(hv[good]), 4) if good.any() else None
        except parselmouth.PraatError as exc:
            invalid_reasons["hnr_db"] = str(exc).strip()

        # CPPS (Praat PowerCepstrogram)
        cpps_val, cpps_err = _compute_cpps_praat(sound, cfg)
        measures["cpp_db"] = cpps_val
        if cpps_err:
            invalid_reasons["cpp_db"] = cpps_err

        # Jitter y shimmer: estrictamente condicionados a alta periodicidad (voiced_ratio >= 0.80)
        if voiced_ratio >= cfg.perturbation_min_voiced_ratio and duration_sec >= 0.5:
            try:
                pp = call(sound, "To PointProcess (periodic, cc)", cfg.pitch_floor_hz, cfg.pitch_ceiling_hz)
                floor_p = 0.8 / cfg.pitch_ceiling_hz
                ceil_p = 1.25 / cfg.pitch_floor_hz
                jit = call(pp, "Get jitter (local)", 0, 0, floor_p, ceil_p, 1.3)
                shim = call([sound, pp], "Get shimmer (local)", 0, 0, floor_p, ceil_p, 1.3, 1.6)
                measures["jitter_local_pct"] = finite_or_none(100.0 * jit, 4)
                measures["shimmer_local_pct"] = finite_or_none(100.0 * shim, 4)
            except parselmouth.PraatError as exc:
                msg = str(exc).strip()
                invalid_reasons["jitter_local_pct"] = msg
                invalid_reasons["shimmer_local_pct"] = msg
        else:
            msg = f"Perturbación restringida: requiere voiced_ratio >= {cfg.perturbation_min_voiced_ratio:.2f} (actual {voiced_ratio:.2f})."
            invalid_reasons["jitter_local_pct"] = msg
            invalid_reasons["shimmer_local_pct"] = msg

    # Familia Espectro (STFT Hann 25 ms sin padding)
    if len(y) >= width and len(frame_db) > 0 and clip_ratio < cfg.clipping_limit:
        freq, _, spec = stft(
            y,
            sr,
            window="hann",
            nperseg=width,
            noverlap=max(0, width - hop),
            boundary=None,
            padded=False,
        )
        mag = np.abs(spec)
        active = frame_db[: mag.shape[1]] >= cfg.silence_dbfs
        if active.any():
            m = mag[:, active]
            denom = np.maximum(m.sum(axis=0), 1e-15)
            measures["centroid_hz"] = finite_or_none(np.median(np.sum(freq[:, None] * m, axis=0) / denom), 2)
            power = np.mean(m * m, axis=1)
            band = (freq >= 500.0) & (freq <= 4000.0) & (power > 1e-20)
            if sr >= 10000 and band.sum() > 5:
                tilt = np.polyfit(np.log2(freq[band]), 10.0 * np.log10(power[band]), 1)[0]
                measures["spectral_tilt_db_oct"] = finite_or_none(tilt, 4)
            else:
                invalid_reasons["spectral_tilt_db_oct"] = "Frecuencia de muestreo o banda 500–4000 Hz insuficiente."
            if sr >= 12000:
                low = float(np.sum(power[(freq >= 50.0) & (freq < 1000.0)]))
                high = float(np.sum(power[(freq >= 1000.0) & (freq <= 5000.0)]))
                if low > 0.0 and high > 0.0:
                    measures["low_high_db"] = finite_or_none(10.0 * np.log10(low / high), 4)
                else:
                    invalid_reasons["low_high_db"] = "Sin energía suficiente en bandas 50–1000 / 1000–5000 Hz."
            else:
                invalid_reasons["low_high_db"] = "Se requiere sr >= 12000 Hz para balance 50–1000 / 1000–5000 Hz."

    for key, val in measures.items():
        if val is None:
            invalid_reasons.setdefault(key, "Medición indefinida o segmento sin cobertura/calidad suficiente.")

    # Indicador #3: Índice de Confiabilidad / Calidad del Segmento
    non_null_count = sum(1 for v in measures.values() if v is not None)
    non_null_cov = round(non_null_count / len(measures), 4)
    if not eligible or clip_ratio >= cfg.clipping_limit:
        quality_level = "INSUFICIENTE"
    elif audio_origin == "eq_derived" or voiced_ratio < 0.65 or non_null_cov < 0.70 or clip_ratio >= 0.002:
        quality_level = "MEDIA"
    else:
        quality_level = "ALTA"

    result: dict[str, Any] = {
        "measures": measures,
        "invalid_reasons": invalid_reasons,
        "pauses": pauses_info,
        "quality": {
            "eligible": bool(eligible),
            "level": quality_level,
            "clipping_ratio": finite_or_none(clip_ratio, 6),
            "voiced_ratio": measures["voiced_ratio"],
            "non_null_coverage": non_null_cov,
            "audio_origin": audio_origin,
            "warnings": warnings,
        },
    }
    if return_contour:
        result["contour"] = {
            "times_ms": [offset_ms + int(round(float(t) * 1000.0)) for t in pitch_xs],
            "f0_hz": [finite_or_none(v, 2) if v > 0 else None for v in all_f0],
        }
    return result


def _resolve_subject_id(turns_data: dict[str, Any] | None, requested_subject: str | None) -> str | None:
    if requested_subject and requested_subject.strip():
        return requested_subject.strip()
    if turns_data and turns_data.get("subject_ids"):
        return str(turns_data["subject_ids"][0])
    return None


def _interval_belongs_to_subject(
    start_ms: int,
    end_ms: int,
    turns_data: dict[str, Any],
    subject_id: str,
) -> tuple[bool, str | None]:
    """Verifica que [start_ms, end_ms] pertenezca al sujeto de interés sin solapamiento ni entrevistador."""
    turns = turns_data.get("turns", [])
    overlapping = [t for t in turns if t["start_ms"] < end_ms and start_ms < t["end_ms"]]
    if not overlapping:
        return False, "El rango seleccionado no coincide con ningún turno anotado del sujeto de interés."

    for t in overlapping:
        if t.get("overlap"):
            return False, f"El rango se cruza con un turno con solapamiento ({t['turn_id']})."
        if t["speaker_id"] != subject_id:
            return (
                False,
                f"El rango incluye voz de otro hablante ({t['speaker_id']} / {t['role']}, turno {t['turn_id']}), no del sujeto de interés ({subject_id}).",
            )

    # Verificar que los turnos del sujeto cubran la casi totalidad del rango (tolerancia 150 ms)
    covered_ms = 0
    for t in overlapping:
        s = max(start_ms, t["start_ms"])
        e = min(end_ms, t["end_ms"])
        if e > s:
            covered_ms += e - s
    if covered_ms < (end_ms - start_ms) - 150:
        return False, "Parte del rango seleccionado queda fuera de turnos validados del sujeto de interés."
    return True, None


def suggest_calm_candidates(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
    *,
    audio_origin: str = "original",
    turns_data: dict[str, Any] | None = None,
    subject_id: str | None = None,
    min_duration_ms: int = 4000,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Asistente de calibración: busca tramos estables/calmados (>= 4 s) del sujeto de interés.

    Nunca presupone que los primeros segundos del audio son neutrales.
    """
    duration_ms = int(round(len(y) / float(sr) * 1000.0))
    resolved_subject = _resolve_subject_id(turns_data, subject_id)

    # Regiones elegibles para buscar tramos calmados
    search_regions: list[tuple[int, int, str | None]] = []
    if turns_data and resolved_subject:
        for t in turns_data.get("turns", []):
            if t["speaker_id"] == resolved_subject and not t.get("overlap"):
                if (t["end_ms"] - t["start_ms"]) >= min_duration_ms:
                    search_regions.append((t["start_ms"], t["end_ms"], t["turn_id"]))
    else:
        search_regions.append((0, duration_ms, None))

    if not search_regions:
        return []

    raw_candidates: list[dict[str, Any]] = []
    block_ms = max(min_duration_ms, int(round(2.0 * cfg.window_sec * 1000.0)))
    step_ms = 1000

    for reg_start, reg_end, turn_id in search_regions:
        cur = reg_start
        while cur + block_ms <= reg_end:
            s_idx = int(round(cur / 1000.0 * sr))
            e_idx = int(round((cur + block_ms) / 1000.0 * sr))
            seg = extract_segment(y[s_idx:e_idx], sr, cfg, audio_origin=audio_origin, offset_ms=cur)
            m = seg["measures"]
            q = seg["quality"]
            if q["eligible"] and m["f0_median_hz"] is not None and m["rms_dbfs"] is not None:
                raw_candidates.append(
                    {
                        "initTimeInMS": cur,
                        "lengthInMS": block_ms,
                        "start_ms": cur,
                        "end_ms": cur + block_ms,
                        "turn_id": turn_id,
                        "f0_median_hz": m["f0_median_hz"],
                        "f0_range_st": m["f0_range_st"] if m["f0_range_st"] is not None else 6.0,
                        "rms_dbfs": m["rms_dbfs"],
                        "rms_variability_db": m["rms_variability_db"] if m["rms_variability_db"] is not None else 6.0,
                        "hnr_db": m["hnr_db"],
                        "cpp_db": m["cpp_db"],
                        "voiced_ratio": q["voiced_ratio"],
                        "quality": q["level"],
                    }
                )
            cur += step_ms

    if not raw_candidates:
        return []

    # Referencia global para penalizar picos altos (ej. gritos o alteración al inicio)
    f0_vals = np.array([c["f0_median_hz"] for c in raw_candidates], dtype=float)
    rms_vals = np.array([c["rms_dbfs"] for c in raw_candidates], dtype=float)
    f0_p35 = float(np.percentile(f0_vals, 35))
    rms_p35 = float(np.percentile(rms_vals, 35))

    scored: list[dict[str, Any]] = []
    for c in raw_candidates:
        # Menor rango tonal + menor variabilidad RMS + F0/RMS moderados-bajos + alta sonoridad = más calmado
        f0_excess = max(0.0, (c["f0_median_hz"] - f0_p35) / 25.0)
        rms_excess = max(0.0, (c["rms_dbfs"] - rms_p35) / 4.0)
        range_pen = c["f0_range_st"] / 4.0
        var_pen = c["rms_variability_db"] / 4.0
        voiced_bonus = (c["voiced_ratio"] or 0.0) * 2.0
        penalty = range_pen + var_pen + f0_excess * 1.3 + rms_excess * 1.1
        stability_score = max(0.0, min(100.0, round(100.0 * math.exp(-penalty / 4.0) * (0.7 + 0.3 * min(1.0, voiced_bonus / 1.6)), 1)))
        entry = dict(c)
        entry["stability_score"] = stability_score
        entry["reason"] = (
            f"Estabilidad {stability_score:.0f}/100 · F0 {c['f0_median_hz']:.1f} Hz "
            f"(rango {c['f0_range_st']:.1f} st) · RMS {c['rms_dbfs']:.1f} dBFS · Calidad {c['quality']}"
        )
        scored.append(entry)

    scored.sort(key=lambda x: (-x["stability_score"], x["f0_range_st"], x["start_ms"]))

    # Filtrar candidatos redundantes muy solapados (> 50 %)
    selected: list[dict[str, Any]] = []
    for cand in scored:
        if any(
            min(cand["end_ms"], s["end_ms"]) - max(cand["start_ms"], s["start_ms"]) > 0.5 * cand["lengthInMS"]
            for s in selected
        ):
            continue
        selected.append(cand)
        if len(selected) >= top_k:
            break
    return selected


def calibrate_baseline(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
    ranges_raw: list[dict[str, Any]],
    *,
    audio_meta: dict[str, Any],
    turns_data: dict[str, Any] | None = None,
    subject_id: str | None = None,
    author: str = "",
    reason: str = "",
    baseline_id: str = "BL-0001",
    baseline_version: int = 1,
    previous_baseline_version: int | None = None,
) -> dict[str, Any]:
    """Calibra línea base robusta (Mediana/MAD) en estado calmado con 1 o múltiples rangos (>= 4000 ms)."""
    cfg.validate(sr)
    if not isinstance(ranges_raw, list) or len(ranges_raw) == 0:
        raise BioacousticError(
            "Debe enviar al menos un rango en 'ranges_ms' para calibrar la línea base.",
            error_code="INSUFFICIENT_DURATION",
            http_status=422,
        )

    duration_ms = audio_meta["duration_ms"]
    normalized_ranges = [
        normalize_interval_ms(r, duration_ms=duration_ms, label=f"rango de línea base #{i+1}")
        for i, r in enumerate(ranges_raw)
    ]
    normalized_ranges.sort(key=lambda r: (r["start_ms"], r["end_ms"]))

    # Verificar que no existan rangos duplicados o solapados entre sí
    merged_check: list[dict[str, int]] = []
    for r in normalized_ranges:
        if merged_check and r["start_ms"] < merged_check[-1]["end_ms"]:
            raise BioacousticError(
                f"Los rangos de línea base se solapan ({merged_check[-1]['end_ms']} ms > {r['start_ms']} ms).",
                error_code="INVALID_INTERVAL",
                http_status=422,
            )
        merged_check.append(r)

    total_selected_ms = sum(r["lengthInMS"] for r in normalized_ranges)
    if total_selected_ms < 4000:
        raise BioacousticError(
            f"La selección total dura {total_selected_ms} ms; se requieren al menos 4000 ms de voz del sujeto de interés en estado calmado.",
            error_code="INSUFFICIENT_DURATION",
            http_status=422,
        )

    resolved_subject = _resolve_subject_id(turns_data, subject_id)
    speaker_verified = False
    warnings: list[str] = []

    if turns_data and resolved_subject:
        for r in normalized_ranges:
            ok, err_msg = _interval_belongs_to_subject(r["start_ms"], r["end_ms"], turns_data, resolved_subject)
            if not ok:
                raise BioacousticError(
                    err_msg or "Rango no corresponde al sujeto de interés.",
                    error_code="NOT_SUBJECT_OF_INTEREST",
                    http_status=422,
                )
        speaker_verified = True
    else:
        warnings.append("Turnos verbales no provistos o sin rol verificado; speaker_verified=false.")

    # Extraer subventanas no solapadas para construir Mediana y MAD robustos
    block_ms = int(round(cfg.window_sec * 1000.0))
    # Si hay rangos individuales más cortos que window_sec pero >= 1000 ms, usar subbloques de 1000 ms
    if all(r["lengthInMS"] < block_ms for r in normalized_ranges) and min(r["lengthInMS"] for r in normalized_ranges) >= 1000:
        block_ms = 1000

    valid_parts: list[dict[str, float | None]] = []
    total_valid_ms = 0
    clipping_hits = 0
    voiced_hits = 0
    audio_origin = audio_meta.get("audio_origin", "original")

    for r in normalized_ranges:
        cur = r["start_ms"]
        while cur + block_ms <= r["end_ms"]:
            s_idx = int(round(cur / 1000.0 * sr))
            e_idx = int(round((cur + block_ms) / 1000.0 * sr))
            seg = extract_segment(y[s_idx:e_idx], sr, cfg, audio_origin=audio_origin, offset_ms=cur)
            clip_r = seg["quality"]["clipping_ratio"] or 0.0
            if clip_r >= cfg.clipping_limit:
                clipping_hits += 1
            if (seg["quality"]["voiced_ratio"] or 0.0) >= cfg.minimum_voiced_ratio:
                voiced_hits += 1
            if seg["quality"]["eligible"]:
                valid_parts.append(seg["measures"])
                total_valid_ms += block_ms
            cur += block_ms

    if clipping_hits > 0 and len(valid_parts) < 2:
        raise BioacousticError(
            "Se detectó saturación digital (clipping) en la selección de línea base. Elija un tramo limpio.",
            error_code="CLIPPING_DETECTED",
            http_status=422,
        )
    if voiced_hits == 0:
        raise BioacousticError(
            "No se detectaron cuadros de voz periódica válidos en el tramo seleccionado.",
            error_code="NO_VOICED_FRAMES",
            http_status=422,
        )
    if len(valid_parts) < 2 or total_valid_ms < 4000:
        raise BioacousticError(
            f"La selección válida dura {total_valid_ms} ms ({len(valid_parts)} bloques válidos); se requieren al menos 4000 ms de voz del sujeto de interés en estado calmado.",
            error_code="INSUFFICIENT_DURATION",
            http_status=422,
        )

    statistics: dict[str, dict[str, Any]] = {}
    for feat, floor in SCALE_FLOORS.items():
        vals = [p[feat] for p in valid_parts if p.get(feat) is not None]
        if len(vals) >= 2:
            arr = np.asarray(vals, dtype=float)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            scale = max(1.4826 * mad, floor)
            statistics[feat] = {
                "median": finite_or_none(med, 4),
                "mad": finite_or_none(mad, 4),
                "scale": finite_or_none(scale, 4),
                "scale_floor": floor,
                "n_valid": len(vals),
            }

    if "f0_median_hz" not in statistics or "rms_dbfs" not in statistics:
        raise BioacousticError(
            "La selección carece de suficientes mediciones válidas de F0 y RMS para calibrar la línea base.",
            error_code="NO_VOICED_FRAMES",
            http_status=422,
        )

    if audio_origin == "eq_derived":
        warnings.append("Línea base calibrada sobre audio derivado (eq_derived); comparar sólo contra el mismo origen.")

    valid_ratio = total_valid_ms / float(total_selected_ms)
    if audio_origin == "original" and valid_ratio >= 0.75 and clipping_hits == 0:
        quality = "ALTA"
    elif valid_ratio >= 0.50:
        quality = "MEDIA"
    else:
        quality = "INSUFICIENTE"

    baseline_summary = {
        "f0_median_hz": statistics["f0_median_hz"]["median"],
        "f0_mad_hz": statistics["f0_median_hz"]["mad"],
        "rms_dbfs_median": statistics["rms_dbfs"]["median"],
        "rms_dbfs_mad": statistics["rms_dbfs"]["mad"],
        "hnr_median_db": statistics["hnr_db"]["median"] if "hnr_db" in statistics else None,
        "cpp_median_db": statistics["cpp_db"]["median"] if "cpp_db" in statistics else None,
    }

    ts = local_now_iso()
    sec_str = f"{total_selected_ms / 1000.0:.1f}".replace(".", ",")
    n_rng = len(normalized_ranges)
    rng_word = "rango" if n_rng == 1 else "rangos"
    history_entry = {
        "action": "Línea base bioacústica actualizada" if baseline_version > 1 else "Línea base bioacústica calibrada",
        "detail": f"{n_rng} {rng_word} ({sec_str} s) · v{baseline_version} · Calidad {quality}",
        "author": author.strip() or "Especialista",
        "reason": reason.strip() or "Calibración de estado calmado",
        "timestamp": ts,
    }

    return {
        "status": "calibrated",
        "baseline_id": baseline_id,
        "baseline_version": baseline_version,
        "previous_baseline_version": previous_baseline_version,
        "subject_id": resolved_subject or "sujeto_unico",
        "audio_path": audio_meta["path"],
        "audio_sha256": audio_meta["sha256"],
        "audio_origin": audio_origin,
        "ranges_ms": normalized_ranges,
        "subwindow_ms": block_ms,
        "valid_subwindows": len(valid_parts),
        "quality": quality,
        "total_selected_ms": int(total_selected_ms),
        "total_valid_ms": int(total_valid_ms),
        "speaker_verified": speaker_verified,
        "baseline_summary": baseline_summary,
        "statistics": statistics,
        "warnings": warnings,
        "author": author.strip() or "Especialista",
        "reason": reason.strip() or "Tramo calmado confirmado",
        "created_at": ts,
        "history_entry": history_entry,
    }


def _find_previous_context(
    start_ms: int,
    end_ms: int,
    turns_data: dict[str, Any] | None,
    subject_id: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Encuentra el turno actual del sujeto y la pregunta / contexto precedente."""
    if not turns_data:
        return None, None
    turns = turns_data.get("turns", [])
    if not turns:
        return None, None

    turns_by_id = {t["turn_id"]: t for t in turns}
    # Turno actual que más solapa con [start_ms, end_ms]
    overlapping = [t for t in turns if t["start_ms"] < end_ms and start_ms < t["end_ms"]]
    current_turn: dict[str, Any] | None = None
    if overlapping:
        # Priorizar el turno del sujeto con mayor solapamiento
        subj_turns = [t for t in overlapping if not subject_id or t["speaker_id"] == subject_id]
        pool = subj_turns or overlapping
        current_turn = max(pool, key=lambda t: min(end_ms, t["end_ms"]) - max(start_ms, t["start_ms"]))

    prev_turn: dict[str, Any] | None = None
    if current_turn and current_turn.get("parent_question_id") in turns_by_id:
        prev_turn = turns_by_id[current_turn["parent_question_id"]]
    else:
        ref_start = current_turn["start_ms"] if current_turn else start_ms
        prior = [t for t in turns if t["end_ms"] <= ref_start + 50 and (current_turn is None or t["turn_id"] != current_turn["turn_id"])]
        if prior:
            # Preferir pregunta del entrevistador inmediatamente previa
            interviewer_prior = [t for t in prior if t["role"] == "interviewer"]
            prev_turn = interviewer_prior[-1] if interviewer_prior else prior[-1]

    prev_ctx = None
    if prev_turn:
        prev_ctx = {
            "turn_id": prev_turn["turn_id"],
            "speaker_id": prev_turn["speaker_id"],
            "role": prev_turn["role"],
            "turn_type": prev_turn["turn_type"],
            "text": prev_turn["text"],
            "start_ms": prev_turn["start_ms"],
            "end_ms": prev_turn["end_ms"],
        }
    return current_turn, prev_ctx


def compute_turn_verbal_metrics(
    current_turn: dict[str, Any] | None,
    previous_context: dict[str, Any] | None,
    pauses_info: dict[str, Any],
) -> dict[str, Any]:
    """Calcula latencia de respuesta, velocidad del habla y tasa de articulación sin duplicar ASR."""
    if not current_turn:
        return {
            "turn_id": None,
            "text": None,
            "response_latency_ms": None,
            "speech_rate_wps": None,
            "speech_rate_sps": None,
            "articulation_rate_sps": None,
            "disfluency_count": None,
        }

    dur_sec = max(0.001, current_turn["lengthInMS"] / 1000.0)
    latency_ms: int | None = None
    if previous_context is not None and previous_context.get("end_ms") is not None:
        raw_lat = current_turn["start_ms"] - int(previous_context["end_ms"])
        latency_ms = max(0, int(raw_lat))

    wc = current_turn.get("word_count")
    sc = current_turn.get("syllable_count")
    pause_sec = (pauses_info.get("pause_total_ms") or 0) / 1000.0
    artic_sec = max(0.2, dur_sec - pause_sec)

    speech_rate_wps = finite_or_none(wc / dur_sec, 3) if wc is not None else None
    speech_rate_sps = finite_or_none(sc / dur_sec, 3) if sc is not None else None
    articulation_rate_sps = finite_or_none(sc / artic_sec, 3) if sc is not None else None
    disfluency_count = len(current_turn.get("disfluencies") or [])

    return {
        "turn_id": current_turn["turn_id"],
        "text": current_turn.get("text", ""),
        "response_latency_ms": latency_ms,
        "speech_rate_wps": speech_rate_wps,
        "speech_rate_sps": speech_rate_sps,
        "articulation_rate_sps": articulation_rate_sps,
        "disfluency_count": disfluency_count,
    }


def evaluate_indicators(
    seg: dict[str, Any],
    baseline: dict[str, Any],
    cfg: AnalysisConfig,
    *,
    turn_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calcula desviaciones robustas y los 4 indicadores compuestos explicables."""
    quality = seg["quality"]
    threshold = cfg.effective_threshold()
    if not quality["eligible"]:
        return {
            "status": "abstain",
            "reason": "Calidad o cobertura vocal insuficiente",
            "zscores": {},
            "evidence": [],
            "indicators": {
                "convergence_families": 0,
                "triggered_families": [],
                "convergence_score": None,
                "arousal_z": None,
                "vocal_tension_z": None,
                "interactional_fluency_z": None,
                "quality": quality["level"],
                "supervised_port": {
                    "status": "not_loaded",
                    "arousal_pred": None,
                    "valence_pred": None,
                },
            },
        }

    zscores: dict[str, float] = {}
    evidence: list[dict[str, Any]] = []
    triggered_families: set[str] = set()
    stats = baseline.get("statistics", {})

    for feat, ref in stats.items():
        obs = seg["measures"].get(feat)
        if obs is None:
            continue
        z = (obs - ref["median"]) / ref["scale"]
        zf = finite_or_none(z, 3)
        if zf is None:
            continue
        zscores[feat] = zf
        if abs(zf) >= threshold:
            unit, fam, _ = FEATURE_SPECS[feat]
            triggered_families.add(fam)
            evidence.append(
                {
                    "feature": feat,
                    "family": fam,
                    "observed": obs,
                    "reference": ref["median"],
                    "delta": finite_or_none(obs - ref["median"], 3),
                    "robust_deviation": zf,
                    "unit": unit,
                }
            )

    # Indicador 1: Convergencia Multivariada
    conv_families = len(triggered_families)
    conv_score = (
        finite_or_none(float(np.mean([abs(e["robust_deviation"]) for e in evidence])) * (1.0 + 0.25 * (conv_families - 1)), 3)
        if evidence
        else 0.0
    )

    # Indicador 2A: Activación Vocal (Arousal)
    arousal_parts = [zscores[f] for f in ("f0_median_hz", "rms_dbfs") if f in zscores]
    arousal_z = finite_or_none(float(np.mean(np.clip(arousal_parts, -6.0, 6.0))), 3) if arousal_parts else None

    # Indicador 2B: Inestabilidad / Tensión Vocal
    tension_terms = [
        ("f0_range_st", 1.0),
        ("hnr_db", -1.0),
        ("cpp_db", -1.0),
        ("jitter_local_pct", 1.0),
        ("shimmer_local_pct", 1.0),
        ("spectral_tilt_db_oct", 0.5),
    ]
    tension_parts = [max(0.0, sign * zscores[f]) for f, sign in tension_terms if f in zscores]
    vocal_tension_z = finite_or_none(float(np.mean(np.clip(tension_parts, 0.0, 6.0))), 3) if tension_parts else None

    # Indicador 2C: Cambio en Fluidez Interaccional (cuando hay correlación verbal)
    fluency_parts: list[float] = []
    if "pause_ratio" in zscores:
        fluency_parts.append(max(0.0, zscores["pause_ratio"]))
    if turn_metrics:
        lat = turn_metrics.get("response_latency_ms")
        if lat is not None and lat > 0:
            # Referencia exploratoria de latencia conversacional (~400 ms -> z descriptivo)
            fluency_parts.append(max(0.0, min(6.0, (lat - 350.0) / 350.0)))
        disf = turn_metrics.get("disfluency_count")
        if disf is not None and disf > 0:
            fluency_parts.append(min(6.0, float(disf) * 1.2))
    interactional_fluency_z = finite_or_none(float(np.mean(np.clip(fluency_parts, 0.0, 6.0))), 3) if fluency_parts else None

    return {
        "status": "descriptive",
        "zscores": zscores,
        "evidence": evidence,
        "indicators": {
            "convergence_families": conv_families,
            "triggered_families": sorted(triggered_families),
            "convergence_score": conv_score,
            "arousal_z": arousal_z,
            "vocal_tension_z": vocal_tension_z,
            "interactional_fluency_z": interactional_fluency_z,
            "quality": quality["level"],
            "supervised_port": {
                "status": "not_loaded",
                "arousal_pred": None,
                "valence_pred": None,
            },
        },
    }


def _build_popover_summary(
    evidence: list[dict[str, Any]],
    indicators: dict[str, Any],
    turn_metrics: dict[str, Any],
    previous_context: dict[str, Any] | None,
) -> str:
    """Construye resumen humano conciso para el popover de EMBox v3 (Joaquín)."""
    parts: list[str] = []
    by_feat = {e["feature"]: e for e in evidence}
    if "f0_median_hz" in by_feat:
        d = by_feat["f0_median_hz"]["delta"]
        sign = "+" if d >= 0 else ""
        parts.append(f"F0 {sign}{d:.0f} Hz sobre línea base")
    if "rms_dbfs" in by_feat:
        d = by_feat["rms_dbfs"]["delta"]
        sign = "+" if d >= 0 else ""
        parts.append(f"Nivel {sign}{d:.1f} dBFS")
    vt = indicators.get("vocal_tension_z")
    if vt is not None and vt >= 1.2:
        parts.append("Tensión vocal alta")
    elif any(f in by_feat for f in ("hnr_db", "cpp_db", "jitter_local_pct", "shimmer_local_pct")):
        parts.append("Cambio en calidad vocal")
    if not parts and evidence:
        top = max(evidence, key=lambda x: abs(x["robust_deviation"]))
        parts.append(f"{top['feature']} (z={top['robust_deviation']:+.1f})")
    lat = turn_metrics.get("response_latency_ms")
    if lat is not None:
        if previous_context and previous_context.get("turn_id"):
            parts.append(f"Latencia {lat} ms (tras pregunta {previous_context['turn_id']})")
        else:
            parts.append(f"Latencia {lat} ms")
    elif previous_context and previous_context.get("turn_id"):
        parts.append(f"Tras {previous_context['turn_id']}")
    return " · ".join(parts) if parts else "Variación bioacústica descriptiva"


def _compute_metrics_delta(prev_metrics: dict[str, Any], new_metrics: dict[str, Any], prev_len: int, new_len: int) -> dict[str, Any]:
    delta: dict[str, Any] = {"length_ms": int(new_len - prev_len)}
    for key in ("f0_median_hz", "f0_range_st", "rms_dbfs", "hnr_db", "cpp_db", "jitter_local_pct", "shimmer_local_pct", "centroid_hz"):
        v1 = prev_metrics.get(key)
        v2 = new_metrics.get(key)
        if v1 is not None and v2 is not None:
            delta[key] = finite_or_none(v2 - v1, 3)
        else:
            delta[key] = None
    return delta


def compute_waveform_preview(y: np.ndarray, sr: int, max_points: int = 1800) -> dict[str, Any]:
    """Genera envolvente min/max compacta para visualización ágil en Viewer y Línea de Tiempo."""
    n = len(y)
    duration_ms = int(round(n / float(sr) * 1000.0))
    bins = min(max_points, max(100, n // max(1, sr // 100)))
    edges = np.linspace(0, n, bins + 1, dtype=int)
    times_ms: list[int] = []
    mins: list[float] = []
    maxs: list[float] = []
    for i in range(bins):
        seg = y[edges[i] : edges[i + 1]]
        if len(seg) == 0:
            continue
        mid_ms = int(round(((edges[i] + edges[i + 1]) * 0.5) / float(sr) * 1000.0))
        times_ms.append(mid_ms)
        mins.append(round(float(np.min(seg)), 4))
        maxs.append(round(float(np.max(seg)), 4))
    return {"duration_ms": duration_ms, "times_ms": times_ms, "min": mins, "max": maxs}


def compute_global_f0_contour(y: np.ndarray, sr: int, cfg: AnalysisConfig, step_sec: float = 0.02) -> dict[str, Any]:
    """Contorno F0 global sincronizado a resolución de cuadro para gráfico del Viewer y API."""
    sound = parselmouth.Sound(y, sampling_frequency=sr)
    try:
        pitch = sound.to_pitch_cc(
            time_step=step_sec,
            pitch_floor=cfg.pitch_floor_hz,
            pitch_ceiling=cfg.pitch_ceiling_hz,
        )
        xs = pitch.xs()
        freqs = pitch.selected_array["frequency"]
        return {
            "step_ms": int(round(step_sec * 1000.0)),
            "times_ms": [int(round(float(t) * 1000.0)) for t in xs],
            "f0_hz": [finite_or_none(v, 2) if v > 0 else None for v in freqs],
        }
    except parselmouth.PraatError:
        return {"step_ms": int(round(step_sec * 1000.0)), "times_ms": [], "f0_hz": []}


def run_analysis(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
    baseline: dict[str, Any],
    *,
    audio_meta: dict[str, Any],
    turns_data: dict[str, Any] | None = None,
    subject_id: str | None = None,
    analysis_id: str = "AN-0001",
    project_id: str = "Proyecto_EMBox",
    recording_id: str | None = None,
    preserve_pitch_preference: bool = True,
    progress: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Ejecuta el análisis bioacústico completo por ventanas sobre el sujeto de interés."""
    cfg.validate(sr)
    duration_sec = len(y) / float(sr)
    duration_ms = audio_meta["duration_ms"]
    audio_origin = audio_meta.get("audio_origin", "original")
    resolved_subject = _resolve_subject_id(turns_data, subject_id or baseline.get("subject_id"))
    single_speaker = turns_data is None

    baseline_ranges = baseline.get("ranges_ms", [])
    starts_sec = np.arange(0.0, duration_sec, cfg.step_sec)
    windows: list[dict[str, Any]] = []

    for idx, t in enumerate(starts_sec):
        end_sec = min(float(t + cfg.window_sec), duration_sec)
        if end_sec - t < 0.5:
            continue
        start_ms = int(round(t * 1000.0))
        end_ms = int(round(end_sec * 1000.0))
        s_idx = int(round(t * sr))
        e_idx = int(round(end_sec * sr))

        seg = extract_segment(y[s_idx:e_idx], sr, cfg, audio_origin=audio_origin, offset_ms=start_ms)
        is_baseline = any(start_ms < br["end_ms"] and br["start_ms"] < end_ms for br in baseline_ranges)
        current_turn, prev_ctx = _find_previous_context(start_ms, end_ms, turns_data, resolved_subject)
        turn_metrics = compute_turn_verbal_metrics(current_turn, prev_ctx, seg["pauses"])

        # Regla: colas incompletas conservan mediciones pero se abstienen de comparación
        if end_sec - t < cfg.window_sec - 1e-6:
            seg["quality"]["eligible"] = False
            seg["quality"]["level"] = "INSUFICIENTE"
            seg["quality"]["warnings"].append("VENTANA_INCOMPLETA: medidas conservadas, comparación omitida")

        speaker_label = resolved_subject or "sujeto_unico"
        if not single_speaker and resolved_subject:
            ok, err_msg = _interval_belongs_to_subject(start_ms, end_ms, turns_data, resolved_subject)
            if current_turn:
                speaker_label = current_turn["speaker_id"]
            if not ok:
                seg["quality"]["eligible"] = False
                seg["quality"]["warnings"].append(f"FUERA_DE_SUJETO: {err_msg}")

        comp = evaluate_indicators(seg, baseline, cfg, turn_metrics=turn_metrics)

        windows.append(
            {
                "id": f"W{idx + 1:05d}",
                "initTimeInMS": start_ms,
                "lengthInMS": end_ms - start_ms,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "speaker_id": speaker_label,
                "is_baseline": is_baseline,
                "measures": seg["measures"],
                "invalid_reasons": seg["invalid_reasons"],
                "pauses": seg["pauses"],
                "quality": seg["quality"],
                "comparison": comp,
                "turn_metrics": turn_metrics,
                "previous_context": prev_ctx,
            }
        )
        if progress:
            progress((idx + 1) / max(1, len(starts_sec)))

    # Tendencia sostenida de estado de ánimo (mood trend) separada de cambios locales
    mood_series: list[dict[str, Any]] = []
    arousal_buf: list[float] = []
    tension_buf: list[float] = []
    k_roll = max(3, int(cfg.mood_rolling_windows))
    for w in windows:
        ind = w["comparison"]["indicators"]
        if ind["arousal_z"] is not None:
            arousal_buf.append(ind["arousal_z"])
        if ind["vocal_tension_z"] is not None:
            tension_buf.append(ind["vocal_tension_z"])
        mood_series.append(
            {
                "time_ms": (w["start_ms"] + w["end_ms"]) // 2,
                "arousal_z": ind["arousal_z"],
                "vocal_tension_z": ind["vocal_tension_z"],
                "arousal_mood_trend": finite_or_none(np.mean(arousal_buf[-k_roll:]), 3) if arousal_buf else None,
                "tension_mood_trend": finite_or_none(np.mean(tension_buf[-k_roll:]), 3) if tension_buf else None,
            }
        )

    # Fusión de ventanas consecutivas en Alertas candidatas (amarillo)
    raw_alerts: list[dict[str, Any]] = []
    for w in windows:
        ev = w["comparison"]["evidence"]
        if not ev or w["is_baseline"]:
            continue
        sig = tuple(sorted((e["feature"], e["robust_deviation"] > 0) for e in ev))
        if (
            raw_alerts
            and raw_alerts[-1]["_signature"] == sig
            and w["start_ms"] <= raw_alerts[-1]["end_ms"] + int(cfg.step_sec * 1000)
        ):
            cur_a = raw_alerts[-1]
            cur_a["end_ms"] = w["end_ms"]
            cur_a["lengthInMS"] = cur_a["end_ms"] - cur_a["initTimeInMS"]
            cur_a["window_ids"].append(w["id"])
            by_f = {e["feature"]: e for e in cur_a["evidence"]}
            for e in ev:
                if e["feature"] not in by_f or abs(e["robust_deviation"]) > abs(by_f[e["feature"]]["robust_deviation"]):
                    by_f[e["feature"]] = e
            cur_a["evidence"] = list(by_f.values())
        else:
            raw_alerts.append(
                {
                    "candidate_id": f"C{len(raw_alerts) + 1:04d}",
                    "initTimeInMS": w["start_ms"],
                    "lengthInMS": w["lengthInMS"],
                    "start_ms": w["start_ms"],
                    "end_ms": w["end_ms"],
                    "window_ids": [w["id"]],
                    "evidence": list(ev),
                    "_signature": sig,
                }
            )

    alerts: list[dict[str, Any]] = []
    ts = local_now_iso()
    for ra in raw_alerts:
        s_idx = int(round(ra["start_ms"] / 1000.0 * sr))
        e_idx = int(round(ra["end_ms"] / 1000.0 * sr))
        seg_full = extract_segment(y[s_idx:e_idx], sr, cfg, audio_origin=audio_origin, offset_ms=ra["start_ms"])
        cur_turn, prev_ctx = _find_previous_context(ra["start_ms"], ra["end_ms"], turns_data, resolved_subject)
        t_metrics = compute_turn_verbal_metrics(cur_turn, prev_ctx, seg_full["pauses"])
        comp_full = evaluate_indicators(seg_full, baseline, cfg, turn_metrics=t_metrics)
        ind = comp_full["indicators"]
        ev_final = comp_full["evidence"] or ra["evidence"]
        if ind["convergence_families"] == 0 and ev_final:
            fams = sorted({FEATURE_SPECS[e["feature"]][1] for e in ev_final if e["feature"] in FEATURE_SPECS})
            ind["convergence_families"] = len(fams)
            ind["triggered_families"] = fams

        summary = _build_popover_summary(ev_final, ind, t_metrics, prev_ctx)

        v1 = {
            "version": 1,
            "initTimeInMS": ra["initTimeInMS"],
            "lengthInMS": ra["lengthInMS"],
            "start_ms": ra["start_ms"],
            "end_ms": ra["end_ms"],
            "state": "alerta",
            "color": STATE_TO_COLOR["alerta"],
            "metrics": deepcopy(seg_full["measures"]),
            "invalid_reasons": deepcopy(seg_full["invalid_reasons"]),
            "indicators": deepcopy(ind),
            "pauses": deepcopy(seg_full["pauses"]),
            "turn_metrics": deepcopy(t_metrics),
            "previous_context": deepcopy(prev_ctx),
            "delta_from_prev": None,
            "author": "Sistema (detección automática)",
            "reason": "Candidato bioacústico inicial generado frente a línea base calmada",
            "timestamp": ts,
        }

        alerts.append(
            {
                "candidate_id": ra["candidate_id"],
                "channel": "audio_bioacoustic",
                "state": "alerta",
                "color": STATE_TO_COLOR["alerta"],
                "initTimeInMS": ra["initTimeInMS"],
                "lengthInMS": ra["lengthInMS"],
                "start_ms": ra["start_ms"],
                "end_ms": ra["end_ms"],
                "subject_id": resolved_subject or "sujeto_unico",
                "previous_context": prev_ctx,
                "turn_metrics": t_metrics,
                "measures": seg_full["measures"],
                "invalid_reasons": seg_full["invalid_reasons"],
                "pauses": seg_full["pauses"],
                "evidence": ev_final,
                "indicators": ind,
                "summary_for_popover": summary,
                "window_ids": ra["window_ids"],
                "revision_version": 1,
                "revision_history": [v1],
            }
        )

    f0_contour = compute_global_f0_contour(y, sr, cfg, step_sec=0.02)
    waveform = compute_waveform_preview(y, sr)

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "analysis_id": analysis_id,
        "project_id": project_id,
        "recording_id": recording_id or Path(audio_meta["path"]).stem,
        "created_at": ts,
        "software": {
            "name": PLUGIN_NAME,
            "version": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "parselmouth": parselmouth.__version__,
            "praat": parselmouth.PRAAT_VERSION,
        },
        "source": audio_meta,
        "audio_origin": audio_origin,
        "subject_id": resolved_subject or "sujeto_unico",
        "speaker_mode": "single_speaker_declared" if single_speaker else "turns_verbal_verified",
        "turns_source": {
            "path": turns_data.get("source_path"),
            "sha256": turns_data.get("source_sha256"),
            "turn_count": len(turns_data.get("turns", [])),
        }
        if turns_data
        else None,
        "config": cfg.to_dict(),
        "sensitivity": cfg.sensitivity,
        "preserve_pitch_preference": bool(preserve_pitch_preference),
        "baseline_id": baseline["baseline_id"],
        "baseline_version": baseline["baseline_version"],
        "baseline": baseline,
        "feature_dictionary": {
            k: {"unit": v[0], "family": v[1], "definition": v[2]} for k, v in FEATURE_SPECS.items()
        },
        "affective_supervised_port": {
            "status": "not_loaded",
            "port_ready": True,
            "model_id": None,
            "metrics": None,
            "predictions": [],
            "reason": "Puerto opcional preparado para estimador dimensional en español con evaluación speaker-independent (CCC/MAE/RMSE). Sin pesos entrenados.",
        },
        "windows": windows,
        "mood_series": mood_series,
        "f0_contour": f0_contour,
        "waveform_preview": waveform,
        "alerts": alerts,
        "limitations": list(STANDARD_LIMITATIONS),
    }


def adjust_segment_versioned(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    audio_meta: dict[str, Any],
    new_interval_raw: dict[str, Any] | None = None,
    new_state: str | None = None,
    author: str = "",
    reason: str = "",
    turns_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ajusta bordes y/o estado de un segmento SIN sobrescribir versiones previas (ej. 5-10s -> 5-11s)."""
    if not author.strip():
        raise BioacousticError("Debe indicar el nombre del especialista ('author').", error_code="MISSING_AUTHOR", http_status=400)
    if not reason.strip():
        raise BioacousticError("Debe registrar una justificación ('reason') para trazabilidad pericial.", error_code="MISSING_REASON", http_status=400)

    state_target = (new_state or candidate["state"]).strip().lower()
    if state_target not in VALID_STATES:
        raise BioacousticError(
            f"Estado inválido '{state_target}'. Use: {', '.join(VALID_STATES)}.",
            error_code="INVALID_STATE",
            http_status=400,
        )

    duration_ms = audio_meta["duration_ms"]
    if new_interval_raw is not None:
        iv = normalize_interval_ms(new_interval_raw, duration_ms=duration_ms, label="nuevo intervalo de segmento")
    else:
        iv = {
            "initTimeInMS": candidate["initTimeInMS"],
            "lengthInMS": candidate["lengthInMS"],
            "start_ms": candidate["start_ms"],
            "end_ms": candidate["end_ms"],
        }

    audio_origin = audio_meta.get("audio_origin", "original")
    s_idx = int(round(iv["start_ms"] / 1000.0 * sr))
    e_idx = int(round(iv["end_ms"] / 1000.0 * sr))
    seg = extract_segment(y[s_idx:e_idx], sr, cfg, audio_origin=audio_origin, offset_ms=iv["start_ms"])
    cur_turn, prev_ctx = _find_previous_context(iv["start_ms"], iv["end_ms"], turns_data, candidate.get("subject_id"))
    t_metrics = compute_turn_verbal_metrics(cur_turn, prev_ctx, seg["pauses"])
    comp = evaluate_indicators(seg, baseline, cfg, turn_metrics=t_metrics)
    ind = comp["indicators"]
    ev = comp["evidence"]

    prev_rev = candidate["revision_history"][-1]
    next_version = int(prev_rev["version"]) + 1
    delta = _compute_metrics_delta(
        prev_rev["metrics"],
        seg["measures"],
        int(prev_rev["lengthInMS"]),
        int(iv["lengthInMS"]),
    )

    ts = local_now_iso()
    new_rev = {
        "version": next_version,
        "initTimeInMS": iv["initTimeInMS"],
        "lengthInMS": iv["lengthInMS"],
        "start_ms": iv["start_ms"],
        "end_ms": iv["end_ms"],
        "state": state_target,
        "color": STATE_TO_COLOR[state_target],
        "metrics": deepcopy(seg["measures"]),
        "invalid_reasons": deepcopy(seg["invalid_reasons"]),
        "indicators": deepcopy(ind),
        "pauses": deepcopy(seg["pauses"]),
        "turn_metrics": deepcopy(t_metrics),
        "previous_context": deepcopy(prev_ctx),
        "delta_from_prev": delta,
        "author": author.strip(),
        "reason": reason.strip(),
        "timestamp": ts,
    }

    candidate["initTimeInMS"] = iv["initTimeInMS"]
    candidate["lengthInMS"] = iv["lengthInMS"]
    candidate["start_ms"] = iv["start_ms"]
    candidate["end_ms"] = iv["end_ms"]
    candidate["state"] = state_target
    candidate["color"] = STATE_TO_COLOR[state_target]
    candidate["measures"] = seg["measures"]
    candidate["invalid_reasons"] = seg["invalid_reasons"]
    candidate["pauses"] = seg["pauses"]
    candidate["indicators"] = ind
    candidate["evidence"] = ev if ev else candidate.get("evidence", [])
    candidate["turn_metrics"] = t_metrics
    candidate["previous_context"] = prev_ctx
    candidate["summary_for_popover"] = _build_popover_summary(candidate["evidence"], ind, t_metrics, prev_ctx)
    candidate["revision_version"] = next_version
    candidate["revision_history"].append(new_rev)

    return {
        "candidate_id": candidate["candidate_id"],
        "current_version": next_version,
        "state": state_target,
        "color": STATE_TO_COLOR[state_target],
        "initTimeInMS": iv["initTimeInMS"],
        "lengthInMS": iv["lengthInMS"],
        "start_ms": iv["start_ms"],
        "end_ms": iv["end_ms"],
        "summary_for_popover": candidate["summary_for_popover"],
        "revision_history": deepcopy(candidate["revision_history"]),
        "history_entry": {
            "action": f"Segmento {candidate['candidate_id']} actualizado a v{next_version} ({state_target})",
            "detail": (
                f"[{prev_rev['start_ms']}–{prev_rev['end_ms']} ms] → "
                f"[{iv['start_ms']}–{iv['end_ms']} ms] · Δdur {delta['length_ms']:+d} ms · {author.strip()}"
            ),
            "author": author.strip(),
            "reason": reason.strip(),
            "timestamp": ts,
        },
    }


def create_manual_segment(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
    baseline: dict[str, Any],
    interval_raw: dict[str, Any],
    *,
    candidate_id: str,
    audio_meta: dict[str, Any],
    state: str = "segmento",
    author: str = "Especialista",
    reason: str = "Segmento creado manualmente por el especialista",
    turns_data: dict[str, Any] | None = None,
    subject_id: str | None = None,
) -> dict[str, Any]:
    """Permite al especialista crear un segmento manual aunque el sistema no haya generado alerta."""
    iv = normalize_interval_ms(interval_raw, duration_ms=audio_meta["duration_ms"], label="segmento manual")
    audio_origin = audio_meta.get("audio_origin", "original")
    s_idx = int(round(iv["start_ms"] / 1000.0 * sr))
    e_idx = int(round(iv["end_ms"] / 1000.0 * sr))
    seg = extract_segment(y[s_idx:e_idx], sr, cfg, audio_origin=audio_origin, offset_ms=iv["start_ms"])
    cur_turn, prev_ctx = _find_previous_context(iv["start_ms"], iv["end_ms"], turns_data, subject_id)
    t_metrics = compute_turn_verbal_metrics(cur_turn, prev_ctx, seg["pauses"])
    comp = evaluate_indicators(seg, baseline, cfg, turn_metrics=t_metrics)
    ind = comp["indicators"]
    ev = comp["evidence"]
    summary = _build_popover_summary(ev, ind, t_metrics, prev_ctx)
    state_norm = state if state in VALID_STATES else "segmento"
    ts = local_now_iso()

    v1 = {
        "version": 1,
        "initTimeInMS": iv["initTimeInMS"],
        "lengthInMS": iv["lengthInMS"],
        "start_ms": iv["start_ms"],
        "end_ms": iv["end_ms"],
        "state": state_norm,
        "color": STATE_TO_COLOR[state_norm],
        "metrics": deepcopy(seg["measures"]),
        "invalid_reasons": deepcopy(seg["invalid_reasons"]),
        "indicators": deepcopy(ind),
        "pauses": deepcopy(seg["pauses"]),
        "turn_metrics": deepcopy(t_metrics),
        "previous_context": deepcopy(prev_ctx),
        "delta_from_prev": None,
        "author": author.strip() or "Especialista",
        "reason": reason.strip() or "Segmento manual",
        "timestamp": ts,
    }

    return {
        "candidate_id": candidate_id,
        "channel": "audio_bioacoustic",
        "state": state_norm,
        "color": STATE_TO_COLOR[state_norm],
        "initTimeInMS": iv["initTimeInMS"],
        "lengthInMS": iv["lengthInMS"],
        "start_ms": iv["start_ms"],
        "end_ms": iv["end_ms"],
        "subject_id": subject_id or baseline.get("subject_id") or "sujeto_unico",
        "previous_context": prev_ctx,
        "turn_metrics": t_metrics,
        "measures": seg["measures"],
        "invalid_reasons": seg["invalid_reasons"],
        "pauses": seg["pauses"],
        "evidence": ev,
        "indicators": ind,
        "summary_for_popover": summary,
        "window_ids": [],
        "revision_version": 1,
        "revision_history": [v1],
    }
