"""Motor bioacústico especializado de EMBox-Bioacústico.

Implementa:
- 5 familias bioacústicas reproducibles mediante Parselmouth/Praat y SciPy:
  1. Prosodia (F0 mediana, rango en semitonos, pendiente, IQR).
  2. Energía digital (rms_dbfs relativo, variabilidad RMS).
  3. Calidad vocal (HNR, CPPS, jitter y shimmer condicionados a voiced_ratio >= 0.80).
  4. Espectro y tracto vocal condicionado (centroide, pendiente espectral, balance,
     y formantes F1–F3 condicionados a voiced_ratio >= 0.65).
  5. Temporalidad e interacción (baja energía, sonoridad, pausas intra-habla,
     latencia de respuesta, velocidad del habla y tasa de articulación).
- 3 indicadores compuestos explicables (sin estimador ni clasificador de emociones):
  1. Índice de Convergencia Multivariada.
  2. Índices Exploratorios por Dimensión Vocal + tendencia sostenida por bloques.
  3. Índice de Confiabilidad y Calidad del Segmento (ALTA / MEDIA / INSUFICIENTE).
- Calibración asistida de línea base en estado calmado (>= 4000 ms) con Mediana y MAD.
- Foco exclusivo en el sujeto de interés mostrando siempre la pregunta previa.
- Trazabilidad versionada e inmutable ante ajustes de bordes (ej. 5–10 s -> 5–11 s).
"""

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

from . import PLUGIN_NAME, SCHEMA_VERSION, __version__
from .models import (
    AUDIO_ORIGINS,
    SCANS_CBCA_GUIDE,
    STATE_TO_COLOR,
    VALID_STATES,
    AnalysisConfig,
    BioacousticError,
    finite_or_none,
    local_now_iso,
    normalize_interval_ms,
    sha256_file,
)

# Diccionario completo de las 5 familias bioacústicas (incluyendo F1–F3 condicionados de Tabla 3)
FEATURE_SPECS: dict[str, tuple[str, str, str]] = {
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
    "f1_median_hz": ("Hz", "espectro", "Primer formante F1 mediano en cuadros periódicos (voiced_ratio >= 0.65)"),
    "f2_median_hz": ("Hz", "espectro", "Segundo formante F2 mediano en cuadros periódicos (voiced_ratio >= 0.65)"),
    "f3_median_hz": ("Hz", "espectro", "Tercer formante F3 mediano en cuadros periódicos (voiced_ratio >= 0.65)"),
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
    "f1_median_hz": 45.0,
    "f2_median_hz": 120.0,
    "f3_median_hz": 180.0,
    "low_energy_ratio": 0.10,
    "pause_ratio": 0.08,
}

# Límites interpretativos obligatorios en todo reporte
STANDARD_LIMITATIONS: list[str] = [
    "Herramienta de apoyo bioacústico trazable para especialistas humanos; no es detector de mentiras ni clasificador emocional.",
    "Los índices compuestos (Convergencia Multivariada, Exploratorios por Dimensión y Confiabilidad) son descriptivos respecto de la línea base individual.",
    "El nivel digital se expresa estrictamente en dBFS relativo y no equivale a presión sonora calibrada (dB SPL).",
    "Jitter y shimmer se condicionan a voiced_ratio >= 0.80, y formantes F1–F3 a voiced_ratio >= 0.65.",
    "Toda medición inválida o indefinida se conserva como null con motivo explícito, jamás sustituida por 0.0.",
    "La valencia afectiva tiene baja confiabilidad sólo en audio y exige contraste multicanal con contenido verbal, rostro y criterio humano (SCAnS / CBCA).",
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
        )
    p = Path(path)
    if not p.is_file():
        raise BioacousticError(f"No existe el archivo de audio: {p}", error_code="FILE_NOT_FOUND")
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
                ) from exc
            if proc.returncode != 0:
                raise BioacousticError(
                    f"FFmpeg no pudo decodificar el audio: {proc.stderr[-300:]}",
                    error_code="DECODE_FAILED",
                )
            values, sr = sf.read(str(decoded), dtype="float64", always_2d=True)
            decoder = "ffmpeg_pcm_f32le_unnormalized"

    if channel < 0 or channel >= values.shape[1]:
        raise BioacousticError(
            f"El audio tiene {values.shape[1]} canal(es); canal solicitado ({channel}) fuera de rango.",
            error_code="INVALID_CHANNEL",
        )
    if sr < 8000 or len(values) < int(sr * 0.5):
        raise BioacousticError(
            "El audio debe tener al menos 0.5 s de duración y muestreo >= 8000 Hz.",
            error_code="AUDIO_TOO_SHORT",
        )
    if not np.isfinite(values).all():
        raise BioacousticError("El archivo contiene muestras no finitas (NaN/Inf).", error_code="CORRUPT_AUDIO")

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
    if len(frame_db) == 0:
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
        elif run_start is not None:
            dur_ms = int(round((i - run_start) * frame_step_sec * 1000.0))
            if dur_ms >= pause_min_ms:
                s_ms = offset_ms + int(round(run_start * frame_step_sec * 1000.0))
                pauses.append({"start_ms": s_ms, "end_ms": s_ms + dur_ms, "length_ms": dur_ms})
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
        cepstrogram = call(sound, "To PowerCepstrogram", cfg.pitch_floor_hz, 0.002, 5000.0, 50.0)
        for smooth_arg in (False, "no"):
            try:
                cpps = call(
                    cepstrogram,
                    "Get CPPS",
                    smooth_arg,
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
                if val is not None:
                    return val, None
            except parselmouth.PraatError:
                continue
        return None, "CPPS indefinido en el segmento."
    except parselmouth.PraatError as exc:
        return None, f"CPPS no disponible en segmento: {str(exc).strip()[:120]}"


def _compute_conditioned_formants(
    sound: parselmouth.Sound,
    f0_times: np.ndarray,
    cfg: AnalysisConfig,
    sr: int,
) -> tuple[dict[str, float | None], str | None]:
    """Extrae F1–F3 medianos sólo sobre cuadros periódicos sonoros (Tabla 3 del Informe 2)."""
    out: dict[str, float | None] = {"f1_median_hz": None, "f2_median_hz": None, "f3_median_hz": None}
    if len(f0_times) < 5:
        return out, "Menos de 5 cuadros periódicos para estimar formantes F1–F3."
    nyquist_cap = min(cfg.formant_max_hz, (sr / 2.0) * 0.92)
    if nyquist_cap < 3200.0:
        return out, f"Frecuencia de muestreo ({sr} Hz) insuficiente para formantes hasta F3."
    try:
        formant = call(sound, "To Formant (burg)", 0.0, 5, float(nyquist_cap), 0.025, 50.0)
        sample_times = f0_times[:: max(1, len(f0_times) // 40)]
        vals: dict[int, list[float]] = {1: [], 2: [], 3: []}
        for t in sample_times:
            t_f = float(t)
            for idx in (1, 2, 3):
                try:
                    hz = float(call(formant, "Get value at time", idx, t_f, "hertz", "Linear"))
                    if math.isfinite(hz) and 80.0 <= hz <= nyquist_cap:
                        vals[idx].append(hz)
                except parselmouth.PraatError:
                    continue
        for idx, key in ((1, "f1_median_hz"), (2, "f2_median_hz"), (3, "f3_median_hz")):
            if len(vals[idx]) >= 3:
                out[key] = finite_or_none(np.median(vals[idx]), 2)
        return out, None
    except parselmouth.PraatError as exc:
        return out, f"Formantes no disponibles en segmento: {str(exc).strip()[:120]}"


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
        for k in ("low_energy_ratio", "rms_variability_db", "pause_ratio"):
            invalid_reasons[k] = "Ventana inferior a 25 ms."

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

        # Jitter y shimmer: condicionados a alta periodicidad (voiced_ratio >= 0.80)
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

        # Formantes F1–F3 condicionados (Tabla 3 del Informe 2: voiced_ratio >= 0.65)
        if voiced_ratio >= cfg.formant_min_voiced_ratio and clip_ratio < cfg.clipping_limit:
            f_vals, f_err = _compute_conditioned_formants(sound, f0_times, cfg, sr)
            measures.update(f_vals)
            if f_err:
                for fk in ("f1_median_hz", "f2_median_hz", "f3_median_hz"):
                    invalid_reasons[fk] = f_err
        else:
            msg = f"Formantes condicionados requieren voiced_ratio >= {cfg.formant_min_voiced_ratio:.2f} (actual {voiced_ratio:.2f})."
            for fk in ("f1_median_hz", "f2_median_hz", "f3_median_hz"):
                invalid_reasons[fk] = msg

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

    # Indicador 3: Confiabilidad y Calidad del Segmento
    non_null_count = sum(1 for v in measures.values() if v is not None)
    non_null_cov = round(non_null_count / len(measures), 4)
    if not eligible or clip_ratio >= cfg.clipping_limit:
        quality_level = "INSUFICIENTE"
    elif audio_origin == "eq_derived" or voiced_ratio < 0.65 or non_null_cov < 0.65 or clip_ratio >= 0.002:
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

    covered_ms = 0
    for t in overlapping:
        s = max(start_ms, t["start_ms"])
        e = min(end_ms, t["end_ms"])
        if e > s:
            covered_ms += e - s
    if covered_ms < (end_ms - start_ms) - 150:
        return False, "Parte del rango seleccionado queda fuera de turnos validados del sujeto de interés."
    return True, None


def _find_previous_context(
    start_ms: int,
    end_ms: int,
    turns_data: dict[str, Any] | None,
    subject_id: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Localiza el turno actual del sujeto de interés y la pregunta/contexto inmediatamente previo."""
    if not turns_data or not turns_data.get("turns"):
        return None, None
    turns = turns_data["turns"]
    overlapping = [t for t in turns if t["start_ms"] < end_ms and start_ms < t["end_ms"]]
    if subject_id:
        subj_ov = [t for t in overlapping if t["speaker_id"] == subject_id]
        current = subj_ov[0] if subj_ov else (overlapping[0] if overlapping else None)
    else:
        current = overlapping[0] if overlapping else None

    prev_ctx: dict[str, Any] | None = None
    if current:
        pq_id = current.get("parent_question_id")
        if pq_id:
            matched = next((t for t in turns if t["turn_id"] == pq_id), None)
            if matched:
                prev_ctx = matched
        if prev_ctx is None:
            prior = [t for t in turns if t["end_ms"] <= current["start_ms"] + 50 and t["turn_id"] != current["turn_id"]]
            if prior:
                questions = [t for t in prior if t["role"] == "interviewer" or t["turn_type"] == "question"]
                prev_ctx = questions[-1] if questions else prior[-1]
    else:
        prior = [t for t in turns if t["end_ms"] <= start_ms + 50]
        if prior:
            questions = [t for t in prior if t["role"] == "interviewer" or t["turn_type"] == "question"]
            prev_ctx = questions[-1] if questions else prior[-1]

    if prev_ctx is None:
        return current, None

    return current, {
        "turn_id": prev_ctx["turn_id"],
        "speaker_id": prev_ctx["speaker_id"],
        "role": prev_ctx["role"],
        "turn_type": prev_ctx["turn_type"],
        "start_ms": prev_ctx["start_ms"],
        "end_ms": prev_ctx["end_ms"],
        "text": prev_ctx["text"],
    }


def suggest_calm_windows(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
    *,
    turns_data: dict[str, Any] | None = None,
    subject_id: str | None = None,
    candidate_sec: float = 4.0,
) -> list[dict[str, Any]]:
    """Asistente que sugiere candidatos en estado calmado (sin asumir neutralidad inicial)."""
    cfg.validate(sr)
    duration_sec = len(y) / float(sr)
    resolved_subject = _resolve_subject_id(turns_data, subject_id)

    samples: list[dict[str, Any]] = []
    step_sec = 1.0
    t = 0.0
    while t + candidate_sec <= duration_sec + 1e-6:
        s_ms = int(round(t * 1000.0))
        e_ms = int(round((t + candidate_sec) * 1000.0))
        t += step_sec

        if turns_data and resolved_subject:
            ok, _ = _interval_belongs_to_subject(s_ms, e_ms, turns_data, resolved_subject)
            if not ok:
                continue

        s_idx = int(round((s_ms / 1000.0) * sr))
        e_idx = int(round((e_ms / 1000.0) * sr))
        seg = extract_segment(y[s_idx:e_idx], sr, cfg, offset_ms=s_ms)
        m = seg["measures"]
        if not seg["quality"]["eligible"] or m["f0_median_hz"] is None or m["rms_dbfs"] is None:
            continue
        samples.append(
            {
                "initTimeInMS": s_ms,
                "lengthInMS": e_ms - s_ms,
                "start_ms": s_ms,
                "end_ms": e_ms,
                "f0_median_hz": m["f0_median_hz"],
                "f0_range_st": m["f0_range_st"] or 0.0,
                "rms_dbfs": m["rms_dbfs"],
                "voiced_ratio": m["voiced_ratio"] or 0.0,
                "hnr_db": m["hnr_db"] or 0.0,
            }
        )

    if not samples:
        return []

    med_f0 = float(np.median([s["f0_median_hz"] for s in samples]))
    med_rms = float(np.median([s["rms_dbfs"] for s in samples]))

    scored: list[dict[str, Any]] = []
    for s in samples:
        f0_dev_st = abs(12.0 * np.log2(max(s["f0_median_hz"], 1.0) / max(med_f0, 1.0)))
        rms_dev = abs(s["rms_dbfs"] - med_rms)
        calm_score = round(100.0 / (1.0 + 0.6 * f0_dev_st + 0.4 * s["f0_range_st"] + 0.15 * rms_dev), 1)
        s["calm_score"] = calm_score
        s["reason"] = (
            f"F0 estable ({s['f0_median_hz']:.0f} Hz, rango {s['f0_range_st']:.1f} st), "
            f"sonoridad {s['voiced_ratio']:.0%}"
        )
        scored.append(s)

    scored.sort(key=lambda x: (-x["calm_score"], x["start_ms"]))
    selected: list[dict[str, Any]] = []
    for cand in scored:
        if any(cand["start_ms"] < ex["end_ms"] and ex["start_ms"] < cand["end_ms"] for ex in selected):
            continue
        selected.append(cand)
        if len(selected) >= 5:
            break
    return selected


def build_baseline(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
    ranges_raw: list[dict[str, Any]],
    *,
    audio_meta: dict[str, Any],
    turns_data: dict[str, Any] | None = None,
    subject_id: str | None = None,
    confirmed_by: str = "Especialista",
    confirmation_note: str = "Tramo en estado calmado confirmado manualmente",
    baseline_id: str = "BL-0001",
    baseline_version: int = 1,
) -> dict[str, Any]:
    """Construye referencia robusta (Mediana y MAD) sobre tramos calmados del sujeto de interés."""
    cfg.validate(sr)
    if not ranges_raw:
        raise BioacousticError("Debe especificar al menos un rango en estado calmado.", error_code="EMPTY_BASELINE")

    duration_ms = audio_meta["duration_ms"]
    audio_origin = audio_meta.get("audio_origin", "original")
    resolved_subject = _resolve_subject_id(turns_data, subject_id)
    single_speaker = turns_data is None

    normalized_ranges = [normalize_interval_ms(r, duration_ms=duration_ms) for r in ranges_raw]
    total_ms = sum(r["length_ms"] for r in normalized_ranges)
    if total_ms < cfg.baseline_min_total_ms:
        raise BioacousticError(
            f"La línea base calmada suma {total_ms} ms; se requieren al menos {cfg.baseline_min_total_ms} ms.",
            error_code="BASELINE_TOO_SHORT",
        )

    if not single_speaker and resolved_subject:
        for r in normalized_ranges:
            ok, err_msg = _interval_belongs_to_subject(r["start_ms"], r["end_ms"], turns_data, resolved_subject)
            if not ok:
                raise BioacousticError(
                    err_msg or "Rango no válido para el sujeto de interés.",
                    error_code="NON_TARGET_SPEAKER",
                )

    subwindows: list[dict[str, Any]] = []
    for r in normalized_ranges:
        s_sec = r["start_ms"] / 1000.0
        e_sec = r["end_ms"] / 1000.0
        dur = e_sec - s_sec
        step = cfg.window_sec if dur >= cfg.window_sec * 2.0 else max(0.5, dur / 2.0)
        cur = s_sec
        while cur + min(cfg.window_sec, max(0.8, step)) <= e_sec + 1e-6:
            w_end = min(e_sec, cur + cfg.window_sec)
            if w_end - cur < 0.75:
                break
            s_idx = int(round(cur * sr))
            e_idx = int(round(w_end * sr))
            seg = extract_segment(y[s_idx:e_idx], sr, cfg, audio_origin=audio_origin, offset_ms=int(round(cur * 1000.0)))
            if seg["quality"]["eligible"]:
                subwindows.append(seg)
            cur += step

    if len(subwindows) < 2:
        raise BioacousticError(
            "Los rangos calmados seleccionados no reúnen al menos 2 subventanas acústicas válidas.",
            error_code="BASELINE_INSUFFICIENT_VOICED",
        )

    stats: dict[str, dict[str, Any]] = {}
    for feat, floor in SCALE_FLOORS.items():
        vals = [sw["measures"][feat] for sw in subwindows if sw["measures"].get(feat) is not None]
        if len(vals) < 2:
            continue
        arr = np.asarray(vals, dtype=float)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        scale = max(1.4826 * mad, floor)
        stats[feat] = {
            "median": finite_or_none(med, 4),
            "mad": finite_or_none(mad, 4),
            "scale": finite_or_none(scale, 4),
            "sample_count": int(len(arr)),
            "unit": FEATURE_SPECS[feat][0],
            "family": FEATURE_SPECS[feat][1],
        }

    if "f0_median_hz" not in stats or "rms_dbfs" not in stats:
        raise BioacousticError(
            "No fue posible calcular F0 o nivel digital válidos para la línea base.",
            error_code="BASELINE_INSUFFICIENT_FEATURES",
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "baseline_id": baseline_id,
        "baseline_version": baseline_version,
        "subject_id": resolved_subject or "sujeto_unico",
        "speaker_mode": "single_speaker_declared" if single_speaker else "turns_verbal_verified",
        "method": "tramo_calmado_mediana_mad",
        "confirmed_by": confirmed_by,
        "confirmation_note": confirmation_note,
        "created_at": local_now_iso(),
        "audio_sha256": audio_meta["sha256"],
        "audio_origin": audio_origin,
        "ranges_ms": normalized_ranges,
        "total_duration_ms": int(total_ms),
        "valid_subwindows": len(subwindows),
        "statistics": stats,
    }


def compute_turn_verbal_metrics(
    current_turn: dict[str, Any] | None,
    previous_context: dict[str, Any] | None,
    pauses_info: dict[str, Any],
) -> dict[str, Any]:
    """Calcula latencia de respuesta, velocidad del habla y tasa de articulación."""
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

    dur_sec = max(0.1, (current_turn["end_ms"] - current_turn["start_ms"]) / 1000.0)
    latency_ms: int | None = None
    if previous_context is not None:
        latency_ms = max(0, int(current_turn["start_ms"] - int(previous_context["end_ms"])))

    wc = current_turn.get("word_count")
    sc = current_turn.get("syllable_count")
    pause_sec = (pauses_info.get("pause_total_ms") or 0) / 1000.0
    artic_sec = max(0.2, dur_sec - pause_sec)

    return {
        "turn_id": current_turn["turn_id"],
        "text": current_turn.get("text", ""),
        "response_latency_ms": latency_ms,
        "speech_rate_wps": finite_or_none(wc / dur_sec, 3) if wc is not None else None,
        "speech_rate_sps": finite_or_none(sc / dur_sec, 3) if sc is not None else None,
        "articulation_rate_sps": finite_or_none(sc / artic_sec, 3) if sc is not None else None,
        "disfluency_count": len(current_turn.get("disfluencies") or []),
    }


def evaluate_indicators(
    seg: dict[str, Any],
    baseline: dict[str, Any],
    cfg: AnalysisConfig,
    *,
    turn_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calcula desviaciones robustas y los 3 indicadores compuestos explicables (sin estimador de emociones)."""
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

    # Indicador 1: Índice de Convergencia Multivariada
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

    # Indicador 2C: Fluidez Interaccional (cruce con turnos)
    fluency_parts: list[float] = []
    if "pause_ratio" in zscores:
        fluency_parts.append(max(0.0, zscores["pause_ratio"]))
    if turn_metrics:
        lat = turn_metrics.get("response_latency_ms")
        if lat is not None and lat > 0:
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
        },
    }


def _build_candidate_summary(
    evidence: list[dict[str, Any]],
    indicators: dict[str, Any],
    turn_metrics: dict[str, Any],
    previous_context: dict[str, Any] | None,
) -> str:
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
            parts.append(f"Latencia {lat} ms (tras {previous_context['turn_id']})")
        else:
            parts.append(f"Latencia {lat} ms")
    elif previous_context and previous_context.get("turn_id"):
        parts.append(f"Tras {previous_context['turn_id']}")
    return " · ".join(parts) if parts else "Variación bioacústica descriptiva"


def _compute_metrics_delta(prev_metrics: dict[str, Any], new_metrics: dict[str, Any], prev_len: int, new_len: int) -> dict[str, Any]:
    delta: dict[str, Any] = {"length_ms": int(new_len - prev_len)}
    for key in ("f0_median_hz", "f0_range_st", "rms_dbfs", "hnr_db", "cpp_db", "jitter_local_pct", "shimmer_local_pct", "centroid_hz", "f1_median_hz", "f2_median_hz"):
        v1 = prev_metrics.get(key)
        v2 = new_metrics.get(key)
        delta[key] = finite_or_none(v2 - v1, 3) if (v1 is not None and v2 is not None) else None
    return delta


def compute_waveform_preview(y: np.ndarray, sr: int, max_points: int = 1800) -> dict[str, Any]:
    """Genera envolvente min/max compacta para visualización ágil en pantalla."""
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
    """Contorno F0 global sincronizado a resolución de cuadro."""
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
    project_id: str = "EMBox_Bioacustico",
    recording_id: str | None = None,
    preserve_pitch_preference: bool = True,
    progress: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Ejecuta el análisis bioacústico completo por ventanas sobre el sujeto de interés."""
    cfg.validate(sr)
    duration_sec = len(y) / float(sr)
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

    # Tendencia sostenida por bloques (estado de ánimo en bloques largos vs. variación local puntual en segundos)
    sustained_series: list[dict[str, Any]] = []
    arousal_buf: list[float] = []
    tension_buf: list[float] = []
    k_roll = max(3, int(cfg.mood_rolling_windows))
    for w in windows:
        ind = w["comparison"]["indicators"]
        if ind["arousal_z"] is not None:
            arousal_buf.append(ind["arousal_z"])
        if ind["vocal_tension_z"] is not None:
            tension_buf.append(ind["vocal_tension_z"])
        sustained_series.append(
            {
                "time_ms": (w["start_ms"] + w["end_ms"]) // 2,
                "arousal_z": ind["arousal_z"],
                "vocal_tension_z": ind["vocal_tension_z"],
                "arousal_sustained_trend": finite_or_none(np.mean(arousal_buf[-k_roll:]), 3) if arousal_buf else None,
                "tension_sustained_trend": finite_or_none(np.mean(tension_buf[-k_roll:]), 3) if tension_buf else None,
            }
        )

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

        summary = _build_candidate_summary(ev_final, ind, t_metrics, prev_ctx)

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
                "summary": summary,
                "window_ids": ra["window_ids"],
                "human_checklist": {"checked_codes": [], "note": "", "updated_by": None, "updated_at": None},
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
        "scans_cbca_guide": SCANS_CBCA_GUIDE,
        "windows": windows,
        "sustained_series": sustained_series,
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
        raise BioacousticError("Debe indicar el nombre del especialista ('author').", error_code="MISSING_AUTHOR")
    if not reason.strip():
        raise BioacousticError("Debe registrar una justificación ('reason') para trazabilidad pericial.", error_code="MISSING_REASON")

    state_target = (new_state or candidate["state"]).strip().lower()
    if state_target not in VALID_STATES:
        raise BioacousticError(f"Estado inválido '{state_target}'. Use: {', '.join(VALID_STATES)}.", error_code="INVALID_STATE")

    duration_ms = audio_meta["duration_ms"]
    if new_interval_raw is not None:
        interval = normalize_interval_ms(new_interval_raw, duration_ms=duration_ms)
    else:
        interval = {
            "initTimeInMS": candidate["initTimeInMS"],
            "lengthInMS": candidate["lengthInMS"],
            "start_ms": candidate["start_ms"],
            "end_ms": candidate["end_ms"],
        }

    resolved_subject = _resolve_subject_id(turns_data, candidate.get("subject_id") or baseline.get("subject_id"))
    if turns_data is not None and resolved_subject:
        ok, err_msg = _interval_belongs_to_subject(interval["start_ms"], interval["end_ms"], turns_data, resolved_subject)
        if not ok:
            raise BioacousticError(err_msg or "Intervalo fuera del sujeto de interés.", error_code="NON_TARGET_SPEAKER")

    s_idx = int(round((interval["start_ms"] / 1000.0) * sr))
    e_idx = int(round((interval["end_ms"] / 1000.0) * sr))
    audio_origin = audio_meta.get("audio_origin", "original")
    seg_new = extract_segment(y[s_idx:e_idx], sr, cfg, audio_origin=audio_origin, offset_ms=interval["start_ms"])
    cur_turn, prev_ctx = _find_previous_context(interval["start_ms"], interval["end_ms"], turns_data, resolved_subject)
    t_metrics = compute_turn_verbal_metrics(cur_turn, prev_ctx, seg_new["pauses"])
    comp_new = evaluate_indicators(seg_new, baseline, cfg, turn_metrics=t_metrics)
    ind_new = comp_new["indicators"]
    ev_new = comp_new["evidence"]

    prev_entry = candidate["revision_history"][-1]
    prev_len = int(prev_entry["lengthInMS"])
    delta = _compute_metrics_delta(prev_entry["metrics"], seg_new["measures"], prev_len, interval["lengthInMS"])

    next_ver = int(candidate["revision_version"]) + 1
    ts = local_now_iso()
    new_entry = {
        "version": next_ver,
        "initTimeInMS": interval["initTimeInMS"],
        "lengthInMS": interval["lengthInMS"],
        "start_ms": interval["start_ms"],
        "end_ms": interval["end_ms"],
        "state": state_target,
        "color": STATE_TO_COLOR[state_target],
        "metrics": deepcopy(seg_new["measures"]),
        "invalid_reasons": deepcopy(seg_new["invalid_reasons"]),
        "indicators": deepcopy(ind_new),
        "pauses": deepcopy(seg_new["pauses"]),
        "turn_metrics": deepcopy(t_metrics),
        "previous_context": deepcopy(prev_ctx),
        "delta_from_prev": delta,
        "author": author.strip(),
        "reason": reason.strip(),
        "timestamp": ts,
    }

    updated = deepcopy(candidate)
    updated["state"] = state_target
    updated["color"] = STATE_TO_COLOR[state_target]
    updated["initTimeInMS"] = interval["initTimeInMS"]
    updated["lengthInMS"] = interval["lengthInMS"]
    updated["start_ms"] = interval["start_ms"]
    updated["end_ms"] = interval["end_ms"]
    updated["previous_context"] = prev_ctx
    updated["turn_metrics"] = t_metrics
    updated["measures"] = seg_new["measures"]
    updated["invalid_reasons"] = seg_new["invalid_reasons"]
    updated["pauses"] = seg_new["pauses"]
    updated["evidence"] = ev_new
    updated["indicators"] = ind_new
    updated["summary"] = _build_candidate_summary(ev_new, ind_new, t_metrics, prev_ctx)
    updated["revision_version"] = next_ver
    updated["revision_history"].append(new_entry)
    return updated
