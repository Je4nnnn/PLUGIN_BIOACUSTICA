"""Generador de entrevista sintética demostrativa (WAV PCM + turns_verbal.json de Matías)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .models import VERBAL_SCHEMA_VERSION, sha256_file, write_json_strict


def _synth_voice_segment(
    sr: int,
    duration_sec: float,
    f0_base: float,
    f0_mod_hz: float,
    f0_mod_rate: float,
    rms_target_dbfs: float,
    *,
    jitter_noise: float = 0.002,
    aspiration_noise: float = 0.008,
    pause_ranges: list[tuple[float, float]] | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Sintetiza señal periódica armónica vocal-like con envolvente natural y pausas opcionales."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    f0_t = f0_base + f0_mod_hz * np.sin(2.0 * np.pi * f0_mod_rate * t)
    f0_t += rng.normal(0.0, max(0.1, f0_base * jitter_noise), size=n)
    f0_t = np.clip(f0_t, 75.0, 420.0)
    phase = 2.0 * np.pi * np.cumsum(f0_t) / float(sr)

    # Serie armónica con pendiente espectral realista (~-6 dB/octava) + formantes vocales aproximados
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 14):
        fk = k * f0_base
        if fk >= sr * 0.45:
            break
        # Envolvente formántica suave alrededor de 500 Hz, 1500 Hz y 2600 Hz
        g1 = np.exp(-0.5 * ((fk - 520.0) / 260.0) ** 2)
        g2 = 0.65 * np.exp(-0.5 * ((fk - 1550.0) / 380.0) ** 2)
        g3 = 0.35 * np.exp(-0.5 * ((fk - 2650.0) / 480.0) ** 2)
        amp = (1.0 / (k ** 1.15)) * (0.35 + g1 + g2 + g3)
        sig += amp * np.sin(k * phase)

    # Ruido aspirado sutil
    sig += rng.normal(0.0, aspiration_noise, size=n)

    # Fade in/out suave de 40 ms
    fade = min(int(0.04 * sr), n // 4)
    if fade > 1:
        sig[:fade] *= np.linspace(0.0, 1.0, fade)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade)

    # Escalar a nivel RMS dBFS deseado antes de aplicar pausas
    cur_rms = float(np.sqrt(np.mean(sig * sig))) + 1e-12
    target_rms = 10.0 ** (rms_target_dbfs / 20.0)
    sig *= target_rms / cur_rms

    # Pausas intra-turno explícitas
    if pause_ranges:
        for ps, pe in pause_ranges:
            i0 = max(0, int(round(ps * sr)))
            i1 = min(n, int(round(pe * sr)))
            if i1 > i0:
                sig[i0:i1] = rng.normal(0.0, 1e-4, size=i1 - i0)

    return np.clip(sig, -0.95, 0.95)


def _synth_bird_chirp(sr: int, duration_sec: float) -> np.ndarray:
    """Sintetiza gorjeo agudo exterior (2.5–3.7 kHz) para demostrar perfilamiento ambiental."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    out = np.zeros(n, dtype=np.float64)
    for start in (0.15, 0.65, 1.15):
        mask = (t >= start) & (t < start + 0.28)
        tl = t[mask] - start
        freq = 2600.0 + 900.0 * np.sin(2.0 * np.pi * 6.5 * tl)
        ph = 2.0 * np.pi * np.cumsum(freq) / float(sr)
        env = np.sin(np.pi * tl / 0.28) ** 2
        out[mask] += 0.045 * env * np.sin(ph)
    return out


def generate_demo_interview(data_dir: str | Path) -> dict[str, Any]:
    """Crea entrevista sintética completa (WAV PCM 16 kHz + turns_verbal.json contrato Matías)."""
    out = Path(data_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    wav_path = out / "demo_entrevista_pericial.wav"
    turns_path = out / "demo_turns_verbal.json"

    sr = 16000
    total_sec = 36.0
    n_total = int(round(total_sec * sr))
    rng = np.random.default_rng(2026)
    # Piso de ruido de sala muy bajo (~-68 dBFS)
    audio = rng.normal(0.0, 0.0004, size=n_total)

    def place(start_sec: float, seg: np.ndarray) -> None:
        i0 = int(round(start_sec * sr))
        i1 = min(n_total, i0 + len(seg))
        audio[i0:i1] += seg[: i1 - i0]

    # T01: Entrevistador (0.8 - 4.2 s)
    place(0.8, _synth_voice_segment(sr, 3.4, f0_base=124.0, f0_mod_hz=5.0, f0_mod_rate=0.7, rms_target_dbfs=-22.0, seed=1))

    # T02: Sujeto ALTERADO al inicio (4.8 - 10.2 s) -> demuestra por qué inicio NO es línea base
    place(
        4.8,
        _synth_voice_segment(
            sr,
            5.4,
            f0_base=232.0,
            f0_mod_hz=26.0,
            f0_mod_rate=1.6,
            rms_target_dbfs=-13.5,
            jitter_noise=0.015,
            aspiration_noise=0.045,
            seed=2,
        ),
    )

    # T03: Entrevistador calma (10.8 - 13.8 s)
    place(10.8, _synth_voice_segment(sr, 3.0, f0_base=121.0, f0_mod_hz=4.0, f0_mod_rate=0.6, rms_target_dbfs=-22.5, seed=3))

    # T04: Sujeto CALMADO Y ESTABLE (14.4 - 21.4 s, 7.0 s) -> Línea base ideal
    place(
        14.4,
        _synth_voice_segment(
            sr,
            7.0,
            f0_base=168.0,
            f0_mod_hz=3.5,
            f0_mod_rate=0.5,
            rms_target_dbfs=-21.5,
            jitter_noise=0.0015,
            aspiration_noise=0.005,
            seed=4,
        ),
    )

    # T05: Entrevistador pregunta crítica (22.0 - 25.0 s)
    place(22.0, _synth_voice_segment(sr, 3.0, f0_base=126.0, f0_mod_hz=6.0, f0_mod_rate=0.8, rms_target_dbfs=-21.5, seed=5))

    # T06: Sujeto responde con latencia de 700 ms, aumento F0/RMS, tensión vocal y pausa intra-turno (25.7 - 32.2 s)
    place(
        25.7,
        _synth_voice_segment(
            sr,
            6.5,
            f0_base=218.0,
            f0_mod_hz=22.0,
            f0_mod_rate=1.4,
            rms_target_dbfs=-14.5,
            jitter_noise=0.014,
            aspiration_noise=0.04,
            pause_ranges=[(2.7, 3.25)],
            seed=6,
        ),
    )

    # Sonido ambiental exterior (33.0 - 34.8 s): gorjeo de ave en fondo
    place(33.0, _synth_bird_chirp(sr, 1.8))

    audio = np.clip(audio, -0.98, 0.98)
    sf.write(str(wav_path), audio, sr, subtype="PCM_16")
    wav_sha = sha256_file(wav_path)

    turns_payload: dict[str, Any] = {
        "schema_version": VERBAL_SCHEMA_VERSION,
        "project_id": "Entrevistas_2026_Demo",
        "recording_id": "demo_entrevista_pericial",
        "time_origin": "decoded_audio_zero",
        "audio_original": {
            "path": f"data/{wav_path.name}",
            "sha256": wav_sha,
            "sample_rate_hz": sr,
            "channels": 1,
            "duration_ms": int(round(total_sec * 1000)),
        },
        "speakers": [
            {"speaker_id": "E", "role": "interviewer", "label": "Entrevistador", "manual_verified": True},
            {"speaker_id": "P", "role": "subject_of_interest", "label": "Sujeto de interés (Demo)", "manual_verified": True},
        ],
        "turns": [
            {
                "turn_id": "T01",
                "speaker_id": "E",
                "role": "interviewer",
                "turn_type": "question",
                "start_ms": 800,
                "end_ms": 4200,
                "overlap": False,
                "text": "Buenas tardes. Antes de comenzar, dígame cómo se siente en este momento.",
                "word_count": 12,
                "syllable_count": 23,
                "disfluencies": [],
            },
            {
                "turn_id": "T02",
                "speaker_id": "P",
                "role": "subject_of_interest",
                "turn_type": "answer",
                "parent_question_id": "T01",
                "start_ms": 4800,
                "end_ms": 10200,
                "overlap": False,
                "text": "¡Estoy muy alterado por todo esto, ya lo expliqué antes y nadie escuchó!",
                "word_count": 13,
                "syllable_count": 25,
                "disfluencies": [],
            },
            {
                "turn_id": "T03",
                "speaker_id": "E",
                "role": "interviewer",
                "turn_type": "question",
                "start_ms": 10800,
                "end_ms": 13800,
                "overlap": False,
                "text": "Tómese un respiro tranquilo. Cuénteme primero su rutina habitual de trabajo.",
                "word_count": 11,
                "syllable_count": 24,
                "disfluencies": [],
            },
            {
                "turn_id": "T04",
                "speaker_id": "P",
                "role": "subject_of_interest",
                "turn_type": "answer",
                "parent_question_id": "T03",
                "start_ms": 14400,
                "end_ms": 21400,
                "overlap": False,
                "text": "Trabajo de lunes a viernes en turno de mañana, llego cerca de las ocho y reviso el inventario.",
                "word_count": 18,
                "syllable_count": 34,
                "disfluencies": [],
            },
            {
                "turn_id": "T05",
                "speaker_id": "E",
                "role": "interviewer",
                "turn_type": "question",
                "start_ms": 22000,
                "end_ms": 25000,
                "overlap": False,
                "text": "¿Qué recuerda exactamente de lo ocurrido esa noche en la ruta?",
                "word_count": 11,
                "syllable_count": 22,
                "disfluencies": [],
            },
            {
                "turn_id": "T06",
                "speaker_id": "P",
                "role": "subject_of_interest",
                "turn_type": "answer",
                "parent_question_id": "T05",
                "start_ms": 25700,
                "end_ms": 32200,
                "overlap": False,
                "text": "Fue de noche en la ruta... eh... no recuerdo bien quién conducía en ese instante.",
                "word_count": 15,
                "syllable_count": 28,
                "disfluencies": [
                    {"type": "pausa_llena", "start_ms": 28400, "end_ms": 28950, "text": "eh..."}
                ],
            },
        ],
    }

    write_json_strict(turns_path, turns_payload)
    return {
        "wav_path": str(wav_path),
        "turns_path": str(turns_path),
        "sha256": wav_sha,
        "duration_ms": int(round(total_sec * 1000)),
        "recommended_calm_range_ms": {"initTimeInMS": 14400, "lengthInMS": 7000},
    }
