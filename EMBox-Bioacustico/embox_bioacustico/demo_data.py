"""Generador de entrevista pericial sintética (WAV PCM + turnos verbales Q/A) para demostración y pruebas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .models import VERBAL_SCHEMA_VERSION, sha256_file, write_json_strict


def _synth_voice_segment(
    sr: int,
    duration_sec: float,
    f0_hz: float,
    amplitude: float = 0.25,
    noise_level: float = 0.008,
    vibrato_hz: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Genera señal vocal sintética con formantes aproximados (tracto vocal simple) y ruido."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    if vibrato_hz > 0.0:
        f_inst = f0_hz + vibrato_hz * np.sin(2.0 * np.pi * 4.5 * t)
        phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)
    else:
        phase = 2.0 * np.pi * f0_hz * t

    sig = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase + 0.3)
        + 0.20 * np.sin(3.0 * phase + 0.6)
        + 0.14 * np.sin(4.0 * phase + 0.9)
        + 0.10 * np.sin(5.0 * phase)
    )
    # Envolvente suave para evitar clicks en transiciones
    fade = min(int(0.025 * sr), n // 6)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade)
        sig[:fade] *= ramp
        sig[-fade:] *= ramp[::-1]

    sig = amplitude * (sig / max(1e-9, np.max(np.abs(sig))))
    sig += rng.normal(0.0, noise_level, size=n)
    return np.clip(sig, -0.95, 0.95)


def generate_demo_interview(data_dir: str | Path) -> dict[str, Any]:
    """Crea entrevista sintética de 24 s demostrando inicio alterado, calma >=4s, pregunta previa, alerta y ave exterior."""
    out = Path(data_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    wav_path = out / "demo_entrevista_pericial.wav"
    turns_path = out / "demo_turns_verbal.json"

    sr = 16000
    parts = [
        # 0.0 - 4.0 s: Inicio alterado del Sujeto de Interés (demuestra no asumir neutralidad inicial)
        _synth_voice_segment(sr, 4.0, f0_hz=176.0, amplitude=0.38, vibrato_hz=7.0, noise_level=0.015, seed=1),
        # 4.0 - 10.0 s: Tramo en estado calmado (6 s >= 4 s para línea base robusta)
        _synth_voice_segment(sr, 6.0, f0_hz=124.0, amplitude=0.22, vibrato_hz=0.5, noise_level=0.005, seed=2),
        # 10.0 - 13.8 s: Entrevistador formula pregunta clave (no debe incluirse en línea base del SDI)
        _synth_voice_segment(sr, 3.8, f0_hz=110.0, amplitude=0.24, vibrato_hz=0.0, noise_level=0.006, seed=3),
        # 13.8 - 14.4 s: Latencia de respuesta (600 ms de silencio antes de responder)
        np.zeros(int(round(0.6 * sr)), dtype=np.float64),
        # 14.4 - 20.0 s: Respuesta alterada del Sujeto de Interés (F0 + energía altas + vibrato)
        _synth_voice_segment(sr, 5.6, f0_hz=188.0, amplitude=0.48, vibrato_hz=9.0, noise_level=0.022, seed=4),
        # 20.0 - 24.0 s: Cierre sereno + tono ambiental externo suave al final (19.0..20.5 aprox)
        _synth_voice_segment(sr, 4.0, f0_hz=126.0, amplitude=0.21, vibrato_hz=0.4, noise_level=0.005, seed=5),
    ]
    y = np.concatenate(parts)
    # Insertar breve sonido ambiental agudo (simula canto de ave externa ~3.2 kHz en 19.0–19.6 s)
    s_bird = int(19.0 * sr)
    e_bird = int(19.6 * sr)
    t_b = np.arange(e_bird - s_bird) / float(sr)
    y[s_bird:e_bird] = np.clip(y[s_bird:e_bird] + 0.04 * np.sin(2.0 * np.pi * 3200.0 * t_b), -0.95, 0.95)

    sf.write(str(wav_path), y, sr, subtype="PCM_16")
    wav_sha = sha256_file(wav_path)

    turns_payload = {
        "schema_version": VERBAL_SCHEMA_VERSION,
        "recording_id": "demo_entrevista_pericial",
        "source_sha256": wav_sha,
        "time_origin": "decoded_audio_zero",
        "subject_ids": ["SDI_01"],
        "turns": [
            {
                "turn_id": "T001",
                "speaker_id": "SDI_01",
                "speaker_role": "subject_of_interest",
                "turn_type": "statement",
                "start_ms": 0,
                "end_ms": 4000,
                "overlap": False,
                "text": "Mire, yo venía recién llegando muy alterado por lo que pasó afuera.",
                "word_count": 12,
                "disfluencies": [],
            },
            {
                "turn_id": "T002",
                "speaker_id": "SDI_01",
                "speaker_role": "subject_of_interest",
                "turn_type": "statement",
                "start_ms": 4000,
                "end_ms": 10000,
                "overlap": False,
                "text": "Trabajo hace ocho años en ese mismo horario, vivo a dos cuadras y suelo caminar tranquilo.",
                "word_count": 16,
                "disfluencies": [],
            },
            {
                "turn_id": "T003",
                "speaker_id": "ENT_01",
                "speaker_role": "interviewer",
                "turn_type": "question",
                "start_ms": 10000,
                "end_ms": 13800,
                "overlap": False,
                "text": "¿Dónde estuvo usted esa noche entre las diez y las once?",
                "word_count": 11,
                "disfluencies": [],
            },
            {
                "turn_id": "T004",
                "speaker_id": "SDI_01",
                "speaker_role": "subject_of_interest",
                "turn_type": "answer",
                "parent_question_id": "T003",
                "start_ms": 14400,
                "end_ms": 20000,
                "overlap": False,
                "text": "Eh... bueno, esa noche me quedé solo revisando unas llaves antes de salir.",
                "word_count": 13,
                "disfluencies": [{"type": "filled_pause", "text": "Eh..."}],
            },
            {
                "turn_id": "T005",
                "speaker_id": "SDI_01",
                "speaker_role": "subject_of_interest",
                "turn_type": "statement",
                "start_ms": 20000,
                "end_ms": 24000,
                "overlap": False,
                "text": "Después volví directo a mi casa sin hablar con nadie más.",
                "word_count": 11,
                "disfluencies": [],
            },
        ],
    }
    write_json_strict(turns_path, turns_payload)
    return {
        "wav_path": str(wav_path),
        "turns_path": str(turns_path),
        "wav_sha256": wav_sha,
        "duration_ms": int(round(len(y) / float(sr) * 1000.0)),
    }
