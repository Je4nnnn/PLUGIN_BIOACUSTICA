"""Pruebas unitarias del motor bioacústico: exactitud, calidad, calma, indicadores y trazabilidad."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bioacoustic_plugin.demo_data import generate_demo_interview
from bioacoustic_plugin.embox_adapter import export_analysis_bundle
from bioacoustic_plugin.engine import extract_segment, load_audio
from bioacoustic_plugin.models import AnalysisConfig, BioacousticError, dumps_strict
from bioacoustic_plugin.store import BioacousticSessionStore


def _pure_tone_wav(path: Path, freq_hz: float, amp: float = 0.2, dur_sec: float = 6.0, sr: int = 16000) -> Path:
    t = np.arange(int(dur_sec * sr), dtype=np.float64) / sr
    y = amp * np.sin(2.0 * np.pi * freq_hz * t)
    sf.write(str(path), y, sr, subtype="PCM_16")
    return path


def test_acoustic_accuracy_f0_and_rms_dbfs(tmp_path: Path) -> None:
    for freq in (120.0, 180.0, 260.0):
        wav = _pure_tone_wav(tmp_path / f"tone_{int(freq)}.wav", freq_hz=freq, amp=0.25, dur_sec=3.0)
        y, sr, _ = load_audio(wav)
        seg = extract_segment(y, sr, AnalysisConfig())
        m = seg["measures"]
        assert seg["quality"]["eligible"] is True
        assert seg["quality"]["level"] == "ALTA"
        # Criterio Tabla 4: error relativo F0 <= 1 %
        assert m["f0_median_hz"] is not None
        assert abs(m["f0_median_hz"] - freq) / freq <= 0.01
        # Criterio Tabla 4: error absoluto rms_dbfs <= 0.5 dB (RMS seno = amp / sqrt(2))
        expected_db = 20.0 * np.log10(0.25 / np.sqrt(2.0))
        assert m["rms_dbfs"] is not None
        assert abs(m["rms_dbfs"] - expected_db) <= 0.5
        # CPPS y HNR calculados y finitos
        assert m["hnr_db"] is not None
        assert m["cpp_db"] is not None


def test_silence_and_clipping_never_produce_fake_zero_or_nan(tmp_path: Path) -> None:
    sr = 16000
    # Silencio puro -> F0 debe ser None con motivo explícito, nunca 0.0
    sil_wav = tmp_path / "silence.wav"
    sf.write(str(sil_wav), np.zeros(sr * 3, dtype=np.float64), sr, subtype="PCM_16")
    y_sil, _, _ = load_audio(sil_wav)
    seg_sil = extract_segment(y_sil, sr, AnalysisConfig())
    assert seg_sil["quality"]["eligible"] is False
    assert seg_sil["quality"]["level"] == "INSUFICIENTE"
    assert seg_sil["measures"]["f0_median_hz"] is None
    assert "f0_median_hz" in seg_sil["invalid_reasons"]
    # Serialización estricta prohibiendo NaN/Infinity
    json.loads(dumps_strict(seg_sil))

    # Señal saturada (clipping) -> rechazada como elegible
    clip_wav = tmp_path / "clipped.wav"
    t = np.arange(sr * 3) / sr
    y_clip = np.clip(5.0 * np.sin(2.0 * np.pi * 160.0 * t), -1.0, 1.0)
    sf.write(str(clip_wav), y_clip, sr, subtype="PCM_16")
    y_c, _, _ = load_audio(clip_wav)
    seg_clip = extract_segment(y_c, sr, AnalysisConfig())
    assert seg_clip["quality"]["eligible"] is False
    assert any("CLIPPING" in w for w in seg_clip["quality"]["warnings"])


def test_stereo_channel_isolation_and_eq_derived_flag(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(sr * 3) / sr
    ch0 = 0.2 * np.sin(2.0 * np.pi * 150.0 * t)
    ch1 = 0.2 * np.sin(2.0 * np.pi * 240.0 * t)
    stereo = np.column_stack([ch0, ch1])
    wav = tmp_path / "stereo.wav"
    sf.write(str(wav), stereo, sr, subtype="PCM_16")

    y0, _, meta0 = load_audio(wav, channel=0, audio_origin="original")
    y1, _, meta1 = load_audio(wav, channel=1, audio_origin="eq_derived", parent_sha256="abc123")
    s0 = extract_segment(y0, sr, AnalysisConfig(), audio_origin=meta0["audio_origin"])
    s1 = extract_segment(y1, sr, AnalysisConfig(), audio_origin=meta1["audio_origin"])
    assert abs(s0["measures"]["f0_median_hz"] - 150.0) < 2.0
    assert abs(s1["measures"]["f0_median_hz"] - 240.0) < 2.5
    assert s0["quality"]["level"] == "ALTA"
    assert s1["quality"]["level"] == "MEDIA"  # eq_derived degrada a MEDIA con advertencia explícita


def test_demo_end_to_end_calm_assistant_versioned_adjust_and_embox_export(tmp_path: Path) -> None:
    demo = generate_demo_interview(tmp_path / "data")
    store = BioacousticSessionStore(state_dir=tmp_path / "state")
    store.ensure_audio_loaded(demo["wav_path"], recording_id="demo_test")
    store.load_turns(demo["turns_path"])

    # 1. El asistente de calma debe preferir T04 (14.4–21.4 s) por sobre el inicio alterado T02 (4.8–10.2 s)
    cands = store.suggest_calm_baseline(subject_id="P")
    assert len(cands) >= 1
    best = cands[0]
    assert 14000 <= best["start_ms"] <= 18000, f"Se esperaba tramo calmado T04, llegó {best}"

    # 2. Rechazo si duración < 4000 ms
    with pytest.raises(BioacousticError) as exc_short:
        store.calibrate_baseline(ranges_ms=[{"initTimeInMS": 14400, "lengthInMS": 2500}], subject_id="P")
    assert exc_short.value.error_code == "INSUFFICIENT_DURATION"

    # 3. Rechazo si el rango pertenece al entrevistador (T01)
    with pytest.raises(BioacousticError) as exc_wrong_spk:
        store.calibrate_baseline(
            ranges_ms=[{"initTimeInMS": 800, "lengthInMS": 3400}, {"initTimeInMS": 14400, "lengthInMS": 4000}],
            subject_id="P",
        )
    assert exc_wrong_spk.value.error_code == "NOT_SUBJECT_OF_INTEREST"

    # 4. Calibración v1 (1 rango) y v2 (2 rangos) sin sobrescribir
    bl1 = store.calibrate_baseline(ranges_ms=[{"initTimeInMS": 14400, "lengthInMS": 7000}], subject_id="P")
    assert bl1["baseline_version"] == 1
    assert bl1["speaker_verified"] is True
    assert bl1["quality"] == "ALTA"

    bl2 = store.calibrate_baseline(
        ranges_ms=[{"initTimeInMS": 14400, "lengthInMS": 2500}, {"initTimeInMS": 17400, "lengthInMS": 3500}],
        subject_id="P",
    )
    assert bl2["baseline_version"] == 2
    assert bl2["previous_baseline_version"] == 1
    assert len(store.get_baselines()) == 2

    # 5. Análisis completo -> debe detectar alertas en T02 y T06 con pregunta previa T01 / T05
    rep = store.run_analysis(baseline_id=bl1["baseline_id"], sensitivity="media", subject_id="P")
    assert len(rep["alerts"]) >= 2
    t06_alerts = [a for a in rep["alerts"] if a["start_ms"] >= 25000]
    assert len(t06_alerts) >= 1
    a6 = t06_alerts[0]
    assert a6["previous_context"] is not None
    assert a6["previous_context"]["turn_id"] == "T05"
    assert a6["turn_metrics"]["response_latency_ms"] == 700
    assert a6["indicators"]["convergence_families"] >= 2
    assert a6["indicators"]["arousal_z"] is not None

    # 6. Trazabilidad versionada al ajustar intervalo (sin sobrescribir v1)
    adj = store.adjust_segment(
        candidate_id=a6["candidate_id"],
        new_interval_ms={"initTimeInMS": a6["initTimeInMS"], "lengthInMS": a6["lengthInMS"] + 1000},
        new_state="pin",
        author="Perito Test",
        reason="Ampliación +1000 ms para validar cierre y pausa",
    )
    assert adj["current_version"] == 2
    assert adj["state"] == "pin"
    assert len(adj["revision_history"]) == 2
    assert adj["revision_history"][0]["version"] == 1
    assert adj["revision_history"][1]["delta_from_prev"]["length_ms"] == 1000

    # 7. Evento ambiental exterior
    amb = store.add_ambient_event(
        interval_ms={"initTimeInMS": 33000, "lengthInMS": 1800},
        label="Canto de ave en fondo exterior",
        source="original",
        author="Perito Test",
    )
    assert amb["event_id"] == "AMB-0001"

    # 8. Exportación JSON + CSV + EMBox v3 + EMBox v0.5
    exp = export_analysis_bundle(
        store.get_latest_analysis(include_heavy=True),
        tmp_path / "export",
        ambient_events=store.get_ambient_events(),
        baselines_history=store.get_baselines(),
        history_log=store.get_history(),
    )
    assert Path(exp["report_path"]).is_file()
    assert Path(exp["csv_path"]).is_file()
    assert Path(exp["embox_v3_path"]).is_file()
    assert exp["embox_v05_exported"] is True
    proj = json.loads(Path(exp["embox_project_path"]).read_text(encoding="utf-8"))
    assert len(proj["tags"]) >= 1
    assert proj["tags"][0]["lengthInMS"] > 0
