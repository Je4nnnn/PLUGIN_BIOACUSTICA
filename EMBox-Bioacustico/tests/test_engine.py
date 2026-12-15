"""Pruebas unitarias y de rigor científico del motor EMBox-Bioacústico."""

from __future__ import annotations

import json
import numpy as np
import soundfile as sf

from embox_bioacustico.demo_data import generate_demo_interview
from embox_bioacustico.embox_adapter import export_analysis_bundle
from embox_bioacustico.engine import FEATURE_SPECS, extract_segment, load_audio
from embox_bioacustico.models import AnalysisConfig, dumps_strict
from embox_bioacustico.store import BioacousticSessionStore


def _harmonic_tone(sr: int, duration_sec: float, f0_hz: float, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float64) / float(sr)
    sig = (
        0.55 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.28 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
        + 0.17 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t)
    )
    sig = amp * (sig / np.max(np.abs(sig)))
    return sig


def test_acoustic_accuracy_f0_and_rms_dbfs(tmp_path) -> None:
    sr = 16000
    y = _harmonic_tone(sr, 2.5, f0_hz=220.0, amp=0.35)
    wav_path = tmp_path / "tone_220.wav"
    sf.write(str(wav_path), y, sr, subtype="PCM_16")

    dec, dec_sr, meta = load_audio(wav_path)
    assert dec_sr == sr
    assert meta["audio_origin"] == "original"

    cfg = AnalysisConfig()
    seg = extract_segment(dec, dec_sr, cfg)
    f0 = seg["measures"]["f0_median_hz"]
    assert f0 is not None
    assert abs(f0 - 220.0) / 220.0 <= 0.01  # Error F0 <= 1% (Tabla 4)

    expected_rms_db = 20.0 * np.log10(np.sqrt(np.mean(dec * dec)))
    assert abs(seg["measures"]["rms_dbfs"] - expected_rms_db) <= 0.5  # Error rms_dbfs <= 0.5 dB
    assert seg["measures"]["cpp_db"] is not None
    assert seg["measures"]["f1_median_hz"] is not None
    assert seg["measures"]["f2_median_hz"] is not None
    assert set(seg["measures"].keys()) == set(FEATURE_SPECS.keys())


def test_silence_and_clipping_never_produce_fake_zero_or_nan(tmp_path) -> None:
    sr = 16000
    silence = np.zeros(int(2.0 * sr), dtype=np.float64)
    clipped = np.clip(2.5 * _harmonic_tone(sr, 2.0, 140.0, amp=0.9), -1.0, 1.0)

    cfg = AnalysisConfig()
    seg_sil = extract_segment(silence, sr, cfg)
    seg_clip = extract_segment(clipped, sr, cfg)

    assert seg_sil["quality"]["level"] == "INSUFICIENTE"
    assert seg_sil["measures"]["f0_median_hz"] is None
    assert "f0_median_hz" in seg_sil["invalid_reasons"]

    assert seg_clip["quality"]["level"] == "INSUFICIENTE"
    assert any("CLIPPING" in w for w in seg_clip["quality"]["warnings"])
    assert seg_clip["measures"]["f0_median_hz"] is None

    # Serialización estricta sin NaN
    assert "NaN" not in dumps_strict({"sil": seg_sil, "clip": seg_clip})


def test_stereo_channel_isolation_and_eq_derived_flag(tmp_path) -> None:
    sr = 16000
    ch0 = _harmonic_tone(sr, 2.0, f0_hz=125.0, amp=0.25)
    ch1 = _harmonic_tone(sr, 2.0, f0_hz=260.0, amp=0.25)
    stereo = np.column_stack([ch0, ch1])
    wav = tmp_path / "stereo.wav"
    sf.write(str(wav), stereo, sr, subtype="PCM_16")

    y0, _, m0 = load_audio(wav, channel=0, audio_origin="original")
    y1, _, m1 = load_audio(wav, channel=1, audio_origin="eq_derived", parent_sha256=m0["sha256"])

    cfg = AnalysisConfig()
    s0 = extract_segment(y0, sr, cfg, audio_origin=m0["audio_origin"])
    s1 = extract_segment(y1, sr, cfg, audio_origin=m1["audio_origin"])

    assert abs(s0["measures"]["f0_median_hz"] - 125.0) < 3.0
    assert abs(s1["measures"]["f0_median_hz"] - 260.0) < 4.0
    assert any("AUDIO_ECUALIZADO" in w for w in s1["quality"]["warnings"])


def test_no_emotion_estimator_and_end_to_end_calm_versioning_cbca_export(tmp_path) -> None:
    demo = generate_demo_interview(tmp_path / "data")
    store = BioacousticSessionStore(tmp_path / "sesion")
    store.load_audio_file(demo["wav_path"], audio_origin="original", project_id="Test_EMBox")
    store.load_turns(demo["turns_path"], subject_id="SDI_01")

    # El asistente sugiere tramos calmados evitando el inicio alterado (0-4s) y entrevistador (10-13.8s)
    cands = store.suggest_calm(candidate_sec=4.0)
    assert cands

    # Calibración en calma válida (4-10 s)
    bl = store.create_or_update_baseline(
        {
            "ranges_ms": [{"start_ms": 4000, "end_ms": 10000}],
            "subject_id": "SDI_01",
            "confirmed_by": "Perito Test",
        }
    )
    assert bl["baseline_id"] == "BL-0001"
    assert bl["total_duration_ms"] == 6000

    # Entorno exterior + Análisis completo
    store.add_ambient_event({"start_ms": 19000, "end_ms": 19600, "label": "Canto de ave", "author": "Perito Test"})
    report = store.run_full_analysis({"sensitivity": "media"})
    assert "affective_supervised_port" not in report
    assert "supervised_port" not in dumps_strict(report)
    assert report["alerts"], "Debe detectar el tramo alterado 14.4–20 s frente a calma 4–10 s"

    t4_cands = [a for a in report["alerts"] if a["previous_context"] and a["previous_context"]["turn_id"] == "T003"]
    assert t4_cands, "Debe existir al menos un candidato vinculado a la pregunta previa T003"
    first_cand = t4_cands[0]
    assert "supervised_port" not in first_cand["indicators"]

    # Ajuste versionado inmutable (simula 5–10 s -> 5–11 s dentro del turno T004: 14.4–19 s -> 14.4–20 s)
    adj1 = store.adjust_candidate(
        {
            "candidate_id": first_cand["candidate_id"],
            "start_ms": 14400,
            "end_ms": 18500,
            "new_state": "segmento",
            "author": "Perito Test",
            "reason": "Primer ajuste de borde",
        }
    )
    adj2 = store.adjust_candidate(
        {
            "candidate_id": first_cand["candidate_id"],
            "start_ms": 14400,
            "end_ms": 19500,
            "new_state": "pin",
            "author": "Perito Test",
            "reason": "Segundo ajuste conservando historial completo",
        }
    )
    assert adj1["revision_version"] == 2
    assert adj2["revision_version"] == 3
    assert len(adj2["revision_history"]) == 3
    assert adj2["revision_history"][-1]["delta_from_prev"]["length_ms"] == 1000

    # Guía humana SCAnS + CBCA (Anexo A)
    checked = store.update_human_checklist(
        first_cand["candidate_id"],
        ["SCAnS-C1", "CBCA-02"],
        "Anotación humana en transcripción vinculada",
        "Perito Test",
    )
    assert checked["human_checklist"]["checked_codes"] == ["CBCA-02", "SCAnS-C1"]

    # Exportación contrato futuro EMBox + EMBOX_LOCAL
    an_latest = store.latest_analysis()
    exp = export_analysis_bundle(
        an_latest,
        tmp_path / "export",
        ambient_events=store.ambient_events,
        baselines_history=store.baselines,
        history_log=store.history_log,
    )
    future = json.loads((tmp_path / "export" / "embox_future_contract.json").read_text(encoding="utf-8"))
    assert future["schema_version"] == "embox-future-plugin-contract/1.0"
    assert future["time_origin"] == "decoded_audio_zero"
    assert len(future["ambient_events"]) == 1
    assert exp["embox_v05_exported"] is True
    assert exp["embox_tags_count"] >= 1
