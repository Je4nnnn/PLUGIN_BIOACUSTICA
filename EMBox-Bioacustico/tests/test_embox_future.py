"""Pruebas de validación de restricciones periciales e interoperabilidad futura EMBox."""

from __future__ import annotations

import json
import pytest

from embox_bioacustico.demo_data import generate_demo_interview
from embox_bioacustico.models import BioacousticError
from embox_bioacustico.store import BioacousticSessionStore


def test_rejects_interviewer_in_calm_baseline_and_adjustment(tmp_path) -> None:
    demo = generate_demo_interview(tmp_path / "data")
    store = BioacousticSessionStore(tmp_path / "sesion")
    store.load_audio_file(demo["wav_path"])
    store.load_turns(demo["turns_path"], subject_id="SDI_01")

    # Intentar incluir el turno T003 (10–13.8 s, entrevistador) en la línea base calmada del SDI debe fallar
    with pytest.raises(BioacousticError) as exc_info:
        store.create_or_update_baseline({"ranges_ms": [{"start_ms": 9500, "end_ms": 13800}]})
    assert exc_info.value.error_code == "NON_TARGET_SPEAKER"


def test_embox_v05_exact_ms_and_sha256_integrity(tmp_path) -> None:
    from embox_bioacustico.embox_adapter import export_analysis_bundle
    from embox_bioacustico.models import sha256_file

    demo = generate_demo_interview(tmp_path / "data")
    store = BioacousticSessionStore(tmp_path / "sesion")
    store.load_audio_file(demo["wav_path"])
    store.load_turns(demo["turns_path"], subject_id="SDI_01")
    store.create_or_update_baseline({"ranges_ms": [{"start_ms": 4000, "end_ms": 10000}]})
    an = store.run_full_analysis({"sensitivity": "media"})

    exp = export_analysis_bundle(an, tmp_path / "exp", export_embox_v05=True)
    pj = json.loads((tmp_path / "exp" / "embox_v05_proyecto" / "project.json").read_text(encoding="utf-8"))
    prov = json.loads((tmp_path / "exp" / "embox_v05_proyecto" / "procedencia_embox.json").read_text(encoding="utf-8"))

    assert prov["source_sha256"] == demo["wav_sha256"]
    assert sha256_file(prov["copied_wav"]) == demo["wav_sha256"]
    assert len(pj["tags"]) == exp["embox_tags_count"]
    for tag, cand in zip(pj["tags"], an["alerts"]):
        assert abs(tag["initTimeInMS"] - cand["initTimeInMS"]) <= 1
        assert abs(tag["lengthInMS"] - cand["lengthInMS"]) <= 1
