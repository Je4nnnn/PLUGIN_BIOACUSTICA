"""Interfaz de línea de comandos (CLI) para EMBox-Bioacústico."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import PLUGIN_NAME, __version__
from .demo_data import generate_demo_interview
from .embox_adapter import export_analysis_bundle
from .gui import launch_gui
from .models import dumps_strict
from .store import BioacousticSessionStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embox-bioacustico",
        description=f"{PLUGIN_NAME} v{__version__} — Prototipo standalone con contrato de interoperabilidad futura EMBox",
    )
    sub = parser.add_subparsers(dest="command")

    p_gui = sub.add_parser("gui", help="Abre el Viewer Especializado de escritorio (PySide6 + Matplotlib)")
    p_gui.add_argument("--no-demo", action="store_true", help="Inicia vacío sin cargar entrevista demo")

    p_demo = sub.add_parser("demo", help="Ejecuta el flujo completo sobre entrevista sintética y exporta paquete EMBox futuro")
    p_demo.add_argument("--out", default="salidas/demo", help="Carpeta de salida")

    p_an = sub.add_parser("analyze", help="Analiza un audio local con rango calmado y opcionalmente turnos JSON/CSV")
    p_an.add_argument("--audio", required=True, help="Ruta de audio o video")
    p_an.add_argument("--turns", default=None, help="Ruta de turnos verbales (.json o .csv)")
    p_an.add_argument("--calm-start-ms", type=int, required=True, help="Inicio tramo calmado (ms)")
    p_an.add_argument("--calm-end-ms", type=int, required=True, help="Fin tramo calmado (ms)")
    p_an.add_argument("--sensitivity", default="media", choices=["baja", "media", "alta"])
    p_an.add_argument("--origin", default="original", choices=["original", "eq_derived"])
    p_an.add_argument("--out", default="salidas/cli", help="Carpeta de salida")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "gui"

    if cmd == "gui":
        return launch_gui(demo=not getattr(args, "no_demo", False))

    if cmd == "demo":
        base = Path(args.out).resolve()
        demo = generate_demo_interview(base / "insumos")
        store = BioacousticSessionStore(base / "sesion")
        store.load_audio_file(demo["wav_path"], audio_origin="original", project_id="Demo_EMBox_Bioacustico")
        store.load_turns(demo["turns_path"], subject_id="SDI_01")
        store.create_or_update_baseline({"ranges_ms": [{"start_ms": 4000, "end_ms": 10000}]})
        store.add_ambient_event({"start_ms": 19000, "end_ms": 19600, "label": "Canto de ave exterior", "author": "CLI Demo"})
        an = store.run_full_analysis({"sensitivity": "media"})
        exported = export_analysis_bundle(
            an,
            base / "export",
            ambient_events=store.ambient_events,
            baselines_history=store.baselines,
            history_log=store.history_log,
        )
        print(dumps_strict({"analysis_id": an["analysis_id"], "alerts": len(an["alerts"]), "exported": exported}))
        return 0

    if cmd == "analyze":
        out = Path(args.out).resolve()
        store = BioacousticSessionStore(out / "sesion")
        store.load_audio_file(args.audio, audio_origin=args.origin)
        if args.turns:
            store.load_turns(args.turns)
        store.create_or_update_baseline({"ranges_ms": [{"start_ms": args.calm_start_ms, "end_ms": args.calm_end_ms}]})
        an = store.run_full_analysis({"sensitivity": args.sensitivity})
        exported = export_analysis_bundle(
            an,
            out / "export",
            ambient_events=store.ambient_events,
            baselines_history=store.baselines,
            history_log=store.history_log,
        )
        print(dumps_strict({"analysis_id": an["analysis_id"], "alerts": len(an["alerts"]), "exported": exported}))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
