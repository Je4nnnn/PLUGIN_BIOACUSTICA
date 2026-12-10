"""Punto de entrada CLI para GUI + Servidor HTTP local, modo solo servidor, demo y análisis."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import DEFAULT_HOST, DEFAULT_PORT, PLUGIN_NAME, __version__
from .demo_data import generate_demo_interview
from .embox_adapter import export_analysis_bundle
from .models import dumps_strict
from .server import BioacousticHTTPServer
from .store import BioacousticSessionStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bioacoustic-plugin",
        description=f"{PLUGIN_NAME} v{__version__} — Plugin Bioacústico Especializado para EMBox v3",
    )
    sub = parser.add_subparsers(dest="command")

    p_gui = sub.add_parser("gui", help="Abre el Viewer Especializado con servidor HTTP local integrado")
    p_gui.add_argument("--host", default=DEFAULT_HOST)
    p_gui.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_gui.add_argument("--no-server", action="store_true", help="Desactiva el servidor HTTP embebido")
    p_gui.add_argument("--demo", action="store_true", help="Carga automáticamente la entrevista demo")

    p_srv = sub.add_parser("server", help="Ejecuta solo el servidor HTTP local (127.0.0.1:8765) para Joaquín")
    p_srv.add_argument("--host", default=DEFAULT_HOST)
    p_srv.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_srv.add_argument("--preload-demo", action="store_true", help="Precarga el audio y turnos demo al iniciar")

    p_demo = sub.add_parser("demo", help="Genera el audio y turns_verbal.json demostrativos en ./data")
    p_demo.add_argument("--dir", default=None, help="Directorio destino")

    p_an = sub.add_parser("analyze", help="Ejecuta calibración + análisis por línea de comandos y exporta JSON/EMBox")
    p_an.add_argument("--audio", required=True)
    p_an.add_argument("--baseline-start-ms", type=int, required=True)
    p_an.add_argument("--baseline-end-ms", type=int, required=True)
    p_an.add_argument("--turns", default=None)
    p_an.add_argument("--subject", default=None)
    p_an.add_argument("--sensitivity", default="media", choices=("baja", "media", "alta"))
    p_an.add_argument("--origin", default="original", choices=("original", "eq_derived"))
    p_an.add_argument("--out", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    plugin_root = Path(__file__).resolve().parent.parent

    if args.command in (None, "gui"):
        from .gui import launch_gui

        return launch_gui(
            host=getattr(args, "host", DEFAULT_HOST),
            port=getattr(args, "port", DEFAULT_PORT),
            enable_server=not getattr(args, "no_server", False),
            autoload_demo=getattr(args, "demo", False),
        )

    if args.command == "server":
        store = BioacousticSessionStore(state_dir=plugin_root / "salidas")
        if args.preload_demo:
            demo = generate_demo_interview(plugin_root / "data")
            store.ensure_audio_loaded(demo["wav_path"], recording_id="demo_entrevista_pericial")
            store.load_turns(demo["turns_path"])
        srv = BioacousticHTTPServer(store, host=args.host, port=args.port, export_root=plugin_root / "salidas")
        srv.serve_forever()
        return 0

    if args.command == "demo":
        out = Path(args.dir) if args.dir else (plugin_root / "data")
        info = generate_demo_interview(out)
        print(dumps_strict(info, indent=2))
        return 0

    if args.command == "analyze":
        store = BioacousticSessionStore()
        store.ensure_audio_loaded(args.audio, audio_origin=args.origin)
        if args.turns:
            store.load_turns(args.turns)
        store.calibrate_baseline(
            ranges_ms=[{"start_ms": args.baseline_start_ms, "end_ms": args.baseline_end_ms}],
            subject_id=args.subject,
        )
        rep = store.run_analysis(sensitivity=args.sensitivity, subject_id=args.subject)
        exp = export_analysis_bundle(
            rep,
            args.out,
            baselines_history=store.get_baselines(),
            history_log=store.get_history(),
        )
        print(dumps_strict(exp, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
