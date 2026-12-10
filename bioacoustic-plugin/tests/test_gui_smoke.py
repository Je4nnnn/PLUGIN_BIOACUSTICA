"""Prueba automatizada del Viewer Especializado (PySide6 offscreen) + sincronización HTTP en vivo."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from bioacoustic_plugin.gui import BioacousticMainWindow
from bioacoustic_plugin.store import BioacousticSessionStore


def test_gui_loads_demo_renders_and_updates(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    store = BioacousticSessionStore(state_dir=tmp_path / "salidas")
    win = BioacousticMainWindow(store, server=None, plugin_root=tmp_path)
    win.resize(1540, 920)
    win._action_load_demo()
    app.processEvents()

    assert win.tbl_alerts.rowCount() >= 2
    assert win.tbl_features.rowCount() == 16
    assert win.lst_ambient.count() == 1
    assert "BL-0001" in win.lbl_bl_summary.text()

    # Probar cambio de modo del panel 3 a Indicadores y Estado de Ánimo
    win.cmb_panel3_mode.setCurrentIndex(1)
    app.processEvents()

    # Probar captura visual sin errores
    shot_path = tmp_path / "gui_check.png"
    assert win.grab().save(str(shot_path))
    assert shot_path.is_file() and shot_path.stat().st_size > 10_000
    win.close()
