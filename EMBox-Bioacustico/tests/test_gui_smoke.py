"""Prueba de humo de la interfaz PySide6 + Matplotlib de EMBox-Bioacústico."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from embox_bioacustico.gui import BioacousticViewerWindow
from embox_bioacustico.store import BioacousticSessionStore


def test_gui_standalone_loads_demo_3_cards_and_scans_cbca(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    store = BioacousticSessionStore(tmp_path / "gui_sesion")
    win = BioacousticViewerWindow(store=store, load_demo_on_start=True)

    assert win.tbl_alerts.rowCount() >= 1
    assert win.tbl_windows.rowCount() >= 10
    assert win.lst_ambient.count() == 1
    assert not hasattr(win, "card_port")

    # Probar guardado manual de checklist SCAnS/CBCA
    first_id = win.tbl_alerts.item(0, 0).text()
    win.current_candidate_id = first_id
    win._checklist_boxes["SCAnS-C1"].setChecked(True)
    win.txt_cbca_note.setText("Observación humana de prueba")
    win.on_save_human_checklist()

    snap = store.build_session_snapshot()
    cand = next(a for a in snap["alerts"] if a["candidate_id"] == first_id)
    assert "SCAnS-C1" in cand["human_checklist"]["checked_codes"]

    win.close()
    app.processEvents()
