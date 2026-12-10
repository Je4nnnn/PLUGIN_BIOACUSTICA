"""Viewer Especializado (PySide6 + Matplotlib) integrado en vivo con el servidor HTTP local."""

from __future__ import annotations

import os
import sys
import tempfile
import webbrowser
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.widgets import SpanSelector

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import DEFAULT_HOST, DEFAULT_PORT, PLUGIN_NAME, __version__
from .demo_data import generate_demo_interview
from .embox_adapter import export_analysis_bundle
from .engine import FEATURE_SPECS
from .models import BioacousticError, STATE_TO_HEX
from .server import BioacousticHTTPServer
from .store import BioacousticSessionStore

try:
    import winsound
except ImportError:
    winsound = None  # type: ignore[assignment]


DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0b1220;
    color: #e2e8f0;
    font-family: "Segoe UI", system-ui, sans-serif;
    font-size: 12px;
}
QFrame#TopBar {
    background-color: #111c2e;
    border-bottom: 1px solid #24344d;
}
QGroupBox {
    background-color: #111c2e;
    border: 1px solid #24344d;
    border-radius: 10px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #38bdf8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QPushButton {
    background-color: #1e293b;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 6px 11px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #27364e;
    border-color: #475569;
}
QPushButton:pressed {
    background-color: #0f172a;
}
QPushButton#PrimaryBtn {
    background-color: #0284c7;
    border-color: #0369a1;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369a1;
}
QPushButton#CalmBtn {
    background-color: #059669;
    border-color: #047857;
    color: #ffffff;
}
QPushButton#CalmBtn:hover {
    background-color: #047857;
}
QPushButton#WarnBtn {
    background-color: #d97706;
    border-color: #b45309;
    color: #ffffff;
}
QPushButton#WarnBtn:hover {
    background-color: #b45309;
}
QPushButton#ServerPill {
    background-color: rgba(16, 185, 129, 0.16);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.45);
    border-radius: 14px;
    padding: 4px 12px;
    font-size: 11px;
}
QPushButton#ServerPill:hover {
    background-color: rgba(16, 185, 129, 0.28);
}
QLineEdit, QSpinBox, QComboBox, QTextEdit {
    background-color: #09101d;
    color: #f8fafc;
    border: 1px solid #2b3c57;
    border-radius: 6px;
    padding: 5px 8px;
}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus, QTextEdit:focus {
    border-color: #38bdf8;
}
QTableWidget, QListWidget {
    background-color: #09101d;
    alternate-background-color: #0f1a2d;
    border: 1px solid #24344d;
    border-radius: 8px;
    gridline-color: #1e2d44;
    selection-background-color: #1d4ed8;
    selection-color: #ffffff;
}
QHeaderView::section {
    background-color: #152238;
    color: #cbd5e1;
    padding: 6px;
    border: none;
    border-bottom: 1px solid #24344d;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid #24344d;
    border-radius: 8px;
    background-color: #111c2e;
    top: -1px;
}
QTabBar::tab {
    background-color: #0f172a;
    color: #94a3b8;
    border: 1px solid #24344d;
    padding: 7px 12px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 3px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #17253d;
    color: #38bdf8;
    border-bottom-color: #17253d;
}
QScrollArea {
    border: none;
    background: transparent;
}
QFrame#MetricCard {
    background-color: #0d1729;
    border: 1px solid #24344d;
    border-radius: 8px;
    padding: 8px;
}
QFrame#ContextCard {
    background-color: #131f37;
    border-left: 4px solid #6366f1;
    border-top: 1px solid #24344d;
    border-right: 1px solid #24344d;
    border-bottom: 1px solid #24344d;
    border-radius: 7px;
    padding: 8px;
}
QStatusBar {
    background-color: #111c2e;
    border-top: 1px solid #24344d;
    color: #94a3b8;
}
"""


class _StoreSignalBridge(QObject):
    event_received = Signal(str, dict)


class _AudioSlicePlayer:
    """Reproductor local sin dependencias pesadas usando WAV temporal y winsound en Windows."""

    def __init__(self) -> None:
        self._tmp_path: Path | None = None

    def play_slice(self, y: np.ndarray, sr: int, start_ms: int, end_ms: int) -> None:
        self.stop()
        if winsound is None:
            return
        i0 = max(0, int(round(start_ms / 1000.0 * sr)))
        i1 = min(len(y), int(round(end_ms / 1000.0 * sr)))
        if i1 <= i0:
            return
        seg = np.clip(y[i0:i1], -1.0, 1.0)
        fd, name = tempfile.mkstemp(prefix="bioacoustic_play_", suffix=".wav")
        os.close(fd)
        self._tmp_path = Path(name)
        sf.write(str(self._tmp_path), seg, sr, subtype="PCM_16")
        winsound.PlaySound(str(self._tmp_path), winsound.SND_FILENAME | winsound.SND_ASYNC)

    def stop(self) -> None:
        if winsound is not None:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        if self._tmp_path and self._tmp_path.exists():
            try:
                self._tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._tmp_path = None


class BioacousticMainWindow(QMainWindow):
    """Interfaz principal del Viewer Especializado de bioacoustic-plugin."""

    def __init__(
        self,
        store: BioacousticSessionStore,
        server: BioacousticHTTPServer | None = None,
        *,
        plugin_root: Path | None = None,
    ) -> None:
        super().__init__()
        self.store = store
        self.server = server
        self.plugin_root = plugin_root or Path(__file__).resolve().parent.parent
        self.player = _AudioSlicePlayer()

        self._baseline_draft_ranges: list[dict[str, int]] = []
        self._selected_candidate_id: str | None = None
        self._active_span_ms: tuple[int, int] = (0, 4000)
        self._span_selector: SpanSelector | None = None

        self._bridge = _StoreSignalBridge()
        self._bridge.event_received.connect(self._on_store_event_qt)
        self.store.add_listener(lambda ev, payload: self._bridge.event_received.emit(ev, payload))

        self.setWindowTitle(f"EMBox · Bioacústica Especializada (v{__version__})")
        self.resize(1540, 920)
        self.setStyleSheet(DARK_QSS)

        self._build_ui()
        self._refresh_all()

    # ------------------------------------------------------------------
    # Construcción de la Interfaz
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        root_lay = QVBoxLayout(central)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        root_lay.addWidget(self._build_top_bar())

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(5)
        left_w = self._build_left_panel()
        left_w.setMinimumWidth(315)
        left_w.setMaximumWidth(410)
        center_w = self._build_center_panel()
        center_w.setMinimumWidth(560)
        right_w = self._build_right_panel()
        right_w.setMinimumWidth(405)
        splitter.addWidget(left_w)
        splitter.addWidget(center_w)
        splitter.addWidget(right_w)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([335, 770, 435])

        root_lay.addWidget(splitter, 1)
        self.setCentralWidget(central)

        status = QStatusBar()
        self.setStatusBar(status)
        self.footer_note = QLabel(
            "Rigor pericial: herramienta de apoyo bioacústico trazable (SCAnS / EMBox). "
            "No constituye detector automático de engaño ni diagnóstico emocional."
        )
        self.footer_note.setStyleSheet("color: #64748b; font-size: 11px; padding-right: 10px;")
        status.addPermanentWidget(self.footer_note)
        status.showMessage("Listo. Cargue un audio o pulse «Cargar Demo Completa» para explorar el flujo.")

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        t1 = QLabel("EMBox · Bioacústica Especializada")
        t1.setFont(QFont("Segoe UI", 13, QFont.Bold))
        t1.setStyleSheet("color: #f8fafc; background: transparent;")
        t2 = QLabel("Viewer Especializado · 5 Familias · 4 Indicadores · Calibración Calmada · Trazabilidad Versionada")
        t2.setStyleSheet("color: #94a3b8; font-size: 11px; background: transparent;")
        title_col.addWidget(t1)
        title_col.addWidget(t2)
        lay.addLayout(title_col)

        lay.addStretch(1)

        self.btn_load_audio = QPushButton("Cargar Audio…")
        self.btn_load_audio.setObjectName("PrimaryBtn")
        self.btn_load_audio.clicked.connect(self._action_load_audio)

        self.btn_load_turns = QPushButton("Turnos Matías (.json/.csv)…")
        self.btn_load_turns.clicked.connect(self._action_load_turns)

        self.btn_demo = QPushButton("Cargar Demo Completa")
        self.btn_demo.setObjectName("CalmBtn")
        self.btn_demo.clicked.connect(self._action_load_demo)

        self.btn_export = QPushButton("Exportar JSON / EMBox")
        self.btn_export.clicked.connect(self._action_export)

        srv_txt = f"● API EMBox v3: {self.server.root_url}" if self.server else "○ Servidor HTTP inactivo"
        self.btn_server_pill = QPushButton(srv_txt)
        self.btn_server_pill.setObjectName("ServerPill")
        self.btn_server_pill.setToolTip("Abrir consola interactiva HTTP GET/POST para pruebas de Joaquín")
        self.btn_server_pill.clicked.connect(self._action_open_api_console)

        for w in (self.btn_load_audio, self.btn_load_turns, self.btn_demo, self.btn_export, self.btn_server_pill):
            lay.addWidget(w)

        return bar

    def _build_left_panel(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(10, 6, 6, 10)
        lay.setSpacing(8)

        # --- Paso 1: Audio y Procedencia ---
        gb_src = QGroupBox("1. Audio, Procedencia y Sujeto")
        fl_src = QFormLayout(gb_src)
        fl_src.setSpacing(6)

        self.lbl_audio_name = QLabel("Sin audio cargado")
        self.lbl_audio_name.setWordWrap(True)
        self.lbl_audio_name.setStyleSheet("font-weight: 600; color: #f8fafc;")

        self.lbl_audio_meta = QLabel("Duración: — · SR: — · SHA-256: —")
        self.lbl_audio_meta.setWordWrap(True)
        self.lbl_audio_meta.setStyleSheet("color: #94a3b8; font-size: 11px;")

        self.cmb_origin = QComboBox()
        self.cmb_origin.addItems(["original", "eq_derived"])
        self.cmb_origin.setToolTip("Distinción obligatoria entre audio original intacto y derivado ecualizado (Matías)")

        self.cmb_subject = QComboBox()
        self.cmb_subject.setEditable(True)
        self.cmb_subject.addItem("P")
        self.cmb_subject.setToolTip("Hablante identificado como sujeto de interés")

        self.lbl_turns_status = QLabel("Turnos Matías: no cargados (modo monohablante)")
        self.lbl_turns_status.setWordWrap(True)
        self.lbl_turns_status.setStyleSheet("color: #94a3b8; font-size: 11px;")

        fl_src.addRow("Archivo:", self.lbl_audio_name)
        fl_src.addRow("Detalle:", self.lbl_audio_meta)
        fl_src.addRow("Origen:", self.cmb_origin)
        fl_src.addRow("Sujeto interés:", self.cmb_subject)
        fl_src.addRow("Turnos:", self.lbl_turns_status)
        lay.addWidget(gb_src)

        # --- Paso 2: Calibración en Estado Calmado ---
        gb_bl = QGroupBox("2. Línea Base en Estado Calmado (≥ 4 s)")
        bl_lay = QVBoxLayout(gb_bl)
        bl_lay.setSpacing(6)

        btn_suggest = QPushButton("Asistente: Buscar tramos calmados")
        btn_suggest.clicked.connect(self._action_suggest_calm)
        bl_lay.addWidget(btn_suggest)

        self.lst_calm_suggestions = QListWidget()
        self.lst_calm_suggestions.setMaximumHeight(98)
        self.lst_calm_suggestions.itemDoubleClicked.connect(self._action_use_suggested_calm)
        bl_lay.addWidget(self.lst_calm_suggestions)

        row_rng = QHBoxLayout()
        self.spn_bl_start = QSpinBox()
        self.spn_bl_start.setRange(0, 36_000_000)
        self.spn_bl_start.setSuffix(" ms")
        self.spn_bl_start.setValue(14400)

        self.spn_bl_end = QSpinBox()
        self.spn_bl_end.setRange(0, 36_000_000)
        self.spn_bl_end.setSuffix(" ms")
        self.spn_bl_end.setValue(21400)

        row_rng.addWidget(QLabel("Ini:"))
        row_rng.addWidget(self.spn_bl_start)
        row_rng.addWidget(QLabel("Fin:"))
        row_rng.addWidget(self.spn_bl_end)
        bl_lay.addLayout(row_rng)

        row_bl_btns = QHBoxLayout()
        btn_add_rng = QPushButton("+ Agregar rango")
        btn_add_rng.clicked.connect(self._action_add_baseline_range)
        btn_clr_rng = QPushButton("Limpiar")
        btn_clr_rng.clicked.connect(self._action_clear_baseline_ranges)
        row_bl_btns.addWidget(btn_add_rng)
        row_bl_btns.addWidget(btn_clr_rng)
        bl_lay.addLayout(row_bl_btns)

        self.lst_bl_ranges = QListWidget()
        self.lst_bl_ranges.setMaximumHeight(68)
        bl_lay.addWidget(self.lst_bl_ranges)

        self.btn_calibrate = QPushButton("Calibrar Línea Base Calmada")
        self.btn_calibrate.setObjectName("CalmBtn")
        self.btn_calibrate.clicked.connect(self._action_calibrate_baseline)
        bl_lay.addWidget(self.btn_calibrate)

        self.lbl_bl_summary = QLabel("Sin línea base calibrada todavía.")
        self.lbl_bl_summary.setWordWrap(True)
        self.lbl_bl_summary.setStyleSheet(
            "background-color: #09101d; border: 1px solid #1e3a5f; border-radius: 6px; padding: 7px; color: #cbd5e1; font-size: 11px;"
        )
        bl_lay.addWidget(self.lbl_bl_summary)
        lay.addWidget(gb_bl)

        # --- Paso 3: Análisis Bioacústico ---
        gb_an = QGroupBox("3. Ejecutar Análisis Bioacústico")
        an_lay = QVBoxLayout(gb_an)
        an_lay.setSpacing(6)

        row_sens = QHBoxLayout()
        row_sens.addWidget(QLabel("Sensibilidad:"))
        self.cmb_sensitivity = QComboBox()
        self.cmb_sensitivity.addItems(["baja", "media", "alta"])
        self.cmb_sensitivity.setCurrentText("media")
        row_sens.addWidget(self.cmb_sensitivity, 1)
        an_lay.addLayout(row_sens)

        self.chk_preserve_pitch = QCheckBox("Preservar preferencia de análisis de tono (F0)")
        self.chk_preserve_pitch.setChecked(True)
        an_lay.addWidget(self.chk_preserve_pitch)

        self.btn_analyze = QPushButton("Ejecutar Análisis (5 Familias + 4 Indicadores)")
        self.btn_analyze.setObjectName("PrimaryBtn")
        self.btn_analyze.clicked.connect(self._action_run_analysis)
        an_lay.addWidget(self.btn_analyze)
        lay.addWidget(gb_an)

        # --- Entorno Acústico Exterior (Maher, 2018) ---
        gb_amb = QGroupBox("Entorno Acústico Exterior (Audio Original)")
        amb_lay = QVBoxLayout(gb_amb)
        amb_lay.setSpacing(6)

        row_amb = QHBoxLayout()
        self.spn_amb_start = QSpinBox()
        self.spn_amb_start.setRange(0, 36_000_000)
        self.spn_amb_start.setSuffix(" ms")
        self.spn_amb_start.setValue(33000)
        self.spn_amb_end = QSpinBox()
        self.spn_amb_end.setRange(0, 36_000_000)
        self.spn_amb_end.setSuffix(" ms")
        self.spn_amb_end.setValue(34800)
        row_amb.addWidget(self.spn_amb_start)
        row_amb.addWidget(self.spn_amb_end)
        amb_lay.addLayout(row_amb)

        self.edt_amb_label = QLineEdit()
        self.edt_amb_label.setPlaceholderText("Ej: Canto de ave / sirena / eco de sala…")
        amb_lay.addWidget(self.edt_amb_label)

        btn_add_amb = QPushButton("Registrar Evento Ambiental")
        btn_add_amb.clicked.connect(self._action_add_ambient)
        amb_lay.addWidget(btn_add_amb)

        self.lst_ambient = QListWidget()
        self.lst_ambient.setMaximumHeight(82)
        amb_lay.addWidget(self.lst_ambient)
        lay.addWidget(gb_amb)

        lay.addStretch(1)
        scroll.setWidget(container)
        return scroll

    def _build_center_panel(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(6, 8, 6, 8)
        lay.setSpacing(8)

        # Barra de reproducción y selección interactiva (2 filas limpias para laptops)
        ctrl_frame = QFrame()
        ctrl_frame.setObjectName("MetricCard")
        ctrl_v = QVBoxLayout(ctrl_frame)
        ctrl_v.setContentsMargins(10, 7, 10, 7)
        ctrl_v.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(7)
        self.btn_play_sel = QPushButton("▶ Escuchar selección")
        self.btn_play_sel.setObjectName("PrimaryBtn")
        self.btn_play_sel.clicked.connect(self._action_play_selection)

        self.btn_play_ctx = QPushButton("▶ Con pregunta previa")
        self.btn_play_ctx.clicked.connect(self._action_play_with_context)

        self.btn_stop = QPushButton("■ Detener")
        self.btn_stop.clicked.connect(self.player.stop)

        self.lbl_selection = QLabel("Selección: arrastre sobre la onda")
        self.lbl_selection.setStyleSheet("color: #38bdf8; font-weight: 600; padding: 0 6px;")

        for w in (self.btn_play_sel, self.btn_play_ctx, self.btn_stop, self.lbl_selection):
            row1.addWidget(w)
        row1.addStretch(1)

        row2 = QHBoxLayout()
        row2.setSpacing(7)
        self.btn_sel_to_bl = QPushButton("Usar selección p/ Línea Base")
        self.btn_sel_to_bl.clicked.connect(self._action_copy_span_to_baseline)

        self.btn_sel_to_manual = QPushButton("+ Crear Segmento Manual")
        self.btn_sel_to_manual.clicked.connect(self._action_create_manual_segment)

        lbl_p3 = QLabel("Panel inferior:")
        lbl_p3.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.cmb_panel3_mode = QComboBox()
        self.cmb_panel3_mode.addItems(["Espectrograma (0–5 kHz)", "Indicadores y Estado de Ánimo"])
        self.cmb_panel3_mode.currentIndexChanged.connect(lambda _: self._redraw_plots())

        row2.addWidget(self.btn_sel_to_bl)
        row2.addWidget(self.btn_sel_to_manual)
        row2.addStretch(1)
        row2.addWidget(lbl_p3)
        row2.addWidget(self.cmb_panel3_mode)

        ctrl_v.addLayout(row1)
        ctrl_v.addLayout(row2)
        lay.addWidget(ctrl_frame)

        # Figura Matplotlib de 3 paneles sincronizados
        self.figure = Figure(figsize=(9, 6.8), dpi=100, facecolor="#0b1220")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setStyleSheet("background-color: #111c2e; color: #e2e8f0; border: 1px solid #24344d; border-radius: 6px;")

        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)

        # Leyenda visual compacta
        legend = QLabel(
            "  ■ Verde: Línea base calmada   ■ Amarillo: Alerta automática   ■ Naranja: Segmento en revisión   "
            "■ Rojo: PIN confirmado   ■ Cian: Entorno exterior   ■ Índigo: Turno entrevistador"
        )
        legend.setStyleSheet("color: #94a3b8; font-size: 11px; padding: 2px 4px;")
        lay.addWidget(legend)

        return panel

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(6, 8, 10, 8)
        lay.setSpacing(8)

        # Cabecera y filtro de Alertas / Segmentos / PINs
        top_row = QHBoxLayout()
        lbl_h = QLabel("Candidatos, Segmentos y PINs")
        lbl_h.setFont(QFont("Segoe UI", 11, QFont.Bold))
        lbl_h.setStyleSheet("color: #f8fafc;")
        self.cmb_state_filter = QComboBox()
        self.cmb_state_filter.addItems(["Todos", "alerta", "segmento", "pin", "descartado"])
        self.cmb_state_filter.currentTextChanged.connect(lambda _: self._refresh_alerts_table())
        top_row.addWidget(lbl_h)
        top_row.addStretch(1)
        top_row.addWidget(QLabel("Filtro:"))
        top_row.addWidget(self.cmb_state_filter)
        lay.addLayout(top_row)

        self.tbl_alerts = QTableWidget(0, 6)
        self.tbl_alerts.setHorizontalHeaderLabels(["ID", "Estado", "Intervalo (ms)", "Fam.", "Calidad", "Ver."])
        self.tbl_alerts.setAlternatingRowColors(True)
        self.tbl_alerts.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_alerts.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl_alerts.verticalHeader().setVisible(False)
        self.tbl_alerts.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl_alerts.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tbl_alerts.setMaximumHeight(195)
        self.tbl_alerts.itemSelectionChanged.connect(self._on_alert_selected)
        lay.addWidget(self.tbl_alerts)

        # Pestañas del Inspector Forense
        self.tabs = QTabWidget()

        # --- Tab 1: Resumen, Pregunta Previa y 4 Indicadores ---
        tab_summary = QWidget()
        ts_lay = QVBoxLayout(tab_summary)
        ts_lay.setSpacing(8)

        self.ctx_card = QFrame()
        self.ctx_card.setObjectName("ContextCard")
        ctx_lay = QVBoxLayout(self.ctx_card)
        ctx_lay.setSpacing(4)
        self.lbl_prev_q_title = QLabel("Contexto / Pregunta Previa")
        self.lbl_prev_q_title.setStyleSheet("color: #a5b4fc; font-weight: 700; font-size: 11px;")
        self.lbl_prev_q_body = QLabel("Seleccione una alerta o segmento para inspeccionar la pregunta precedente.")
        self.lbl_prev_q_body.setWordWrap(True)
        self.lbl_turn_reply = QLabel("")
        self.lbl_turn_reply.setWordWrap(True)
        self.lbl_turn_reply.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.lbl_verbal_metrics = QLabel("")
        self.lbl_verbal_metrics.setWordWrap(True)
        self.lbl_verbal_metrics.setStyleSheet("color: #38bdf8; font-size: 11px; font-weight: 600;")
        ctx_lay.addWidget(self.lbl_prev_q_title)
        ctx_lay.addWidget(self.lbl_prev_q_body)
        ctx_lay.addWidget(self.lbl_turn_reply)
        ctx_lay.addWidget(self.lbl_verbal_metrics)
        ts_lay.addWidget(self.ctx_card)

        # Grid 2x2 para los 4 Indicadores Compuestos
        grid_ind = QGridLayout()
        grid_ind.setSpacing(6)
        self.card_conv = self._make_indicator_card("1. Convergencia Multivariada", "—")
        self.card_arousal = self._make_indicator_card("2. Índices Exploratorios", "—")
        self.card_quality = self._make_indicator_card("3. Confiabilidad / Calidad", "—")
        self.card_port = self._make_indicator_card("4. Puerto Supervisado (Opcional)", "Inactivo · Sin corpus")
        grid_ind.addWidget(self.card_conv[0], 0, 0)
        grid_ind.addWidget(self.card_arousal[0], 0, 1)
        grid_ind.addWidget(self.card_quality[0], 1, 0)
        grid_ind.addWidget(self.card_port[0], 1, 1)
        ts_lay.addLayout(grid_ind)

        self.lbl_popover_preview = QLabel("Resumen Popover EMBox v3: —")
        self.lbl_popover_preview.setWordWrap(True)
        self.lbl_popover_preview.setStyleSheet(
            "background-color: #09101d; border: 1px solid #24344d; border-radius: 7px; padding: 8px; color: #fde68a; font-size: 11px;"
        )
        ts_lay.addWidget(self.lbl_popover_preview)
        ts_lay.addStretch(1)
        self.tabs.addTab(tab_summary, "Resumen")

        # --- Tab 2: Desglose de las 5 Familias ---
        tab_fam = QWidget()
        tf_lay = QVBoxLayout(tab_fam)
        self.tbl_features = QTableWidget(0, 5)
        self.tbl_features.setHorizontalHeaderLabels(["Familia", "Parámetro", "Observado", "Base", "Nota / Motivo null"])
        self.tbl_features.setAlternatingRowColors(True)
        self.tbl_features.verticalHeader().setVisible(False)
        self.tbl_features.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl_features.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        tf_lay.addWidget(self.tbl_features)
        self.tabs.addTab(tab_fam, "5 Familias")

        # --- Tab 3: Revisión Humana y Ajuste Versionado (5-10s -> 5-11s) ---
        tab_rev = QWidget()
        tr_lay = QVBoxLayout(tab_rev)
        tr_lay.setSpacing(6)

        form_rev = QFormLayout()
        self.edt_author = QLineEdit("María González (Perito)")
        self.cmb_new_state = QComboBox()
        self.cmb_new_state.addItems(["alerta", "segmento", "pin", "descartado"])

        row_adj_ms = QHBoxLayout()
        self.spn_adj_start = QSpinBox()
        self.spn_adj_start.setRange(0, 36_000_000)
        self.spn_adj_start.setSuffix(" ms")
        self.spn_adj_end = QSpinBox()
        self.spn_adj_end.setRange(0, 36_000_000)
        self.spn_adj_end.setSuffix(" ms")
        row_adj_ms.addWidget(QLabel("Ini:"))
        row_adj_ms.addWidget(self.spn_adj_start)
        row_adj_ms.addWidget(QLabel("Fin:"))
        row_adj_ms.addWidget(self.spn_adj_end)

        self.edt_reason = QTextEdit()
        self.edt_reason.setMaximumHeight(54)
        self.edt_reason.setPlaceholderText("Justificación técnica del cambio o promoción a Segmento/PIN…")

        form_rev.addRow("Especialista:", self.edt_author)
        form_rev.addRow("Nuevo estado:", self.cmb_new_state)
        form_rev.addRow("Intervalo:", row_adj_ms)
        form_rev.addRow("Justificación:", self.edt_reason)
        tr_lay.addLayout(form_rev)

        self.btn_save_revision = QPushButton("Guardar Revisión / Nueva Versión (sin sobrescribir)")
        self.btn_save_revision.setObjectName("WarnBtn")
        self.btn_save_revision.clicked.connect(self._action_save_revision)
        tr_lay.addWidget(self.btn_save_revision)

        lbl_hist_t = QLabel("Historial inmutable de versiones del segmento (con delta exacto):")
        lbl_hist_t.setStyleSheet("color: #94a3b8; font-size: 11px; margin-top: 4px;")
        tr_lay.addWidget(lbl_hist_t)

        self.tbl_revisions = QTableWidget(0, 6)
        self.tbl_revisions.setHorizontalHeaderLabels(["Ver.", "Intervalo (ms)", "Estado", "F0 (Hz)", "RMS (dBFS)", "Δ vs previa"])
        self.tbl_revisions.setAlternatingRowColors(True)
        self.tbl_revisions.verticalHeader().setVisible(False)
        self.tbl_revisions.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl_revisions.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        tr_lay.addWidget(self.tbl_revisions, 1)

        self.tabs.addTab(tab_rev, "Versiones")

        # --- Tab 4: Historial Global EMBox (7.1) ---
        tab_log = QWidget()
        tl_lay = QVBoxLayout(tab_log)
        self.lst_history = QListWidget()
        tl_lay.addWidget(self.lst_history)
        self.tabs.addTab(tab_log, "Historial (7.1)")

        lay.addWidget(self.tabs, 1)
        return panel

    def _make_indicator_card(self, title: str, initial: str) -> tuple[QFrame, QLabel]:
        frame = QFrame()
        frame.setObjectName("MetricCard")
        v = QVBoxLayout(frame)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(3)
        lt = QLabel(title)
        lt.setStyleSheet("color: #94a3b8; font-size: 10px; font-weight: 700;")
        lv = QLabel(initial)
        lv.setWordWrap(True)
        lv.setStyleSheet("color: #f8fafc; font-size: 11px; font-weight: 600;")
        v.addWidget(lt)
        v.addWidget(lv)
        return frame, lv

    # ------------------------------------------------------------------
    # Acciones de Usuario
    # ------------------------------------------------------------------
    def _action_open_api_console(self) -> None:
        if self.server:
            webbrowser.open(self.server.root_url + "/")

    def _action_load_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar archivo de audio",
            str(self.plugin_root / "data"),
            "Audio (*.wav *.flac *.mp3 *.m4a *.ogg *.mp4);;Todos (*.*)",
        )
        if not path:
            return
        try:
            self.store.ensure_audio_loaded(path, audio_origin=self.cmb_origin.currentText())
            self.statusBar().showMessage(f"Audio cargado correctamente: {Path(path).name}")
        except BioacousticError as exc:
            QMessageBox.warning(self, "Error al cargar audio", exc.message)

    def _action_load_turns(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar turnos verbales de Matías (JSON o CSV)",
            str(self.plugin_root / "data"),
            "Turnos (*.json *.csv);;Todos (*.*)",
        )
        if not path:
            return
        try:
            self.store.load_turns(path)
            self.statusBar().showMessage(f"Turnos verbales cargados: {Path(path).name}")
        except BioacousticError as exc:
            QMessageBox.warning(self, "Error en turnos verbales", exc.message)

    def _action_load_demo(self) -> None:
        try:
            demo = generate_demo_interview(self.plugin_root / "data")
            self.store.ensure_audio_loaded(
                demo["wav_path"],
                audio_origin="original",
                project_id="Entrevistas_2026_Demo",
                recording_id="demo_entrevista_pericial",
            )
            self.store.load_turns(demo["turns_path"])
            self._action_suggest_calm()
            rec = demo["recommended_calm_range_ms"]
            self._baseline_draft_ranges = [
                {
                    "initTimeInMS": rec["initTimeInMS"],
                    "lengthInMS": rec["lengthInMS"],
                    "start_ms": rec["initTimeInMS"],
                    "end_ms": rec["initTimeInMS"] + rec["lengthInMS"],
                }
            ]
            self._refresh_baseline_draft_list()
            self.store.calibrate_baseline(
                ranges_ms=self._baseline_draft_ranges,
                subject_id="P",
                author="María González (Demo)",
                reason="Tramo calmado T04 (14.4–21.4 s) identificado tras inicio alterado",
            )
            self.store.run_analysis(sensitivity="media", subject_id="P")
            if not self.store.get_ambient_events():
                self.store.add_ambient_event(
                    interval_ms={"initTimeInMS": 33000, "lengthInMS": 1800},
                    label="Canto de ave en fondo exterior (audio original)",
                    source="original",
                    author="María González (Demo)",
                )
            self.statusBar().showMessage(
                "Demo cargada y analizada: inicio alterado (T02), línea base calmada (T04), alerta tras pregunta crítica (T06) y entorno exterior."
            )
        except Exception as exc:
            QMessageBox.critical(self, "Error al cargar demo", str(exc))

    def _action_suggest_calm(self) -> None:
        try:
            cands = self.store.suggest_calm_baseline(subject_id=self.cmb_subject.currentText().strip() or None)
            self.lst_calm_suggestions.clear()
            if not cands:
                self.lst_calm_suggestions.addItem("No se hallaron tramos estables >= 4000 ms.")
                return
            for c in cands:
                item = QListWidgetItem(
                    f"[{c['start_ms']}–{c['end_ms']} ms] · {c['reason']}"
                )
                item.setData(Qt.UserRole, c)
                self.lst_calm_suggestions.addItem(item)
            self.statusBar().showMessage(
                f"Asistente de calma: {len(cands)} tramos sugeridos (doble clic para cargar en rangos de línea base)."
            )
        except BioacousticError as exc:
            QMessageBox.warning(self, "Asistente de calma", exc.message)

    def _action_use_suggested_calm(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.UserRole)
        if not isinstance(data, dict):
            return
        self.spn_bl_start.setValue(int(data["start_ms"]))
        self.spn_bl_end.setValue(int(data["end_ms"]))
        self._baseline_draft_ranges = [
            {
                "initTimeInMS": int(data["start_ms"]),
                "lengthInMS": int(data["end_ms"]) - int(data["start_ms"]),
                "start_ms": int(data["start_ms"]),
                "end_ms": int(data["end_ms"]),
            }
        ]
        self._refresh_baseline_draft_list()

    def _action_add_baseline_range(self) -> None:
        s = self.spn_bl_start.value()
        e = self.spn_bl_end.value()
        if e <= s:
            QMessageBox.warning(self, "Rango inválido", "El tiempo final debe ser mayor al inicial.")
            return
        self._baseline_draft_ranges.append(
            {"initTimeInMS": s, "lengthInMS": e - s, "start_ms": s, "end_ms": e}
        )
        self._refresh_baseline_draft_list()

    def _action_clear_baseline_ranges(self) -> None:
        self._baseline_draft_ranges.clear()
        self._refresh_baseline_draft_list()

    def _refresh_baseline_draft_list(self) -> None:
        self.lst_bl_ranges.clear()
        total = 0
        for r in self._baseline_draft_ranges:
            total += r["lengthInMS"]
            self.lst_bl_ranges.addItem(
                f"{r['start_ms']} – {r['end_ms']} ms  ({r['lengthInMS'] / 1000.0:.2f} s)"
            )
        if self._baseline_draft_ranges:
            self.statusBar().showMessage(f"Rangos en borrador de línea base: {len(self._baseline_draft_ranges)} (total {total} ms)")

    def _action_calibrate_baseline(self) -> None:
        ranges = list(self._baseline_draft_ranges)
        if not ranges:
            s, e = self.spn_bl_start.value(), self.spn_bl_end.value()
            if e > s:
                ranges = [{"initTimeInMS": s, "lengthInMS": e - s}]
        try:
            bl = self.store.calibrate_baseline(
                ranges_ms=ranges,
                subject_id=self.cmb_subject.currentText().strip() or None,
                author=self.edt_author.text().strip() or "Especialista",
                reason="Calibración manual en estado calmado desde Viewer Especializado",
            )
            self.statusBar().showMessage(
                f"Línea base {bl['baseline_id']} (v{bl['baseline_version']}) calibrada · Calidad {bl['quality']}"
            )
        except BioacousticError as exc:
            QMessageBox.warning(self, f"Calibración rechazada ({exc.error_code})", exc.message)

    def _action_run_analysis(self) -> None:
        try:
            rep = self.store.run_analysis(
                sensitivity=self.cmb_sensitivity.currentText(),
                preserve_pitch_preference=self.chk_preserve_pitch.isChecked(),
                subject_id=self.cmb_subject.currentText().strip() or None,
            )
            self.statusBar().showMessage(
                f"Análisis {rep['analysis_id']} completado · {len(rep['alerts'])} alertas candidatas."
            )
        except BioacousticError as exc:
            QMessageBox.warning(self, f"No se pudo analizar ({exc.error_code})", exc.message)

    def _action_add_ambient(self) -> None:
        label = self.edt_amb_label.text().strip()
        if not label:
            QMessageBox.warning(self, "Etiqueta requerida", "Describa el sonido ambiental exterior observado.")
            return
        try:
            self.store.add_ambient_event(
                interval_ms={"start_ms": self.spn_amb_start.value(), "end_ms": self.spn_amb_end.value()},
                label=label,
                source="original",
                author=self.edt_author.text().strip() or "Especialista",
            )
            self.edt_amb_label.clear()
        except BioacousticError as exc:
            QMessageBox.warning(self, "Error en evento ambiental", exc.message)

    def _action_copy_span_to_baseline(self) -> None:
        s, e = self._active_span_ms
        if e <= s:
            return
        self.spn_bl_start.setValue(s)
        self.spn_bl_end.setValue(e)
        self._action_add_baseline_range()

    def _action_create_manual_segment(self) -> None:
        s, e = self._active_span_ms
        if e <= s:
            QMessageBox.information(self, "Selección", "Arrastre sobre la forma de onda para elegir un intervalo.")
            return
        try:
            seg = self.store.add_manual_segment(
                interval_ms={"start_ms": s, "end_ms": e},
                state="segmento",
                author=self.edt_author.text().strip() or "Especialista",
                reason="Segmento marcado manualmente en el Viewer Especializado",
            )
            self._selected_candidate_id = seg["candidate_id"]
            self._refresh_all()
        except BioacousticError as exc:
            QMessageBox.warning(self, "Segmento manual", exc.message)

    def _action_save_revision(self) -> None:
        if not self._selected_candidate_id:
            QMessageBox.information(self, "Seleccione un segmento", "Elija una alerta o segmento de la tabla superior.")
            return
        try:
            res = self.store.adjust_segment(
                candidate_id=self._selected_candidate_id,
                new_interval_ms={"start_ms": self.spn_adj_start.value(), "end_ms": self.spn_adj_end.value()},
                new_state=self.cmb_new_state.currentText(),
                author=self.edt_author.text().strip(),
                reason=self.edt_reason.toPlainText().strip(),
            )
            self.edt_reason.clear()
            self.statusBar().showMessage(
                f"Guardada versión v{res['current_version']} de {res['candidate_id']} ({res['state']}) sin sobrescribir previas."
            )
        except BioacousticError as exc:
            QMessageBox.warning(self, f"Error de revisión ({exc.error_code})", exc.message)

    def _action_play_selection(self) -> None:
        y, sr, _ = self.store.get_audio_buffers()
        if y is None or sr is None:
            return
        s, e = self._active_span_ms
        if e <= s:
            s, e = 0, int(round(len(y) / sr * 1000))
        self.player.play_slice(y, sr, s, e)

    def _action_play_with_context(self) -> None:
        y, sr, _ = self.store.get_audio_buffers()
        if y is None or sr is None:
            return
        cand = self._get_selected_candidate()
        if not cand:
            self._action_play_selection()
            return
        start_ms = cand["start_ms"]
        prev = cand.get("previous_context")
        if prev and prev.get("start_ms") is not None:
            start_ms = min(start_ms, int(prev["start_ms"]))
        self.player.play_slice(y, sr, start_ms, cand["end_ms"])

    def _action_export(self) -> None:
        report = self.store.get_latest_analysis(include_heavy=True)
        if report is None:
            QMessageBox.information(self, "Exportar", "Ejecute primero un análisis bioacústico.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Carpeta de destino para exportación", str(self.plugin_root / "salidas"))
        if not folder:
            return
        try:
            exp = export_analysis_bundle(
                report,
                Path(folder) / f"export_{report['analysis_id']}",
                ambient_events=self.store.get_ambient_events(),
                baselines_history=self.store.get_baselines(),
                history_log=self.store.get_history(),
                include_unconfirmed=True,
                export_embox_v05=True,
            )
            QMessageBox.information(
                self,
                "Exportación completada",
                f"Paquete guardado en:\n{exp['output_dir']}\n\n"
                f"• reporte_bioacustico.json\n"
                f"• mediciones_ventanas.csv\n"
                f"• embox_v3_timeline.json\n"
                f"• EMBox v0.5 project.json: {'Sí' if exp['embox_v05_exported'] else 'No (solo WAV)'}",
            )
        except BioacousticError as exc:
            QMessageBox.warning(self, "Error al exportar", exc.message)

    # ------------------------------------------------------------------
    # Sincronización en vivo con HTTP Server / Store
    # ------------------------------------------------------------------
    def _on_store_event_qt(self, event_type: str, payload: dict[str, Any]) -> None:
        if event_type == "viewer_open_requested":
            cid = payload.get("candidate_id")
            if cid:
                self._selected_candidate_id = str(cid)
            if payload.get("initTimeInMS") is not None and payload.get("lengthInMS") is not None:
                s = int(payload["initTimeInMS"])
                self._active_span_ms = (s, s + int(payload["lengthInMS"]))
            self.showNormal()
            self.raise_()
            self.activateWindow()
            self.statusBar().showMessage(f"Enfocado desde EMBox v3 (/viewer/open) → {cid or self._active_span_ms}")
        elif event_type == "baseline_calibrated":
            bl = payload.get("baseline", {})
            self.statusBar().showMessage(
                f"Línea base sincronizada: {bl.get('baseline_id')} v{bl.get('baseline_version')} ({bl.get('quality')})"
            )
        elif event_type == "analysis_completed":
            self.statusBar().showMessage(
                f"Análisis sincronizado: {payload.get('analysis_id')} · {payload.get('alert_count')} alertas"
            )
        elif event_type == "segment_adjusted":
            self._selected_candidate_id = payload.get("candidate_id") or self._selected_candidate_id
            self.statusBar().showMessage(
                f"Segmento {payload.get('candidate_id')} actualizado a v{payload.get('version')}"
            )
        self._refresh_all()

    def _get_selected_candidate(self) -> dict[str, Any] | None:
        if not self._selected_candidate_id:
            return None
        for a in self.store.get_alerts():
            if a["candidate_id"] == self._selected_candidate_id:
                return a
        return None

    def _refresh_all(self) -> None:
        snap = self.store.get_state_snapshot()
        audio = snap.get("audio")
        if audio:
            self.lbl_audio_name.setText(audio["filename"])
            self.lbl_audio_meta.setText(
                f"Duración: {audio['duration_ms']} ms ({audio['duration_sec']:.2f} s) · "
                f"{audio['sample_rate_hz']} Hz · {audio['audio_origin'].upper()} · "
                f"SHA-256: {audio['sha256'][:12]}…"
            )
            self.cmb_origin.setCurrentText(audio["audio_origin"])
        else:
            self.lbl_audio_name.setText("Sin audio cargado")
            self.lbl_audio_meta.setText("Duración: — · SR: — · SHA-256: —")

        if snap.get("turns_loaded"):
            speakers = snap.get("speakers", [])
            subj_list = [s["speaker_id"] for s in speakers if s["role"] == "subject_of_interest"]
            self.lbl_turns_status.setText(
                f"Cargados: {snap['turns_count']} turnos · Sujeto(s): {', '.join(subj_list) or 'sin rol'}"
            )
            if subj_list and self.cmb_subject.findText(subj_list[0]) < 0:
                self.cmb_subject.addItem(subj_list[0])
            if subj_list:
                self.cmb_subject.setCurrentText(subj_list[0])
        else:
            self.lbl_turns_status.setText("Turnos Matías: no cargados (modo monohablante)")

        bl = snap.get("latest_baseline")
        if bl:
            s = bl["baseline_summary"]
            self.lbl_bl_summary.setText(
                f"<b>{bl['baseline_id']} (v{bl['baseline_version']}) · Calidad {bl['quality']}</b><br>"
                f"Válido: {bl['total_valid_ms']} ms · Verif. hablante: {'Sí' if bl['speaker_verified'] else 'No'}<br>"
                f"F0 med: {s['f0_median_hz']} Hz (MAD {s['f0_mad_hz']}) · RMS: {s['rms_dbfs_median']} dBFS<br>"
                f"HNR: {s['hnr_median_db']} dB · CPPS: {s['cpp_median_db']} dB"
            )
        else:
            self.lbl_bl_summary.setText("Sin línea base calibrada todavía.")

        self.lst_ambient.clear()
        for ev in snap.get("ambient_events", []):
            self.lst_ambient.addItem(
                f"{ev['event_id']} [{ev['start_ms']}–{ev['end_ms']} ms] · {ev['label']}"
            )

        self.lst_history.clear()
        for entry in reversed(self.store.get_history()):
            self.lst_history.addItem(
                f"#{entry['seq']} · {entry['action']}\n   {entry.get('detail', '')} ({entry.get('timestamp', '')})"
            )

        self._refresh_alerts_table()
        self._redraw_plots()

    def _refresh_alerts_table(self) -> None:
        alerts = self.store.get_alerts()
        flt = self.cmb_state_filter.currentText()
        if flt != "Todos":
            alerts = [a for a in alerts if a["state"] == flt]

        self.tbl_alerts.blockSignals(True)
        self.tbl_alerts.setRowCount(len(alerts))
        selected_row = -1
        for r, a in enumerate(alerts):
            cid = a["candidate_id"]
            if cid == self._selected_candidate_id:
                selected_row = r
            state = a["state"]
            ind = a["indicators"]
            vals = [
                cid,
                state.upper(),
                f"{a['start_ms']} – {a['end_ms']}",
                str(ind.get("convergence_families", 0)),
                str(ind.get("quality", "—")),
                f"v{a.get('revision_version', 1)}",
            ]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if c == 1:
                    item.setForeground(QColor(STATE_TO_HEX.get(state, "#e2e8f0")))
                self.tbl_alerts.setItem(r, c, item)
        self.tbl_alerts.blockSignals(False)

        if selected_row >= 0:
            self.tbl_alerts.selectRow(selected_row)
            self._populate_candidate_inspector(alerts[selected_row])
        elif alerts:
            self._selected_candidate_id = alerts[0]["candidate_id"]
            self.tbl_alerts.selectRow(0)
            self._populate_candidate_inspector(alerts[0])
        else:
            self._populate_candidate_inspector(None)

    def _on_alert_selected(self) -> None:
        rows = self.tbl_alerts.selectionModel().selectedRows()
        if not rows:
            return
        cid = self.tbl_alerts.item(rows[0].row(), 0).text()
        self._selected_candidate_id = cid
        cand = self._get_selected_candidate()
        if cand:
            self._active_span_ms = (cand["start_ms"], cand["end_ms"])
            self.lbl_selection.setText(f"Selección: {cand['start_ms']} – {cand['end_ms']} ms ({cand['candidate_id']})")
        self._populate_candidate_inspector(cand)
        self._redraw_plots()

    def _populate_candidate_inspector(self, cand: dict[str, Any] | None) -> None:
        if not cand:
            self.lbl_prev_q_body.setText("Sin candidato seleccionado.")
            self.lbl_turn_reply.setText("")
            self.lbl_verbal_metrics.setText("")
            self.card_conv[1].setText("—")
            self.card_arousal[1].setText("—")
            self.card_quality[1].setText("—")
            self.lbl_popover_preview.setText("Resumen Popover EMBox v3: —")
            self.tbl_features.setRowCount(0)
            self.tbl_revisions.setRowCount(0)
            return

        # Contexto previo / pregunta precedente
        prev = cand.get("previous_context")
        if prev:
            self.lbl_prev_q_title.setText(
                f"Pregunta / Contexto Previo · {prev['turn_id']} ({prev['speaker_id']} · fin {prev['end_ms']} ms)"
            )
            self.lbl_prev_q_body.setText(f"«{prev.get('text') or '(sin texto)'}»")
        else:
            self.lbl_prev_q_title.setText("Pregunta / Contexto Previo")
            self.lbl_prev_q_body.setText("Sin turno previo anotado (modo monohablante o inicio de registro).")

        tm = cand.get("turn_metrics") or {}
        if tm.get("text"):
            self.lbl_turn_reply.setText(f"Respuesta ({tm.get('turn_id')}): «{tm['text']}»")
        else:
            self.lbl_turn_reply.setText("")

        vm_parts = []
        if tm.get("response_latency_ms") is not None:
            vm_parts.append(f"Latencia: {tm['response_latency_ms']} ms")
        if tm.get("speech_rate_wps") is not None:
            vm_parts.append(f"Vel.: {tm['speech_rate_wps']} pal/s")
        if tm.get("articulation_rate_sps") is not None:
            vm_parts.append(f"Artic.: {tm['articulation_rate_sps']} síl/s")
        pauses = cand.get("pauses") or {}
        vm_parts.append(f"Pausas intra: {pauses.get('pause_count', 0)} ({pauses.get('pause_total_ms', 0)} ms)")
        self.lbl_verbal_metrics.setText(" · ".join(vm_parts))

        # 4 Indicadores Compuestos
        ind = cand["indicators"]
        fams = ", ".join(ind.get("triggered_families") or []) or "ninguna"
        self.card_conv[1].setText(f"{ind.get('convergence_families', 0)} / 5 familias\n({fams})")
        self.card_arousal[1].setText(
            f"Activación Z: {self._fmt(ind.get('arousal_z'))}\n"
            f"Tensión vocal Z: {self._fmt(ind.get('vocal_tension_z'))}\n"
            f"Fluidez Z: {self._fmt(ind.get('interactional_fluency_z'))}"
        )
        self.card_quality[1].setText(
            f"Calidad: {ind.get('quality', '—')}\n"
            f"Versión: v{cand.get('revision_version', 1)} ({cand['state']})"
        )
        self.card_port[1].setText("Estado: No entrenado\n(puerto listo para corpus ES)")
        self.lbl_popover_preview.setText(f"Popover EMBox v3: {cand.get('summary_for_popover', '—')}")

        # Tabla de 5 Familias (con motivos de null explícitos)
        an = self.store.get_latest_analysis(include_heavy=False)
        base_stats = an["baseline"]["statistics"] if an and an.get("baseline") else {}
        measures = cand.get("measures") or {}
        reasons = cand.get("invalid_reasons") or {}

        self.tbl_features.setRowCount(len(FEATURE_SPECS))
        for r, (feat, (unit, fam, _desc)) in enumerate(FEATURE_SPECS.items()):
            obs = measures.get(feat)
            ref = base_stats.get(feat, {}).get("median")
            obs_txt = f"{obs} {unit}" if obs is not None else "null"
            ref_txt = f"{ref} {unit}" if ref is not None else "—"
            note_txt = reasons.get(feat, "OK") if obs is None else "Válido"
            for c, txt in enumerate((fam.upper(), feat, obs_txt, ref_txt, note_txt)):
                it = QTableWidgetItem(txt)
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                if obs is None and c in (2, 4):
                    it.setForeground(QColor("#f59e0b"))
                self.tbl_features.setItem(r, c, it)

        # Controles de revisión y tabla de historial versionado (5-10s -> 5-11s)
        self.spn_adj_start.setValue(int(cand["start_ms"]))
        self.spn_adj_end.setValue(int(cand["end_ms"]))
        self.cmb_new_state.setCurrentText(cand["state"])

        revs = cand.get("revision_history") or []
        self.tbl_revisions.setRowCount(len(revs))
        for r, rev in enumerate(revs):
            m = rev.get("metrics") or {}
            d = rev.get("delta_from_prev")
            if d:
                d_txt = (
                    f"Δdur {d.get('length_ms', 0):+d} ms · "
                    f"ΔF0 {self._fmt(d.get('f0_median_hz'), signed=True)} · "
                    f"ΔRMS {self._fmt(d.get('rms_dbfs'), signed=True)}"
                )
            else:
                d_txt = "Versión inicial"
            vals = [
                f"v{rev['version']}",
                f"{rev['start_ms']}–{rev['end_ms']}",
                rev.get("state", "alerta"),
                self._fmt(m.get("f0_median_hz")),
                self._fmt(m.get("rms_dbfs")),
                d_txt,
            ]
            for c, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.tbl_revisions.setItem(r, c, it)

    @staticmethod
    def _fmt(val: Any, *, signed: bool = False) -> str:
        if val is None:
            return "null"
        return f"{val:+.2f}" if signed else f"{val:.2f}"

    # ------------------------------------------------------------------
    # Gráficos Sincronizados Matplotlib
    # ------------------------------------------------------------------
    def _redraw_plots(self) -> None:
        self.figure.clear()
        y, sr, meta = self.store.get_audio_buffers()
        if y is None or sr is None or meta is None:
            ax = self.figure.add_subplot(111, facecolor="#09101d")
            ax.text(
                0.5,
                0.5,
                "Cargue un archivo de audio o pulse «Cargar Demo Completa»\npara iniciar el análisis bioacústico.",
                color="#94a3b8",
                ha="center",
                va="center",
                fontsize=12,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#24344d")
            self.canvas.draw_idle()
            return

        dur_s = meta["duration_ms"] / 1000.0
        ax1 = self.figure.add_subplot(311, facecolor="#09101d")
        ax2 = self.figure.add_subplot(312, sharex=ax1, facecolor="#09101d")
        ax3 = self.figure.add_subplot(313, sharex=ax1, facecolor="#09101d")

        # --- Panel 1: Forma de onda + turnos + línea base + alertas + entorno ---
        series = self.store.get_waveform_and_series()
        wf = series.get("waveform_preview")
        if wf and wf["times_ms"]:
            t_wf = np.array(wf["times_ms"]) / 1000.0
            ax1.fill_between(t_wf, wf["min"], wf["max"], color="#38bdf8", alpha=0.65, linewidth=0.5)
            ax1.axhline(0.0, color="#334155", linewidth=0.6)

        if self.store.turns_data:
            for turn in self.store.turns_data.get("turns", []):
                ts0, ts1 = turn["start_ms"] / 1000.0, turn["end_ms"] / 1000.0
                if turn["role"] == "interviewer":
                    ax1.axvspan(ts0, ts1, color="#6366f1", alpha=0.14)
                    ax1.text(ts0 + 0.08, 0.86, f"{turn['turn_id']} (E)", color="#a5b4fc", fontsize=7.5, va="top")
                else:
                    ax1.text(ts0 + 0.08, 0.86, f"{turn['turn_id']} ({turn['speaker_id']})", color="#cbd5e1", fontsize=7.5, va="top")

        for br in series.get("baseline_ranges_ms", []):
            ax1.axvspan(br["start_ms"] / 1000.0, br["end_ms"] / 1000.0, color="#10b981", alpha=0.20)
            ax2.axvspan(br["start_ms"] / 1000.0, br["end_ms"] / 1000.0, color="#10b981", alpha=0.14)

        for ev in self.store.get_ambient_events():
            ax1.axvspan(ev["start_ms"] / 1000.0, ev["end_ms"] / 1000.0, color="#06b6d4", alpha=0.25)

        for a in self.store.get_alerts():
            col = STATE_TO_HEX.get(a["state"], "#f59e0b")
            alpha = 0.36 if a["candidate_id"] == self._selected_candidate_id else 0.20
            lw = 1.6 if a["candidate_id"] == self._selected_candidate_id else 0.7
            for ax in (ax1, ax2):
                ax.axvspan(a["start_ms"] / 1000.0, a["end_ms"] / 1000.0, color=col, alpha=alpha)
                if a["candidate_id"] == self._selected_candidate_id:
                    ax.axvline(a["start_ms"] / 1000.0, color=col, linewidth=lw, linestyle="--")
                    ax.axvline(a["end_ms"] / 1000.0, color=col, linewidth=lw, linestyle="--")

        ax1.set_ylim(-1.02, 1.02)
        ax1.set_xlim(0.0, dur_s)
        ax1.set_ylabel("Amplitud", color="#94a3b8", fontsize=9)
        ax1.set_title("Forma de onda, turnos, línea base calmada y alertas bioacústicas (arrastre para seleccionar)", color="#e2e8f0", fontsize=9.5, pad=6)

        # --- Panel 2: Contorno F0 + banda de referencia individual ---
        f0c = series.get("f0_contour")
        if f0c and f0c["times_ms"]:
            t_f0 = np.array(f0c["times_ms"]) / 1000.0
            vals_f0 = np.array([np.nan if v is None else v for v in f0c["f0_hz"]], dtype=float)
            ax2.plot(t_f0, vals_f0, color="#f8fafc", linewidth=1.3, label="F0 (Hz)")

        snap = self.store.get_state_snapshot()
        bl = snap.get("latest_baseline")
        if bl and bl.get("baseline_summary", {}).get("f0_median_hz") is not None:
            med = bl["baseline_summary"]["f0_median_hz"]
            mad = max(bl["baseline_summary"].get("f0_mad_hz") or 0.0, 5.0)
            ax2.axhline(med, color="#10b981", linestyle="--", linewidth=1.1, label=f"Base F0 ({med:.1f} Hz)")
            ax2.axhspan(med - 1.4826 * mad, med + 1.4826 * mad, color="#10b981", alpha=0.14)

        ax2.set_ylabel("F0 (Hz)", color="#94a3b8", fontsize=9)
        ax2.set_title("Contorno F0 (sin interpolación sobre silencios) y banda de referencia individual", color="#e2e8f0", fontsize=9.5, pad=5)
        ax2.legend(loc="upper right", fontsize=8, facecolor="#111c2e", edgecolor="#24344d", labelcolor="#e2e8f0")

        # --- Panel 3: Espectrograma o Indicadores + Estado de Ánimo ---
        if self.cmb_panel3_mode.currentIndex() == 0:
            nfft = min(512, max(128, int(round(0.025 * sr))))
            noverlap = nfft // 2
            ax3.specgram(y, NFFT=nfft, Fs=sr, noverlap=noverlap, cmap="magma", vmin=-95, vmax=-15)
            ax3.set_ylim(0, min(5000, sr / 2))
            ax3.set_ylabel("Frec. (Hz)", color="#94a3b8", fontsize=9)
            ax3.set_title("Espectrograma (0–5 kHz, dB relativos)", color="#e2e8f0", fontsize=9.5, pad=5)
        else:
            ms_list = series.get("mood_series") or []
            if ms_list:
                tm = np.array([m["time_ms"] / 1000.0 for m in ms_list])
                ar = np.array([np.nan if m["arousal_z"] is None else m["arousal_z"] for m in ms_list])
                vt = np.array([np.nan if m["vocal_tension_z"] is None else m["vocal_tension_z"] for m in ms_list])
                tr = np.array([np.nan if m["arousal_mood_trend"] is None else m["arousal_mood_trend"] for m in ms_list])
                ax3.plot(tm, ar, color="#f59e0b", linewidth=1.2, label="Activación vocal (Z)")
                ax3.plot(tm, vt, color="#ef4444", linewidth=1.2, label="Tensión vocal (Z)")
                ax3.plot(tm, tr, color="#38bdf8", linestyle="--", linewidth=1.4, label="Tendencia sostenida (ánimo)")
                ax3.axhline(0.0, color="#475569", linewidth=0.7)
                ax3.legend(loc="upper right", fontsize=8, facecolor="#111c2e", edgecolor="#24344d", labelcolor="#e2e8f0")
            else:
                ax3.text(0.5, 0.5, "Ejecute el análisis para ver la evolución de indicadores.", color="#94a3b8", ha="center", va="center", transform=ax3.transAxes)
            ax3.set_ylabel("Desvío (Z)", color="#94a3b8", fontsize=9)
            ax3.set_title("Evolución temporal de Indicadores Compuestos (local vs. tendencia sostenida)", color="#e2e8f0", fontsize=9.5, pad=5)

        ax3.set_xlabel("Tiempo sobre audio decodificado (segundos · origen 0.000 s)", color="#94a3b8", fontsize=9)

        for ax in (ax1, ax2, ax3):
            ax.tick_params(colors="#94a3b8", labelsize=8)
            ax.grid(True, color="#1e2d44", linestyle=":", linewidth=0.6)
            for sp in ax.spines.values():
                sp.set_color("#24344d")

        self.figure.tight_layout(pad=1.2)
        self._span_selector = SpanSelector(
            ax1,
            self._on_waveform_span_selected,
            "horizontal",
            useblit=True,
            props={"alpha": 0.25, "facecolor": "#38bdf8"},
            interactive=True,
        )
        self.canvas.draw_idle()

    def _on_waveform_span_selected(self, xmin: float, xmax: float) -> None:
        s_ms = max(0, int(round(xmin * 1000.0)))
        e_ms = max(s_ms + 100, int(round(xmax * 1000.0)))
        self._active_span_ms = (s_ms, e_ms)
        self.lbl_selection.setText(f"Selección: {s_ms} – {e_ms} ms ({(e_ms - s_ms) / 1000.0:.2f} s)")
        self.spn_bl_start.setValue(s_ms)
        self.spn_bl_end.setValue(e_ms)
        self.spn_amb_start.setValue(s_ms)
        self.spn_amb_end.setValue(e_ms)

    def closeEvent(self, event: Any) -> None:
        self.player.stop()
        if self.server:
            self.server.stop()
        super().closeEvent(event)


def launch_gui(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    enable_server: bool = True,
    autoload_demo: bool = False,
) -> int:
    plugin_root = Path(__file__).resolve().parent.parent
    store = BioacousticSessionStore(state_dir=plugin_root / "salidas")
    server: BioacousticHTTPServer | None = None
    if enable_server:
        server = BioacousticHTTPServer(store, host=host, port=port, export_root=plugin_root / "salidas")
        try:
            server.start_background()
        except OSError:
            # Si el puerto ya está ocupado, intentar puerto efímero o continuar sin bloquear la GUI
            server = None

    app = QApplication.instance() or QApplication(sys.argv)
    win = BioacousticMainWindow(store, server, plugin_root=plugin_root)
    win.show()
    if autoload_demo:
        win._action_load_demo()
    return app.exec()
