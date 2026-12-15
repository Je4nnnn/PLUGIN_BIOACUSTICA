"""Interfaz de escritorio standalone de EMBox-Bioacústico (PySide6 + Matplotlib)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.widgets import SpanSelector

from PySide6.QtCore import Qt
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

from . import PLUGIN_NAME, __version__
from .demo_data import generate_demo_interview
from .embox_adapter import export_analysis_bundle
from .engine import FEATURE_SPECS
from .models import SCANS_CBCA_GUIDE, STATE_TO_HEX, BioacousticError, dumps_strict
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
QLabel#FutureBadge {
    background-color: rgba(14, 165, 233, 0.16);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.45);
    border-radius: 13px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 600;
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
    background-color: #162338;
    color: #cbd5e1;
    padding: 6px;
    border: none;
    border-bottom: 1px solid #2b3c57;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid #24344d;
    border-radius: 8px;
    background-color: #0e1726;
}
QTabBar::tab {
    background-color: #131f33;
    color: #94a3b8;
    padding: 7px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 3px;
}
QTabBar::tab:selected {
    background-color: #1e293b;
    color: #38bdf8;
    font-weight: 600;
}
QLabel#Muted {
    color: #94a3b8;
    font-size: 11px;
}
QFrame#Card {
    background-color: #131f33;
    border: 1px solid #24344d;
    border-radius: 10px;
}
"""


def _fmt_ms(ms: int) -> str:
    sec = ms / 1000.0
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f} ({ms} ms)"


class BioacousticViewerWindow(QMainWindow):
    """Ventana principal standalone de EMBox-Bioacústico."""

    def __init__(self, store: BioacousticSessionStore | None = None, *, load_demo_on_start: bool = False) -> None:
        super().__init__()
        self.base_dir = Path(__file__).resolve().parent.parent
        self.store = store or BioacousticSessionStore(self.base_dir / "salidas")
        self.current_candidate_id: str | None = None
        self.temp_play_wav: Path | None = None
        self._calm_ranges_draft: list[dict[str, int]] = []
        self._checklist_boxes: dict[str, QCheckBox] = {}

        self.setWindowTitle(f"{PLUGIN_NAME} v{__version__} — Prototipo Bioacústico Standalone (Meta futura: EMBox)")
        self.resize(1460, 910)
        self.setStyleSheet(DARK_QSS)

        self._build_ui()

        if load_demo_on_start:
            self.load_demo_interview()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Barra superior
        topbar = QFrame()
        topbar.setObjectName("TopBar")
        tb_lay = QHBoxLayout(topbar)
        tb_lay.setContentsMargins(14, 10, 14, 10)
        tb_lay.setSpacing(10)

        title = QLabel(f"EMBox-Bioacústico v{__version__}")
        title.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        title.setStyleSheet("color: #f8fafc;")
        tb_lay.addWidget(title)

        badge = QLabel("Standalone Local · Meta futura: Integración EMBox (Contrato JSON)")
        badge.setObjectName("FutureBadge")
        tb_lay.addWidget(badge)

        tb_lay.addStretch()

        self.btn_demo = QPushButton("Cargar Entrevista Demo")
        self.btn_demo.setObjectName("PrimaryBtn")
        self.btn_demo.clicked.connect(self.load_demo_interview)
        tb_lay.addWidget(self.btn_demo)

        self.btn_load_audio = QPushButton("Cargar Audio…")
        self.btn_load_audio.clicked.connect(self.on_browse_audio)
        tb_lay.addWidget(self.btn_load_audio)

        self.btn_load_turns = QPushButton("Cargar Turnos (.json/.csv)…")
        self.btn_load_turns.clicked.connect(self.on_browse_turns)
        tb_lay.addWidget(self.btn_load_turns)

        self.btn_export = QPushButton("Exportar Paquete Futuro EMBox…")
        self.btn_export.clicked.connect(self.on_export_bundle)
        tb_lay.addWidget(self.btn_export)

        root.addWidget(topbar)

        # Divisor principal
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setContentsMargins(10, 10, 10, 6)
        root.addWidget(splitter, 1)

        # Panel izquierdo
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(410)
        left_scroll.setMaximumWidth(480)
        left_container = QWidget()
        left_lay = QVBoxLayout(left_container)
        left_lay.setContentsMargins(4, 4, 8, 4)
        left_lay.setSpacing(10)
        left_scroll.setWidget(left_container)
        splitter.addWidget(left_scroll)

        # 1. Evidencia y custodia
        grp_src = QGroupBox("1. Insumo de Audio y Custodia")
        form_src = QFormLayout(grp_src)
        self.lbl_audio_name = QLabel("Sin audio cargado")
        self.lbl_audio_name.setWordWrap(True)
        self.lbl_audio_hash = QLabel("SHA-256: —")
        self.lbl_audio_hash.setObjectName("Muted")
        self.cmb_channel = QComboBox()
        self.cmb_channel.addItem("Canal 0 (izq / mono)", 0)
        self.cmb_origin = QComboBox()
        self.cmb_origin.addItem("original (audio íntegro)", "original")
        self.cmb_origin.addItem("eq_derived (acondicionado/derivado)", "eq_derived")
        self.cmb_origin.currentIndexChanged.connect(self.on_origin_changed)

        self.lbl_turns_status = QLabel("Turnos verbales: no cargados (modo monohablante)")
        self.lbl_turns_status.setObjectName("Muted")
        self.lbl_turns_status.setWordWrap(True)
        self.cmb_subject = QComboBox()
        self.cmb_subject.currentTextChanged.connect(self.on_subject_changed)

        form_src.addRow("Archivo:", self.lbl_audio_name)
        form_src.addRow("Integridad:", self.lbl_audio_hash)
        form_src.addRow("Canal:", self.cmb_channel)
        form_src.addRow("Origen:", self.cmb_origin)
        form_src.addRow("Turnos:", self.lbl_turns_status)
        form_src.addRow("Sujeto análisis:", self.cmb_subject)
        left_lay.addWidget(grp_src)

        # 2. Calibración en estado calmado
        grp_bl = QGroupBox("2. Calibración en Estado Calmado (>= 4000 ms)")
        bl_lay = QVBoxLayout(grp_bl)
        lbl_bl_hint = QLabel("No asume neutralidad inicial: confirme al menos 4 s tranquilos del sujeto de interés.")
        lbl_bl_hint.setObjectName("Muted")
        lbl_bl_hint.setWordWrap(True)
        bl_lay.addWidget(lbl_bl_hint)

        btn_row_bl = QHBoxLayout()
        self.btn_suggest_calm = QPushButton("Sugerir tramos calmados")
        self.btn_suggest_calm.clicked.connect(self.on_suggest_calm)
        btn_row_bl.addWidget(self.btn_suggest_calm)

        self.btn_add_span_to_calm = QPushButton("Añadir selección gráfica")
        self.btn_add_span_to_calm.clicked.connect(self.on_add_span_to_calm)
        btn_row_bl.addWidget(self.btn_add_span_to_calm)
        bl_lay.addLayout(btn_row_bl)

        row_bl_rng = QHBoxLayout()
        self.spn_bl_start = QSpinBox()
        self.spn_bl_start.setRange(0, 3_600_000)
        self.spn_bl_start.setSuffix(" ms")
        self.spn_bl_start.setSingleStep(500)
        self.spn_bl_end = QSpinBox()
        self.spn_bl_end.setRange(0, 3_600_000)
        self.spn_bl_end.setSuffix(" ms")
        self.spn_bl_end.setSingleStep(500)
        self.spn_bl_end.setValue(6000)
        self.btn_add_manual_bl = QPushButton("+ Rango")
        self.btn_add_manual_bl.clicked.connect(self.on_add_manual_bl)
        row_bl_rng.addWidget(self.spn_bl_start)
        row_bl_rng.addWidget(self.spn_bl_end)
        row_bl_rng.addWidget(self.btn_add_manual_bl)
        bl_lay.addLayout(row_bl_rng)

        self.lst_calm_ranges = QListWidget()
        self.lst_calm_ranges.setMaximumHeight(82)
        bl_lay.addWidget(self.lst_calm_ranges)

        row_bl_confirm = QHBoxLayout()
        self.btn_clear_calm = QPushButton("Limpiar")
        self.btn_clear_calm.clicked.connect(self.on_clear_calm)
        self.btn_confirm_calm = QPushButton("Confirmar Línea Base Calmada")
        self.btn_confirm_calm.setObjectName("CalmBtn")
        self.btn_confirm_calm.clicked.connect(self.on_confirm_calm)
        row_bl_confirm.addWidget(self.btn_clear_calm)
        row_bl_confirm.addWidget(self.btn_confirm_calm, 1)
        bl_lay.addLayout(row_bl_confirm)

        self.lbl_bl_summary = QLabel("Línea base: pendiente de calibración")
        self.lbl_bl_summary.setWordWrap(True)
        self.lbl_bl_summary.setStyleSheet("color: #34d399; font-weight: 600;")
        bl_lay.addWidget(self.lbl_bl_summary)
        left_lay.addWidget(grp_bl)

        # 3. Ejecución
        grp_run = QGroupBox("3. Análisis Bioacústico y Preferencias")
        run_lay = QFormLayout(grp_run)
        self.cmb_sensitivity = QComboBox()
        self.cmb_sensitivity.addItems(["baja", "media", "alta"])
        self.cmb_sensitivity.setCurrentText("media")
        self.chk_preserve_pitch = QCheckBox("Conservar tono natural / audio íntegro")
        self.chk_preserve_pitch.setChecked(True)
        self.btn_analyze = QPushButton("Analizar Sujeto de Interés")
        self.btn_analyze.setObjectName("PrimaryBtn")
        self.btn_analyze.clicked.connect(self.on_run_analysis)
        run_lay.addRow("Sensibilidad:", self.cmb_sensitivity)
        run_lay.addRow(self.chk_preserve_pitch)
        run_lay.addRow(self.btn_analyze)
        left_lay.addWidget(grp_run)

        # 4. Entorno exterior
        grp_amb = QGroupBox("4. Entorno Acústico Exterior (Maher, 2018)")
        amb_lay = QVBoxLayout(grp_amb)
        amb_hint = QLabel("Registra sonidos externos relevantes (ej. canto de ave) sin alterar el audio original.")
        amb_hint.setObjectName("Muted")
        amb_hint.setWordWrap(True)
        amb_lay.addWidget(amb_hint)

        row_amb = QHBoxLayout()
        self.txt_amb_label = QLineEdit()
        self.txt_amb_label.setPlaceholderText("Ej: Canto de ave exterior (queltehue / zorzal)")
        self.btn_add_amb = QPushButton("Anotar tramo")
        self.btn_add_amb.setObjectName("WarnBtn")
        self.btn_add_amb.clicked.connect(self.on_add_ambient)
        row_amb.addWidget(self.txt_amb_label, 1)
        row_amb.addWidget(self.btn_add_amb)
        amb_lay.addLayout(row_amb)

        self.lst_ambient = QListWidget()
        self.lst_ambient.setMaximumHeight(78)
        amb_lay.addWidget(self.lst_ambient)
        left_lay.addWidget(grp_amb)

        left_lay.addStretch()

        # Panel derecho
        right_splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(right_splitter)
        splitter.setStretchFactor(1, 1)

        # Superior: Gráficos
        plot_frame = QFrame()
        plot_lay = QVBoxLayout(plot_frame)
        plot_lay.setContentsMargins(6, 4, 6, 4)
        self.fig = Figure(figsize=(9, 4.4), dpi=100, facecolor="#0b1220")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, plot_frame)
        self.toolbar.setStyleSheet("background-color: #111c2e; color: #e2e8f0;")
        plot_lay.addWidget(self.toolbar)
        plot_lay.addWidget(self.canvas, 1)

        self.ax_wave = self.fig.add_subplot(3, 1, 1, facecolor="#09101d")
        self.ax_f0 = self.fig.add_subplot(3, 1, 2, sharex=self.ax_wave, facecolor="#09101d")
        self.ax_mood = self.fig.add_subplot(3, 1, 3, sharex=self.ax_wave, facecolor="#09101d")
        self.fig.subplots_adjust(hspace=0.35, left=0.07, right=0.98, top=0.95, bottom=0.11)
        self.span_selector = SpanSelector(
            self.ax_wave,
            self._on_span_selected,
            "horizontal",
            useblit=True,
            props={"alpha": 0.25, "facecolor": "#38bdf8"},
            interactive=True,
        )
        right_splitter.addWidget(plot_frame)

        # Inferior: Pestañas
        self.tabs = QTabWidget()
        right_splitter.addWidget(self.tabs)
        right_splitter.setStretchFactor(0, 5)
        right_splitter.setStretchFactor(1, 5)

        # Tab 1: Revisión Pericial
        tab_rev = QWidget()
        rev_lay = QHBoxLayout(tab_rev)
        rev_lay.setContentsMargins(8, 8, 8, 8)
        rev_lay.setSpacing(10)

        self.tbl_alerts = QTableWidget(0, 6)
        self.tbl_alerts.setHorizontalHeaderLabels(["ID", "Estado", "Intervalo", "Resumen bioacústico", "Calidad", "Ver."])
        self.tbl_alerts.setAlternatingRowColors(True)
        self.tbl_alerts.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_alerts.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tbl_alerts.itemSelectionChanged.connect(self.on_alert_selected)
        rev_lay.addWidget(self.tbl_alerts, 5)

        insp_scroll = QScrollArea()
        insp_scroll.setWidgetResizable(True)
        insp_w = QWidget()
        insp_lay = QVBoxLayout(insp_w)
        insp_lay.setSpacing(8)
        insp_scroll.setWidget(insp_w)
        rev_lay.addWidget(insp_scroll, 6)

        # Tarjetas de los 3 Indicadores Explicables (sin estimador emocional)
        cards_lay = QGridLayout()
        self.card_conv = self._make_indicator_card("1. Convergencia Multivariada", "—")
        self.card_dim = self._make_indicator_card("2. Índices Exploratorios", "—")
        self.card_qual = self._make_indicator_card("3. Confiabilidad y Calidad", "—")
        cards_lay.addWidget(self.card_conv[0], 0, 0)
        cards_lay.addWidget(self.card_dim[0], 0, 1)
        cards_lay.addWidget(self.card_qual[0], 0, 2)
        insp_lay.addLayout(cards_lay)

        self.lbl_prev_ctx = QLabel("Pregunta / contexto previo: seleccione un candidato")
        self.lbl_prev_ctx.setWordWrap(True)
        self.lbl_prev_ctx.setStyleSheet("background-color: #131f33; border: 1px solid #2b3c57; border-radius: 8px; padding: 8px;")
        insp_lay.addWidget(self.lbl_prev_ctx)

        play_row = QHBoxLayout()
        self.btn_play_seg = QPushButton("Reproducir segmento")
        self.btn_play_seg.clicked.connect(self.on_play_segment)
        play_row.addWidget(self.btn_play_seg)
        self.lbl_sel_range = QLabel("Selección gráfica: —")
        self.lbl_sel_range.setObjectName("Muted")
        play_row.addWidget(self.lbl_sel_range, 1)
        insp_lay.addLayout(play_row)

        grp_adj = QGroupBox("Ajuste Versionado (ej. 5–10 s -> 5–11 s) y Promoción a PIN")
        adj_form = QGridLayout(grp_adj)
        self.spn_adj_start = QSpinBox()
        self.spn_adj_start.setRange(0, 3_600_000)
        self.spn_adj_start.setSuffix(" ms")
        self.spn_adj_end = QSpinBox()
        self.spn_adj_end.setRange(0, 3_600_000)
        self.spn_adj_end.setSuffix(" ms")
        self.cmb_adj_state = QComboBox()
        self.cmb_adj_state.addItems(["alerta", "segmento", "pin", "descartado"])
        self.txt_author = QLineEdit("Perito Responsable")
        self.txt_reason = QLineEdit("Ajuste manual de bordes con revisión de pregunta previa")
        self.btn_apply_adj = QPushButton("Guardar Nueva Versión (Sin Sobrescribir)")
        self.btn_apply_adj.setObjectName("PrimaryBtn")
        self.btn_apply_adj.clicked.connect(self.on_apply_adjustment)

        adj_form.addWidget(QLabel("Inicio:"), 0, 0)
        adj_form.addWidget(self.spn_adj_start, 0, 1)
        adj_form.addWidget(QLabel("Fin:"), 0, 2)
        adj_form.addWidget(self.spn_adj_end, 0, 3)
        adj_form.addWidget(QLabel("Estado:"), 1, 0)
        adj_form.addWidget(self.cmb_adj_state, 1, 1)
        adj_form.addWidget(QLabel("Autor:"), 1, 2)
        adj_form.addWidget(self.txt_author, 1, 3)
        adj_form.addWidget(QLabel("Motivo:"), 2, 0)
        adj_form.addWidget(self.txt_reason, 2, 1, 1, 3)
        adj_form.addWidget(self.btn_apply_adj, 3, 0, 1, 4)
        insp_lay.addWidget(grp_adj)

        self.txt_detail = QTextEdit()
        self.txt_detail.setReadOnly(True)
        self.txt_detail.setMinimumHeight(140)
        insp_lay.addWidget(self.txt_detail)

        self.tabs.addTab(tab_rev, "Revisión Bioacústica y Trazabilidad")

        # Tab 2: Guía Humana SCAnS + Aldert Vrij CBCA (Anexo A)
        tab_cbca = QWidget()
        cbca_lay = QVBoxLayout(tab_cbca)
        cbca_lay.setContentsMargins(10, 10, 10, 10)
        lbl_cbca_warn = QLabel(
            "Guía de Revisión Humana (Anexo A del Informe 2): los criterios de Lenguaje SCAnS y CBCA de Aldert Vrij "
            "NO son automáticos ni constituyen detección de mentira; se registran manualmente por el especialista."
        )
        lbl_cbca_warn.setWordWrap(True)
        lbl_cbca_warn.setStyleSheet("color: #fbbf24; font-weight: 600;")
        cbca_lay.addWidget(lbl_cbca_warn)

        for item in SCANS_CBCA_GUIDE:
            chk = QCheckBox(f"[{item['code']}] {item['label']} — {item['description']}")
            self._checklist_boxes[item["code"]] = chk
            cbca_lay.addWidget(chk)

        self.txt_cbca_note = QLineEdit()
        self.txt_cbca_note.setPlaceholderText("Observación pericial humana sobre coherencia, detalles o contexto del relato...")
        cbca_lay.addWidget(self.txt_cbca_note)

        self.btn_save_cbca = QPushButton("Guardar Apreciación Humana en el Candidato Seleccionado")
        self.btn_save_cbca.setObjectName("PrimaryBtn")
        self.btn_save_cbca.clicked.connect(self.on_save_human_checklist)
        cbca_lay.addWidget(self.btn_save_cbca)
        cbca_lay.addStretch()
        self.tabs.addTab(tab_cbca, "Guía Humana SCAnS + CBCA (Anexo A)")

        # Tab 3: Historial
        tab_hist = QWidget()
        h_lay = QVBoxLayout(tab_hist)
        self.lst_history = QListWidget()
        h_lay.addWidget(self.lst_history)
        self.tabs.addTab(tab_hist, "Historial de Auditoría")

        # Tab 4: Contrato Futuro EMBox
        tab_fut = QWidget()
        fut_lay = QVBoxLayout(tab_fut)
        fut_lbl = QLabel(
            "Meta futura: interoperabilidad desacoplada hacia EMBox mediante contrato JSON estándar en milisegundos "
            "(eventos onPlay/onStop/onSeek/onResize/onAnalyze/onPromotePIN) y compatibilidad verificable con EMBOX_LOCAL v0.5."
        )
        fut_lbl.setWordWrap(True)
        fut_lbl.setStyleSheet("color: #7dd3fc; font-weight: 600;")
        fut_lay.addWidget(fut_lbl)
        self.txt_future_json = QTextEdit()
        self.txt_future_json.setReadOnly(True)
        self.txt_future_json.setFont(QFont("Consolas", 10))
        fut_lay.addWidget(self.txt_future_json)
        self.tabs.addTab(tab_fut, "Contrato Futuro EMBox")

        # Tab 5: Tabla de Ventanas
        tab_win = QWidget()
        w_lay = QVBoxLayout(tab_win)
        self.tbl_windows = QTableWidget(0, 10)
        self.tbl_windows.setHorizontalHeaderLabels(
            ["Ventana", "Inicio", "Fin", "Hablante", "Calma", "F0 (Hz)", "F1 (Hz)", "RMS (dBFS)", "CPPS (dB)", "Calidad"]
        )
        self.tbl_windows.setAlternatingRowColors(True)
        w_lay.addWidget(self.tbl_windows)
        self.tabs.addTab(tab_win, "Mediciones por Ventana")

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Prototipo standalone listo. Cargue un audio o ejecute la entrevista demostrativa.")

    def _make_indicator_card(self, title: str, initial: str) -> tuple[QFrame, QLabel]:
        frame = QFrame()
        frame.setObjectName("Card")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(8, 6, 8, 6)
        t = QLabel(title)
        t.setStyleSheet("color: #38bdf8; font-weight: 700; font-size: 11px;")
        v = QLabel(initial)
        v.setWordWrap(True)
        v.setStyleSheet("color: #f8fafc; font-size: 11px;")
        lay.addWidget(t)
        lay.addWidget(v)
        return frame, v

    def _show_error(self, exc: Exception) -> None:
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            raise exc
        QMessageBox.warning(self, PLUGIN_NAME, str(exc))

    def load_demo_interview(self) -> None:
        try:
            demo = generate_demo_interview(self.base_dir / "data")
            self.store.load_audio_file(
                demo["wav_path"],
                audio_origin="original",
                project_id="Demo_EMBox_Bioacustico",
                recording_id="demo_entrevista_pericial",
            )
            self.store.load_turns(demo["turns_path"], subject_id="SDI_01")
            self._calm_ranges_draft = [{"initTimeInMS": 4000, "lengthInMS": 6000, "start_ms": 4000, "end_ms": 10000}]
            self.store.create_or_update_baseline(
                {
                    "ranges_ms": self._calm_ranges_draft,
                    "subject_id": "SDI_01",
                    "confirmed_by": "Especialista Demo",
                    "confirmation_note": "Tramo calmado 4–10 s tras inicio alterado 0–4 s",
                }
            )
            self.store.add_ambient_event(
                {
                    "start_ms": 19000,
                    "end_ms": 19600,
                    "label": "Canto de ave exterior (~3.2 kHz)",
                    "note": "Entorno exterior conservado en el audio original intacto (Maher, 2018)",
                    "author": "Especialista Demo",
                }
            )
            self.store.run_full_analysis({"sensitivity": "media"})
            self.refresh_from_store()
            self.status.showMessage("Demo cargada: inicio alterado (0–4 s), calma (4–10 s), pregunta previa (10–13.8 s) y entorno exterior.")
        except Exception as exc:
            self._show_error(exc)

    def on_browse_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar audio o video",
            str(self.base_dir),
            "Audio/Video (*.wav *.flac *.mp3 *.m4a *.ogg *.mp4);;Todos (*.*)",
        )
        if not path:
            return
        try:
            origin = self.cmb_origin.currentData()
            self.store.load_audio_file(path, channel=0, audio_origin=origin)
            self._calm_ranges_draft = []
            self.refresh_from_store()
            self.status.showMessage(f"Audio cargado: {Path(path).name}")
        except Exception as exc:
            self._show_error(exc)

    def on_browse_turns(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar turnos verbales / transcripción (JSON o CSV)",
            str(self.base_dir),
            "Turnos (*.json *.csv);;Todos (*.*)",
        )
        if not path:
            return
        try:
            res = self.store.load_turns(path)
            self.refresh_from_store()
            self.status.showMessage(f"Turnos cargados: {res['turn_count']} intervenciones.")
        except Exception as exc:
            self._show_error(exc)

    def on_origin_changed(self) -> None:
        if not self.store.audio_meta:
            return
        origin = self.cmb_origin.currentData()
        if origin != self.store.audio_meta.get("audio_origin"):
            try:
                self.store.set_audio_origin(origin)
                self.refresh_from_store()
            except Exception as exc:
                self._show_error(exc)

    def on_subject_changed(self, text: str) -> None:
        if text and self.store.turns_data:
            self.store.set_subject(text)

    def _on_span_selected(self, xmin: float, xmax: float) -> None:
        s_ms = max(0, int(round(xmin * 1000.0)))
        e_ms = max(s_ms + 100, int(round(xmax * 1000.0)))
        self.spn_bl_start.setValue(s_ms)
        self.spn_bl_end.setValue(e_ms)
        self.spn_adj_start.setValue(s_ms)
        self.spn_adj_end.setValue(e_ms)
        self.lbl_sel_range.setText(f"Selección gráfica: {s_ms} – {e_ms} ms ({(e_ms - s_ms) / 1000.0:.2f} s)")

    def on_suggest_calm(self) -> None:
        try:
            cands = self.store.suggest_calm(candidate_sec=4.0)
            if not cands:
                QMessageBox.information(self, PLUGIN_NAME, "No se encontraron candidatos automáticos de >= 4 s para el sujeto.")
                return
            self._calm_ranges_draft = [
                {"initTimeInMS": c["initTimeInMS"], "lengthInMS": c["lengthInMS"], "start_ms": c["start_ms"], "end_ms": c["end_ms"]}
                for c in cands[:2]
            ]
            self._refresh_calm_list()
            self.status.showMessage(f"Asistente propuso {len(self._calm_ranges_draft)} tramo(s) calmado(s). Confirme para calibrar.")
        except Exception as exc:
            self._show_error(exc)

    def on_add_span_to_calm(self) -> None:
        self.on_add_manual_bl()

    def on_add_manual_bl(self) -> None:
        s_ms = self.spn_bl_start.value()
        e_ms = self.spn_bl_end.value()
        if e_ms <= s_ms:
            self._show_error(BioacousticError("El fin debe ser mayor al inicio."))
            return
        self._calm_ranges_draft.append({"initTimeInMS": s_ms, "lengthInMS": e_ms - s_ms, "start_ms": s_ms, "end_ms": e_ms})
        self._refresh_calm_list()

    def on_clear_calm(self) -> None:
        self._calm_ranges_draft = []
        self._refresh_calm_list()

    def _refresh_calm_list(self) -> None:
        self.lst_calm_ranges.clear()
        for r in self._calm_ranges_draft:
            self.lst_calm_ranges.addItem(f"{r['start_ms']} – {r['end_ms']} ms ({r['lengthInMS'] / 1000.0:.1f} s)")

    def on_confirm_calm(self) -> None:
        try:
            ranges = self._calm_ranges_draft or [
                {
                    "initTimeInMS": self.spn_bl_start.value(),
                    "lengthInMS": max(1, self.spn_bl_end.value() - self.spn_bl_start.value()),
                    "start_ms": self.spn_bl_start.value(),
                    "end_ms": self.spn_bl_end.value(),
                }
            ]
            bl = self.store.create_or_update_baseline(
                {
                    "ranges_ms": ranges,
                    "subject_id": self.store.selected_subject_id,
                    "confirmed_by": self.txt_author.text().strip() or "Especialista",
                }
            )
            self._calm_ranges_draft = list(bl["ranges_ms"])
            self.refresh_from_store()
            self.status.showMessage(f"Línea base calmada {bl['baseline_id']} calibrada.")
        except Exception as exc:
            self._show_error(exc)

    def on_run_analysis(self) -> None:
        try:
            an = self.store.run_full_analysis(
                {
                    "sensitivity": self.cmb_sensitivity.currentText(),
                    "preserve_pitch_preference": self.chk_preserve_pitch.isChecked(),
                }
            )
            self.refresh_from_store()
            self.status.showMessage(f"Análisis {an['analysis_id']} completado ({len(an['alerts'])} candidatos).")
        except Exception as exc:
            self._show_error(exc)

    def on_add_ambient(self) -> None:
        try:
            s_ms = self.spn_adj_start.value()
            e_ms = self.spn_adj_end.value()
            if e_ms <= s_ms:
                e_ms = min(s_ms + 1500, self.store.audio_meta["duration_ms"]) if self.store.audio_meta else s_ms + 1500
            ev = self.store.add_ambient_event(
                {
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "label": self.txt_amb_label.text().strip(),
                    "author": self.txt_author.text().strip() or "Especialista",
                }
            )
            self.txt_amb_label.clear()
            self.refresh_from_store()
            self.status.showMessage(f"Evento ambiental {ev['event_id']} registrado.")
        except Exception as exc:
            self._show_error(exc)

    def on_alert_selected(self) -> None:
        rows = self.tbl_alerts.selectionModel().selectedRows()
        if not rows:
            return
        cid = self.tbl_alerts.item(rows[0].row(), 0).text()
        self.current_candidate_id = cid
        snap = self.store.build_session_snapshot()
        cand = next((a for a in snap["alerts"] if a["candidate_id"] == cid), None)
        if cand:
            self._populate_inspector(cand)

    def _populate_inspector(self, cand: dict[str, Any]) -> None:
        self.spn_adj_start.setValue(cand["start_ms"])
        self.spn_adj_end.setValue(cand["end_ms"])
        self.cmb_adj_state.setCurrentText(cand["state"])

        ind = cand["indicators"]
        fams = ", ".join(ind.get("triggered_families") or []) or "ninguna"
        self.card_conv[1].setText(
            f"Familias: {ind['convergence_families']}/5 ({fams})\nScore: {ind['convergence_score']}"
        )
        self.card_dim[1].setText(
            f"Activación (z): {ind['arousal_z']}\n"
            f"Tensión vocal (z): {ind['vocal_tension_z']}\n"
            f"Fluidez (z): {ind['interactional_fluency_z']}"
        )
        origin = (self.store.audio_meta or {}).get("audio_origin", "original")
        self.card_qual[1].setText(
            f"Nivel: {ind['quality']}\nOrigen: {origin}"
        )

        pctx = cand.get("previous_context")
        tm = cand.get("turn_metrics") or {}
        if pctx:
            ctx_txt = (
                f"<b>Pregunta / contexto previo ({pctx['turn_id']}, {_fmt_ms(pctx['start_ms'])}–{pctx['end_ms']} ms):</b> "
                f"«{pctx['text']}»<br>"
                f"<b>Respuesta analizada ({tm.get('turn_id') or '—'}):</b> «{tm.get('text') or '—'}» · "
                f"Latencia: <b>{tm.get('response_latency_ms')} ms</b> · "
                f"Velocidad: {tm.get('speech_rate_sps')} síl/s · Articulación: {tm.get('articulation_rate_sps')} síl/s"
            )
        else:
            ctx_txt = "<b>Contexto previo:</b> Modo monohablante o sin turno precedente anotado."
        self.lbl_prev_ctx.setText(ctx_txt)

        # Checklist humano SCAnS + CBCA (Anexo A)
        chk_state = cand.get("human_checklist") or {}
        checked = set(chk_state.get("checked_codes") or [])
        for code, box in self._checklist_boxes.items():
            box.setChecked(code in checked)
        self.txt_cbca_note.setText(chk_state.get("note") or "")

        lines = [f"=== MEDICIONES BIOACÚSTICAS ({cand['candidate_id']} · v{cand['revision_version']}) ==="]
        for k, val in cand["measures"].items():
            unit = FEATURE_SPECS[k][0]
            if val is None:
                why = cand["invalid_reasons"].get(k, "indefinido")
                lines.append(f"  - {k}: null  [motivo: {why}]")
            else:
                lines.append(f"  - {k}: {val} {unit}")

        lines.append("\n=== HISTORIAL INMUTABLE DE REVISIONES ===")
        for v in cand["revision_history"]:
            d_str = ""
            if v.get("delta_from_prev"):
                d_str = f" | delta_prev={v['delta_from_prev']}"
            lines.append(
                f"  v{v['version']} [{v['start_ms']}..{v['end_ms']} ms | len={v['lengthInMS']} ms] "
                f"estado={v['state']} ({v['color']}) · autor={v['author']} · {v['reason']}{d_str}"
            )
        self.txt_detail.setPlainText("\n".join(lines))

    def on_apply_adjustment(self) -> None:
        if not self.current_candidate_id:
            self._show_error(BioacousticError("Seleccione primero un candidato de la tabla."))
            return
        try:
            updated = self.store.adjust_candidate(
                {
                    "candidate_id": self.current_candidate_id,
                    "start_ms": self.spn_adj_start.value(),
                    "end_ms": self.spn_adj_end.value(),
                    "new_state": self.cmb_adj_state.currentText(),
                    "author": self.txt_author.text().strip(),
                    "reason": self.txt_reason.text().strip(),
                }
            )
            self.refresh_from_store()
            self.status.showMessage(
                f"{updated['candidate_id']} actualizado a v{updated['revision_version']} (versiones previas conservadas)."
            )
        except Exception as exc:
            self._show_error(exc)

    def on_save_human_checklist(self) -> None:
        if not self.current_candidate_id:
            self._show_error(BioacousticError("Seleccione primero un candidato en la pestaña Revisión Bioacústica."))
            return
        try:
            codes = [code for code, box in self._checklist_boxes.items() if box.isChecked()]
            self.store.update_human_checklist(
                self.current_candidate_id,
                codes,
                self.txt_cbca_note.text(),
                self.txt_author.text().strip() or "Especialista",
            )
            self.refresh_from_store()
            self.status.showMessage(f"Guía SCAnS/CBCA guardada manualmente para {self.current_candidate_id}.")
        except Exception as exc:
            self._show_error(exc)

    def on_play_segment(self) -> None:
        if self.store.y is None or self.store.sr is None or winsound is None:
            return
        s_ms = self.spn_adj_start.value()
        e_ms = self.spn_adj_end.value()
        if e_ms <= s_ms:
            return
        s_idx = int(round((s_ms / 1000.0) * self.store.sr))
        e_idx = min(len(self.store.y), int(round((e_ms / 1000.0) * self.store.sr)))
        seg = self.store.y[s_idx:e_idx]
        if len(seg) < 100:
            return
        fd, tmp_name = tempfile.mkstemp(prefix="embox_bio_seg_", suffix=".wav")
        os.close(fd)
        self.temp_play_wav = Path(tmp_name)
        sf.write(str(self.temp_play_wav), seg, self.store.sr, subtype="PCM_16")
        winsound.PlaySound(str(self.temp_play_wav), winsound.SND_FILENAME | winsound.SND_ASYNC)

    def on_export_bundle(self) -> None:
        an = self.store.latest_analysis()
        if not an:
            self._show_error(BioacousticError("Ejecute primero un análisis para exportar."))
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta de exportación", str(self.base_dir / "salidas"))
        if not out_dir:
            return
        try:
            res = export_analysis_bundle(
                an,
                out_dir,
                ambient_events=self.store.ambient_events,
                baselines_history=self.store.baselines,
                history_log=self.store.history_log,
                include_unconfirmed=True,
                export_embox_v05=True,
            )
            QMessageBox.information(
                self,
                PLUGIN_NAME,
                f"Paquete futuro EMBox exportado correctamente en:\n{res['output_dir']}\n\n"
                f"Contrato futuro: embox_future_contract.json\n"
                f"Reporte completo: reporte_bioacustico.json\n"
                f"CSV cuantitativo: mediciones_ventanas.csv\n"
                f"Proyecto EMBOX_LOCAL: {'Sí (' + str(res.get('embox_tags_count', 0)) + ' etiquetas)' if res.get('embox_v05_exported') else 'No'}",
            )
        except Exception as exc:
            self._show_error(exc)

    def refresh_from_store(self) -> None:
        snap = self.store.build_session_snapshot()
        meta = snap["audio_meta"]
        if meta:
            self.lbl_audio_name.setText(f"{meta['filename']} ({meta['duration_sec']:.2f} s · {meta['sample_rate_hz']} Hz)")
            self.lbl_audio_hash.setText(f"SHA-256: {meta['sha256'][:20]}… · origen: {meta['audio_origin']}")
            idx = self.cmb_origin.findData(meta["audio_origin"])
            if idx >= 0:
                self.cmb_origin.blockSignals(True)
                self.cmb_origin.setCurrentIndex(idx)
                self.cmb_origin.blockSignals(False)

        if snap["turns_loaded"]:
            self.lbl_turns_status.setText(f"{len(snap['turns'])} turnos cargados (sujeto + pregunta previa)")
            self.cmb_subject.blockSignals(True)
            self.cmb_subject.clear()
            for s in snap["subject_ids"]:
                self.cmb_subject.addItem(s)
            if snap["selected_subject_id"]:
                self.cmb_subject.setCurrentText(snap["selected_subject_id"])
            self.cmb_subject.blockSignals(False)
        else:
            self.lbl_turns_status.setText("Turnos verbales: no cargados (modo monohablante)")

        self._refresh_calm_list()
        bl = snap["latest_baseline"]
        if bl:
            f0_med = bl["statistics"]["f0_median_hz"]["median"]
            f0_sc = bl["statistics"]["f0_median_hz"]["scale"]
            self.lbl_bl_summary.setText(
                f"{bl['baseline_id']} (v{bl['baseline_version']}): F0={f0_med:.1f} Hz (±{f0_sc:.1f} MAD) · {bl['total_duration_ms']} ms"
            )
        else:
            self.lbl_bl_summary.setText("Línea base: pendiente de calibración (>= 4000 ms)")

        self.lst_ambient.clear()
        for ev in snap["ambient_events"]:
            self.lst_ambient.addItem(f"{ev['event_id']} [{ev['start_ms']}..{ev['end_ms']} ms] {ev['label']}")

        alerts = snap["alerts"]
        self.tbl_alerts.setRowCount(len(alerts))
        sel_row = 0
        for r, a in enumerate(alerts):
            if a["candidate_id"] == self.current_candidate_id:
                sel_row = r
            items = [
                QTableWidgetItem(a["candidate_id"]),
                QTableWidgetItem(f"{a['state'].upper()} ({a['color']})"),
                QTableWidgetItem(f"{a['start_ms']/1000:.2f}–{a['end_ms']/1000:.2f} s"),
                QTableWidgetItem(a.get("summary") or "—"),
                QTableWidgetItem(a["indicators"]["quality"]),
                QTableWidgetItem(f"v{a['revision_version']}"),
            ]
            hex_c = STATE_TO_HEX.get(a["state"], "#94a3b8")
            items[1].setForeground(QColor(hex_c))
            for c, it in enumerate(items):
                self.tbl_alerts.setItem(r, c, it)

        if alerts:
            self.tbl_alerts.selectRow(sel_row)
            self._populate_inspector(alerts[sel_row])

        an = self.store.latest_analysis()
        if an:
            wins = an["windows"]
            self.tbl_windows.setRowCount(len(wins))
            for r, w in enumerate(wins):
                m = w["measures"]
                vals = [
                    w["id"],
                    f"{w['start_ms']}",
                    f"{w['end_ms']}",
                    w["speaker_id"],
                    "Sí" if w["is_baseline"] else "No",
                    str(m.get("f0_median_hz")),
                    str(m.get("f1_median_hz")),
                    str(m.get("rms_dbfs")),
                    str(m.get("cpp_db")),
                    w["quality"]["level"],
                ]
                for c, txt in enumerate(vals):
                    self.tbl_windows.setItem(r, c, QTableWidgetItem(txt))

            self.txt_future_json.setPlainText(
                dumps_strict(
                    {
                        "schema_version": "embox-future-plugin-contract/1.0",
                        "integration_status": "standalone_ready_for_future_embox_adapter",
                        "project_id": an["project_id"],
                        "source_sha256": an["source"]["sha256"],
                        "baseline_id": an["baseline_id"],
                        "candidates_count": len(an["alerts"]),
                        "ambient_events": snap["ambient_events"],
                        "sample_candidate": an["alerts"][0] if an["alerts"] else None,
                    },
                    indent=2,
                )
            )

        self.lst_history.clear()
        for h in reversed(snap["history_log"]):
            self.lst_history.addItem(f"#{h['seq']} [{h['timestamp']}] {h['action']} — {h['summary']}")

        self._redraw_plots(snap)

    def _redraw_plots(self, snap: dict[str, Any]) -> None:
        self.ax_wave.clear()
        self.ax_f0.clear()
        self.ax_mood.clear()

        wf = snap["waveform_preview"]
        if wf and wf["times_ms"]:
            ts = np.asarray(wf["times_ms"], dtype=float) / 1000.0
            self.ax_wave.fill_between(ts, wf["min"], wf["max"], color="#38bdf8", alpha=0.55)
            self.ax_wave.set_ylabel("Amplitud", color="#cbd5e1", fontsize=9)
            self.ax_wave.set_title("Forma de onda, referencia calmada y candidatos (arrastre para seleccionar rango)", color="#e2e8f0", fontsize=10)

        f0c = snap["f0_contour"]
        if f0c and f0c["times_ms"]:
            ts_f = np.asarray(f0c["times_ms"], dtype=float) / 1000.0
            ys_f = np.asarray([np.nan if v is None else v for v in f0c["f0_hz"]], dtype=float)
            self.ax_f0.plot(ts_f, ys_f, color="#22d3ee", linewidth=1.3, label="F0 (Hz)")
            bl = snap["latest_baseline"]
            if bl and "f0_median_hz" in bl["statistics"]:
                med = bl["statistics"]["f0_median_hz"]["median"]
                self.ax_f0.axhline(med, color="#10b981", linestyle="--", linewidth=1.1, label=f"Calma F0 ({med:.0f} Hz)")
                for r in bl["ranges_ms"]:
                    self.ax_wave.axvspan(r["start_ms"] / 1000.0, r["end_ms"] / 1000.0, color="#10b981", alpha=0.18)
                    self.ax_f0.axvspan(r["start_ms"] / 1000.0, r["end_ms"] / 1000.0, color="#10b981", alpha=0.15)
            self.ax_f0.set_ylabel("F0 (Hz)", color="#cbd5e1", fontsize=9)
            self.ax_f0.legend(loc="upper right", fontsize=8)

        for ev in snap["ambient_events"]:
            self.ax_wave.axvspan(ev["start_ms"] / 1000.0, ev["end_ms"] / 1000.0, color="#a855f7", alpha=0.22)

        for a in snap["alerts"]:
            color = STATE_TO_HEX.get(a["state"], "#f59e0b")
            self.ax_wave.axvspan(a["start_ms"] / 1000.0, a["end_ms"] / 1000.0, color=color, alpha=0.25)
            self.ax_f0.axvspan(a["start_ms"] / 1000.0, a["end_ms"] / 1000.0, color=color, alpha=0.18)

        ss = snap.get("sustained_series") or []
        if ss:
            ts_m = np.asarray([m["time_ms"] / 1000.0 for m in ss], dtype=float)
            ar_tr = np.asarray([np.nan if m["arousal_sustained_trend"] is None else m["arousal_sustained_trend"] for m in ss], dtype=float)
            vt_tr = np.asarray([np.nan if m["tension_sustained_trend"] is None else m["tension_sustained_trend"] for m in ss], dtype=float)
            self.ax_mood.plot(ts_m, ar_tr, color="#f59e0b", linewidth=1.4, label="Tendencia Activación (bloques)")
            self.ax_mood.plot(ts_m, vt_tr, color="#fb7185", linewidth=1.4, label="Tendencia Tensión vocal")
            self.ax_mood.axhline(0.0, color="#475569", linewidth=0.8)
            self.ax_mood.set_ylabel("Índices (z)", color="#cbd5e1", fontsize=9)
            self.ax_mood.set_xlabel("Tiempo desde audio decodificado 0,000 s", color="#cbd5e1", fontsize=9)
            self.ax_mood.legend(loc="upper right", fontsize=8)

        for ax in (self.ax_wave, self.ax_f0, self.ax_mood):
            ax.tick_params(colors="#94a3b8", labelsize=8)
            ax.grid(True, color="#1e293b", alpha=0.6, linewidth=0.6)
        self.canvas.draw_idle()


def launch_gui(*, demo: bool = True) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    win = BioacousticViewerWindow(load_demo_on_start=demo)
    win.show()
    return app.exec()
