import sys
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
import pyqtgraph as pg

from s2p_loader import S2PMeasurement, parse_s2p_file
from calibration import CalibrationResult, resample_s_matrix, run_calibration
from s2p_generator import save_s2p_file

DEFAULT_FILES: List[str] = []

TRACE_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]

ROLES = ["Объект (DUT)", "L (Линия)", "R (Нагрузка)", "T (Перемычка)"]

DISPLAY_MODES = {
    "Модуль (дБ)": "DB",
    "Модуль (лин.)": "MAG",
    "Действительная часть (Re)": "RE",
    "Мнимая часть (Im)": "IM",
    "Фаза (°)": "PHASE",
    "Развернутая фаза (°)": "UPHASE",
}

VIEW_LAYOUTS = [
    "Все параметры (сетка 2×2)",
    "Только S11",
    "Только S21",
    "Только S12",
    "Только S22",
]

CALIB_METHODS = {
    "LTR (8 шагов, сплайн Акимы, ф. 2.4–2.10)": "LTR",
    "LRT (средняя линия + 4 итерации)": "LRT",
    "LR (без перемычки T, 4 итерации)": "LR",
    "Экспресс-метод (без итераций, ф. 1.4–1.5)": "Экспресс",
}

SPLINE_CHOICES = {
    "Сплайн Акимы (Akima)": "akima",
    "Кубический сплайн (Cubic)": "cubic",
}

REFLECT_SIGN_CHOICES = {
    "КЗ — Short (Γ ≈ -1)": -1.0,
    "ХХ — Open (Γ ≈ +1)": 1.0,
}

CALIB_VIEWS = [
    "1. Средняя линия: Akima vs Cubic и узлы ±90° (как на Рис. 2.2)",
    "2. Очистка объекта: Сырой S vs Очищенный Sx (ф. 2.10)",
    "3. Извлеченные матрицы адаптеров (ИАА и ИАВ)",
]


def _guess_role_from_name(filename: str) -> str:
    """Автоматически подсказывает роль файла по его имени (всегда можно сменить вручную)."""
    low = filename.lower()
    if low.startswith("r_") or "short" in low or "open" in low:
        return "R (Нагрузка)"
    if low.startswith("t_") or "thru" in low or "spl30" in low:
        return "T (Перемычка)"
    if low.startswith("l_") or "line" in low or "t120" in low or "t240" in low or "spl120" in low:
        return "L (Линия)"
    return "Объект (DUT)"


class MicrowaveAnalyzerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Анализ и вторичная калибровка СВЧ-трактов (Этапы 1–2)")
        self.resize(1460, 880)

        pg.setConfigOption("background", "w")
        pg.setConfigOption("foreground", "k")
        pg.setConfigOptions(antialias=False)

        self.measurements: List[S2PMeasurement] = []
        self.plot_widgets: Dict[str, pg.PlotWidget] = {}
        self.calib_result: Optional[CalibrationResult] = None

        # Графики вкладки калибровки
        self.midline_plots: Dict[str, pg.PlotWidget] = {}
        self.dut_plots: Dict[str, pg.PlotWidget] = {}
        self.adap_plots: Dict[str, pg.PlotWidget] = {}

        self._init_ui()

        if DEFAULT_FILES:
            self.load_files(DEFAULT_FILES)

    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # ==================== ЛЕВАЯ ПАНЕЛЬ: СЕРИЯ ФАЙЛОВ ====================
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        btn_group = QGroupBox("Загрузка серии измерений (.s2p)")
        btn_layout = QVBoxLayout(btn_group)

        self.btn_add_files = QPushButton("Добавить файлы .s2p...")
        self.btn_add_files.clicked.connect(self.on_add_files_clicked)

        self.btn_add_folder = QPushButton("Открыть папку серии...")
        self.btn_add_folder.clicked.connect(self.on_add_folder_clicked)

        row_toggle = QHBoxLayout()
        self.btn_check_all = QPushButton("Вкл. все")
        self.btn_check_all.clicked.connect(lambda: self._set_all_checked(True))
        self.btn_uncheck_all = QPushButton("Выкл. все")
        self.btn_uncheck_all.clicked.connect(lambda: self._set_all_checked(False))
        self.btn_clear = QPushButton("Очистить")
        self.btn_clear.clicked.connect(self.on_clear_clicked)
        row_toggle.addWidget(self.btn_check_all)
        row_toggle.addWidget(self.btn_uncheck_all)
        row_toggle.addWidget(self.btn_clear)

        btn_layout.addWidget(self.btn_add_files)
        btn_layout.addWidget(self.btn_add_folder)
        btn_layout.addLayout(row_toggle)
        left_layout.addWidget(btn_group)

        table_group = QGroupBox("Файлы текущей серии (назначьте роли L, T, R и Объект)")
        table_layout = QVBoxLayout(table_group)

        self.file_table = QTableWidget(0, 4)
        self.file_table.setHorizontalHeaderLabels(["Вкл", "Файл", "Роль в серии", "Точек"])
        self.file_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.file_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.file_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.file_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.file_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.file_table.itemSelectionChanged.connect(self.on_file_selected)

        table_layout.addWidget(self.file_table)
        left_layout.addWidget(table_group, stretch=2)

        meta_group = QGroupBox("Метаданные файла / Журнал калибровки")
        meta_layout = QVBoxLayout(meta_group)
        self.meta_text = QTextEdit()
        self.meta_text.setReadOnly(True)
        meta_layout.addWidget(self.meta_text)
        left_layout.addWidget(meta_group, stretch=1)

        splitter.addWidget(left_panel)

        # ==================== ПРАВАЯ ПАНЕЛЬ: ВКЛАДКИ ЭТАПОВ ====================
        self.tabs = QTabWidget()
        splitter.addWidget(self.tabs)

        self._init_viewer_tab()
        self._init_calibration_tab()

        splitter.setSizes([450, 1010])

    def _make_plot_widget(self, title: str, add_legend: bool = True) -> pg.PlotWidget:
        pw = pg.PlotWidget(title=title)
        pw.showGrid(x=True, y=True, alpha=0.3)
        if add_legend:
            pw.addLegend(offset=(10, 10), brush=pg.mkBrush(255, 255, 255, 215))
        pw.setLabel("bottom", "Частота", units="ГГц")
        pw.getAxis("left").enableAutoSIPrefix(False)
        pw.getAxis("bottom").enableAutoSIPrefix(False)
        pw.getPlotItem().setDownsampling(ds=True, auto=True, mode="peak")
        pw.getPlotItem().setClipToView(True)
        return pw

    # ---------------- ВКЛАДКА 1: ПРОСМОТР СЕРИИ ----------------

    def _init_viewer_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        controls_bar = QHBoxLayout()
        controls_bar.addWidget(QLabel("Режим экрана:"))
        self.combo_layout = QComboBox()
        self.combo_layout.addItems(VIEW_LAYOUTS)
        self.combo_layout.currentIndexChanged.connect(self.update_plot_visibility)
        controls_bar.addWidget(self.combo_layout)

        controls_bar.addSpacing(20)
        controls_bar.addWidget(QLabel("Представление данных:"))
        self.combo_format = QComboBox()
        self.combo_format.addItems(list(DISPLAY_MODES.keys()))
        self.combo_format.currentIndexChanged.connect(self.replot_all)
        controls_bar.addWidget(self.combo_format)
        controls_bar.addStretch()
        layout.addLayout(controls_bar)

        plots_container = QWidget()
        plots_grid = QVBoxLayout(plots_container)
        row1 = QHBoxLayout()
        row2 = QHBoxLayout()
        plots_grid.addLayout(row1)
        plots_grid.addLayout(row2)

        for param, target_row in [("S11", row1), ("S21", row1), ("S12", row2), ("S22", row2)]:
            pw = self._make_plot_widget(f"Параметр {param}")
            self.plot_widgets[param] = pw
            target_row.addWidget(pw)

        layout.addWidget(plots_container, stretch=1)
        self.tabs.addTab(tab, "1. Просмотр серии (.s2p)")

    # ---------------- ВКЛАДКА 2: ВТОРИЧНАЯ КАЛИБРОВКА ----------------

    def _init_calibration_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Верхняя панель параметров калибровки
        ctrl_group = QGroupBox("Настройки вторичной калибровки (исключение адаптеров ИАА и ИАВ)")
        ctrl_vbox = QVBoxLayout(ctrl_group)

        row_top = QHBoxLayout()
        row_top.addWidget(QLabel("Метод:"))
        self.combo_calib_method = QComboBox()
        self.combo_calib_method.addItems(list(CALIB_METHODS.keys()))
        row_top.addWidget(self.combo_calib_method, stretch=2)

        row_top.addWidget(QLabel("Сплайн:"))
        self.combo_spline = QComboBox()
        self.combo_spline.addItems(list(SPLINE_CHOICES.keys()))
        row_top.addWidget(self.combo_spline, stretch=1)

        row_top.addWidget(QLabel("Мера R:"))
        self.combo_reflect_sign = QComboBox()
        self.combo_reflect_sign.addItems(list(REFLECT_SIGN_CHOICES.keys()))
        row_top.addWidget(self.combo_reflect_sign, stretch=1)
        ctrl_vbox.addLayout(row_top)

        row_actions = QHBoxLayout()
        self.btn_run_calib = QPushButton("Выполнить вторичную калибровку")
        self.btn_run_calib.setMinimumHeight(32)
        self.btn_run_calib.clicked.connect(self.on_run_calibration)
        row_actions.addWidget(self.btn_run_calib, stretch=2)

        self.btn_add_cleaned = QPushButton("Добавить очищенные Sx в таблицу серии")
        self.btn_add_cleaned.setEnabled(False)
        self.btn_add_cleaned.clicked.connect(self.on_add_cleaned_to_series)
        row_actions.addWidget(self.btn_add_cleaned, stretch=2)

        self.btn_save_calib = QPushButton("Сохранить Sx / ИАА / ИАВ в папку...")
        self.btn_save_calib.setEnabled(False)
        self.btn_save_calib.clicked.connect(self.on_save_calibration_results)
        row_actions.addWidget(self.btn_save_calib, stretch=2)
        ctrl_vbox.addLayout(row_actions)

        layout.addWidget(ctrl_group)

        # Панель выбора вида графиков калибровки
        view_bar = QHBoxLayout()
        view_bar.addWidget(QLabel("Экран результатов:"))
        self.combo_calib_view = QComboBox()
        self.combo_calib_view.addItems(CALIB_VIEWS)
        self.combo_calib_view.currentIndexChanged.connect(self.on_calib_view_changed)
        view_bar.addWidget(self.combo_calib_view, stretch=2)

        view_bar.addWidget(QLabel("Объект:"))
        self.combo_calib_dut = QComboBox()
        self.combo_calib_dut.currentIndexChanged.connect(self.replot_calibration)
        view_bar.addWidget(self.combo_calib_dut, stretch=1)

        view_bar.addWidget(QLabel("Формат (для экранов 2–3):"))
        self.combo_calib_fmt = QComboBox()
        self.combo_calib_fmt.addItems(list(DISPLAY_MODES.keys()))
        self.combo_calib_fmt.currentIndexChanged.connect(self.replot_calibration)
        view_bar.addWidget(self.combo_calib_fmt, stretch=1)
        layout.addLayout(view_bar)

        # Стек из трех экранов графиков калибровки
        self.calib_stack = QStackedWidget()
        layout.addWidget(self.calib_stack, stretch=1)

        # Экран 0: Средние линии Akima vs Cubic и узлы ±90° (Рис. 2.2)
        page_mid = QWidget()
        mid_grid = QVBoxLayout(page_mid)
        r1, r2 = QHBoxLayout(), QHBoxLayout()
        mid_grid.addLayout(r1)
        mid_grid.addLayout(r2)
        for key, title, target_row in [
            ("re_a", "ИАА (S11): Действительная часть — Рис. 2.2а", r1),
            ("im_a", "ИАА (S11): Мнимая часть — Рис. 2.2б", r1),
            ("re_b", "ИАВ (S22): Действительная часть", r2),
            ("im_b", "ИАВ (S22): Мнимая часть", r2),
        ]:
            pw = self._make_plot_widget(title)
            self.midline_plots[key] = pw
            target_row.addWidget(pw)
        self.calib_stack.addWidget(page_mid)

        # Экран 1: Сравнение Сырой S vs Очищенный Sx (ф. 2.10)
        page_dut = QWidget()
        dut_grid = QVBoxLayout(page_dut)
        d1, d2 = QHBoxLayout(), QHBoxLayout()
        dut_grid.addLayout(d1)
        dut_grid.addLayout(d2)
        for param, target_row in [("S11", d1), ("S21", d1), ("S12", d2), ("S22", d2)]:
            pw = self._make_plot_widget(f"Объект {param}: Сырой vs Очищенный Sx")
            self.dut_plots[param] = pw
            target_row.addWidget(pw)
        self.calib_stack.addWidget(page_dut)

        # Экран 2: Параметры найденных адаптеров ИАА и ИАВ
        page_adap = QWidget()
        adap_grid = QVBoxLayout(page_adap)
        a1, a2 = QHBoxLayout(), QHBoxLayout()
        adap_grid.addLayout(a1)
        adap_grid.addLayout(a2)
        for param, target_row in [("S11", a1), ("S21", a1), ("S12", a2), ("S22", a2)]:
            pw = self._make_plot_widget(f"Адаптеры ИАА / ИАВ — {param}")
            self.adap_plots[param] = pw
            target_row.addWidget(pw)
        self.calib_stack.addWidget(page_adap)

        self.tabs.addTab(tab, "2. Вторичная калибровка (Этап 2)")

    # ==================== ЗАГРУЗКА И ТАБЛИЦА ФАЙЛОВ ====================

    def on_add_files_clicked(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите один или несколько файлов .s2p",
            "",
            "Touchstone S2P (*.s2p *.S2P);;Все файлы (*.*)",
        )
        if files:
            self.load_files(files)

    def on_add_folder_clicked(self):
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку с серией .s2p")
        if folder:
            folder_path = Path(folder)
            s2p_files = sorted(list(folder_path.glob("*.s2p")) + list(folder_path.glob("*.S2P")))
            unique_files = list(dict.fromkeys(str(p.resolve()) for p in s2p_files))
            if not unique_files:
                QMessageBox.information(self, "Папка пуста", "В выбранной папке не найдено файлов .s2p.")
                return
            self.load_files(unique_files)

    def _set_all_checked(self, state: bool):
        for row in range(self.file_table.rowCount()):
            chk_widget = self.file_table.cellWidget(row, 0)
            if chk_widget is not None:
                chk = chk_widget.findChild(QCheckBox)
                if chk is not None:
                    chk.blockSignals(True)
                    chk.setChecked(state)
                    chk.blockSignals(False)
        self.replot_all()

    def on_clear_clicked(self):
        self.measurements.clear()
        self.file_table.setRowCount(0)
        self.meta_text.clear()
        self.calib_result = None
        self.btn_add_cleaned.setEnabled(False)
        self.btn_save_calib.setEnabled(False)
        self.replot_all()

    def load_files(self, filepaths: List[str]):
        errors = []
        for fp in filepaths:
            try:
                meas = parse_s2p_file(fp)
                meas.role = _guess_role_from_name(meas.name)
                self._append_measurement(meas)
            except Exception as exc:
                errors.append(f"{Path(fp).name}: {exc}")

        self.replot_all()
        if self.measurements and self.file_table.currentRow() < 0:
            self.file_table.selectRow(0)

        if errors:
            QMessageBox.warning(
                self,
                "Ошибки при чтении файлов",
                "Не удалось загрузить следующие файлы:\n\n" + "\n".join(errors),
            )

    def _append_measurement(self, meas: S2PMeasurement):
        self.measurements.append(meas)
        index = len(self.measurements) - 1
        row = self.file_table.rowCount()
        self.file_table.insertRow(row)

        chk = QCheckBox()
        chk.setChecked(True)
        chk.stateChanged.connect(self.replot_all)
        chk_widget = QWidget()
        chk_layout = QHBoxLayout(chk_widget)
        chk_layout.addWidget(chk)
        chk_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chk_layout.setContentsMargins(0, 0, 0, 0)
        self.file_table.setCellWidget(row, 0, chk_widget)

        color_hex = TRACE_COLORS[index % len(TRACE_COLORS)]
        name_item = QTableWidgetItem(meas.name)
        name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        name_item.setForeground(pg.mkColor(color_hex))
        self.file_table.setItem(row, 1, name_item)

        role_combo = QComboBox()
        role_combo.addItems(ROLES)
        role_combo.setCurrentText(meas.role if meas.role in ROLES else ROLES[0])
        role_combo.currentTextChanged.connect(lambda text, m=meas: setattr(m, "role", text))
        self.file_table.setCellWidget(row, 2, role_combo)

        pts_item = QTableWidgetItem(str(meas.num_points))
        pts_item.setFlags(pts_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        pts_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.file_table.setItem(row, 3, pts_item)

    def on_file_selected(self):
        row = self.file_table.currentRow()
        if row < 0 or row >= len(self.measurements):
            return

        meas = self.measurements[row]
        f_min = meas.freq_ghz[0] if meas.num_points > 0 else 0.0
        f_max = meas.freq_ghz[-1] if meas.num_points > 0 else 0.0

        info_lines = [
            f"Файл: {meas.filepath}",
            f"Роль: {meas.role}",
            f"Формат: {meas.raw_freq_unit} | S | {meas.raw_format} | R = {meas.z0} Ом",
            f"Диапазон: {f_min:.6f} — {f_max:.6f} ГГц ({meas.num_points} точек)",
            "-" * 45,
        ]
        info_lines.extend(meas.comments if meas.comments else ["(Комментарии в шапке отсутствуют)"])
        self.meta_text.setPlainText("\n".join(info_lines))

    # ==================== ОТРИСОВКА ВКЛАДКИ 1 ====================

    def update_plot_visibility(self):
        selection = self.combo_layout.currentText()
        if selection == "Все параметры (сетка 2×2)":
            for pw in self.plot_widgets.values():
                pw.setVisible(True)
        else:
            target_param = selection.split()[-1]
            for param, pw in self.plot_widgets.items():
                pw.setVisible(param == target_param)

    def _transform_complex_array(self, s_complex: np.ndarray, mode_code: str) -> np.ndarray:
        if mode_code == "DB":
            return 20.0 * np.log10(np.maximum(np.abs(s_complex), 1e-15))
        if mode_code == "MAG":
            return np.abs(s_complex)
        if mode_code == "RE":
            return np.real(s_complex)
        if mode_code == "IM":
            return np.imag(s_complex)
        if mode_code == "PHASE":
            return np.angle(s_complex, deg=True)
        if mode_code == "UPHASE":
            return np.rad2deg(np.unwrap(np.angle(s_complex)))
        return np.real(s_complex)

    def replot_all(self):
        mode_label = self.combo_format.currentText()
        mode_code = DISPLAY_MODES[mode_label]

        for param, pw in self.plot_widgets.items():
            pw.clear()
            pw.setLabel("left", f"{param} — {mode_label}")

        for idx, meas in enumerate(self.measurements):
            chk_widget = self.file_table.cellWidget(idx, 0)
            if chk_widget is not None:
                chk = chk_widget.findChild(QCheckBox)
                if chk is not None and not chk.isChecked():
                    continue

            pen = pg.mkPen(color=TRACE_COLORS[idx % len(TRACE_COLORS)], width=1.6)
            for param, pw in self.plot_widgets.items():
                y_data = self._transform_complex_array(meas.get_param(param), mode_code)
                pw.plot(meas.freq_ghz, y_data, pen=pen, name=meas.name)

    # ==================== ЛОГИКА И ОТРИСОВКА ВКЛАДКИ 2 ====================

    def on_run_calibration(self):
        if not self.measurements:
            QMessageBox.warning(self, "Нет данных", "Сначала загрузите файлы серии (.s2p) слева.")
            return

        method = CALIB_METHODS[self.combo_calib_method.currentText()]
        spline = SPLINE_CHOICES[self.combo_spline.currentText()]
        refl_sign = REFLECT_SIGN_CHOICES[self.combo_reflect_sign.currentText()]

        try:
            self.calib_result = run_calibration(
                self.measurements,
                method=method,
                spline_type=spline,
                reflect_sign=refl_sign,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка калибровки", str(exc))
            return

        self.btn_add_cleaned.setEnabled(True)
        self.btn_save_calib.setEnabled(True)

        self.combo_calib_dut.blockSignals(True)
        self.combo_calib_dut.clear()
        self.combo_calib_dut.addItems(list(self.calib_result.cleaned_duts.keys()))
        self.combo_calib_dut.blockSignals(False)

        self.meta_text.setPlainText(
            "=== РЕЗУЛЬТАТ ВТОРИЧНОЙ КАЛИБРОВКИ ===\n"
            + "\n".join(self.calib_result.report_lines)
        )
        self.replot_calibration()

    def on_calib_view_changed(self, idx: int):
        self.calib_stack.setCurrentIndex(idx)
        self.replot_calibration()

    def replot_calibration(self):
        res = self.calib_result
        if res is None:
            return

        f = res.freq_ghz

        # --- Экран 0: Средняя линия Akima vs Cubic и узлы ±90° (как на Рис. 2.2) ---
        pen_raw = pg.mkPen("#1f77b4", width=1.2)
        pen_akima = pg.mkPen("#c62828", width=2.2)
        pen_cubic = pg.mkPen("#2e7d32", width=2.0, style=Qt.PenStyle.DashLine)

        mid_cfg = [
            ("re_a", np.real(res.raw_l_s11), np.real(res.midline_a_akima), np.real(res.midline_a_cubic), np.real(res.nodes_s11a), "Re(S11)"),
            ("im_a", np.imag(res.raw_l_s11), np.imag(res.midline_a_akima), np.imag(res.midline_a_cubic), np.imag(res.nodes_s11a), "Im(S11)"),
            ("re_b", np.real(res.raw_l_s22), np.real(res.midline_b_akima), np.real(res.midline_b_cubic), np.real(res.nodes_s11b), "Re(S22)"),
            ("im_b", np.imag(res.raw_l_s22), np.imag(res.midline_b_akima), np.imag(res.midline_b_cubic), np.imag(res.nodes_s11b), "Im(S22)"),
        ]
        for key, raw_y, ak_y, cu_y, node_y, ylabel in mid_cfg:
            pw = self.midline_plots[key]
            pw.clear()
            pw.setLabel("left", ylabel)
            pw.plot(f, raw_y, pen=pen_raw, name="Линия S^L (сырая)")
            pw.plot(f, ak_y, pen=pen_akima, name="Akima (средняя линия)")
            pw.plot(f, cu_y, pen=pen_cubic, name="Cubic (кубический)")
            if len(res.nodes_freq) > 0:
                pw.plot(
                    res.nodes_freq,
                    node_y,
                    pen=None,
                    symbol="o",
                    symbolSize=7,
                    symbolBrush="k",
                    symbolPen="k",
                    name="Узлы f_n (±90°)",
                )

        # --- Экран 1: Сырой S vs Очищенный Sx ---
        mode_label = self.combo_calib_fmt.currentText()
        mode_code = DISPLAY_MODES[mode_label]
        dut_key = self.combo_calib_dut.currentText()
        if dut_key in res.cleaned_duts:
            clean_meas = res.cleaned_duts[dut_key]
            raw_meas = next((m for m in self.measurements if m.name == dut_key), None)
            raw_s = resample_s_matrix(raw_meas, f) if raw_meas is not None else None

            pen_s_raw = pg.mkPen("#ff7f0e", width=1.4, style=Qt.PenStyle.DashLine)
            pen_s_clean = pg.mkPen("#1f77b4", width=2.0)

            param_idx = {"S11": (0, 0), "S21": (1, 0), "S12": (0, 1), "S22": (1, 1)}
            for param, pw in self.dut_plots.items():
                pw.clear()
                pw.setLabel("left", f"{param} — {mode_label}")
                r, c = param_idx[param]
                if raw_s is not None:
                    pw.plot(f, self._transform_complex_array(raw_s[:, r, c], mode_code), pen=pen_s_raw, name=f"Сырой ({dut_key})")
                pw.plot(f, self._transform_complex_array(clean_meas.s_matrix[:, r, c], mode_code), pen=pen_s_clean, name=f"Очищенный Sx ({res.method})")

        # --- Экран 2: Параметры найденных адаптеров ИАА и ИАВ ---
        pen_iaa = pg.mkPen("#1f77b4", width=1.8)
        pen_iab = pg.mkPen("#d62728", width=1.8)
        param_idx = {"S11": (0, 0), "S21": (1, 0), "S12": (0, 1), "S22": (1, 1)}
        for param, pw in self.adap_plots.items():
            pw.clear()
            pw.setLabel("left", f"{param} — {mode_label}")
            r, c = param_idx[param]
            pw.plot(f, self._transform_complex_array(res.s_iaa[:, r, c], mode_code), pen=pen_iaa, name="ИАА (S^a)")
            pw.plot(f, self._transform_complex_array(res.s_iab[:, r, c], mode_code), pen=pen_iab, name="ИАВ (S^b, нотация методички)")

    def on_add_cleaned_to_series(self):
        if self.calib_result is None:
            return
        for clean_meas in self.calib_result.cleaned_duts.values():
            self._append_measurement(clean_meas)
        self.replot_all()
        self.tabs.setCurrentIndex(0)

    def on_save_calibration_results(self):
        res = self.calib_result
        if res is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку для сохранения результатов калибровки")
        if not folder:
            return

        out_dir = Path(folder)
        saved: List[Path] = []
        try:
            for clean_meas in res.cleaned_duts.values():
                saved.append(
                    save_s2p_file(
                        clean_meas,
                        out_dir / clean_meas.name,
                        freq_unit="GHZ",
                        data_format="RI",
                        precision=15,
                        header_first=True,
                    )
                )

            iaa_meas = S2PMeasurement(
                filepath=out_dir / f"IAA_extracted_{res.method.lower()}.s2p",
                name=f"IAA_extracted_{res.method.lower()}.s2p",
                freq_ghz=res.freq_ghz,
                s_matrix=res.s_iaa,
                raw_format="RI",
                raw_freq_unit="GHZ",
                comments=[f"Extracted IAA by {res.method}"],
            )
            iab_meas = S2PMeasurement(
                filepath=out_dir / f"IAB_extracted_{res.method.lower()}.s2p",
                name=f"IAB_extracted_{res.method.lower()}.s2p",
                freq_ghz=res.freq_ghz,
                s_matrix=res.s_iab_cascade,
                raw_format="RI",
                raw_freq_unit="GHZ",
                comments=[f"Extracted IAB (cascade port order) by {res.method}"],
            )
            saved.append(save_s2p_file(iaa_meas, iaa_meas.filepath, "GHZ", "RI", 15, True))
            saved.append(save_s2p_file(iab_meas, iab_meas.filepath, "GHZ", "RI", 15, True))

            QMessageBox.information(
                self,
                "Результаты сохранены",
                "Сохранены очищенные файлы (формат spl_x, точность 15 знаков):\n\n"
                + "\n".join(f"• {p.name}" for p in saved),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MicrowaveAnalyzerWindow()
    window.show()
    sys.exit(app.exec())