import sys
from datetime import datetime
from pathlib import Path
from typing import Dict
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
import pyqtgraph as pg

from s2p_loader import S2PMeasurement
from s2p_generator import (
    add_vna_noise,
    cascade_s_matrices,
    generate_calibration_series,
    make_adapter_s_matrix,
    make_bandpass_filter_s_matrix,
    make_line_s_matrix,
    make_reflect_load_s_matrix,
    save_s2p_file,
)

DISPLAY_MODES = {
    "Модуль (дБ)": "DB",
    "Модуль (лин.)": "MAG",
    "Действительная часть (Re)": "RE",
    "Мнимая часть (Im)": "IM",
    "Фаза (°)": "PHASE",
    "Развернутая фаза (°)": "UPHASE",
}

DEVICE_TYPES = [
    "Линия передачи (L) / Перемычка (T)",
    "Отражающая нагрузка R (КЗ / ХХ)",
    "Согласованная нагрузка (50 Ом)",
    "Полосовой фильтр (ППФ)",
]

REFLECT_TYPES = {
    "Короткое замыкание — КЗ (Short, Γ ≈ -1)": "short",
    "Холостой ход — ХХ (Open, Γ ≈ +1)": "open",
}

DEFECT_TYPES = {
    "Без дефекта (исправный тракт)": "none",
    "Ослабленный разъем (рост отражения с частотой)": "loose_connector",
    "Залом кабеля / дефект пайки (резонансный провал)": "cable_break",
}

HEADER_PROFILES = [
    "Прибор Agilent N5222A (комментарии '!', затем '#')",
    "САПР Ansys HFSS (с блоком '! Variables:')",
    "Расчетный скрипт spl_x (строка '#' первая, 15 знаков)",
]


class S2PGeneratorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Генератор и конструктор файлов .s2p — Виртуальный СВЧ-стенд")
        self.resize(1400, 860)

        pg.setConfigOption("background", "w")
        pg.setConfigOption("foreground", "k")
        pg.setConfigOptions(antialias=False)

        self.plot_widgets: Dict[str, pg.PlotWidget] = {}
        self.current_meas: S2PMeasurement | None = None

        self._init_ui()
        self.update_preview()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # ==================== ЛЕВАЯ ПАНЕЛЬ (С ПРОКРУТКОЙ) ====================
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        # --- 1. Сетка частот и параметры формата .s2p ---
        grid_group = QGroupBox("1. Сетка частот и формат файла (.s2p)")
        grid_form = QFormLayout(grid_group)

        self.spin_f_start = QDoubleSpinBox()
        self.spin_f_start.setRange(0.001, 100.0)
        self.spin_f_start.setDecimals(4)
        self.spin_f_start.setValue(1.0)
        self.spin_f_start.setSuffix(" ГГц")

        self.spin_f_stop = QDoubleSpinBox()
        self.spin_f_stop.setRange(0.01, 100.0)
        self.spin_f_stop.setDecimals(4)
        self.spin_f_stop.setValue(8.0)
        self.spin_f_stop.setSuffix(" ГГц")

        self.spin_points = QSpinBox()
        self.spin_points.setRange(11, 50001)
        self.spin_points.setSingleStep(100)
        self.spin_points.setValue(801)

        self.combo_freq_unit = QComboBox()
        self.combo_freq_unit.addItems(["HZ", "MHZ", "GHZ"])
        self.combo_freq_unit.setCurrentText("HZ")

        self.combo_data_fmt = QComboBox()
        self.combo_data_fmt.addItems(["RI", "MA", "DB"])
        self.combo_data_fmt.setCurrentText("RI")

        self.spin_z0 = QDoubleSpinBox()
        self.spin_z0.setRange(1.0, 500.0)
        self.spin_z0.setValue(50.0)
        self.spin_z0.setSuffix(" Ом")

        self.combo_profile = QComboBox()
        self.combo_profile.addItems(HEADER_PROFILES)

        grid_form.addRow("Начальная частота:", self.spin_f_start)
        grid_form.addRow("Конечная частота:", self.spin_f_stop)
        grid_form.addRow("Количество точек:", self.spin_points)
        grid_form.addRow("Единица частоты в файле:", self.combo_freq_unit)
        grid_form.addRow("Формат записи S-параметров:", self.combo_data_fmt)
        grid_form.addRow("Волновое сопротивление R:", self.spin_z0)
        grid_form.addRow("Шаблон заголовка:", self.combo_profile)
        left_layout.addWidget(grid_group)

        # --- 2. Тип СВЧ-устройства и его физические параметры ---
        dev_group = QGroupBox("2. Параметры моделируемого СВЧ-объекта")
        dev_layout = QVBoxLayout(dev_group)

        type_form = QFormLayout()
        self.combo_device = QComboBox()
        self.combo_device.addItems(DEVICE_TYPES)
        type_form.addRow("Тип устройства:", self.combo_device)
        dev_layout.addLayout(type_form)

        self.stack_device = QStackedWidget()
        dev_layout.addWidget(self.stack_device)

        # Страница 0: Линия (L) / Перемычка (T) — включая l = 0 мм для LRT
        page_line = QWidget()
        form_line = QFormLayout(page_line)
        self.spin_line_len = QDoubleSpinBox()
        self.spin_line_len.setRange(0.0, 2000.0)
        self.spin_line_len.setValue(120.0)
        self.spin_line_len.setSuffix(" мм")
        self.spin_line_len.setToolTip("0 мм = прямое сквозное соединение переходов встык (T для LRT)")

        self.spin_eps = QDoubleSpinBox()
        self.spin_eps.setRange(1.0, 25.0)
        self.spin_eps.setDecimals(2)
        self.spin_eps.setValue(2.80)

        self.spin_loss = QDoubleSpinBox()
        self.spin_loss.setRange(0.0, 10.0)
        self.spin_loss.setDecimals(3)
        self.spin_loss.setValue(0.35)
        self.spin_loss.setSuffix(" дБ/(м·ГГц)")

        self.spin_line_refl = QDoubleSpinBox()
        self.spin_line_refl.setRange(0.0, 0.5)
        self.spin_line_refl.setDecimals(3)
        self.spin_line_refl.setSingleStep(0.005)
        self.spin_line_refl.setValue(0.015)

        form_line.addRow("Длина lp (0 = прямой стык T):", self.spin_line_len)
        form_line.addRow("Диэлектрическая проницаемость (ε_eff):", self.spin_eps)
        form_line.addRow("Погонные потери:", self.spin_loss)
        form_line.addRow("Отражение на стыках линии:", self.spin_line_refl)
        self.stack_device.addWidget(page_line)

        # Страница 1: Отражающая нагрузка R (КЗ / ХХ)
        page_reflect = QWidget()
        form_reflect = QFormLayout(page_reflect)

        self.combo_refl_type = QComboBox()
        self.combo_refl_type.addItems(list(REFLECT_TYPES.keys()))

        self.combo_refl_port = QComboBox()
        self.combo_refl_port.addItems(["both (Оба порта)", "port1 (Только Порт 1)", "port2 (Только Порт 2)"])

        self.spin_refl_mag = QDoubleSpinBox()
        self.spin_refl_mag.setRange(0.5, 1.0)
        self.spin_refl_mag.setDecimals(4)
        self.spin_refl_mag.setSingleStep(0.005)
        self.spin_refl_mag.setValue(0.9920)

        self.spin_refl_offset = QDoubleSpinBox()
        self.spin_refl_offset.setRange(0.0, 200.0)
        self.spin_refl_offset.setValue(0.0)
        self.spin_refl_offset.setSuffix(" мм")

        form_reflect.addRow("Режим нагрузки R:", self.combo_refl_type)
        form_reflect.addRow("Подключение к портам:", self.combo_refl_port)
        form_reflect.addRow("Модуль отражения |Γ|:", self.spin_refl_mag)
        form_reflect.addRow("Электрический вынос (offset):", self.spin_refl_offset)
        self.stack_device.addWidget(page_reflect)

        # Страница 2: Согласованная нагрузка (50 Ом)
        page_matched = QWidget()
        form_matched = QFormLayout(page_matched)
        self.spin_match_refl = QDoubleSpinBox()
        self.spin_match_refl.setRange(0.0, 0.3)
        self.spin_match_refl.setDecimals(4)
        self.spin_match_refl.setSingleStep(0.005)
        self.spin_match_refl.setValue(0.025)
        form_matched.addRow("Остаточное отражение |Γ|:", self.spin_match_refl)
        self.stack_device.addWidget(page_matched)

        # Страница 3: Полосовой фильтр (ППФ)
        page_filter = QWidget()
        form_filter = QFormLayout(page_filter)
        self.spin_f_center = QDoubleSpinBox()
        self.spin_f_center.setRange(0.1, 50.0)
        self.spin_f_center.setValue(4.5)
        self.spin_f_center.setSuffix(" ГГц")

        self.spin_bw = QDoubleSpinBox()
        self.spin_bw.setRange(0.05, 20.0)
        self.spin_bw.setValue(1.5)
        self.spin_bw.setSuffix(" ГГц")

        self.spin_order = QSpinBox()
        self.spin_order.setRange(1, 9)
        self.spin_order.setValue(3)

        form_filter.addRow("Центральная частота (f0):", self.spin_f_center)
        form_filter.addRow("Полоса пропускания (Δf):", self.spin_bw)
        form_filter.addRow("Порядок фильтра (N):", self.spin_order)
        self.stack_device.addWidget(page_filter)

        left_layout.addWidget(dev_group)

        # --- 3. Искажающие адаптеры (ИАА / ИАВ), шум и дефекты тракта ---
        adap_group = QGroupBox("3. Искажающие адаптеры (ИАА / ИАВ) и дефекты тракта")
        adap_form = QFormLayout(adap_group)

        self.chk_use_adapters = QCheckBox("Включить адаптеры [ИАА -> Объект/Мера -> ИАВ]")
        self.chk_use_adapters.setChecked(True)

        self.spin_adap_refl = QDoubleSpinBox()
        self.spin_adap_refl.setRange(0.0, 0.4)
        self.spin_adap_refl.setDecimals(3)
        self.spin_adap_refl.setSingleStep(0.01)
        self.spin_adap_refl.setValue(0.080)

        self.combo_defect = QComboBox()
        self.combo_defect.addItems(list(DEFECT_TYPES.keys()))

        self.spin_noise = QDoubleSpinBox()
        self.spin_noise.setRange(0.0, 0.01)
        self.spin_noise.setDecimals(6)
        self.spin_noise.setSingleStep(0.00005)
        self.spin_noise.setValue(0.00006)

        self.edit_custom_comment = QLineEdit("Measurements: Synthetic S2P")

        adap_form.addRow(self.chk_use_adapters)
        adap_form.addRow("Уровень отражения ИАА/ИАВ:", self.spin_adap_refl)
        adap_form.addRow("Дефект измерительного тракта:", self.combo_defect)
        adap_form.addRow("Тепловой шум прибора (СКО):", self.spin_noise)
        adap_form.addRow("Доп. комментарий (!):", self.edit_custom_comment)
        left_layout.addWidget(adap_group)

        # --- 4. Экспорт одиночного файла и калибровочной серии ---
        export_group = QGroupBox("4. Экспорт в файлы .s2p и калибровочные серии")
        export_layout = QVBoxLayout(export_group)

        self.btn_save_single = QPushButton("Сохранить текущий .s2p файл...")
        self.btn_save_single.setMinimumHeight(32)
        self.btn_save_single.clicked.connect(self.on_save_single_clicked)
        export_layout.addWidget(self.btn_save_single)

        series_form = QFormLayout()
        self.spin_series_t = QDoubleSpinBox()
        self.spin_series_t.setRange(0.0, 500.0)
        self.spin_series_t.setValue(30.0)
        self.spin_series_t.setSuffix(" мм")
        self.spin_series_t.setToolTip("0 мм для LRT (прямой стык), 20–30 мм для LTR (короткая линия)")

        self.spin_series_l = QDoubleSpinBox()
        self.spin_series_l.setRange(10.0, 2000.0)
        self.spin_series_l.setValue(120.0)
        self.spin_series_l.setSuffix(" мм")

        self.chk_split_r = QCheckBox("Разделить меру R на 2 файла (Порт 1 / Порт 2)")
        self.chk_split_r.setChecked(False)

        self.chk_save_gt = QCheckBox("Сохранять эталоны (IAA, IAB, DUT_x) в ground_truth/")
        self.chk_save_gt.setChecked(True)

        series_form.addRow("Длина T в серии (0 = LRT):", self.spin_series_t)
        series_form.addRow("Длина L в серии:", self.spin_series_l)
        series_form.addRow(self.chk_split_r)
        series_form.addRow(self.chk_save_gt)
        export_layout.addLayout(series_form)

        self.btn_save_series = QPushButton("Сгенерировать полную серию (T, L, R + Объект) в папку...")
        self.btn_save_series.setMinimumHeight(34)
        self.btn_save_series.clicked.connect(self.on_save_series_clicked)
        export_layout.addWidget(self.btn_save_series)

        left_layout.addWidget(export_group)
        left_layout.addStretch()

        scroll_area.setWidget(left_panel)
        splitter.addWidget(scroll_area)

        # ==================== ПРАВАЯ ПАНЕЛЬ: ЖИВОЙ ПРЕДПРОСМОТР ====================
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("Представление на предпросмотре:"))
        self.combo_view_mode = QComboBox()
        self.combo_view_mode.addItems(list(DISPLAY_MODES.keys()))
        self.combo_view_mode.currentIndexChanged.connect(self.replot_preview)
        top_bar.addWidget(self.combo_view_mode)

        self.btn_refresh = QPushButton("Обновить реализацию шума")
        self.btn_refresh.clicked.connect(self.update_preview)
        top_bar.addWidget(self.btn_refresh)
        top_bar.addStretch()
        right_layout.addLayout(top_bar)

        plots_widget = QWidget()
        plots_layout = QVBoxLayout(plots_widget)
        row1 = QHBoxLayout()
        row2 = QHBoxLayout()
        plots_layout.addLayout(row1)
        plots_layout.addLayout(row2)

        for param, target_row in [
            ("S11", row1),
            ("S21", row1),
            ("S12", row2),
            ("S22", row2),
        ]:
            pw = pg.PlotWidget(title=f"Предпросмотр {param}")
            pw.showGrid(x=True, y=True, alpha=0.3)
            pw.setLabel("bottom", "Частота", units="ГГц")
            pw.getAxis("left").enableAutoSIPrefix(False)
            pw.getAxis("bottom").enableAutoSIPrefix(False)
            pw.getPlotItem().setDownsampling(ds=True, auto=True, mode="peak") # type: ignore
            pw.getPlotItem().setClipToView(True) # type: ignore
            self.plot_widgets[param] = pw
            target_row.addWidget(pw)

        right_layout.addWidget(plots_widget, stretch=1)
        splitter.addWidget(right_panel)
        splitter.setSizes([490, 910])

        # Связываем изменения всех контролов с мгновенным обновлением графика
        self.combo_device.currentIndexChanged.connect(self.on_device_type_changed)
        for spin in [
            self.spin_f_start, self.spin_f_stop, self.spin_points, self.spin_z0,
            self.spin_line_len, self.spin_eps, self.spin_loss, self.spin_line_refl,
            self.spin_refl_mag, self.spin_refl_offset, self.spin_match_refl,
            self.spin_f_center, self.spin_bw, self.spin_order,
            self.spin_adap_refl, self.spin_noise,
        ]:
            spin.valueChanged.connect(self.update_preview)

        for combo in [self.combo_refl_type, self.combo_refl_port, self.combo_defect, self.combo_profile]:
            combo.currentIndexChanged.connect(self.update_preview)

        self.chk_use_adapters.stateChanged.connect(self.update_preview)

    # ==================== ЛОГИКА СИНТЕЗА И ПРЕДПРОСМОТРА ====================

    def on_device_type_changed(self, idx: int):
        self.stack_device.setCurrentIndex(idx)
        self.update_preview()

    def build_current_measurement(self) -> S2PMeasurement:
        f_start = min(self.spin_f_start.value(), self.spin_f_stop.value() - 0.001)
        f_stop = max(self.spin_f_stop.value(), f_start + 0.001)
        n_pts = self.spin_points.value()
        freq_ghz = np.linspace(f_start, f_stop, n_pts)

        dev_idx = self.combo_device.currentIndex()
        use_adapters = self.chk_use_adapters.isChecked()
        noise_std = self.spin_noise.value()
        defect_code = DEFECT_TYPES[self.combo_defect.currentText()]
        rng = np.random.default_rng()

        s_iaa = None
        s_iab = None
        if use_adapters:
            adap_r = self.spin_adap_refl.value()
            s_iaa = make_adapter_s_matrix(freq_ghz, 16.0, adap_r, defect_type=defect_code)
            s_iab = make_adapter_s_matrix(freq_ghz, 19.0, adap_r * 1.15, defect_type="none")

        if dev_idx == 0:
            # Линия передачи (L) или перемычка (T), включая l = 0 мм
            s_clean = make_line_s_matrix(
                freq_ghz,
                length_mm=self.spin_line_len.value(),
                eps_eff=self.spin_eps.value(),
                loss_db_per_m_ghz=self.spin_loss.value(),
                port_reflection=self.spin_line_refl.value(),
            )
            s_total = cascade_s_matrices([s_iaa, s_clean, s_iab]) if use_adapters else s_clean # type: ignore

        elif dev_idx == 1:
            # Отражающая нагрузка R (КЗ или ХХ), теперь корректно через ИАА/ИАВ!
            port_key = self.combo_refl_port.currentText().split()[0]
            refl_type = REFLECT_TYPES[self.combo_refl_type.currentText()]
            s_total = make_reflect_load_s_matrix(
                freq_ghz,
                active_port=port_key,
                reflect_type=refl_type,
                reflection_mag=self.spin_refl_mag.value(),
                offset_length_mm=self.spin_refl_offset.value(),
                s_iaa=s_iaa,
                s_iab=s_iab,
            )

        elif dev_idx == 2:
            # Согласованная нагрузка 50 Ом (также с учетом ИАА/ИАВ при включенном чекбоксе)
            s_total = make_reflect_load_s_matrix(
                freq_ghz,
                active_port="both",
                reflect_type="open",
                reflection_mag=self.spin_match_refl.value(),
                offset_length_mm=5.0,
                s_iaa=s_iaa,
                s_iab=s_iab,
            )

        else:
            # Полосовой фильтр (ППФ)
            s_clean = make_bandpass_filter_s_matrix(
                freq_ghz,
                f_center_ghz=self.spin_f_center.value(),
                bandwidth_ghz=self.spin_bw.value(),
                order=self.spin_order.value(),
            )
            s_total = cascade_s_matrices([s_iaa, s_clean, s_iab]) if use_adapters else s_clean # type: ignore

        s_total = add_vna_noise(s_total, noise_std, rng)

        profile_idx = self.combo_profile.currentIndex()
        now_en = datetime.now().strftime("%A, %B %d, %Y %H:%M:%S")
        now_ru = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
        extra_comm = self.edit_custom_comment.text().strip()

        if profile_idx == 0:
            comments = [
                "Agilent Technologies,N5222A,MY51421503,A.09.80.20",
                f"Date: {now_en}",
                "Correction: S11(Full 2 Port(1,2))",
                "S2P File: Measurements: S11, S21, S12, S22:",
            ]
        elif profile_idx == 1:
            comments = [
                "Ansys HFSS Version 2021.2.2",
                f"Date: {now_en}",
                f"Variables: lp = {self.spin_line_len.value()}mm, eps = {self.spin_eps.value()}, defect = {defect_code}",
            ]
        else:
            comments = [
                f"Date: {now_ru}",
                "Measurements: ZVoln 1port 2port",
            ]

        if extra_comm:
            comments.append(extra_comm)

        return S2PMeasurement(
            filepath=Path("preview.s2p"),
            name="preview.s2p",
            freq_ghz=freq_ghz,
            s_matrix=s_total,
            z0=self.spin_z0.value(),
            raw_format=self.combo_data_fmt.currentText(),
            raw_freq_unit=self.combo_freq_unit.currentText(),
            comments=comments,
        )

    def update_preview(self):
        self.current_meas = self.build_current_measurement()
        self.replot_preview()

    def _transform_complex(self, arr: np.ndarray, mode_code: str) -> np.ndarray:
        if mode_code == "DB":
            return 20.0 * np.log10(np.maximum(np.abs(arr), 1e-15))
        if mode_code == "MAG":
            return np.abs(arr)
        if mode_code == "RE":
            return np.real(arr)
        if mode_code == "IM":
            return np.imag(arr)
        if mode_code == "PHASE":
            return np.angle(arr, deg=True)
        if mode_code == "UPHASE":
            return np.rad2deg(np.unwrap(np.angle(arr)))
        return np.real(arr)

    def replot_preview(self):
        if self.current_meas is None:
            return

        mode_label = self.combo_view_mode.currentText()
        mode_code = DISPLAY_MODES[mode_label]
        pen = pg.mkPen(color="#1f77b4", width=1.6)

        for param, pw in self.plot_widgets.items():
            pw.clear()
            pw.setLabel("left", f"{param} — {mode_label}")
            y = self._transform_complex(self.current_meas.get_param(param), mode_code)
            pw.plot(self.current_meas.freq_ghz, y, pen=pen)

    # ==================== СОХРАНЕНИЕ ФАЙЛОВ ====================

    def on_save_single_clicked(self):
        if self.current_meas is None:
            self.update_preview()

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить сгенерированный .s2p файл",
            "synthetic_device.s2p",
            "Touchstone S2P (*.s2p);;Все файлы (*.*)",
        )
        if not file_path:
            return

        is_spl_x_style = self.combo_profile.currentIndex() == 2
        precision = 15 if is_spl_x_style else 8

        try:
            saved = save_s2p_file(
                self.current_meas, # type: ignore
                file_path,
                freq_unit=self.combo_freq_unit.currentText(),
                data_format=self.combo_data_fmt.currentText(),
                precision=precision,
                header_first=is_spl_x_style,
            )
            QMessageBox.information(
                self,
                "Файл сохранен",
                f"Файл успешно сгенерирован:\n{saved}\n\n"
                f"Точек: {self.current_meas.num_points}, формат: " # type: ignore
                f"{self.combo_freq_unit.currentText()} S {self.combo_data_fmt.currentText()}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))

    def on_save_series_clicked(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Выберите папку для сохранения полной калибровочной серии (T, L, R + Объект)"
        )
        if not folder:
            return

        f_start = min(self.spin_f_start.value(), self.spin_f_stop.value() - 0.001)
        f_stop = max(self.spin_f_stop.value(), f_start + 0.001)
        defect_code = DEFECT_TYPES[self.combo_defect.currentText()]
        refl_type = REFLECT_TYPES[self.combo_refl_type.currentText()]

        try:
            files = generate_calibration_series(
                output_dir=folder,
                f_start_ghz=f_start,
                f_stop_ghz=f_stop,
                num_points=self.spin_points.value(),
                t_length_mm=self.spin_series_t.value(),
                l_length_mm=self.spin_series_l.value(),
                eps_eff=self.spin_eps.value(),
                loss_db_per_m_ghz=self.spin_loss.value(),
                reflect_type=refl_type,
                reflect_mag=self.spin_refl_mag.value(),
                reflect_offset_mm=self.spin_refl_offset.value(),
                adap_refl=self.spin_adap_refl.value(),
                defect_type=defect_code,
                noise_std=self.spin_noise.value(),
                freq_unit=self.combo_freq_unit.currentText(),
                data_format=self.combo_data_fmt.currentText(),
                z0=self.spin_z0.value(),
                split_reflect_files=self.chk_split_r.isChecked(),
                save_ground_truth=self.chk_save_gt.isChecked(),
            )
            root_path = Path(folder)
            rel_names = "\n".join(f"• {p.relative_to(root_path)}" for p in files)
            QMessageBox.information(
                self,
                "Серия сгенерирована",
                f"В папке {folder} создана серия из {len(files)} файлов:\n\n{rel_names}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка генерации серии", str(exc))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = S2PGeneratorWindow()
    win.show()
    sys.exit(app.exec())