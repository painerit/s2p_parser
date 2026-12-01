from datetime import datetime
from pathlib import Path
from typing import List, Optional
import numpy as np

from s2p_loader import FREQ_MULTIPLIERS, S2PMeasurement


# ==============================================================================
# 1. ЭКСПОРТ И СОХРАНЕНИЕ В ФОРМАТ TOUCHSTONE (.S2P)
# ==============================================================================

def save_s2p_file(
    meas: S2PMeasurement,
    filepath: str | Path,
    freq_unit: Optional[str] = None,
    data_format: Optional[str] = None,
    precision: int = 8,
    header_first: bool = False,
) -> Path:
    """
    Векторизованное сохранение объекта S2PMeasurement в файл стандарта .s2p.
    - precision=8 подходит для имитации прибора Agilent N5222A.
    - precision=15 и header_first=True повторяют формат файлов spl_x (concat4).
    """
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    f_unit = (freq_unit or meas.raw_freq_unit).upper()
    d_fmt = (data_format or meas.raw_format).upper()

    if f_unit not in FREQ_MULTIPLIERS:
        raise ValueError(f"Неподдерживаемая единица частоты: {f_unit}")

    freq_scaled = meas.freq_ghz / FREQ_MULTIPLIERS[f_unit]

    # Строгий порядок стандарта Touchstone: S11, S21, S12, S22
    s_flat = np.column_stack([
        meas.s_matrix[:, 0, 0],  # S11
        meas.s_matrix[:, 1, 0],  # S21
        meas.s_matrix[:, 0, 1],  # S12
        meas.s_matrix[:, 1, 1],  # S22
    ])

    if d_fmt == "RI":
        c1 = np.real(s_flat)
        c2 = np.imag(s_flat)
    elif d_fmt == "MA":
        c1 = np.abs(s_flat)
        c2 = np.angle(s_flat, deg=True)
    elif d_fmt == "DB":
        mag = np.maximum(np.abs(s_flat), 1e-15)
        c1 = 20.0 * np.log10(mag)
        c2 = np.angle(s_flat, deg=True)
    else:
        raise ValueError(f"Неподдерживаемый формат данных: {d_fmt}")

    table = np.zeros((meas.num_points, 9), dtype=np.float64)
    table[:, 0] = freq_scaled
    table[:, 1::2] = c1
    table[:, 2::2] = c2

    option_line = f"# {f_unit} S {d_fmt} R {meas.z0:g}"
    comment_lines = [f"! {c}" if not c.startswith("!") else c for c in meas.comments]

    header_lines: List[str] = []
    if header_first:
        header_lines.append(option_line)
        header_lines.extend(comment_lines)
    else:
        header_lines.extend(comment_lines)
        header_lines.append(option_line)

    freq_fmt = "%.0f" if f_unit == "HZ" else f"%.{min(precision, 6)}g"
    val_fmt = f"%.{precision}g"
    fmt_list = [freq_fmt] + [val_fmt] * 8

    with out_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(header_lines) + "\n")
        np.savetxt(f, table, fmt=fmt_list, delimiter=" ")

    return out_path


# ==============================================================================
# 2. КАСКАДИРОВАНИЕ ЧЕТЫРЕХПОЛЮСНИКОВ И ВКЛЮЧЕНИЕ ОДНОПОРТОВЫХ НАГРУЗОК
# ==============================================================================

def s_to_t(s: np.ndarray) -> np.ndarray:
    """Перевод матрицы рассеяния S (N, 2, 2) в волновую матрицу передачи T (N, 2, 2)."""
    s11, s12 = s[:, 0, 0], s[:, 0, 1]
    s21, s22 = s[:, 1, 0], s[:, 1, 1]
    det_s = s11 * s22 - s12 * s21

    t = np.zeros_like(s, dtype=np.complex128)
    t[:, 0, 0] = -det_s / s21
    t[:, 0, 1] = s11 / s21
    t[:, 1, 0] = -s22 / s21
    t[:, 1, 1] = 1.0 / s21
    return t


def t_to_s(t: np.ndarray) -> np.ndarray:
    """Обратный перевод волновой матрицы передачи T (N, 2, 2) в матрицу S (N, 2, 2)."""
    t11, t12 = t[:, 0, 0], t[:, 0, 1]
    t21, t22 = t[:, 1, 0], t[:, 1, 1]
    det_t = t11 * t22 - t12 * t21

    s = np.zeros_like(t, dtype=np.complex128)
    s[:, 0, 0] = t12 / t22
    s[:, 0, 1] = det_t / t22
    s[:, 1, 0] = 1.0 / t22
    s[:, 1, 1] = -t21 / t22
    return s


def cascade_s_matrices(s_list: List[np.ndarray]) -> np.ndarray:
    """Последовательное соединение двухпортовых звеньев (например: ИАА -> Объект -> ИАВ)."""
    t_total = s_to_t(s_list[0])
    for s_next in s_list[1:]:
        t_total = t_total @ s_to_t(s_next)
    return t_to_s(t_total)


def embed_one_port_loads(
    s_iaa: np.ndarray,
    s_iab: np.ndarray,
    gamma_a: np.ndarray,
    gamma_b: np.ndarray,
) -> np.ndarray:
    """
    Рассчитывает матрицу рассеяния, измеряемую ВАЦ, когда к внутреннему выходу
    адаптера ИАА (Порт 2 ИАА) подключена нагрузка gamma_a, а к внутреннему входу
    адаптера ИАВ (Порт 1 ИАВ) подключена нагрузка gamma_b (схема R на Рис. 2.1):

        Порт 1 -> [ИАА] -> (gamma_a)     (gamma_b) <- [ИАВ] <- Порт 2

    Сквозной связи между портами нет (S21 = S12 = 0 до добавления шума ВАЦ).
    """
    n = s_iaa.shape[0]
    s_meas = np.zeros((n, 2, 2), dtype=np.complex128)

    s_meas[:, 0, 0] = s_iaa[:, 0, 0] + (
        s_iaa[:, 0, 1] * s_iaa[:, 1, 0] * gamma_a
    ) / (1.0 - s_iaa[:, 1, 1] * gamma_a)

    s_meas[:, 1, 1] = s_iab[:, 1, 1] + (
        s_iab[:, 1, 0] * s_iab[:, 0, 1] * gamma_b
    ) / (1.0 - s_iab[:, 0, 0] * gamma_b)

    return s_meas


def add_vna_noise(
    s_matrix: np.ndarray,
    noise_std: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Добавляет комплексный гауссов тепловой шум приемников ВАЦ ко всем S-параметрам."""
    if noise_std <= 0.0:
        return s_matrix.copy()
    if rng is None:
        rng = np.random.default_rng()
    noise = noise_std * (
        rng.standard_normal(s_matrix.shape) + 1j * rng.standard_normal(s_matrix.shape)
    )
    return s_matrix + noise


# ==============================================================================
# 3. ФИЗИЧЕСКИЕ МОДЕЛИ СВЧ-УСТРОЙСТВ И КАЛИБРОВОЧНЫХ МЕР (L, T, R, ФИЛЬТРЫ)
# ==============================================================================

def make_line_s_matrix(
    freq_ghz: np.ndarray,
    length_mm: float,
    eps_eff: float = 2.8,
    loss_db_per_m_ghz: float = 0.35,
    port_reflection: float = 0.015,
) -> np.ndarray:
    """
    Моделирует линию передачи (L) или перемычку (T) заданной длины length_mm.
    При length_mm <= 0 возвращает идеальное прямое сквозное соединение (Thru нулевой длины).
    """
    n = len(freq_ghz)
    s = np.zeros((n, 2, 2), dtype=np.complex128)

    if length_mm <= 0.0:
        s[:, 1, 0] = 1.0 + 0.0j
        s[:, 0, 1] = 1.0 + 0.0j
        return s

    c0 = 299.792458  # мм/нс
    beta = 2.0 * np.pi * freq_ghz * np.sqrt(eps_eff) / c0
    alpha_db = (loss_db_per_m_ghz * 1e-3) * freq_ghz * length_mm
    loss_lin = 10.0 ** (-alpha_db / 20.0)

    exp_gamma = loss_lin * np.exp(-1j * beta * length_mm)

    r = port_reflection
    denom = 1.0 - (r ** 2) * (exp_gamma ** 2)
    s11 = r * (1.0 - exp_gamma ** 2) / denom
    s21 = (1.0 - r ** 2) * exp_gamma / denom

    s[:, 0, 0] = s11
    s[:, 1, 0] = s21
    s[:, 0, 1] = s21
    s[:, 1, 1] = s11
    return s


def make_one_port_gamma(
    freq_ghz: np.ndarray,
    reflection_mag: float = 0.992,
    offset_length_mm: float = 0.0,
    reflect_type: str = "short",  # "short" (КЗ, знак -1) или "open" (ХХ, знак +1)
    eps_eff: float = 1.0,
) -> np.ndarray:
    """
    Возвращает комплексный коэффициент отражения Gamma(f) однопортовой нагрузки:
    - reflect_type="short": короткое замыкание (КЗ), фаза около -180° на нулевом выносе;
    - reflect_type="open":  холостой ход (ХХ), фаза около 0° на нулевом выносе.
    """
    if reflect_type not in ("short", "open"):
        raise ValueError(f"Неизвестный тип отражателя: {reflect_type}")

    sign = -1.0 if reflect_type == "short" else 1.0
    c0 = 299.792458
    phase = -4.0 * np.pi * freq_ghz * np.sqrt(eps_eff) * offset_length_mm / c0
    return sign * reflection_mag * np.exp(1j * phase)


def make_reflect_load_s_matrix(
    freq_ghz: np.ndarray,
    active_port: str = "both",  # "port1", "port2" или "both"
    reflect_type: str = "short",  # "short" (КЗ) или "open" (ХХ)
    reflection_mag: float = 0.992,
    offset_length_mm: float = 0.0,
    matched_reflection_mag: float = 0.14,
    s_iaa: Optional[np.ndarray] = None,
    s_iab: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Моделирует отражающую меру R (КЗ или ХХ).
    Если переданы s_iaa и s_iab, нагрузки подключаются к внутренним выходам адаптеров
    (физически корректное измерение меры R с прибора).
    """
    gamma_refl = make_one_port_gamma(
        freq_ghz,
        reflection_mag=reflection_mag,
        offset_length_mm=offset_length_mm,
        reflect_type=reflect_type,
    )
    gamma_matched = make_one_port_gamma(
        freq_ghz,
        reflection_mag=matched_reflection_mag,
        offset_length_mm=offset_length_mm * 0.5,
        reflect_type="open",
    )

    gamma_a = gamma_refl if active_port in ("port1", "both") else gamma_matched
    gamma_b = gamma_refl if active_port in ("port2", "both") else gamma_matched

    if s_iaa is not None and s_iab is not None:
        return embed_one_port_loads(s_iaa, s_iab, gamma_a, gamma_b)

    n = len(freq_ghz)
    s = np.zeros((n, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = gamma_a
    s[:, 1, 1] = gamma_b
    return s


def make_bandpass_filter_s_matrix(
    freq_ghz: np.ndarray,
    f_center_ghz: float = 4.5,
    bandwidth_ghz: float = 1.5,
    order: int = 3,
) -> np.ndarray:
    """Моделирует полосовой фильтр (ППФ) с полосой пропускания и крутыми скатами."""
    x = (freq_ghz - f_center_ghz) / (0.5 * bandwidth_ghz)
    ripple = 0.15 * np.cos(order * np.arccos(np.clip(x, -1.0, 1.0)))
    pole_factor = np.where(np.abs(x) <= 1.0, ripple, (x ** order))

    s21_mag = 1.0 / np.sqrt(1.0 + 0.25 * (pole_factor ** 2))
    s11_mag = np.sqrt(np.maximum(1.0 - s21_mag ** 2, 1e-6))

    phase_s21 = -order * np.arctan(x) - 0.4 * np.pi * freq_ghz
    phase_s11 = phase_s21 + 0.5 * np.pi

    s = np.zeros((len(freq_ghz), 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s11_mag * np.exp(1j * phase_s11) * 0.98
    s[:, 1, 0] = s21_mag * np.exp(1j * phase_s21) * 0.97
    s[:, 0, 1] = s[:, 1, 0]
    s[:, 1, 1] = s[:, 0, 0]
    return s


def make_adapter_s_matrix(
    freq_ghz: np.ndarray,
    electrical_len_mm: float = 18.0,
    reflection_level: float = 0.08,
    defect_type: str = "none",  # "none", "loose_connector", "cable_break"
) -> np.ndarray:
    """
    Генерирует матрицу искажающего адаптера (ИАА или ИАВ).
    Позволяет внедрить контролируемый дефект тракта для обучения нейросети (Этап 3).
    """
    s_adap = make_line_s_matrix(
        freq_ghz,
        length_mm=electrical_len_mm,
        eps_eff=2.1,
        loss_db_per_m_ghz=0.5,
        port_reflection=reflection_level,
    )

    if defect_type == "loose_connector":
        defect_r = np.clip(0.04 * freq_ghz, 0.0, 0.45)
        s_adap[:, 0, 0] += defect_r * np.exp(-1j * 0.8 * freq_ghz)
        s_adap[:, 1, 0] *= np.sqrt(1.0 - defect_r ** 2)
        s_adap[:, 0, 1] = s_adap[:, 1, 0]

    elif defect_type == "cable_break":
        f_res = 0.5 * (freq_ghz[0] + freq_ghz[-1])
        notch = 1.0 - 0.35 * np.exp(-((freq_ghz - f_res) / 0.35) ** 2)
        s_adap[:, 1, 0] *= notch
        s_adap[:, 0, 1] *= notch
        s_adap[:, 0, 0] += (1.0 - notch) * 0.5

    return s_adap


# ==============================================================================
# 4. ПАКЕТНАЯ ГЕНЕРАЦИЯ КАЛИБРОВОЧНОЙ СЕРИИ (T, L, R + DUT + ЭТАЛОНЫ)
# ==============================================================================

def generate_calibration_series(
    output_dir: str | Path,
    f_start_ghz: float = 1.0,
    f_stop_ghz: float = 8.0,
    num_points: int = 801,
    t_length_mm: float = 30.0,
    l_length_mm: float = 120.0,
    eps_eff: float = 2.8,
    loss_db_per_m_ghz: float = 0.35,
    reflect_type: str = "short",
    reflect_mag: float = 0.992,
    reflect_offset_mm: float = 0.0,
    adap_refl: float = 0.08,
    defect_type: str = "none",
    noise_std: float = 6e-5,
    freq_unit: str = "HZ",
    data_format: str = "RI",
    z0: float = 50.0,
    split_reflect_files: bool = False,
    save_ground_truth: bool = True,
    seed: Optional[int] = None,
) -> List[Path]:
    """
    Создает физически согласованную серию .s2p файлов на единой сетке частот
    с общими искажающими адаптерами ИАА и ИАВ для всех мер:
    - T_{t_length_mm}mm.s2p (при 0 мм — прямой стык LRT, иначе перемычка LTR)
    - L_{l_length_mm}mm.s2p (длинная линия L)
    - R_{reflect_type}_both.s2p (или пара R_port1 / R_port2 при split_reflect_files=True)
    - DUT_filter_raw.s2p («сырое» измерение фильтра в адаптерах)
    В подпапку ground_truth/ сохраняются истинные матрицы:
    - IAA_true.s2p, IAB_true.s2p, DUT_x_clean.s2p, L_x_clean.s2p, T_x_clean.s2p.
    """
    out_folder = Path(output_dir)
    out_folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    freq_ghz = np.linspace(f_start_ghz, f_stop_ghz, num_points)
    now_en = datetime.now().strftime("%A, %B %d, %Y %H:%M:%S")
    now_ru = datetime.now().strftime("%d.%m.%Y %H:%M:%S")

    # Единые искажающие адаптеры для всей серии (несимметричные: ИАА != ИАВ)
    s_iaa = make_adapter_s_matrix(
        freq_ghz, electrical_len_mm=16.0, reflection_level=adap_refl, defect_type=defect_type
    )
    s_iab = make_adapter_s_matrix(
        freq_ghz, electrical_len_mm=19.0, reflection_level=adap_refl * 1.15, defect_type="none"
    )

    # Истинные (чистые) матрицы мер и исследуемого устройства
    s_thru_clean = make_line_s_matrix(
        freq_ghz, length_mm=t_length_mm, eps_eff=eps_eff, loss_db_per_m_ghz=loss_db_per_m_ghz,
        port_reflection=0.0,
    )
    s_line_clean = make_line_s_matrix(
        freq_ghz, length_mm=l_length_mm, eps_eff=eps_eff, loss_db_per_m_ghz=loss_db_per_m_ghz,
        port_reflection=0.0,
    )
    f_mid = 0.5 * (f_start_ghz + f_stop_ghz)
    bw = max(0.25 * (f_stop_ghz - f_start_ghz), 0.2)
    s_dut_clean = make_bandpass_filter_s_matrix(freq_ghz, f_center_ghz=f_mid, bandwidth_ghz=bw, order=3)

    # «Сырые» измерения с прибора (внутри адаптеров ИАА и ИАВ + шум ВАЦ)
    s_thru_raw = add_vna_noise(cascade_s_matrices([s_iaa, s_thru_clean, s_iab]), noise_std, rng)
    s_line_raw = add_vna_noise(cascade_s_matrices([s_iaa, s_line_clean, s_iab]), noise_std, rng)
    s_dut_raw = add_vna_noise(cascade_s_matrices([s_iaa, s_dut_clean, s_iab]), noise_std, rng)

    base_comments = [
        "Agilent Technologies,N5222A,MY51421503,A.09.80.20",
        f"Date: {now_en}",
        "Correction: S11(Full 2 Port(1,2))",
        f"Variables: T={t_length_mm:g}mm, L={l_length_mm:g}mm, R={reflect_type}, defect={defect_type}",
    ]

    t_fname = "T_0mm_direct.s2p" if t_length_mm <= 0.0 else f"T_{t_length_mm:g}mm.s2p"
    l_fname = f"L_{l_length_mm:g}mm.s2p"

    raw_datasets = [
        (t_fname, s_thru_raw, "T (Перемычка)"),
        (l_fname, s_line_raw, "L (Линия)"),
        ("DUT_filter_raw.s2p", s_dut_raw, "Объект (DUT)"),
    ]

    if split_reflect_files:
        s_r1 = add_vna_noise(
            make_reflect_load_s_matrix(
                freq_ghz,
                active_port="port1",
                reflect_type=reflect_type,
                reflection_mag=reflect_mag,
                offset_length_mm=reflect_offset_mm,
                s_iaa=s_iaa,
                s_iab=s_iab,
            ),
            noise_std,
            rng,
        )
        s_r2 = add_vna_noise(
            make_reflect_load_s_matrix(
                freq_ghz,
                active_port="port2",
                reflect_type=reflect_type,
                reflection_mag=reflect_mag,
                offset_length_mm=reflect_offset_mm,
                s_iaa=s_iaa,
                s_iab=s_iab,
            ),
            noise_std,
            rng,
        )
        raw_datasets.append((f"R_{reflect_type}_port1.s2p", s_r1, "R (Нагрузка)"))
        raw_datasets.append((f"R_{reflect_type}_port2.s2p", s_r2, "R (Нагрузка)"))
    else:
        s_r_both = add_vna_noise(
            make_reflect_load_s_matrix(
                freq_ghz,
                active_port="both",
                reflect_type=reflect_type,
                reflection_mag=reflect_mag,
                offset_length_mm=reflect_offset_mm,
                s_iaa=s_iaa,
                s_iab=s_iab,
            ),
            noise_std,
            rng,
        )
        raw_datasets.append((f"R_{reflect_type}_both.s2p", s_r_both, "R (Нагрузка)"))

    saved_files: List[Path] = []
    for fname, s_mat, role in raw_datasets:
        meas = S2PMeasurement(
            filepath=out_folder / fname,
            name=fname,
            freq_ghz=freq_ghz,
            s_matrix=s_mat,
            z0=z0,
            raw_format=data_format,
            raw_freq_unit=freq_unit,
            comments=base_comments,
            role=role,
        )
        saved_files.append(
            save_s2p_file(
                meas,
                out_folder / fname,
                freq_unit=freq_unit,
                data_format=data_format,
                precision=8,
                header_first=False,
            )
        )

    # Сохраняем эталонные («истинные») матрицы в отдельную подпапку ground_truth/
    if save_ground_truth:
        gt_folder = out_folder / "ground_truth"
        gt_comments = [
            f"Date: {now_ru}",
            "Measurements: Ground Truth Reference (no VNA noise)",
            f"Variables: T={t_length_mm:g}mm, L={l_length_mm:g}mm, R={reflect_type}, defect={defect_type}",
        ]
        gt_datasets = [
            ("IAA_true.s2p", s_iaa, "Эталон ИАА"),
            ("IAB_true.s2p", s_iab, "Эталон ИАВ"),
            ("DUT_x_clean.s2p", s_dut_clean, "Объект (DUT)"),
            ("L_x_clean.s2p", s_line_clean, "L (Линия)"),
            ("T_x_clean.s2p", s_thru_clean, "T (Перемычка)"),
        ]
        for fname, s_mat, role in gt_datasets:
            meas = S2PMeasurement(
                filepath=gt_folder / fname,
                name=fname,
                freq_ghz=freq_ghz,
                s_matrix=s_mat,
                z0=z0,
                raw_format="RI",
                raw_freq_unit="GHZ",
                comments=gt_comments,
                role=role,
            )
            saved_files.append(
                save_s2p_file(
                    meas,
                    gt_folder / fname,
                    freq_unit="GHZ",
                    data_format="RI",
                    precision=15,
                    header_first=True,
                )
            )

    return saved_files


if __name__ == "__main__":
    files = generate_calibration_series("./synthetic_series_ltr", t_length_mm=30.0, l_length_mm=120.0)
    print(f"Сгенерирована серия из {len(files)} файлов:")
    for p in files:
        print(" ->", p)