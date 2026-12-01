from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline
from scipy.signal import find_peaks

from s2p_loader import S2PMeasurement


@dataclass
class CalibrationResult:
    """Полный результат вторичной калибровки для отображения и экспорта."""
    method: str
    spline_type: str
    freq_ghz: np.ndarray
    # Адаптеры в портовой нотации методички (1 = коаксиал ВАЦ, 2 = линия/объект)
    s_iaa: np.ndarray
    s_iab: np.ndarray
    # Адаптер ИАВ в сквозной нотации каскада (1 = объект, 2 = Порт 2 ВАЦ)
    s_iab_cascade: np.ndarray
    # Данные для построения графиков «средней линии» (как на Рис. 2.2 методички)
    raw_l_s11: np.ndarray
    raw_l_s22: np.ndarray
    midline_a_akima: np.ndarray
    midline_a_cubic: np.ndarray
    midline_b_akima: np.ndarray
    midline_b_cubic: np.ndarray
    nodes_freq: np.ndarray
    nodes_s11a: np.ndarray
    nodes_s11b: np.ndarray
    # Очищенный коэффициент передачи разностной линии T(f) = S^{Lx}_{21} (ф. 2.8)
    s_lx_21: Optional[np.ndarray] = None
    # Очищенные объекты S_x (имя исходного файла -> S2PMeasurement)
    cleaned_duts: Dict[str, S2PMeasurement] = field(default_factory=dict)
    report_lines: List[str] = field(default_factory=list)


# ==============================================================================
# 1. ВСПОМОГАТЕЛЬНЫЕ МАТЕМАТИЧЕСКИЕ УТИЛИТЫ
# ==============================================================================

def _det2x2(s: np.ndarray) -> np.ndarray:
    """Определитель матрицы 2x2 на каждой частотной точке: S11*S22 - S12*S21."""
    return s[:, 0, 0] * s[:, 1, 1] - s[:, 0, 1] * s[:, 1, 0]


def _swap_ports(s: np.ndarray) -> np.ndarray:
    """Меняет местами Порт 1 и Порт 2 (перевод ИАВ между нотацией методички и каскадом)."""
    out = np.empty_like(s)
    out[:, 0, 0] = s[:, 1, 1]
    out[:, 0, 1] = s[:, 1, 0]
    out[:, 1, 0] = s[:, 0, 1]
    out[:, 1, 1] = s[:, 0, 0]
    return out


def _interp_complex_linear(f_new: np.ndarray, f_old: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.interp(f_new, f_old, np.real(y)) + 1j * np.interp(f_new, f_old, np.imag(y))


def resample_s_matrix(meas: S2PMeasurement, target_freq_ghz: np.ndarray) -> np.ndarray:
    """Приводит матрицу S к общей частотной сетке target_freq_ghz при необходимости."""
    if len(meas.freq_ghz) == len(target_freq_ghz) and np.allclose(meas.freq_ghz, target_freq_ghz, rtol=0, atol=1e-9):
        return meas.s_matrix.copy()

    out = np.zeros((len(target_freq_ghz), 2, 2), dtype=np.complex128)
    for r in range(2):
        for c in range(2):
            out[:, r, c] = _interp_complex_linear(target_freq_ghz, meas.freq_ghz, meas.s_matrix[:, r, c])
    return out


def continuous_sqrt(z: np.ndarray, freq_ghz: np.ndarray, expected_dc_sign: float = 1.0) -> np.ndarray:
    """
    Непрерывный комплексный квадратный корень без скачков на разрезе ±pi.
    Знак ветви фиксируется по линейной экстраполяции фазы к f = 0 ГГц
    (для КЗ expected_dc_sign = -1.0, для ХХ expected_dc_sign = +1.0).
    """
    mag = np.sqrt(np.maximum(np.abs(z), 1e-30))
    phase = 0.5 * np.unwrap(np.angle(z))

    # Определяем знак ветви по экстраполяции фазы к нулевой частоте
    if len(freq_ghz) >= 2:
        k_fit = max(2, min(len(freq_ghz), max(10, len(freq_ghz) // 4)))
        coeffs = np.polyfit(freq_ghz[:k_fit], phase[:k_fit], 1)
        dc_phase = float(coeffs[1])
    else:
        dc_phase = float(phase[0])

    dc_vec = np.exp(1j * dc_phase)
    res = mag * np.exp(1j * phase)
    if np.real(dc_vec) * expected_dc_sign < 0.0:
        res = -res
    return res


def find_quarter_wave_nodes(freq_ghz: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    Находит частоты f_n, в которых arg(z) -> ±pi/2 (формулы 2.4 и 2.9 методички),
    т.е. пересечения нечетных кратных pi/2 с субсеточной линейной интерполяцией.
    """
    phi = np.unwrap(np.angle(z))
    u = phi / np.pi - 0.5  # целые значения u соответствуют phi = (k + 0.5) * pi
    min_gap = 1e-5 * max(freq_ghz[-1] - freq_ghz[0], 1e-9)

    nodes: List[float] = []
    for i in range(len(freq_ghz) - 1):
        u0, u1 = float(u[i]), float(u[i + 1])
        if u0 == u1:
            continue
        lo, hi = (u0, u1) if u0 < u1 else (u1, u0)
        k_start = int(np.ceil(lo))
        k_end = int(np.floor(hi))
        for k in range(k_start, k_end + 1):
            t = (k - u0) / (u1 - u0)
            if 0.0 <= t <= 1.0:
                f_cross = float(freq_ghz[i] + t * (freq_ghz[i + 1] - freq_ghz[i]))
                if not nodes or abs(f_cross - nodes[-1]) > min_gap:
                    nodes.append(f_cross)

    return np.array(sorted(nodes), dtype=np.float64)


def interpolate_complex_spline(
    f_nodes: np.ndarray,
    y_nodes: np.ndarray,
    freq_ghz: np.ndarray,
    method: str = "akima",
) -> np.ndarray:
    """
    Кусочная интерполяция комплексной функции на всю сетку частот (Шаг 3 методички):
    - method='akima': сплайн Акимы (Akima1DInterpolator, устойчив к выбросам)
    - method='cubic': кубический сплайн (CubicSpline)
    """
    n = len(f_nodes)
    if n == 0:
        return np.zeros(len(freq_ghz), dtype=np.complex128)
    if n == 1:
        return np.full(len(freq_ghz), y_nodes[0], dtype=np.complex128)
    if n == 2:
        re = np.polyval(np.polyfit(f_nodes, np.real(y_nodes), 1), freq_ghz)
        im = np.polyval(np.polyfit(f_nodes, np.imag(y_nodes), 1), freq_ghz)
        return re + 1j * im

    if method == "cubic":
        spl_re = CubicSpline(f_nodes, np.real(y_nodes), bc_type="not-a-knot", extrapolate=True)
        spl_im = CubicSpline(f_nodes, np.imag(y_nodes), bc_type="not-a-knot", extrapolate=True)
        return spl_re(freq_ghz) + 1j * spl_im(freq_ghz)

    spl_re = Akima1DInterpolator(f_nodes, np.real(y_nodes))
    spl_im = Akima1DInterpolator(f_nodes, np.imag(y_nodes))
    return spl_re(freq_ghz, extrapolate=True) + 1j * spl_im(freq_ghz, extrapolate=True)


def extract_midline_envelope(freq_ghz: np.ndarray, y_complex: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Выделяет плавную «среднюю линию» из осциллирующей зависимости S^L_11 или S^L_22
    (для методов LR, LRT и Экспресс) как полусумму верхней и нижней огибающих.
    Возвращает кортеж (midline_akima, midline_cubic).
    """
    def _midline_real(r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        amp = float(np.ptp(r))
        prom = max(amp * 0.04, 1e-6)
        min_dist = max(3, len(r) // 120)

        peaks_hi, _ = find_peaks(r, prominence=prom, distance=min_dist)
        peaks_lo, _ = find_peaks(-r, prominence=prom, distance=min_dist)

        if len(peaks_hi) >= 3 and len(peaks_lo) >= 3:
            up_ak = interpolate_complex_spline(freq_ghz[peaks_hi], r[peaks_hi].astype(np.complex128), freq_ghz, "akima").real # type: ignore
            lo_ak = interpolate_complex_spline(freq_ghz[peaks_lo], r[peaks_lo].astype(np.complex128), freq_ghz, "akima").real # type: ignore
            up_cu = interpolate_complex_spline(freq_ghz[peaks_hi], r[peaks_hi].astype(np.complex128), freq_ghz, "cubic").real # type: ignore
            lo_cu = interpolate_complex_spline(freq_ghz[peaks_lo], r[peaks_lo].astype(np.complex128), freq_ghz, "cubic").real # type: ignore
            return 0.5 * (up_ak + lo_ak), 0.5 * (up_cu + lo_cu)

        # Запасной вариант при малом числе периодов осцилляций: скользящее среднее
        win = max(5, (len(r) // 8) | 1)
        kernel = np.ones(win) / win
        pad = win // 2
        smoothed = np.convolve(np.pad(r, pad, mode="edge"), kernel, mode="valid")[:len(r)]
        return smoothed, smoothed

    re_ak, re_cu = _midline_real(np.real(y_complex))
    im_ak, im_cu = _midline_real(np.imag(y_complex))
    return re_ak + 1j * im_ak, re_cu + 1j * im_cu


def combine_reflect_measurements(
    r_list: List[S2PMeasurement],
    target_freq_ghz: np.ndarray,
) -> np.ndarray:
    """
    Собирает единую матрицу отражающей меры S^R из одного двухпортового файла
    (КЗ/ХХ на обоих портах) или из пары раздельных файлов (Порт 1 + Порт 2).
    """
    if len(r_list) == 1:
        return resample_s_matrix(r_list[0], target_freq_ghz)

    mats = [resample_s_matrix(m, target_freq_ghz) for m in r_list]
    # Выбираем файл с максимальным средним |S11| для Порта 1 и с максимальным |S22| для Порта 2
    idx_p1 = int(np.argmax([np.mean(np.abs(m[:, 0, 0])) for m in mats]))
    idx_p2 = int(np.argmax([np.mean(np.abs(m[:, 1, 1])) for m in mats]))

    s_r = np.zeros((len(target_freq_ghz), 2, 2), dtype=np.complex128)
    s_r[:, 0, 0] = mats[idx_p1][:, 0, 0]
    s_r[:, 1, 1] = mats[idx_p2][:, 1, 1]
    return s_r


# ==============================================================================
# 2. СТРОГИЕ ФОРМУЛЫ ЭКСТРАКЦИИ ИЗ МЕТОДИЧКИ (2.8) И (2.10)
# ==============================================================================

def extract_lx_s21(s_l: np.ndarray, s_iaa: np.ndarray, s_iab: np.ndarray) -> np.ndarray:
    """
    Формула (2.8) методички (Шаг 6 LTR-метода):
    Вычисление коэффициента передачи T(f) = S^{Lx}_{21} экстракцией параметров
    искажающих адаптеров ИАА (s_iaa) и ИАВ (s_iab) из L-соединения.
    """
    det_sl = _det2x2(s_l)
    det_sa = _det2x2(s_iaa)
    det_sb = _det2x2(s_iab)

    sa22 = s_iaa[:, 1, 1]
    sa12 = s_iaa[:, 0, 1]
    sb22 = s_iab[:, 1, 1]
    sb21 = s_iab[:, 1, 0]

    term1 = sa22 * (sb22 * det_sl - s_l[:, 0, 0] * det_sb)
    term2 = (det_sb - s_l[:, 1, 1] * sb22) * det_sa
    denom = term1 + term2
    return (s_l[:, 1, 0] * sa12 * sb21) / denom


def deembed_dut(s_meas: np.ndarray, s_iaa: np.ndarray, s_iab: np.ndarray) -> np.ndarray:
    """
    Формула (2.10) методички:
    Исключение параметров искажающих адаптеров ИАА и ИАВ из «сырой» матрицы S
    для получения истинной матрицы исследуемого объекта S_x.
    """
    det_s = _det2x2(s_meas)
    det_sa = _det2x2(s_iaa)
    det_sb = _det2x2(s_iab)

    s11, s12 = s_meas[:, 0, 0], s_meas[:, 0, 1]
    s21, s22 = s_meas[:, 1, 0], s_meas[:, 1, 1]

    sa11, sa12 = s_iaa[:, 0, 0], s_iaa[:, 0, 1]
    sa21, sa22 = s_iaa[:, 1, 0], s_iaa[:, 1, 1]

    sb11, sb12 = s_iab[:, 0, 0], s_iab[:, 0, 1]
    sb21, sb22 = s_iab[:, 1, 0], s_iab[:, 1, 1]

    denom = sa22 * (sb22 * det_s - s11 * det_sb) + (det_sb - s22 * sb22) * det_sa

    s_x = np.zeros_like(s_meas, dtype=np.complex128)
    s_x[:, 0, 0] = ((det_s - sa11 * s22) * sb22 - (s11 - sa11) * det_sb) / denom
    s_x[:, 1, 0] = (s21 * sa12 * sb21) / denom
    s_x[:, 0, 1] = (s12 * sa21 * sb12) / denom
    s_x[:, 1, 1] = ((det_s - sb11 * s11) * sa22 - (s22 - sb11) * det_sa) / denom
    return s_x


# ==============================================================================
# 3. РАСЧЕТ ПАРАМЕТРОВ ИАА И ИАВ ПО ИЗВЕСТНЫМ S^a_11, S^b_11
# ==============================================================================

def _solve_adapters_from_t_and_r(
    s_t: np.ndarray,
    s_r: np.ndarray,
    sa11: np.ndarray,
    sb11: np.ndarray,
    freq_ghz: np.ndarray,
    reflect_sign: float = -1.0,  # -1.0 для КЗ (Short), +1.0 для ХХ (Open)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Точное аналитическое определение остальных параметров адаптеров ИАА и ИАВ
    (S^a_22, S^b_22, S^a_12, S^a_21, S^b_12, S^b_21) по мерам T и R
    при известных S^a_11 и S^b_11 (Шаги 4–5 LTR и шаг LRT).
    """
    dt1 = s_t[:, 0, 0] - sa11
    dt2 = s_t[:, 1, 1] - sb11
    dr_a = s_r[:, 0, 0] - sa11
    dr_b = s_r[:, 1, 1] - sb11

    st21 = s_t[:, 1, 0]
    st12 = s_t[:, 0, 1]
    st_prod = st21 * st12

    # u = S^a_22 * S^b_22
    u = (dt1 * dt2) / st_prod
    one_minus_u = 1.0 - u

    w_a = (st_prod * one_minus_u) / dr_b + dt1
    w_b = (st_prod * one_minus_u) / dr_a + dt2

    # Вычисляем неизвестный отражатель Gamma (не требует идеальности |Gamma|=1)
    gamma_sq = st_prod / (w_a * w_b)
    gamma = continuous_sqrt(gamma_sq, freq_ghz, expected_dc_sign=reflect_sign)

    # Произведения коэффициентов передачи P_a = S^a_12 * S^a_21 и P_b = S^b_12 * S^b_21
    p_a = gamma * one_minus_u * w_a
    p_b = gamma * one_minus_u * w_b

    sa22 = dt2 / (gamma * w_b)
    sb22 = dt1 / (gamma * w_a)

    # Взаимные адаптеры (S^a_12 = S^a_21 = sqrt(P_a)), а S^b_12 и S^b_21 согласуются по S^T_21 и S^T_12
    sa21 = continuous_sqrt(p_a, freq_ghz, expected_dc_sign=1.0)
    sa12 = sa21.copy()
    sb12 = (st21 * one_minus_u) / sa21
    sb21 = (st12 * one_minus_u) / sa12

    n = len(freq_ghz)
    s_iaa = np.zeros((n, 2, 2), dtype=np.complex128)
    s_iaa[:, 0, 0] = sa11
    s_iaa[:, 0, 1] = sa12
    s_iaa[:, 1, 0] = sa21
    s_iaa[:, 1, 1] = sa22

    s_iab = np.zeros((n, 2, 2), dtype=np.complex128)
    s_iab[:, 0, 0] = sb11
    s_iab[:, 0, 1] = sb12
    s_iab[:, 1, 0] = sb21
    s_iab[:, 1, 1] = sb22

    return s_iaa, s_iab


# ==============================================================================
# 4. ЧЕТЫРЕ МЕТОДА ВТОРИЧНОЙ КАЛИБРОВКИ ПО МЕТОДИЧКЕ
# ==============================================================================

def calibrate_ltr(
    s_l: np.ndarray,
    s_t: np.ndarray,
    s_r: np.ndarray,
    freq_ghz: np.ndarray,
    spline_type: str = "akima",
    reflect_sign: float = -1.0,
) -> CalibrationResult:
    """
    8-шаговый LTR-метод строго по разделу 2.1 методички (формулы 2.4–2.10).
    """
    # --- Шаг 1 (ф. 2.4): предварительный массив частот f_n^p, где arg(S^L_21 / S^T_21) -> ±pi/2 ---
    ratio_p = s_l[:, 1, 0] / s_t[:, 1, 0]
    f_nodes_p = find_quarter_wave_nodes(freq_ghz, ratio_p)
    if len(f_nodes_p) < 2:
        raise ValueError(
            "В выбранном диапазоне найдено менее 2 узловых точек ±90° (слишком малая разность длин L и T "
            "или слишком узкая полоса частот)."
        )

    # Интерполируем S^L и S^T в точных узлах f_n^p
    sl11_p = _interp_complex_linear(f_nodes_p, freq_ghz, s_l[:, 0, 0])
    sl22_p = _interp_complex_linear(f_nodes_p, freq_ghz, s_l[:, 1, 1])
    sl21_p = _interp_complex_linear(f_nodes_p, freq_ghz, s_l[:, 1, 0])
    sl12_p = _interp_complex_linear(f_nodes_p, freq_ghz, s_l[:, 0, 1])

    st11_p = _interp_complex_linear(f_nodes_p, freq_ghz, s_t[:, 0, 0])
    st22_p = _interp_complex_linear(f_nodes_p, freq_ghz, s_t[:, 1, 1])
    st21_p = _interp_complex_linear(f_nodes_p, freq_ghz, s_t[:, 1, 0])
    st12_p = _interp_complex_linear(f_nodes_p, freq_ghz, s_t[:, 0, 1])

    # --- Шаг 2: предварительные отражения S^{(a)p}_11(f_n^p) и S^{(b)p}_11(f_n^p) ---
    sa11_nodes_p = (sl11_p * (st21_p ** 2) - st11_p * (sl21_p ** 2)) / ((st21_p ** 2) - (sl21_p ** 2))
    sb11_nodes_p = (sl22_p * (st12_p ** 2) - st22_p * (sl12_p ** 2)) / ((st12_p ** 2) - (sl12_p ** 2))

    # --- Шаг 3: интерполяция сплайнами Акимы (или кубическими) на весь диапазон ---
    sa11_p = interpolate_complex_spline(f_nodes_p, sa11_nodes_p, freq_ghz, method=spline_type)
    sb11_p = interpolate_complex_spline(f_nodes_p, sb11_nodes_p, freq_ghz, method=spline_type)

    # --- Шаги 4–5: предварительные матрицы адаптеров S^{(a)p} и S^{(b)p} ---
    s_iaa_p, s_iab_p = _solve_adapters_from_t_and_r(s_t, s_r, sa11_p, sb11_p, freq_ghz, reflect_sign)

    # --- Шаг 6 (ф. 2.8): извлечение коэффициента передачи T(f) = S^{Lx}_21 ---
    s_lx_21_p = extract_lx_s21(s_l, s_iaa_p, s_iab_p)
    s_lx_p = deembed_dut(s_l, s_iaa_p, s_iab_p)
    s_lx_12_p = s_lx_p[:, 0, 1]

    # --- Шаг 7 (ф. 2.9): уточненный массив частотных точек f_n (arg(S^{Lx}_21) -> ±pi/2) ---
    f_nodes = find_quarter_wave_nodes(freq_ghz, s_lx_21_p)
    if len(f_nodes) < 2:
        f_nodes = f_nodes_p

    # --- Шаг 8: чистовой проход шагов 3–7 на точном массиве f_n ---
    sl11_n = _interp_complex_linear(f_nodes, freq_ghz, s_l[:, 0, 0])
    sl22_n = _interp_complex_linear(f_nodes, freq_ghz, s_l[:, 1, 1])
    sl21_n = _interp_complex_linear(f_nodes, freq_ghz, s_l[:, 1, 0])
    sl12_n = _interp_complex_linear(f_nodes, freq_ghz, s_l[:, 0, 1])

    st11_n = _interp_complex_linear(f_nodes, freq_ghz, s_t[:, 0, 0])
    st22_n = _interp_complex_linear(f_nodes, freq_ghz, s_t[:, 1, 1])
    st21_n = _interp_complex_linear(f_nodes, freq_ghz, s_t[:, 1, 0])
    st12_n = _interp_complex_linear(f_nodes, freq_ghz, s_t[:, 0, 1])

    tl21_n = _interp_complex_linear(f_nodes, freq_ghz, s_lx_21_p)
    tl12_n = _interp_complex_linear(f_nodes, freq_ghz, s_lx_12_p)

    sa11_nodes = (sl11_n * st21_n - st11_n * sl21_n * tl21_n) / (st21_n - sl21_n * tl21_n)
    sb11_nodes = (sl22_n * st12_n - st22_n * sl12_n * tl12_n) / (st12_n - sl12_n * tl12_n)

    # Строим обе кривые (Akima и Cubic) для наглядного сравнения как на Рис. 2.2
    mid_a_akima = interpolate_complex_spline(f_nodes, sa11_nodes, freq_ghz, method="akima")
    mid_a_cubic = interpolate_complex_spline(f_nodes, sa11_nodes, freq_ghz, method="cubic")
    mid_b_akima = interpolate_complex_spline(f_nodes, sb11_nodes, freq_ghz, method="akima")
    mid_b_cubic = interpolate_complex_spline(f_nodes, sb11_nodes, freq_ghz, method="cubic")

    sa11_final = mid_a_akima if spline_type == "akima" else mid_a_cubic
    sb11_final = mid_b_akima if spline_type == "akima" else mid_b_cubic

    s_iaa, s_iab = _solve_adapters_from_t_and_r(s_t, s_r, sa11_final, sb11_final, freq_ghz, reflect_sign)
    s_lx_21_final = extract_lx_s21(s_l, s_iaa, s_iab)

    nodes_str = ", ".join(f"{f:.3f}" for f in f_nodes[:12])
    if len(f_nodes) > 12:
        nodes_str += f" ... (всего {len(f_nodes)})"

    report = [
        f"Метод: LTR (8-шаговый алгоритм, формулы 2.4–2.10)",
        f"Интерполяция средней линии: {'Сплайн Акимы (Akima)' if spline_type == 'akima' else 'Кубический сплайн (Cubic)'}",
        f"Узловых точек ±90° (Шаг 1 -> Шаг 7): {len(f_nodes_p)} -> {len(f_nodes)}",
        f"Частоты узлов f_n (ГГц): {nodes_str}",
    ]

    return CalibrationResult(
        method="LTR",
        spline_type=spline_type,
        freq_ghz=freq_ghz,
        s_iaa=s_iaa,
        s_iab=s_iab,
        s_iab_cascade=_swap_ports(s_iab),
        raw_l_s11=s_l[:, 0, 0],
        raw_l_s22=s_l[:, 1, 1],
        midline_a_akima=mid_a_akima,
        midline_a_cubic=mid_a_cubic,
        midline_b_akima=mid_b_akima,
        midline_b_cubic=mid_b_cubic,
        nodes_freq=f_nodes,
        nodes_s11a=sa11_nodes,
        nodes_s11b=sb11_nodes,
        s_lx_21=s_lx_21_final,
        report_lines=report,
    )


def calibrate_lrt(
    s_l: np.ndarray,
    s_t: np.ndarray,
    s_r: np.ndarray,
    freq_ghz: np.ndarray,
    spline_type: str = "akima",
    reflect_sign: float = -1.0,
    iterations: int = 4,
) -> CalibrationResult:
    """
    LRT-метод (раздел 1.2 методички):
    Первое приближение S^a_11, S^b_11 берется как средняя линия осциллирующих S^L_11, S^L_22,
    после чего за 4 итерации уточняются матрицы S^a и S^b по мерам L, R, T.
    """
    mid_a_ak, mid_a_cu = extract_midline_envelope(freq_ghz, s_l[:, 0, 0])
    mid_b_ak, mid_b_cu = extract_midline_envelope(freq_ghz, s_l[:, 1, 1])

    sa11 = mid_a_ak.copy() if spline_type == "akima" else mid_a_cu.copy()
    sb11 = mid_b_ak.copy() if spline_type == "akima" else mid_b_cu.copy()

    s_iaa, s_iab = _solve_adapters_from_t_and_r(s_t, s_r, sa11, sb11, freq_ghz, reflect_sign)

    for _ in range(iterations):
        s_lx = deembed_dut(s_l, s_iaa, s_iab)
        tl = s_lx[:, 1, 0]
        pa = s_iaa[:, 0, 1] * s_iaa[:, 1, 0]
        pb = s_iab[:, 0, 1] * s_iab[:, 1, 0]
        sa22 = s_iaa[:, 1, 1]
        sb22 = s_iab[:, 1, 1]

        # Вычитаем эхо-волну от дальнего адаптера для уточнения S^a_11 и S^b_11
        sa11_est = s_l[:, 0, 0] - (pa * sb22 * (tl ** 2)) / (1.0 - sa22 * sb22 * (tl ** 2))
        sb11_est = s_l[:, 1, 1] - (pb * sa22 * (tl ** 2)) / (1.0 - sa22 * sb22 * (tl ** 2))

        # Сглаживаем остаточную рябь
        sa11_ak, sa11_cu = extract_midline_envelope(freq_ghz, sa11_est)
        sb11_ak, sb11_cu = extract_midline_envelope(freq_ghz, sb11_est)
        sa11 = 0.5 * sa11 + 0.5 * (sa11_ak if spline_type == "akima" else sa11_cu)
        sb11 = 0.5 * sb11 + 0.5 * (sb11_ak if spline_type == "akima" else sb11_cu)
        s_iaa, s_iab = _solve_adapters_from_t_and_r(s_t, s_r, sa11, sb11, freq_ghz, reflect_sign)

    s_lx_21 = extract_lx_s21(s_l, s_iaa, s_iab)
    return CalibrationResult(
        method="LRT",
        spline_type=spline_type,
        freq_ghz=freq_ghz,
        s_iaa=s_iaa,
        s_iab=s_iab,
        s_iab_cascade=_swap_ports(s_iab),
        raw_l_s11=s_l[:, 0, 0],
        raw_l_s22=s_l[:, 1, 1],
        midline_a_akima=mid_a_ak,
        midline_a_cubic=mid_a_cu,
        midline_b_akima=mid_b_ak,
        midline_b_cubic=mid_b_cu,
        nodes_freq=np.array([], dtype=np.float64),
        nodes_s11a=np.array([], dtype=np.complex128),
        nodes_s11b=np.array([], dtype=np.complex128),
        s_lx_21=s_lx_21,
        report_lines=[
            f"Метод: LRT (средняя линия + {iterations} итерации уточнения)",
            "Опорная плоскость: по мере прямого соединения T",
        ],
    )


def calibrate_lr(
    s_l: np.ndarray,
    s_r: np.ndarray,
    freq_ghz: np.ndarray,
    spline_type: str = "akima",
    reflect_sign: float = -1.0,
    iterations: int = 4,
) -> CalibrationResult:
    """
    LR-метод (раздел 1.2 методички):
    Использует только длинную линию L и отражатель R (без перемычки T).
    Выполняет выделение средней линии и 4 итерации уточнения S^a_22, S^b_22, P_a, P_b.
    """
    mid_a_ak, mid_a_cu = extract_midline_envelope(freq_ghz, s_l[:, 0, 0])
    mid_b_ak, mid_b_cu = extract_midline_envelope(freq_ghz, s_l[:, 1, 1])

    sa11 = mid_a_ak if spline_type == "akima" else mid_a_cu
    sb11 = mid_b_ak if spline_type == "akima" else mid_b_cu

    dl1 = s_l[:, 0, 0] - sa11
    dl2 = s_l[:, 1, 1] - sb11
    dr_a = s_r[:, 0, 0] - sa11
    dr_b = s_r[:, 1, 1] - sb11

    sl_prod = s_l[:, 1, 0] * s_l[:, 0, 1]
    u_l = (dl1 * dl2) / sl_prod
    one_minus_ul = 1.0 - u_l

    gamma = reflect_sign  # -1 для КЗ, +1 для ХХ
    sa22 = np.zeros_like(sa11)
    sb22 = np.zeros_like(sb11)
    pa = dr_a / gamma
    pb = dr_b / gamma

    for _ in range(iterations):
        pa = (dr_a / gamma) * (1.0 - sa22 * gamma)
        pb = (dr_b / gamma) * (1.0 - sb22 * gamma)
        sb22 = (dl1 * pb) / (sl_prod * one_minus_ul)
        sa22 = (dl2 * pa) / (sl_prod * one_minus_ul)

    pa = (dr_a / gamma) * (1.0 - sa22 * gamma)
    pb = (dr_b / gamma) * (1.0 - sb22 * gamma)

    sa21 = continuous_sqrt(pa, freq_ghz, expected_dc_sign=1.0)
    sa12 = sa21.copy()
    sb21 = continuous_sqrt(pb, freq_ghz, expected_dc_sign=1.0)
    sb12 = sb21.copy()

    n = len(freq_ghz)
    s_iaa = np.zeros((n, 2, 2), dtype=np.complex128)
    s_iaa[:, 0, 0], s_iaa[:, 0, 1], s_iaa[:, 1, 0], s_iaa[:, 1, 1] = sa11, sa12, sa21, sa22

    s_iab = np.zeros((n, 2, 2), dtype=np.complex128)
    s_iab[:, 0, 0], s_iab[:, 0, 1], s_iab[:, 1, 0], s_iab[:, 1, 1] = sb11, sb12, sb21, sb22

    s_lx_21 = extract_lx_s21(s_l, s_iaa, s_iab)
    return CalibrationResult(
        method="LR",
        spline_type=spline_type,
        freq_ghz=freq_ghz,
        s_iaa=s_iaa,
        s_iab=s_iab,
        s_iab_cascade=_swap_ports(s_iab),
        raw_l_s11=s_l[:, 0, 0],
        raw_l_s22=s_l[:, 1, 1],
        midline_a_akima=mid_a_ak,
        midline_a_cubic=mid_a_cu,
        midline_b_akima=mid_b_ak,
        midline_b_cubic=mid_b_cu,
        nodes_freq=np.array([], dtype=np.float64),
        nodes_s11a=np.array([], dtype=np.complex128),
        nodes_s11b=np.array([], dtype=np.complex128),
        s_lx_21=s_lx_21,
        report_lines=[
            f"Метод: LR (без перемычки T, средняя линия + {iterations} итерации)",
            f"Отражатель R принят идеальным (Γ = {gamma:+.0f}) на стыках ИАА/ИАВ",
        ],
    )


def calibrate_express(
    s_l: np.ndarray,
    s_t: Optional[np.ndarray],
    freq_ghz: np.ndarray,
    spline_type: str = "akima",
) -> CalibrationResult:
    """
    Экспресс-метод (раздел 1.2 методички, формулы 1.4–1.5):
    Работает без итераций в допущении симметрии коэффициентов передачи переходов
    (S^a_12 / S^b_12 = 1). Если мера T задана, используется она как S^{ab};
    если задана только одна мера L — расчет идет исключительно по L.
    """
    mid_a_ak, mid_a_cu = extract_midline_envelope(freq_ghz, s_l[:, 0, 0])
    mid_b_ak, mid_b_cu = extract_midline_envelope(freq_ghz, s_l[:, 1, 1])

    sa11 = mid_a_ak if spline_type == "akima" else mid_a_cu
    sb11 = mid_b_ak if spline_type == "akima" else mid_b_cu

    s_ab = s_t if s_t is not None else s_l
    dab1 = s_ab[:, 0, 0] - sa11
    dab2 = s_ab[:, 1, 1] - sb11
    sab21 = s_ab[:, 1, 0]
    sab12 = s_ab[:, 0, 1]
    sab_prod = sab21 * sab12

    u = (dab1 * dab2) / sab_prod
    one_minus_u = 1.0 - u

    # S^a_21 * S^b_12 = S^{ab}_21 * (1 - S^a_22 * S^b_22), и при S^a_12 = S^b_12:
    root_prod = continuous_sqrt(sab_prod, freq_ghz, expected_dc_sign=1.0)
    sb22 = dab1 / root_prod
    sa22 = dab2 / root_prod

    p_sym = root_prod * one_minus_u
    sa21 = continuous_sqrt(p_sym, freq_ghz, expected_dc_sign=1.0)
    sa12 = sa21.copy()
    sb12 = (sab21 * one_minus_u) / sa21
    sb21 = (sab12 * one_minus_u) / sa12

    n = len(freq_ghz)
    s_iaa = np.zeros((n, 2, 2), dtype=np.complex128)
    s_iaa[:, 0, 0], s_iaa[:, 0, 1], s_iaa[:, 1, 0], s_iaa[:, 1, 1] = sa11, sa12, sa21, sa22

    s_iab = np.zeros((n, 2, 2), dtype=np.complex128)
    s_iab[:, 0, 0], s_iab[:, 0, 1], s_iab[:, 1, 0], s_iab[:, 1, 1] = sb11, sb12, sb21, sb22

    s_lx_21 = extract_lx_s21(s_l, s_iaa, s_iab)
    ref_info = "использована пара L (средняя линия) + T (опорная плоскость)" if s_t is not None else "использована одна мера L (опорная плоскость в центре L)"
    return CalibrationResult(
        method="Экспресс",
        spline_type=spline_type,
        freq_ghz=freq_ghz,
        s_iaa=s_iaa,
        s_iab=s_iab,
        s_iab_cascade=_swap_ports(s_iab),
        raw_l_s11=s_l[:, 0, 0],
        raw_l_s22=s_l[:, 1, 1],
        midline_a_akima=mid_a_ak,
        midline_a_cubic=mid_a_cu,
        midline_b_akima=mid_b_ak,
        midline_b_cubic=mid_b_cu,
        nodes_freq=np.array([], dtype=np.float64),
        nodes_s11a=np.array([], dtype=np.complex128),
        nodes_s11b=np.array([], dtype=np.complex128),
        s_lx_21=s_lx_21,
        report_lines=[
            "Метод: Экспресс-метод (без итераций, допущение S^a_12 / S^b_12 = 1)",
            f"Режим мер: {ref_info}",
        ],
    )


# ==============================================================================
# 5. ЕДИНАЯ ТОЧКА ВХОДА ДЛЯ ПРИЛОЖЕНИЯ
# ==============================================================================

def run_calibration(
    measurements: List[S2PMeasurement],
    method: str = "LTR",
    spline_type: str = "akima",
    reflect_sign: float = -1.0,
) -> CalibrationResult:
    """
    Разбирает загруженную серию по ролям (L, T, R, DUT), запускает выбранный метод
    вторичной калибровки и очищает все файлы с ролью «Объект (DUT)» по формуле (2.10).
    """
    l_files = [m for m in measurements if m.role == "L (Линия)"]
    t_files = [m for m in measurements if m.role == "T (Перемычка)"]
    r_files = [m for m in measurements if m.role == "R (Нагрузка)"]
    dut_files = [m for m in measurements if m.role == "Объект (DUT)"]

    if not l_files:
        raise ValueError("Для калибровки необходимо назначить хотя бы один файл с ролью «L (Линия)».")

    base_meas = l_files[0]
    freq_ghz = base_meas.freq_ghz.copy()
    s_l = base_meas.s_matrix.copy()

    s_t = resample_s_matrix(t_files[0], freq_ghz) if t_files else None
    s_r = combine_reflect_measurements(r_files, freq_ghz) if r_files else None

    if method == "LTR":
        if s_t is None or s_r is None:
            raise ValueError("Для LTR-метода требуются файлы с ролями «L (Линия)», «T (Перемычка)» и «R (Нагрузка)».")
        res = calibrate_ltr(s_l, s_t, s_r, freq_ghz, spline_type=spline_type, reflect_sign=reflect_sign)

    elif method == "LRT":
        if s_t is None or s_r is None:
            raise ValueError("Для LRT-метода требуются файлы с ролями «L (Линия)», «T (Перемычка)» и «R (Нагрузка)».")
        res = calibrate_lrt(s_l, s_t, s_r, freq_ghz, spline_type=spline_type, reflect_sign=reflect_sign)

    elif method == "LR":
        if s_r is None:
            raise ValueError("Для LR-метода требуются файлы с ролями «L (Линия)» и «R (Нагрузка)».")
        res = calibrate_lr(s_l, s_r, freq_ghz, spline_type=spline_type, reflect_sign=reflect_sign)

    elif method == "Экспресс":
        res = calibrate_express(s_l, s_t, freq_ghz, spline_type=spline_type)

    else:
        raise ValueError(f"Неизвестный метод калибровки: {method}")

    # Применяем формулу (2.10) ко всем объектам (DUT) и к самой линии L (для контроля)
    now_ru = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    targets = dut_files if dut_files else [base_meas]
    for dut in targets:
        s_raw = resample_s_matrix(dut, freq_ghz)
        s_clean = deembed_dut(s_raw, res.s_iaa, res.s_iab)
        stem = Path(dut.name).stem
        out_name = f"{stem}_x_{method.lower()}.s2p"
        res.cleaned_duts[dut.name] = S2PMeasurement(
            filepath=Path(out_name),
            name=out_name,
            freq_ghz=freq_ghz,
            s_matrix=s_clean,
            z0=dut.z0,
            raw_format="RI",
            raw_freq_unit="GHZ",
            comments=[
                f"Date: {now_ru}",
                f"De-embedded by {method} ({spline_type}) from {dut.name}",
                "Measurements: ZVoln 1port 2port",
            ],
            role="Объект (DUT)",
        )

    res.report_lines.append(
        f"Диапазон: {freq_ghz[0]:.4f} — {freq_ghz[-1]:.4f} ГГц ({len(freq_ghz)} точек)"
    )
    res.report_lines.append(
        f"Очищено объектов (ф. 2.10): {len(res.cleaned_duts)} ({', '.join(res.cleaned_duts.keys())})"
    )
    return res