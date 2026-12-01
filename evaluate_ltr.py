"""
Скрипт численной проверки погрешности вторичной калибровки LTR.

Воспроизводит опыт из отчета (1–8 ГГц, 801 точка, T = 0 мм, L = 120 мм):
- без шума (noise_std = 0.0);
- при штатном шуме ВАЦ (noise_std = 6e-5) на трех фиксированных seed (42, 123, 2026).

Сохраняет:
- data/control_series/       — контрольная серия (noise_std=6e-5, seed=42) с ground_truth/;
- results/ltr_dut_errors.csv — комплексная RMSE до и после LTR для S11, S21, S12, S22;
- results/ltr_iaa_errors.csv — сверка восстановленной матрицы ИАА с IAA_true.s2p;
- results/dut_phase_error.png — график фазовой ошибки (±180°) с отметкой точек |S_true| < -50 дБ;
- results/iaa_complex_error.png — частотная зависимость погрешности восстановления ИАА.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibration import run_calibration
from s2p_generator import generate_calibration_series
from s2p_loader import parse_s2p_file

# Параметры контрольного опыта из отчета
F_START_GHZ = 1.0
F_STOP_GHZ = 8.0
NUM_POINTS = 801
T_LENGTH_MM = 0.0
L_LENGTH_MM = 120.0
EPS_EFF = 2.8
LOSS_DB_PER_M_GHZ = 0.35
REFLECT_TYPE = "short"
REFLECT_MAG = 0.992
REFLECT_OFFSET_MM = 0.0
ADAP_REFL = 0.08
NOMINAL_NOISE_STD = 6e-5

# Набор прогонов: без шума + 3 фиксированных seed со штатным шумом
RUNS: List[Tuple[str, float, Optional[int]]] = [
    ("no_noise", 0.0, 0),
    ("noise_seed_42", NOMINAL_NOISE_STD, 42),
    ("noise_seed_123", NOMINAL_NOISE_STD, 123),
    ("noise_seed_2026", NOMINAL_NOISE_STD, 2026),
]

PARAM_INDICES: List[Tuple[str, int, int]] = [
    ("S11", 0, 0),
    ("S21", 1, 0),
    ("S12", 0, 1),
    ("S22", 1, 1),
]

LOW_MAG_THRESHOLD_DB = -50.0


def complex_rmse(s_est: np.ndarray, s_true: np.ndarray) -> float:
    """Среднеквадратичная ошибка комплексного коэффициента."""
    return float(np.sqrt(np.mean(np.abs(s_est - s_true) ** 2)))


def wrapped_phase_error_deg(s_est: np.ndarray, s_true: np.ndarray) -> np.ndarray:
    """Разность фаз в градусах с учетом циклического перехода через ±180°."""
    phi_est = np.angle(s_est, deg=True)
    phi_true = np.angle(s_true, deg=True)
    return ((phi_est - phi_true + 180.0) % 360.0) - 180.0


def magnitude_db(s: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(s), 1e-15))


def evaluate_single_run(
    series_dir: Path,
    run_id: str,
    noise_std: float,
    seed: Optional[int],
) -> Dict:
    generate_calibration_series(
        output_dir=series_dir,
        f_start_ghz=F_START_GHZ,
        f_stop_ghz=F_STOP_GHZ,
        num_points=NUM_POINTS,
        t_length_mm=T_LENGTH_MM,
        l_length_mm=L_LENGTH_MM,
        eps_eff=EPS_EFF,
        loss_db_per_m_ghz=LOSS_DB_PER_M_GHZ,
        reflect_type=REFLECT_TYPE,
        reflect_mag=REFLECT_MAG,
        reflect_offset_mm=REFLECT_OFFSET_MM,
        adap_refl=ADAP_REFL,
        defect_type="none",
        noise_std=noise_std,
        freq_unit="HZ",
        data_format="RI",
        z0=50.0,
        split_reflect_files=False,
        save_ground_truth=True,
        seed=seed,
    )

    m_l = parse_s2p_file(series_dir / "L_120mm.s2p")
    m_l.role = "L (Линия)"
    m_t = parse_s2p_file(series_dir / "T_0mm_direct.s2p")
    m_t.role = "T (Перемычка)"
    m_r = parse_s2p_file(series_dir / "R_short_both.s2p")
    m_r.role = "R (Нагрузка)"
    m_dut_raw = parse_s2p_file(series_dir / "DUT_filter_raw.s2p")
    m_dut_raw.role = "Объект (DUT)"

    gt_dir = series_dir / "ground_truth"
    m_dut_true = parse_s2p_file(gt_dir / "DUT_x_clean.s2p")
    m_iaa_true = parse_s2p_file(gt_dir / "IAA_true.s2p")

    calib = run_calibration(
        [m_l, m_t, m_r, m_dut_raw],
        method="LTR",
        spline_type="akima",
        reflect_sign=-1.0,
    )
    m_dut_clean = calib.cleaned_duts["DUT_filter_raw.s2p"]

    freq_ghz = m_dut_true.freq_ghz
    dut_rows = []
    iaa_rows = []
    dut_phase_errs: Dict[str, np.ndarray] = {}
    dut_low_mag_masks: Dict[str, np.ndarray] = {}
    iaa_complex_errs: Dict[str, np.ndarray] = {}

    for param, r, c in PARAM_INDICES:
        # --- Оценка DUT (до и после калибровки) ---
        s_raw = m_dut_raw.s_matrix[:, r, c]
        s_after = m_dut_clean.s_matrix[:, r, c]
        s_true = m_dut_true.s_matrix[:, r, c]

        rmse_before = complex_rmse(s_raw, s_true)
        rmse_after = complex_rmse(s_after, s_true)
        max_err_after = float(np.max(np.abs(s_after - s_true)))

        phase_err = wrapped_phase_error_deg(s_after, s_true)
        low_mask = magnitude_db(s_true) < LOW_MAG_THRESHOLD_DB
        n_low = int(np.sum(low_mask))

        phase_rmse_all = float(np.sqrt(np.mean(phase_err ** 2)))
        phase_rmse_above = (
            float(np.sqrt(np.mean(phase_err[~low_mask] ** 2)))
            if np.any(~low_mask)
            else 0.0
        )

        dut_phase_errs[param] = phase_err
        dut_low_mag_masks[param] = low_mask

        dut_rows.append({
            "run_id": run_id,
            "noise_std": f"{noise_std:.1e}" if noise_std > 0 else "0",
            "seed": "" if noise_std == 0 else str(seed),
            "param": param,
            "rmse_before": f"{rmse_before:.8e}",
            "rmse_after": f"{rmse_after:.8e}",
            "improvement_x": f"{rmse_before / max(rmse_after, 1e-18):.2f}",
            "max_err_after": f"{max_err_after:.8e}",
            "phase_rmse_all_deg": f"{phase_rmse_all:.4f}",
            "phase_rmse_above_m50db_deg": f"{phase_rmse_above:.4f}",
            "n_points_below_m50db": str(n_low),
        })

        # --- Сверка восстановленной матрицы ИАА с IAA_true.s2p ---
        iaa_est = calib.s_iaa[:, r, c]
        iaa_true = m_iaa_true.s_matrix[:, r, c]
        iaa_diff = np.abs(iaa_est - iaa_true)
        iaa_phase_err = wrapped_phase_error_deg(iaa_est, iaa_true)
        iaa_mag_err_db = magnitude_db(iaa_est) - magnitude_db(iaa_true)

        iaa_complex_errs[param] = iaa_diff

        iaa_rows.append({
            "run_id": run_id,
            "noise_std": f"{noise_std:.1e}" if noise_std > 0 else "0",
            "seed": "" if noise_std == 0 else str(seed),
            "param": param,
            "rmse_complex": f"{complex_rmse(iaa_est, iaa_true):.8e}",
            "max_err_complex": f"{float(np.max(iaa_diff)):.8e}",
            "mag_rmse_db": f"{float(np.sqrt(np.mean(iaa_mag_err_db ** 2))):.6f}",
            "phase_rmse_deg": f"{float(np.sqrt(np.mean(iaa_phase_err ** 2))):.4f}",
        })

    return {
        "run_id": run_id,
        "noise_std": noise_std,
        "seed": seed,
        "freq_ghz": freq_ghz,
        "nodes_freq": calib.nodes_freq,
        "dut_rows": dut_rows,
        "iaa_rows": iaa_rows,
        "dut_phase_errs": dut_phase_errs,
        "dut_low_mag_masks": dut_low_mag_masks,
        "iaa_complex_errs": iaa_complex_errs,
    }


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_dut_phase_errors(run_outputs: List[Dict], out_path: Path) -> None:
    """Строит 2×2 график фазовой ошибки DUT с учетом ±180° и метками |S_true| < -50 дБ."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    axes_flat = axes.ravel()

    styles = {
        "no_noise": ("#111111", "--", 1.4, "Без шума"),
        "noise_seed_42": ("#1f77b4", "-", 1.2, "Шум 6e-5 (seed=42)"),
        "noise_seed_123": ("#2ca02c", "-", 1.0, "Шум 6e-5 (seed=123)"),
        "noise_seed_2026": ("#ff7f0e", "-", 1.0, "Шум 6e-5 (seed=2026)"),
    }

    freq = run_outputs[0]["freq_ghz"]
    low_masks = run_outputs[0]["dut_low_mag_masks"]

    for ax, (param, _, _) in zip(axes_flat, PARAM_INDICES):
        low_mask = low_masks[param]

        # Подсвечиваем частотные области, где |S_true| < -50 дБ
        if np.any(low_mask):
            for f_val in freq[low_mask]:
                ax.axvline(f_val, color="#ffcccc", alpha=0.35, linewidth=1.2, zorder=1)

        for out in run_outputs:
            rid = out["run_id"]
            color, ls, lw, label = styles[rid]
            y = out["dut_phase_errs"][param]
            ax.plot(freq, y, color=color, linestyle=ls, linewidth=lw, label=label, alpha=0.9, zorder=2)

        # Отдельно отмечаем маркерами точки ниже -50 дБ (для наглядности на всех шумных прогонах)
        if np.any(low_mask):
            labeled = False
            for out in run_outputs:
                if out["noise_std"] > 0:
                    y_low = out["dut_phase_errs"][param][low_mask]
                    ax.scatter(
                        freq[low_mask],
                        y_low,
                        color="#d62728",
                        marker="o",
                        s=26,
                        zorder=4,
                        label=f"|S_true| < {LOW_MAG_THRESHOLD_DB:.0f} дБ ({int(np.sum(low_mask))} тчк)" if not labeled else None,
                    )
                    labeled = True

        ax.axhline(0.0, color="#888888", linewidth=0.7, linestyle=":")
        ax.set_title(f"Фазовая ошибка {param} (после LTR, с учетом ±180°)")
        ax.set_ylabel("Δφ (°)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    axes[1, 0].set_xlabel("Частота (ГГц)")
    axes[1, 1].set_xlabel("Частота (ГГц)")
    fig.suptitle(
        "Фазовая ошибка восстановления DUT методом LTR (1–8 ГГц, 801 точка, T=0 мм, L=120 мм)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_iaa_errors(run_outputs: List[Dict], out_path: Path) -> None:
    """Строит 2×2 график модуля комплексной ошибки восстановления адаптера ИАА."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    axes_flat = axes.ravel()

    styles = {
        "no_noise": ("#111111", "--", 1.5, "Без шума"),
        "noise_seed_42": ("#1f77b4", "-", 1.2, "Шум 6e-5 (seed=42)"),
        "noise_seed_123": ("#2ca02c", "-", 1.0, "Шум 6e-5 (seed=123)"),
        "noise_seed_2026": ("#ff7f0e", "-", 1.0, "Шум 6e-5 (seed=2026)"),
    }

    freq = run_outputs[0]["freq_ghz"]
    nodes = run_outputs[0]["nodes_freq"]

    for ax, (param, _, _) in zip(axes_flat, PARAM_INDICES):
        for out in run_outputs:
            rid = out["run_id"]
            color, ls, lw, label = styles[rid]
            ax.plot(
                freq,
                out["iaa_complex_errs"][param],
                color=color,
                linestyle=ls,
                linewidth=lw,
                label=label,
                alpha=0.9,
            )

        if len(nodes) >= 2:
            ax.axvline(nodes[0], color="#7f7f7f", linestyle=":", linewidth=1.0, label="Крайние узлы f_n (±90°)")
            ax.axvline(nodes[-1], color="#7f7f7f", linestyle=":", linewidth=1.0)

        ax.set_title(f"Ошибка восстановления ИАА: |Ŝ_a - S_a_true| ({param})")
        ax.set_ylabel("|ΔS| (лин.)")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    axes[1, 0].set_xlabel("Частота (ГГц)")
    axes[1, 1].set_xlabel("Частота (ГГц)")
    fig.suptitle(
        "Сверка восстановленной матрицы ИАА с IAA_true.s2p (LTR, сплайн Акимы)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def print_summary(dut_rows: List[Dict[str, str]], iaa_rows: List[Dict[str, str]]) -> None:
    print("\n=== Погрешность восстановления DUT относительно DUT_x_clean.s2p ===")
    print(f"{'Прогон':<17} {'Пар.':<5} {'RMSE до':>13} {'RMSE после':>13} {'Улучш.':>8} {'Δφ RMSE(>−50дБ)':>17} {'<−50дБ':>7}")
    for row in dut_rows:
        print(
            f"{row['run_id']:<17} {row['param']:<5} "
            f"{float(row['rmse_before']):>13.4e} {float(row['rmse_after']):>13.4e} "
            f"{row['improvement_x']:>7}x {float(row['phase_rmse_above_m50db_deg']):>16.4f}° "
            f"{row['n_points_below_m50db']:>7}"
        )

    print("\n=== Сверка восстановленной матрицы ИАА с IAA_true.s2p ===")
    print(f"{'Прогон':<17} {'Пар.':<5} {'RMSE компл.':>13} {'Max компл.':>13} {'RMSE |S| дБ':>12} {'RMSE Δφ':>10}")
    for row in iaa_rows:
        print(
            f"{row['run_id']:<17} {row['param']:<5} "
            f"{float(row['rmse_complex']):>13.4e} {float(row['max_err_complex']):>13.4e} "
            f"{float(row['mag_rmse_db']):>12.5f} {float(row['phase_rmse_deg']):>9.4f}°"
        )


def main() -> None:
    root = Path(__file__).resolve().parent
    control_dir = root / "data" / "control_series"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    all_dut_rows: List[Dict[str, str]] = []
    all_iaa_rows: List[Dict[str, str]] = []
    run_outputs: List[Dict] = []

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_root = Path(tmp_str)
        for run_id, noise_std, seed in RUNS:
            # Серию с seed=42 сохраняем постоянно в data/control_series/ для репозитория
            target_dir = control_dir if run_id == "noise_seed_42" else (tmp_root / run_id)
            out = evaluate_single_run(target_dir, run_id, noise_std, seed)
            run_outputs.append(out)
            all_dut_rows.extend(out["dut_rows"])
            all_iaa_rows.extend(out["iaa_rows"])

    dut_csv = results_dir / "ltr_dut_errors.csv"
    iaa_csv = results_dir / "ltr_iaa_errors.csv"
    dut_plot = results_dir / "dut_phase_error.png"
    iaa_plot = results_dir / "iaa_complex_error.png"

    write_csv(dut_csv, all_dut_rows)
    write_csv(iaa_csv, all_iaa_rows)
    plot_dut_phase_errors(run_outputs, dut_plot)
    plot_iaa_errors(run_outputs, iaa_plot)

    print_summary(all_dut_rows, all_iaa_rows)
    print("\nСохраненные артефакты:")
    print(f" -> Контрольная серия + ground_truth: {control_dir}")
    print(f" -> Таблица ошибок DUT:               {dut_csv}")
    print(f" -> Таблица ошибок ИАА:               {iaa_csv}")
    print(f" -> График фазовой ошибки DUT:        {dut_plot}")
    print(f" -> График ошибки ИАА:                {iaa_plot}")


if __name__ == "__main__":
    main()