from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np


@dataclass
class S2PMeasurement:
    """Хранит данные одного измерения (.s2p файла) из серии."""
    filepath: Path
    name: str
    freq_ghz: np.ndarray          # Массив частот в ГГц, shape: (N,)
    s_matrix: np.ndarray          # Комплексная матрица S-параметров, shape: (N, 2, 2)
    z0: float = 50.0              # Волновое сопротивление (Ом)
    raw_format: str = "RI"        # Исходный формат файла (RI, MA, DB)
    raw_freq_unit: str = "GHZ"    # Исходная единица частоты
    comments: List[str] = field(default_factory=list)
    role: str = "Объект (DUT)"    # Роль в серии: Объект (DUT), L, R, T

    @property
    def num_points(self) -> int:
        return len(self.freq_ghz)

    def get_param(self, param_name: str) -> np.ndarray:
        """Возвращает комплексный массив выбранного параметра: S11, S21, S12 или S22."""
        mapping = {
            "S11": (0, 0),
            "S21": (1, 0),
            "S12": (0, 1),
            "S22": (1, 1),
        }
        i, j = mapping[param_name.upper()]
        return self.s_matrix[:, i, j]


FREQ_MULTIPLIERS: Dict[str, float] = {
    "HZ": 1e-9,
    "KHZ": 1e-6,
    "MHZ": 1e-3,
    "GHZ": 1.0,
}


def parse_s2p_file(
    filepath: str | Path,
    default_freq_unit: str = "GHZ",
    default_format: str = "MA",
    default_z0: float = 50.0,
) -> S2PMeasurement:
    """
    Быстрый векторизованный парсер файла стандарта Touchstone (.s2p).
    Поддерживает форматы RI, MA, dB и десятки тысяч частотных точек.
    Если строка спецификации '#' отсутствует (как в некоторых выгрузках HFSS),
    использует параметры по умолчанию (GHz S MA R 50).
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    # Читаем файл (utf-8 с fallback на cp1251/latin-1 для старых приборов)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw_text = path.read_text(encoding="latin-1")

    comments: List[str] = []
    data_lines: List[str] = []

    freq_unit = default_freq_unit.upper()
    data_format = default_format.upper()
    z0 = default_z0
    header_found = False

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        # Строка комментария
        if stripped.startswith("!"):
            comments.append(stripped[1:].strip())
            continue

        # Строка спецификации формата (# Hz S RI R 50)
        if stripped.startswith("#"):
            header_found = True
            # Убираем все ведущие символы '#'
            tokens = stripped.lstrip("#").strip().upper().split()
            # Стандартный порядок: <freq_unit> <param> <format> R <z0>
            for idx, tok in enumerate(tokens):
                if tok in FREQ_MULTIPLIERS:
                    freq_unit = tok
                elif tok in ("RI", "MA", "DB"):
                    data_format = tok
                elif tok == "R" and idx + 1 < len(tokens):
                    try:
                        z0 = float(tokens[idx + 1])
                    except ValueError:
                        pass
            continue

        # Если комментарий '!' встречается в конце строки с данными
        if "!" in stripped:
            data_part, comment_part = stripped.split("!", 1)
            comments.append(comment_part.strip())
            stripped = data_part.strip()
            if not stripped:
                continue

        data_lines.append(stripped)

    if not header_found:
        comments.insert(
            0,
            f"[Парсер] Строка '#' не найдена, применен формат по умолчанию: {freq_unit} S {data_format} R {z0}"
        )

    # Векторизованное чтение всех чисел через NumPy
    joined_data = "\n".join(data_lines)
    raw_numbers = np.fromstring(joined_data, dtype=np.float64, sep=" ")

    if raw_numbers.size == 0 or raw_numbers.size % 9 != 0:
        raise ValueError(
            f"Некорректная структура данных в файле {path.name}: "
            f"считано {raw_numbers.size} чисел (ожидается кратно 9)."
        )

    table = raw_numbers.reshape(-1, 9)
    n_points = table.shape[0]

    # Перевод частоты в ГГц
    mult = FREQ_MULTIPLIERS.get(freq_unit, 1.0)
    freq_ghz = table[:, 0] * mult

    # Извлечение 4 пар колонок: S11, S21, S12, S22 (в Touchstone .s2p порядок именно такой!)
    c1 = table[:, 1::2]  # Четные индексы после частоты: col 1, 3, 5, 7
    c2 = table[:, 2::2]  # Нечетные индексы: col 2, 4, 6, 8

    if data_format == "RI":
        s_flat = c1 + 1j * c2
    elif data_format == "MA":
        rad = np.deg2rad(c2)
        s_flat = c1 * np.exp(1j * rad)
    elif data_format == "DB":
        mag = 10.0 ** (c1 / 20.0)
        rad = np.deg2rad(c2)
        s_flat = mag * np.exp(1j * rad)
    else:
        raise ValueError(f"Неизвестный формат данных: {data_format}")

    # Формируем матрицу (N, 2, 2):
    # В .s2p колонки идут в порядке: S11 (0), S21 (1), S12 (2), S22 (3)
    s_matrix = np.zeros((n_points, 2, 2), dtype=np.complex128)
    s_matrix[:, 0, 0] = s_flat[:, 0]  # S11
    s_matrix[:, 1, 0] = s_flat[:, 1]  # S21
    s_matrix[:, 0, 1] = s_flat[:, 2]  # S12
    s_matrix[:, 1, 1] = s_flat[:, 3]  # S22

    return S2PMeasurement(
        filepath=path,
        name=path.name,
        freq_ghz=freq_ghz,
        s_matrix=s_matrix,
        z0=z0,
        raw_format=data_format,
        raw_freq_unit=freq_unit,
        comments=comments,
    )