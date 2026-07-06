"""
Генерация синтетического временного ряда в стиле датасета NAB
(Numenta Anomaly Benchmark, категория artificialWithAnomaly).

Почему синтетический ряд, а не прямая загрузка с Kaggle:
в среде выполнения практики отсутствует доступ в интернет, поэтому
вместо скачивания оригинального файла NAB сгенерирован ряд с той же
структурой и той же природой аномалий, что и в оригинальном датасете:
- почасовые наблюдения метрики, похожей на нагрузку сервера (CPU/трафик),
- выраженная суточная сезонность и слабый тренд,
- нормальный шум,
- точечные выбросы (spikes),
- один аномальный интервал (сбой/аномальный режим работы).

Для честной оценки качества обнаружения аномалий сохраняется истинная
разметка (столбец is_anomaly), как это сделано в размеченных файлах NAB.

Если у вас есть доступ в интернет, этот же ноутбук будет работать и на
реальном файле NAB (например, artificialWithAnomaly/art_daily_jumpsup.csv) -
для этого достаточно положить исходный csv в data/raw/ и указать его имя
в параметре DATA_PATH в ноутбуке. Требования к формату: столбец с
временной меткой и один числовой столбец с показателем.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

N_HOURS = 24 * 90          # 90 дней почасовых наблюдений
START_DATE = "2024-01-01"

def generate_series():
    t = np.arange(N_HOURS)
    timestamps = pd.date_range(start=START_DATE, periods=N_HOURS, freq="h")

    # Базовый уровень + слабый линейный тренд
    base_level = 50.0
    trend = 0.01 * t

    # Суточная сезонность (период 24 часа) + недельная сезонность (период 168 часов)
    daily_seasonality = 10 * np.sin(2 * np.pi * t / 24)
    weekly_seasonality = 4 * np.sin(2 * np.pi * t / (24 * 7))

    # Нормальный шум
    noise = np.random.normal(loc=0, scale=1.5, size=N_HOURS)

    value = base_level + trend + daily_seasonality + weekly_seasonality + noise

    is_anomaly = np.zeros(N_HOURS, dtype=int)

    # --- Точечные аномалии (единичные резкие выбросы) ---
    point_anomaly_indices = [500, 900, 1400, 1850]
    for idx in point_anomaly_indices:
        direction = np.random.choice([-1, 1])
        value[idx] += direction * np.random.uniform(25, 35)
        is_anomaly[idx] = 1

    # --- Аномальный интервал (например, сбой оборудования на несколько часов) ---
    interval_start, interval_end = 1100, 1130
    value[interval_start:interval_end] += np.linspace(0, 30, interval_end - interval_start)
    is_anomaly[interval_start:interval_end] = 1

    # --- Второй аномальный интервал (провал/отказ датчика) ---
    interval2_start, interval2_end = 1650, 1665
    value[interval2_start:interval2_end] -= 20
    is_anomaly[interval2_start:interval2_end] = 1

    df = pd.DataFrame({
        "timestamp": timestamps,
        "value": value,
        "is_anomaly": is_anomaly,
    })
    return df


if __name__ == "__main__":
    df = generate_series()
    out_path = "server_load_metric.csv"
    df.to_csv(out_path, index=False)
    print(f"Сохранено {len(df)} строк в {out_path}")
    print(f"Доля аномалий: {df['is_anomaly'].mean():.4f}")
