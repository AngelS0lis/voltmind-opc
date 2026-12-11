"""
VoltMind OPC - Generador de Dataset Realista de Telemetría GPU (MLOps)
======================================================================
Genera:
  1. data/telemetria_gpu_historico.csv (240 registros horarios de un nodo GPU)
  2. data/lectura_en_vivo.csv (lectura más reciente para inferencia en tiempo real)

Incluye deliberadamente:
  - Variables significativas para OLS (Utilizacion_GPU_Pct, Batch_Size, Temp_GPU_C)
  - Una variable altamente colineal (Carga_Tensor_Pct) para detectar y depurar por VIF > 10
  - Una variable de ruido no significativa (Uptime_Dias) para depurar por p-valor > 0.05
  - Predictores significativos para Logit (Latencia_ms, Cola_Peticiones, Temp_GPU_C)
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generar_dataset(seed: int = 42, n: int = 240) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    timestamps = pd.date_range(end="2026-12-10 22:00:00", periods=n, freq="h")

    # Variables operativas base
    utilizacion_gpu = np.clip(rng.normal(62, 22, n), 15, 98).round(1)
    batch_size = rng.choice([4, 8, 16, 24, 32, 48, 64], size=n, p=[0.10, 0.14, 0.22, 0.16, 0.18, 0.12, 0.08])

    # Temperatura correlacionada moderadamente con utilización (VIF saludable < 3.5)
    temp_gpu = np.clip(38.0 + 0.34 * utilizacion_gpu + rng.normal(0, 6.2, n), 40.0, 91.0).round(1)

    # Variable COLINEAL a propósito (para auditoría VIF > 10)
    carga_tensor = np.clip(0.96 * utilizacion_gpu + rng.normal(0, 1.8, n), 10.0, 99.0).round(1)

    # Variable NO SIGNIFICATIVA a propósito (ruido puro, p > 0.05)
    uptime_dias = rng.integers(1, 91, size=n)

    # Variables de carga de red/API para modelo Logit
    cola_peticiones = np.clip(
        np.round(0.18 * utilizacion_gpu + 0.15 * batch_size + rng.normal(0, 6.5, n)),
        0,
        48,
    ).astype(int)

    latencia_ms = np.clip(
        28.0 + 0.55 * utilizacion_gpu + 0.65 * batch_size + 1.15 * cola_peticiones + rng.normal(0, 14.0, n),
        22.0,
        195.0,
    ).round(1)

    # --------------------------------------------------------------------------
    # Variable objetivo continua (OLS): Consumo_Watts
    # --------------------------------------------------------------------------
    consumo_watts = (
        65.0
        + 1.85 * utilizacion_gpu
        + 0.75 * batch_size
        + 1.10 * temp_gpu
        + rng.normal(0, 8.2, n)
    ).round(1)

    # --------------------------------------------------------------------------
    # Variable objetivo binaria (Logit): Colapso_Timeout (0 = Estable, 1 = Timeout)
    # --------------------------------------------------------------------------
    logit_z = (
        -15.2
        + 0.068 * latencia_ms
        + 0.165 * cola_peticiones
        + 0.065 * temp_gpu
    )
    prob_colapso = 1.0 / (1.0 + np.exp(-logit_z))
    colapso_timeout = rng.binomial(1, prob_colapso)

    df = pd.DataFrame(
        {
            "Timestamp": timestamps,
            "Utilizacion_GPU_Pct": utilizacion_gpu,
            "Carga_Tensor_Pct": carga_tensor,
            "Batch_Size": batch_size,
            "Temp_GPU_C": temp_gpu,
            "Uptime_Dias": uptime_dias,
            "Latencia_ms": latencia_ms,
            "Cola_Peticiones": cola_peticiones,
            "Consumo_Watts": consumo_watts,
            "Colapso_Timeout": colapso_timeout,
        }
    )

    # Lectura en vivo simulada (escenario de hora pico con alerta activa para Demo Day)
    lectura_vivo = pd.DataFrame(
        [
            {
                "Timestamp": "2026-12-10 23:00:00",
                "Cliente": "VisionAI Cloud",
                "Nodo": "GPU-02 (NVIDIA L40S)",
                "Utilizacion_GPU_Pct": 86.5,
                "Carga_Tensor_Pct": 84.1,
                "Batch_Size": 48,
                "Temp_GPU_C": 81.2,
                "Uptime_Dias": 34,
                "Latencia_ms": 118.4,
                "Cola_Peticiones": 24,
            }
        ]
    )

    return df, lectura_vivo


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    df, lectura_vivo = generar_dataset()
    hist_path = data_dir / "telemetria_gpu_historico.csv"
    live_path = data_dir / "lectura_en_vivo.csv"

    df.to_csv(hist_path, index=False)
    lectura_vivo.to_csv(live_path, index=False)

    print(f"Dataset historico guardado en: {hist_path} ({len(df)} filas)")
    print(f"Tasa de Colapso_Timeout: {df['Colapso_Timeout'].mean() * 100:.1f}%")
    print(f"Lectura en vivo guardada en: {live_path}")


if __name__ == "__main__":
    main()
