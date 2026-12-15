# EXPERIMENTS — NVDA Quant Engine

Bitácora oficial de evaluación *Walk-Forward* (con purga de 5 días hábiles). Todas las métricas se reportan como **media ± desviación estándar** sobre todos los pliegues *out-of-sample*.

## Criterios de Aprobación (Red Neuronal vs. Benchmark Nivel 2)
* **Dirección:** MCC > 0.05 y al menos +0.03 sobre el mejor modelo de `scikit-learn`.
* **Retorno:** Mejora relativa de 3%–5% en MAE/Huber y Spearman IC > 0.05.
* **Volatilidad:** Superar obligatoriamente a la volatilidad realizada pasada (Nivel 0).
* **Financiero (con comisiones y slippage):** Profit Factor > 1.25, Sharpe/Sortino superior al benchmark y Max Drawdown menor a *Buy & Hold*.
* **Consistencia:** Ganar en >= 60% de los pliegues trimestrales.

---

## 1. Benchmark Base (`scikit-learn` / Heurísticos — Fase 2/3)

*Evaluación sobre `features_v1.0_2026-12.parquet` (**32 pliegues trimestrales Walk-Forward expansivos**, Train ≥ 3 años / Val 6 meses / Test 3 meses, purga de 5 días hábiles, `RobustScaler` ajustado solo en Train; ventana *out-of-sample*: `2018-09-28` a `2026-10-07`).*

| Run ID | Snapshot | Nivel / Modelo | MCC (Dir) | MAE (Ret) | Spearman IC (Ret) | Pinball/MAE (Vol) | Sharpe (Sim) | Max DD | Notas |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `BM-00` | `features_v1.0_2026-12.parquet` | Nivel 0: Naïve / Buy & Hold | `+0.0000 ± 0.0000` | `0.05204 ± 0.01698` | `+0.0000 ± 0.0000` | `0.01346 ± 0.00482` | *Fase 4* | *Fase 4* | Piso absoluto (Dir=+1, Ret=media Train, Vol=persistencia `vol_5d`) |
| `BM-01` | `features_v1.0_2026-12.parquet` | Nivel 1: Logistic / Huber | `+0.0096 ± 0.1623` | `0.07304 ± 0.03854` | `+0.1422 ± 0.2327` | `0.01197 ± 0.00626` | *Fase 4* | *Fase 4* | Señal lineal (`C`/`alpha` en Val); mejora IC y Vol vs. Nivel 0 |
| `BM-02` | `features_v1.0_2026-12.parquet` | Nivel 2: HistGradientBoosting | `+0.0747 ± 0.1421` | `0.06207 ± 0.03146` | `+0.1228 ± 0.1800` | `0.01151 ± 0.00541` | *Fase 4* | *Fase 4* | Rival a vencer (MCC > 0.05, MAE Vol -14.5% vs. Nivel 0) |

---

## 2. Red Neuronal Multi-Tarea (PyTorch — Fase 3)

| Run ID | Snapshot | Arquitectura | Pliegues Ganados | MCC (Dir) | MAE (Ret) | Pinball/MAE (Vol) | Sharpe (Sim) | Max DD | Estado |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `NN-01` | `features_v1.0_2026-12.parquet` | GRU + Attn (2×48, `W=20`, 3 cabezas + Uncertainty Weighting) | `7/32 (21.9%)` | `-0.0309 ± 0.1228` | `0.06151 ± 0.02528` (IC `+0.1063 ± 0.2167`) | `0.00597` / `0.01194 ± 0.00579` | *Fase 4* | *Fase 4* | Rechazado vs. `BM-02` (ADR-005); supera `BM-00` en Vol e IC > 0.05 |

---

## 3. Registro de Promociones (Champion vs. Challenger)

| Fecha | Versión Modelo | Tipo (NN / HGB) | Compuerta 3 (Paridad ONNX) | Motivo de Promoción / Rechazo |
| :--- | :--- | :--- | :---: | :--- |
| `2026-12-14` | `v1.0.0` (`artifacts/models/v1.0/`) | `HGB (BM-02)` | `[ ]` Parcial (Python vs. ORT OK: `<= 5.96e-8`; cierre Rust en Sesión 7) | Promovido `BM-02` como Champion `v1.0.0` por ADR-005: `NN-01` ganó solo `7/32` pliegues (`21.9% < 60%`), MCC `-0.0309` (< `0.05` y < `BM-02 + 0.03`) y mejora MAE Ret `0.91%` (< `3%`). |