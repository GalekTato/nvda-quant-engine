# EXPERIMENTS — NVDA Quant Engine

Bitácora oficial de evaluación *Walk-Forward* (con purga de 5 días hábiles). Todas las métricas se reportan como **media ± desviación estándar** sobre todos los pliegues *out-of-sample*.

## Criterios de Aprobación (Red Neuronal vs. Benchmark Nivel 2)
* **Dirección:** MCC > 0.05 y al menos +0.03 sobre el mejor modelo de `scikit-learn`.
* **Retorno:** Mejora relativa de 3%–5% en MAE/Huber y Spearman IC > 0.05.
* **Volatilidad:** Superar obligatoriamente a la volatilidad realizada pasada (Nivel 0).
* **Financiero (con comisiones y slippage):** Profit Factor > 1.25, Sharpe/Sortino superior al benchmark y Max Drawdown menor a *Buy & Hold*.
* **Consistencia:** Ganar en >= 60% de los pliegues trimestrales.

---

## 1. Benchmark Base (`scikit-learn` / Heurísticos — Fase 2)

| Run ID | Snapshot | Nivel / Modelo | MCC (Dir) | MAE (Ret) | Pinball/MAE (Vol) | Sharpe (Sim) | Max DD | Notas |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `BM-00` | *Pendiente* | Nivel 0: Naïve / Buy & Hold | - | - | - | - | - | Piso absoluto |
| `BM-01` | *Pendiente* | Nivel 1: Logistic / Huber | - | - | - | - | - | Señal lineal |
| `BM-02` | *Pendiente* | Nivel 2: HistGradientBoosting | - | - | - | - | - | Rival a vencer |

---

## 2. Red Neuronal Multi-Tarea (PyTorch — Fase 3)

| Run ID | Snapshot | Arquitectura | Pliegues Ganados | MCC (Dir) | MAE (Ret) | Pinball/MAE (Vol) | Sharpe (Sim) | Max DD | Estado |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `NN-01` | *Pendiente* | GRU + Attn (3 cabezas) | - | - | - | - | - | - | *Pendiente* |

---

## 3. Registro de Promociones (Champion vs. Challenger)

| Fecha | Versión Modelo | Tipo (NN / HGB) | Compuerta 3 (Paridad ONNX) | Motivo de Promoción / Rechazo |
| :--- | :--- | :--- | :---: | :--- |
| *Pendiente* | - | - | [ ] | - |