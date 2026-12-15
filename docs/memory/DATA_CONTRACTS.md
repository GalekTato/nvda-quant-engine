# DATA CONTRACTS — NVDA Quant Engine

Especificación estricta de features, variables objetivo y contratos de intercambio entre Rust y Python.
* **Versión actual del Feature Set:** `v1.0`
* **Horizonte objetivo:** t+5 días hábiles (ventanas móviles diarias).
* **Ventana de calentamiento (*warm-up*):** Primeros 50 días hábiles marcados con `is_valid_row = false`.

---

## 1. Catálogo de Features (`v1.0` — 34 Descriptores)

### A. Mercado y Técnico de NVDA (14 features)
*Todos calculados sobre precios ajustados por splits (`adj_close` y factores OHLC).*
1. `nvda_log_ret_1d`: Retorno logarítmico diario (t vs t-1).
2. `nvda_log_ret_5d`: Retorno logarítmico acumulado a 5 días hábiles.
3. `nvda_log_ret_20d`: Retorno logarítmico acumulado a 20 días hábiles.
4. `nvda_dist_sma20`: Distancia porcentual de `adj_close` respecto a SMA(20).
5. `nvda_dist_sma50`: Distancia porcentual de `adj_close` respecto a SMA(50).
6. `nvda_realized_vol_5d`: Desviación estándar de retornos diarios en ventana de 5 días.
7. `nvda_realized_vol_20d`: Desviación estándar de retornos diarios en ventana de 20 días.
8. `nvda_atr_norm_14d`: ATR(14) dividido entre `adj_close`.
9. `nvda_garman_klass_vol`: Estimador de volatilidad intradía de Garman-Klass.
10. `nvda_rsi_14`: Relative Strength Index (14 días).
11. `nvda_macd_line`: Línea MACD (12, 26).
12. `nvda_macd_hist`: Histograma MACD (señal 9).
13. `nvda_bb_pos_20`: Posición relativa dentro de Bandas de Bollinger (20, 2 sigma).
14. `nvda_rel_vol_20d`: Volumen del día dividido entre promedio móvil de volumen de 20 días.

### B. Ecosistema Semiconductores e Índices (10 features)
15. `tsm_ret_5d`: Retorno logarítmico a 5 días de TSMC (`TSM`).
16. `asml_ret_5d`: Retorno logarítmico a 5 días de ASML (`ASML`).
17. `amd_ret_5d`: Retorno logarítmico a 5 días de AMD (`AMD`).
18. `intc_ret_5d`: Retorno logarítmico a 5 días de Intel (`INTC`).
19. `msft_ret_5d`: Retorno logarítmico a 5 días de Microsoft (`MSFT`).
20. `meta_ret_5d`: Retorno logarítmico a 5 días de Meta (`META`).
21. `soxx_ret_5d`: Retorno logarítmico a 5 días del sector semiconductores (`SOXX` / `^SOX`).
22. `qqq_ret_5d`: Retorno logarítmico a 5 días del NASDAQ-100 (`QQQ` / `^NDX`).
23. `corr_nvda_soxx_20d`: Correlación móvil de 20 días entre retornos de NVDA y SOXX.
24. `corr_nvda_qqq_20d`: Correlación móvil de 20 días entre retornos de NVDA y QQQ.

### C. Macroeconomía — FRED y Mercado (5 features)
*Regla Point-in-Time: solo valores con `release_date <= t`, propagados con forward-fill.*
25. `vix_level`: Nivel de cierre del índice VIX.
26. `vix_chg_5d`: Cambio porcentual a 5 días del VIX.
27. `us10y_level`: Rendimiento del Bono del Tesoro a 10 años.
28. `us10y_chg_5d`: Cambio semanal del US10Y.
29. `fed_funds_cpi_regime`: Tasa efectiva de la Fed y último CPI publicado (almacenados como columnas separadas `fed_funds_rate` y `cpi_yoy` si se prefiere 35 features).

### D. Fundamentales y Calendario — SEC EDGAR (5 features)
*Regla Point-in-Time: solo reportes con `filing_date <= t`.*
30. `days_to_next_earnings`: Días hábiles restantes al próximo reporte trimestral.
31. `days_since_last_earnings`: Días hábiles transcurridos desde el último reporte.
32. `last_eps_surprise_pct`: Sorpresa porcentual del último EPS reportado.
33. `last_yoy_rev_growth`: Crecimiento interanual de ingresos del último 10-Q/10-K.
34. `calendar_cyclical`: Codificación cíclica de día de la semana y mes (`dow_sin`, `dow_cos`, `month_sin`, `month_cos`).

---

## 2. Variables Objetivo (Targets a t+5)
* `target_dir_5d` (int): `1` si `adj_close[t+5] > adj_close[t]`, else `0`.
* `target_ret_5d` (float): `ln(adj_close[t+5] / adj_close[t])`.
* `target_vol_5d` (float): Desviación estándar de los retornos diarios en `[t+1, t+5]`.

---

## 3. Contrato de `manifest.json` (Python -> Rust)
Cada carpeta en `artifacts/models/vX.Y/` debe incluir `model.onnx` y `manifest.json` con:
* `model_version`: Identificador semántico (ej. `v1.0.0`).
* `feature_set_version`: Debe coincidir con `engineered_features` (`v1.0`).
* `window_size`: Entero W (20–30 días hábiles).
* `feature_order`: Arreglo ordenado con el nombre exacto de cada columna de entrada.
* `scaler`: Tipo (`RobustScaler`) + arreglos `center` (mediana) y `scale` (IQR) en el mismo orden de `feature_order`.
* `drift_baseline`: Cuantiles/histogramas de referencia de Train para pruebas KS/PSI en Rust.
* `validation_metrics`: Resumen *out-of-sample* (MCC, MAE, Pinball/Huber, Sharpe, Max Drawdown).