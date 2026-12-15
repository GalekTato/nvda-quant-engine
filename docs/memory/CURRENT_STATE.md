# CURRENT STATE — NVDA Quant Engine

> **Regla de relevo:** Este archivo debe mantenerse corto (máx. 1 página) y actualizarse obligatoriamente al cierre de cada sesión en Antigravity CLI.

## Estado General
* **Fase actual:** **Fase 2 (Feature Engineering Point-in-Time)** completada en DB (`engineered_features` `v1.0` + Compuerta 2 aprobada). Listos para exportar el *snapshot* Parquet inmutable e iniciar **Fase 3 (Entrenamiento y Benchmark Python)**.
* **Último hito completado (Sesión 4):** Creado el crate `feature-engine` en el workspace Rust (`rust/crates/feature-engine`) y tipo compartido `EngineeredFeatureRow` en `shared-types`. Cálculo histórico completo de las 38 columnas del catálogo `v1.0` + 3 targets `t+5` verificado en TimescaleDB:
  * **Ajustes clave:** OHLC ajustado por `adj_close / close` para `nvda_atr_norm_14d` y `nvda_garman_klass_vol` (cero picos en splits 2021/2024); `cpi_yoy` estrictamente Point-in-Time sobre vintages ALFRED con interpolación PIT sobre meses previos ya publicados ante el hueco BLS de `2025-10-01`; `days_to_next_earnings` estimado exclusivamente con filings `filing_date <= t` (cero fuga de futuro); `last_eps_surprise_pct` calculado con el proxy estacional split-consistente `(eps_actual - prior_year_eps) / |prior_year_eps|` desde `raw_payload` SEC EDGAR (53/53 filings).
  * `engineered_features` (`v1.0`): **3,004 filas** (`2015-01-02` a `2026-12-11`), **50** *warm-up* (`is_valid_row = false`), **2,954** válidas (`first_valid_dt = 2015-03-17`, **2,949** con targets `t+5` y **5** filas cola con targets `NULL`, 0 `NULL`/`NaN`/`Inf` en features, 5/5 pruebas contrafactuales PIT exactas).
  * `pipeline_audit_log`: `feature-engine:v1.0` (`success`, `rows_processed = 3004`, `anomalies = 0`). `cargo test --workspace` (**15/15**) limpio.
* **Bloqueos activos:** Ninguno.

## Estado de Compuertas de Auditoría
* [x] **Compuerta 1 (Datos Crudos):** Aprobada al 100% (`raw_market_ohlcv`, `raw_macro_series` y `fundamental_events` verificados).
* [x] **Compuerta 2 (Point-in-Time y Features):** Aprobada al 100% (cero fuga de futuro verificada con 5 cortes contrafactuales, *warm-up* exacto de 50 días, cero `NULL`/`NaN`/`Inf` en las 38 features válidas, cola de 5 sesiones con targets `NULL`).
* [ ] **Compuerta 3 (Paridad PyTorch vs. ONNX en Rust):** Pendiente (Fase 3).

## Siguiente Tarea Atómica (Sesión 5)
1. Agregar exportación de *snapshot* inmutable Parquet (`artifacts/snapshots/features_v1.0_YYYY-MM.parquet`, filas `is_valid_row = true`) en `feature-engine` (usando `arrow`/`parquet` en Rust) y generar el primer *snapshot* verificado desde `engineered_features`.
2. Inicializar el entorno Python (`python/pyproject.toml` + `python/src/data_loader.py` + `python/src/benchmark_suite.py`) implementando la validación **Walk-Forward con purga de 5 días** y `RobustScaler` aislado en Train (ADR-005, ADR-006) para los modelos base (Naïve, Lineal/Ridge-LogReg y `HistGradientBoosting`).

## Contexto Mínimo para la Próxima Sesión
* Leer únicamente: `CURRENT_STATE.md`, `DATA_CONTRACTS.md`, `DECISIONS.md` (ADR-004, ADR-005, ADR-006), `ARCHITECTURE.md` (Secs. 2 y 4), `rust/Cargo.toml` y `rust/crates/feature-engine/src/main.rs`.
