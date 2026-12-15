# CURRENT STATE — NVDA Quant Engine

> **Regla de relevo:** Este archivo debe mantenerse corto (máx. 1 página) y actualizarse obligatoriamente al cierre de cada sesión en Antigravity CLI.

## Estado General
* **Fase actual:** **Fase 3 (Entrenamiento y Benchmark Python)** en progreso. *Snapshot* Parquet inmutable `v1.0` generado y **Benchmarks Nivel 0, 1 y 2 (`BM-00`, `BM-01`, `BM-02`)** completados y registrados en `EXPERIMENTS.md`.
* **Último hito completado (Sesión 5):**
  * **Rust (`feature-engine`):** Agregado módulo `snapshot.rs` (`arrow`/`parquet` con compresión ZSTD e inmutabilidad por defecto) + consulta `fetch_valid_engineered_features` y flags `--snapshot-only` / `--export-snapshot`. Exportado el primer *snapshot* verificado: `artifacts/snapshots/features_v1.0_2026-12.parquet` (**2,954 filas** `is_valid_row = true`, `2015-03-17` a `2026-12-11`, **2,949** con targets `t+5` y **5** filas cola con targets `NULL`).
  * **Python (`python/`):** Inicializado entorno `python/pyproject.toml` (`python/.venv`), creado `python/src/data_loader.py` (carga Parquet preservando la cola, filtrado de targets nulos solo al construir pliegues, validación **Walk-Forward expansiva con purga de 5 días**, `RobustScaler` aislado en Train y constructor causal de secuencias 3D `(Batch, W, F)`), `python/tests/test_data_loader.py` (**6/6** pruebas en verde) y `python/src/benchmark_suite.py`.
  * **Resultados Benchmark (32 pliegues trimestrales OOS, `2018-09-28` a `2026-10-07`):**
    * `BM-00` (Naïve/Persist.): MCC `0.0000`, MAE Ret `0.05204 ± 0.01698`, IC `0.0000`, MAE Vol `0.01346 ± 0.00482`.
    * `BM-01` (Logistic/Huber): MCC `+0.0096 ± 0.1623`, MAE Ret `0.07304 ± 0.03854`, IC `+0.1422 ± 0.2327`, MAE Vol `0.01197 ± 0.00626`.
    * `BM-02` (`HistGradientBoosting`): MCC `+0.0747 ± 0.1421`, MAE Ret `0.06207 ± 0.03146`, IC `+0.1228 ± 0.1800`, MAE Vol `0.01151 ± 0.00541` (**rival a vencer**).
  * `cargo test --workspace` (**16/16**) y `pytest python/tests/test_data_loader.py` (**6/6**) limpios.
* **Bloqueos activos:** Ninguno.

## Estado de Compuertas de Auditoría
* [x] **Compuerta 1 (Datos Crudos):** Aprobada al 100% (`raw_market_ohlcv`, `raw_macro_series` y `fundamental_events` verificados).
* [x] **Compuerta 2 (Point-in-Time y Features):** Aprobada al 100% (cero fuga de futuro, *warm-up* 50 días, snapshot Parquet `v1.0` inmutable verificado).
* [ ] **Compuerta 3 (Paridad PyTorch vs. ONNX en Rust):** Pendiente (siguiente sesión).

## Siguiente Tarea Atómica (Sesión 6)
1. Implementar `python/src/nn_trainer.py` (arquitectura Multi-Tarea **GRU + Atención Temporal + 3 cabezas** con `BCEWithLogits`, `Huber` y `Softplus`/`Pinball` + *Uncertainty Weighting* bajo los mismos 32 pliegues *Walk-Forward* con purga de 5 días y `W=20`–`30`, ADR-005/ADR-006) y registrar `NN-01` en `EXPERIMENTS.md` comparando pliegue a pliegue contra `BM-02`.
2. Implementar `python/src/model_exporter.py` para exportar el modelo ganador (`NN-01` si supera a `BM-02` en promedio y ≥ 60% de pliegues, o `BM-02` `HistGradientBoosting` si no) a `artifacts/models/v1.0/model.onnx` + `manifest.json` con prueba de paridad numérica (`onnxruntime`).

## Contexto Mínimo para la Próxima Sesión
* Leer únicamente: `CURRENT_STATE.md`, `EXPERIMENTS.md`, `DATA_CONTRACTS.md` (Sec. 3 `manifest.json`), `DECISIONS.md` (ADR-004, ADR-005, ADR-006), `python/pyproject.toml`, `python/src/data_loader.py` y `python/src/benchmark_suite.py`.
