# CURRENT STATE — NVDA Quant Engine

> **Regla de relevo:** Este archivo debe mantenerse corto (máx. 1 página) y actualizarse obligatoriamente al cierre de cada sesión en Antigravity CLI.

## Estado General
* **Fase actual:** **Fase 3 (Entrenamiento, Benchmark y Exportación ONNX)** completada. Champion `v1.0.0` (`BM-02` `HistGradientBoosting`) seleccionado por ADR-005 y exportado a `artifacts/models/v1.0/model.onnx` + `manifest.json` con paridad Python vs. `onnxruntime` verificada. Listo para iniciar **Fase 4 (`inference-runtime` en Rust)**.
* **Último hito completado (Sesión 6):**
  * **Entrenamiento `NN-01` (`python/src/nn_trainer.py`):** Implementada red Multi-Tarea **GRU (2×48) + Atención Temporal + 3 cabezas** (`BCEWithLogits`, `Huber delta=0.05`, `Softplus + Pinball q=0.5`, *Uncertainty Weighting*, CUDA RTX 4050, semillas fijas, *gradient clipping* y *Early Stopping*) evaluada sobre los mismos 32 pliegues *Walk-Forward* con purga de 5 días y ventanas causales `W=20` (`2018-09-28` a `2026-10-07`).
  * **Veredicto Champion vs. Challenger (ADR-005):** `NN-01` obtuvo MCC `-0.0309 ± 0.1228`, MAE Ret `0.06151 ± 0.02528` (`+0.91%` vs. `BM-02`), IC `+0.1063 ± 0.2167`, MAE Vol `0.01194 ± 0.00579` (supera `BM-00` en Vol e IC `> 0.05`, pero gana solo `7/32 = 21.9%` pliegues compuestos y no cumple compuertas de MCC ni mejora `>= 3%` MAE Ret). **`BM-02` (`HistGradientBoosting`) gana y se promueve a Champion `v1.0.0`.**
  * **Exportación ONNX (`python/src/model_exporter.py`):** Generados `artifacts/models/v1.0/model.onnx` (554 KB, grafo ONNX unificado con entrada `features: [batch, 1, 38]` y 3 salidas `dir_prob`, `ret_pred`, `vol_pred: [batch, 1]`) y `artifacts/models/v1.0/manifest.json` (38 KB, contrato 1:1 con `rust/crates/shared-types/src/manifest.rs`, `RobustScaler` + `drift_baseline` + métricas OOS).
  * **Paridad numérica y pruebas:** `onnxruntime` vs. Python sobre 126 muestras reales de validación: `max_abs_diff` `dir_prob = 5.96e-8`, `ret_pred = 1.49e-8`, `vol_pred = 3.73e-9` (tol `1e-4`). `pytest python/tests` (**13/13** en verde).
* **Bloqueos activos:** Ninguno.

## Estado de Compuertas de Auditoría
* [x] **Compuerta 1 (Datos Crudos):** Aprobada al 100% (`raw_market_ohlcv`, `raw_macro_series` y `fundamental_events` verificados).
* [x] **Compuerta 2 (Point-in-Time y Features):** Aprobada al 100% (cero fuga de futuro, *warm-up* 50 días, snapshot Parquet `v1.0` inmutable verificado).
* [ ] **Compuerta 3 (Paridad Python vs. ONNX en Rust):** **Parcial** — paridad Python vs. `onnxruntime` verificada (`<= 5.96e-8`); pendiente validación final desde Rust (`inference-runtime`) en Sesión 7 para cierre total.

## Siguiente Tarea Atómica (Sesión 7)
1. Implementar `rust/crates/inference-runtime` para cargar `artifacts/models/v1.0/model.onnx` + `manifest.json` (deserializado con `shared-types::ModelManifest`), replicar el escalado `RobustScaler` idéntico al de Python y ejecutar inferencia ONNX en Rust devolviendo `(dir_prob, ret_pred, vol_pred)`.
2. Ejecutar prueba de paridad numérica estricta Rust (`inference-runtime`) vs. Python/`onnxruntime` sobre el mismo vector de features para cerrar **Compuerta 3**, e implementar los detectores de *data drift* (KS/PSI usando `manifest.drift_baseline`) y *circuit breakers* deterministas.

## Contexto Mínimo para la Próxima Sesión
* Leer únicamente: `CURRENT_STATE.md`, `ARCHITECTURE.md`, `DATA_CONTRACTS.md` (Sec. 3 `manifest.json`), `DECISIONS.md` (ADR-004, ADR-007), `rust/crates/shared-types/src/manifest.rs`, `rust/crates/inference-runtime/Cargo.toml`, `rust/crates/inference-runtime/src/lib.rs` y `artifacts/models/v1.0/manifest.json`.
