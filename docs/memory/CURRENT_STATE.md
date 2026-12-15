# CURRENT STATE — NVDA Quant Engine

> **Regla de relevo:** Este archivo debe mantenerse corto (máx. 1 página) y actualizarse obligatoriamente al cierre de cada sesión en Antigravity CLI.

## Estado General
* **Fase actual:** **Fase 4 (`inference-runtime` en Rust)** completada. Todas las compuertas de auditoría (Compuertas 1, 2 y 3) están cerradas al 100%. Listo para iniciar **Fase 5 (`sim-engine` — Backtesting y Paper Trading determinista en Rust)**.
* **Último hito completado (Sesión 7):**
  * **Crate `rust/crates/inference-runtime` (`ort v2.0.0-rc.15`):** Registrado en `rust/Cargo.toml` con `download-binaries`, `copy-dylibs` y `tls-rustls`; compila y ejecuta directo con `cargo test --workspace` sin variables ni pasos manuales de entorno.
  * **`RobustScaler` (`src/scaler.rs`) e Inferencia ONNX (`src/engine.rs`):** Paridad bit-a-bit con Python (`max_abs_diff = 0.000e0`), manejo seguro de `scale == 0.0 -> 1.0`, validación estricta de `feature_order`, `window_size` y contrato ONNX (`features` -> `dir_prob`, `ret_pred`, `vol_pred`).
  * **Detectores de Drift y Circuit Breakers (`src/drift.rs`, `src/circuit_breaker.rs`):** Pruebas KS y PSI contra `manifest.drift_baseline` y evaluador determinista sin `panic!` (`CircuitBreakerStatus::{Healthy, Warning, Tripped}` + `BreakerReason` serializable para NaN/Inf, esquema, rangos de salida y umbrales KS/PSI) integrado en `InferenceEngine::predict_window_guarded`.
  * **Paridad numérica Rust vs. Python/`onnxruntime` (Compuerta 3):** Verificada sobre 126 muestras reales (`artifacts/models/v1.0/parity_reference.json`): `dir_prob = 1.788e-7`, `ret_pred = 4.470e-8`, `vol_pred = 7.451e-9` (tol `1e-4`). `cargo test --workspace` (**27/27** en verde) y `cargo clippy -p inference-runtime --all-targets -- -D warnings` limpio.
* **Bloqueos activos:** Ninguno.

## Estado de Compuertas de Auditoría
* [x] **Compuerta 1 (Datos Crudos):** Aprobada al 100% (`raw_market_ohlcv`, `raw_macro_series` y `fundamental_events` verificados).
* [x] **Compuerta 2 (Point-in-Time y Features):** Aprobada al 100% (cero fuga de futuro, *warm-up* 50 días, snapshot Parquet `v1.0` inmutable verificado).
* [x] **Compuerta 3 (Paridad Python vs. ONNX en Rust):** Aprobada al 100% (paridad Rust `ort` vs. Python/`onnxruntime` `<= 1.788e-7` en 126 muestras reales; `RobustScaler` `0.000e0`).

## Siguiente Tarea Atómica (Sesión 8)
1. Crear e implementar `rust/crates/sim-engine` (ADR-007): motor determinista de *backtesting* y *Paper Trading* Long-Only + Efectivo, ejecución en `open` de $t+1$, comisiones, *slippage*, *Volatility Targeting* usando `vol_pred`, *Stop-Loss* e integración directa con `inference-runtime::GuardedPrediction` (paso a efectivo si `CircuitBreakerStatus::Tripped`).
2. Ejecutar simulación histórica sobre el snapshot `v1.0` con Champion `v1.0.0`, calcular métricas de portafolio (Sharpe, Max Drawdown, CAGR, Calmar, Turnover) y cubrir casos límite con pruebas unitarias y de integración en `cargo test --workspace`.

## Contexto Mínimo para la Próxima Sesión
* Leer únicamente: `CURRENT_STATE.md`, `ARCHITECTURE.md`, `DECISIONS.md` (ADR-001, ADR-007), `rust/Cargo.toml`, `rust/crates/shared-types/src/lib.rs`, `rust/crates/inference-runtime/src/lib.rs`, `rust/crates/inference-runtime/src/engine.rs` y `rust/crates/inference-runtime/src/circuit_breaker.rs`.
