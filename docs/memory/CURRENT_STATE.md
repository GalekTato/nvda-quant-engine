# CURRENT STATE — NVDA Quant Engine

> **Regla de relevo:** Este archivo debe mantenerse corto (máx. 1 página) y actualizarse obligatoriamente al cierre de cada sesión en Antigravity CLI.

## Estado General
* **Fase actual:** **Fase 5 (`sim-engine` — Backtesting y Paper Trading determinista en Rust)** completada. Listo para iniciar **Fase 6 (`tui-monitor` — Monitor en terminal con `ratatui`)**.
* **Último hito completado (Sesión 8):**
  * **Crate `rust/crates/sim-engine` (ADR-007):** Registrado en `rust/Cargo.toml`; motor determinista **Long-Only + Efectivo** con ejecución causal en `open` de $t+1$, comisiones (`5 bps`), *slippage* (`5 bps`), *Volatility Targeting* (`25%` anual usando `vol_pred`), *Stop-Loss* realista (`low` de $t+1$ y *gap* bajista `open < stop_price` ejecutado a `open` con *slippage*) e integración directa con `inference-runtime::GuardedPrediction` (liquidación a efectivo ante `CircuitBreakerStatus::Tripped`).
  * **Ajuste por splits y carga de datos (`src/portfolio.rs`, `src/simulator.rs`):** El snapshot Parquet `v1.0` no contiene OHLCV; `sim-engine` lee `raw_market_ohlcv` de TimescaleDB (o CSV auxiliar `--ohlcv-path`) y ajusta `open/high/low` con `adj_close / close`, evitando saltos artificiales o *Stop-Loss* falsos en splits (2021, 2024).
  * **CLI, Benchmark y Validación (`src/main.rs`, `tests/historical_simulation.rs`):** Soporte para `--start-date` / `--end-date`, aviso explícito de solapamiento *in-sample* de `v1.0.0` (corte `2026-12-11`) y comparativa directa contra **Buy & Hold NVDA** (2015-03-17 -> 2026-12-11, 2954 sesiones, *in-sample*): Estrategia Sharpe `3.475`, MaxDD `-36.02%`, CAGR `119.99%`, Calmar `3.331`, Vol `23.51%` vs. Buy & Hold Sharpe `1.182`, MaxDD `-66.34%`, CAGR `58.96%`, Calmar `0.889`, Vol `49.45%`.
  * **Calidad del Workspace:** `cargo clippy --workspace --all-targets -- -D warnings` limpio (incluidos 4 lints previos en `feature-engine/src/features.rs`) y `cargo test --workspace` (**31/31** en verde).
* **Bloqueos activos:** Ninguno.

## Estado de Compuertas de Auditoría
* [x] **Compuerta 1 (Datos Crudos):** Aprobada al 100% (`raw_market_ohlcv`, `raw_macro_series` y `fundamental_events` verificados).
* [x] **Compuerta 2 (Point-in-Time y Features):** Aprobada al 100% (cero fuga de futuro, *warm-up* 50 días, snapshot Parquet `v1.0` inmutable verificado).
* [x] **Compuerta 3 (Paridad Python vs. ONNX en Rust):** Aprobada al 100% (paridad Rust `ort` vs. Python/`onnxruntime` `<= 1.788e-7` en 126 muestras reales; `RobustScaler` `0.000e0`).

## Siguiente Tarea Atómica (Sesión 9)
1. Crear e implementar `rust/crates/tui-monitor` con `ratatui` + `crossterm`: panel en terminal mostrando estado de salud del pipeline (`pipeline_audit_log`), señales diarias e indicadores de drift/circuit-breaker (`inference-runtime`), y curva de capital / métricas de *Paper Trading* vs. Buy & Hold (`sim-engine`).
2. Agregar pruebas unitarias para el estado de vista/renderizado en backend de prueba (`ratatui::backend::TestBackend`) y verificar `cargo clippy --workspace -- -D warnings` y `cargo test --workspace`.

## Contexto Mínimo para la Próxima Sesión
* Leer únicamente: `CURRENT_STATE.md`, `ARCHITECTURE.md`, `DECISIONS.md` (ADR-004, ADR-007), `rust/Cargo.toml`, `rust/crates/sim-engine/src/lib.rs`, `rust/crates/sim-engine/src/metrics.rs`, `rust/crates/inference-runtime/src/circuit_breaker.rs` y `rust/crates/shared-types/src/market.rs`.
