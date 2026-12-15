# CURRENT STATE — NVDA Quant Engine

> **Regla de relevo:** Este archivo debe mantenerse corto (máx. 1 página) y actualizarse obligatoriamente al cierre de cada sesión en Antigravity CLI.

## Estado General
* **Fase actual:** **Fase 6 (`tui-monitor` — Monitor en terminal con `ratatui`)** completada. Todas las piezas del **Plano de Ejecución en Rust** (`shared-types`, `ingest-core`, `feature-engine`, `inference-runtime`, `sim-engine`, `tui-monitor`) implementadas y verificadas.
* **Último hito completado (Sesión 9):**
  * **Crate `rust/crates/tui-monitor` (ADR-004 / ADR-007):** Registrado en `rust/Cargo.toml` con `ratatui` + `crossterm` y paleta oficial **Catppuccin Latte** (`src/theme.rs`, fondo explícito `Base #eff1f5`, `Mantle #e6e9ef`, `Surface0 #ccd0da` y mapeo semántico `Green`/`Yellow`/`Peach`/`Red`/`Blue`/`Lavender`).
  * **Vistas, Datos y Resiliencia (`src/data.rs`, `src/app.rs`, `src/ui.rs`):** 3 pestañas navegables (`1:Resumen`, `2:Señales & Drift`, `3:Portafolio & Auditoría`) mostrando `pipeline_audit_log`, señal diaria `t+5` + *Circuit Breaker* + tabla KS/PSI por feature (`inference-runtime`), y curva de capital / métricas Strategy vs. Buy & Hold (`sim-engine`). Degradación limpia cuando TimescaleDB está offline (muestra `DB: OFFLINE` sin crashear y mantiene inferencia/drift sobre Parquet).
  * **Restauración segura de terminal (`src/main.rs`):** `TerminalGuard` con `Drop` + *panic hook* que restauran siempre `raw mode` y `LeaveAlternateScreen`, más atajos `q`/`Esc`, `Tab`/`1-3`, `j`/`k` y `r` para recargar.
  * **Calidad del Workspace:** `cargo clippy --workspace --all-targets -- -D warnings` limpio y `cargo test --workspace` (**36/36** en verde, incluidas **5** pruebas de estado y renderizado en `ratatui::backend::TestBackend`).
* **Bloqueos activos:** Ninguno.

## Estado de Compuertas de Auditoría
* [x] **Compuerta 1 (Datos Crudos):** Aprobada al 100% (`raw_market_ohlcv`, `raw_macro_series` y `fundamental_events` verificados).
* [x] **Compuerta 2 (Point-in-Time y Features):** Aprobada al 100% (cero fuga de futuro, *warm-up* 50 días, snapshot Parquet `v1.0` inmutable verificado).
* [x] **Compuerta 3 (Paridad Python vs. ONNX en Rust):** Aprobada al 100% (paridad Rust `ort` vs. Python/`onnxruntime` `<= 1.788e-7` en 126 muestras reales; `RobustScaler` `0.000e0`).

## Siguiente Tarea Atómica (Sesión 10)
1. Orquestación diaria *end-to-end* (script/comando único que encadene `ingest-core` -> `feature-engine` -> `inference-runtime` / `sim-engine` -> `tui-monitor`) y documentación operativa mínima en `README.md` (o inicio de fase de monitoreo *out-of-sample* / *Paper Trading* en vivo según prioridad del usuario).

## Contexto Mínimo para la Próxima Sesión
* Leer únicamente: `CURRENT_STATE.md`, `ARCHITECTURE.md`, `DECISIONS.md` (ADR-004, ADR-007), `rust/Cargo.toml` y los `src/main.rs` de `ingest-core`, `feature-engine`, `sim-engine` y `tui-monitor`.
