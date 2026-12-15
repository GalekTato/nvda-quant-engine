# CURRENT STATE — NVDA Quant Engine

> **Regla de relevo:** Este archivo debe mantenerse corto (máx. 1 página) y actualizarse obligatoriamente al cierre de cada sesión en Antigravity CLI.

## Estado General
* **Fase actual:** **Release `v1.0.0` CERRADA y verificada end-to-end.** Tanto el **Plano de Entrenamiento en Python** (`Champion v1.0.0` ONNX) como el **Plano de Ejecución en Rust** (`shared-types`, `ingest-core`, `feature-engine`, `inference-runtime`, `sim-engine`, `tui-monitor`) y su orquestación diaria están operativos y validados.
* **Último hito completado (Sesión 10 — Cierre `v1.0.0`):**
  * **Ajustes en `tui-monitor`:**
    * Alineada la simulación histórica en `rust/crates/tui-monitor/src/data.rs` con los valores por defecto de `sim-engine` (`drift_window = None` en `run_with_engine`), eliminando los 2,895 disparos históricos del *Circuit Breaker* contra el baseline reciente y conservando el reporte KS/PSI de ventana reciente (`--drift-window 60`) en la pestaña `2:Señales & Drift`.
    * Mejorada la tabla de `pipeline_audit_log` (`data.rs` + `ui.rs`): orden determinista `ORDER BY COALESCE(finished_at, started_at) DESC, started_at DESC`, capacidad vertical dinámica con indicador de rango visible y columna `Módulo` ampliada (`Min(30)`) para mostrar `ingest-core:fundamental_events` sin truncamiento.
  * **Orquestación diaria y documentación operativa:**
    * Creado `scripts/run_daily.sh` (ejecutable, idempotente, con `--skip-ingest`, `--skip-features`, `--skip-sim`, `--open-tui`, `--release`, `--sim-start-date`, `--json` y autodetección del snapshot Parquet más reciente).
    * Creado `README.md` con guía operativa mínima (TimescaleDB, `.env`, flujo diario, ejecución por crate, atajos TUI y comandos de verificación).
  * **Verificación integral:** `./scripts/run_daily.sh --skip-ingest` ejecutado de extremo a extremo (Compuerta 2 `PASSED`, 2,954 filas válidas, `sim-engine` con 0 disparos de CB), `cargo clippy --workspace --all-targets -- -D warnings` limpio y `cargo test --workspace` (**36/36** en verde).
* **Bloqueos activos:** Ninguno.

## Estado de Compuertas de Auditoría (`v1.0.0`)
* [x] **Compuerta 1 (Datos Crudos):** Aprobada al 100% (`raw_market_ohlcv`, `raw_macro_series` y `fundamental_events` verificados).
* [x] **Compuerta 2 (Point-in-Time y Features):** Aprobada al 100% (cero fuga de futuro, *warm-up* 50 días, snapshot Parquet `v1.0` verificado).
* [x] **Compuerta 3 (Paridad Python vs. ONNX en Rust):** Aprobada al 100% (paridad Rust `ort` vs. Python/`onnxruntime` `<= 1.788e-7` en 126 muestras reales; `RobustScaler` `0.000e0`).

## Siguiente Tarea Atómica (Post-`v1.0.0` / Sesión 11)
1. Iniciar operación de **Paper Trading y monitoreo *out-of-sample* en vivo** (ejecuciones diarias con `./scripts/run_daily.sh --open-tui` posteriores al cutoff `2026-12-11`), o definir alcance de `v1.1` (p. ej., persistencia de señales/posiciones de *Paper Trading* en TimescaleDB o automatización *Champion vs. Challenger* bajo alerta de *Concept Drift*).

## Contexto Mínimo para la Próxima Sesión
* Leer únicamente: `CURRENT_STATE.md`, `DECISIONS.md` y `README.md` (más los archivos específicos del módulo a extender según la prioridad elegida).
