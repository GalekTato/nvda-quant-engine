# CURRENT STATE — NVDA Quant Engine

> **Regla de relevo:** Este archivo debe mantenerse corto (máx. 1 página) y actualizarse obligatoriamente al cierre de cada sesión en Antigravity CLI.

## Estado General
* **Fase actual:** **Fase 1 (Infraestructura y Datos)** en curso.
* **Último hito completado (Sesión 2):** TimescaleDB operativo en `localhost:5432`. Workspace Rust (`rust/Cargo.toml`) inicializado con crates `shared-types` e `ingest-core` (`sqlx` runtime queries, conector asíncrono Yahoo Finance + fallback Stooq con `User-Agent`, backoff exponencial y retardo entre tickers). Ingesta histórica real verificada: **27,036 filas** en `raw_market_ohlcv` (9/9 activos, 3,004 sesiones NYSE exactas c/u entre `2015-01-02` y `2026-12-11`, `missing_rows_count = 0`) y auditoría registrada en `pipeline_audit_log` (solo 2 warnings legítimos en `AMD`: `ZERO_VOLUME` el `2015-01-02` y rally real `+52.29%` el `2016-04-22`). `cargo check --workspace` y `cargo test --workspace` (5/5) limpios.
* **Bloqueos activos:** Ninguno.

## Estado de Compuertas de Auditoría
* [x] **Compuerta 1 (Datos Crudos — Mercado OHLCV):** Aprobada para los 9 activos de `assets_metadata` (unicidad, integridad OHLCV, ajuste de *splits* y alineación de calendario NYSE verificados). Pendiente extender a series macro (FRED/VIX) y fundamentales (SEC EDGAR).
* [ ] **Compuerta 2 (Point-in-Time y Features):** Pendiente (cero fuga de futuro, *warm-up* de 50 días, cero `NaN`).
* [ ] **Compuerta 3 (Paridad PyTorch vs. ONNX en Rust):** Pendiente (Fase 3).

## Siguiente Tarea Atómica (Sesión 3)
1. Implementar en `ingest-core` el conector macroeconómico hacia `raw_macro_series` (FRED: `DGS10`, `FEDFUNDS`, `CPIAUCSL` con `release_date` Point-in-Time + VIX `^VIX` vía Yahoo/FRED).
2. Implementar en `ingest-core` el conector de eventos fundamentales y calendario de *earnings* de NVDA hacia `fundamental_events` (SEC EDGAR CompanyFacts/Submissions con `filing_date` Point-in-Time).
3. Ejecutar ingesta histórica real de macro y fundamentales, verificando filas y registro en `pipeline_audit_log`.

## Contexto Mínimo para la Próxima Sesión
* Leer únicamente: `CURRENT_STATE.md`, `DATA_CONTRACTS.md` (secciones 1.C y 1.D), `DECISIONS.md` (ADR-002), `infra/migrations/001_hypertables.sql` (`raw_macro_series`), `infra/migrations/002_metadata_and_audit.sql` (`fundamental_events`) y `rust/crates/ingest-core/src/main.rs`.
