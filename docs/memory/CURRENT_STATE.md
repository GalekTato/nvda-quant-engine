# CURRENT STATE — NVDA Quant Engine

> **Regla de relevo:** Este archivo debe mantenerse corto (máx. 1 página) y actualizarse obligatoriamente al cierre de cada sesión en Antigravity CLI.

## Estado General
* **Fase actual:** **Fase 1 (Infraestructura y Datos)** completada. Listos para iniciar **Fase 2 (Feature Engineering Point-in-Time)**.
* **Último hito completado (Sesión 3):** Implementados en `ingest-core` los conectores Point-in-Time para macroeconomía (`macro_provider.rs`: FRED ALFRED con *chunking* de 5 años + `^VIX` Yahoo con fallback FRED `VIXCLS`) y fundamentales SEC EDGAR (`sec_provider.rs`: NVDA CIK `0001045810`, `User-Agent` desde `SEC_EDGAR_USER_AGENT`, *rate limit* <= 5 req/s, `raw_payload` JSONB). Ingesta histórica real verificada en TimescaleDB:
  * `raw_market_ohlcv`: **27,036 filas** (9/9 activos, 3,004 sesiones NYSE exactas c/u).
  * `raw_macro_series`: **6,938 filas** (`DGS10`: 3,010; `VIX`: 3,008; `CPIAUCSL`: 774 vintages ALFRED con lag mínimo 37 días; `FEDFUNDS`: 146 vintages con lag mínimo 28 días; `pit_violations = 0`).
  * `fundamental_events`: **53 filas** de `NVDA` (`13` 10-K + `40` 10-Q entre `2013-11-19` y `2026-12-09`, 53/53 con `revenue`, `yoy_rev_growth` y `eps_actual`, `pit_violations = 0`).
  * `pipeline_audit_log`: `ingest-core:macro_series` (`success`, 0 anomalías) e `ingest-core:fundamental_events` (`success`, 0 anomalías). `cargo test --workspace` (9/9) limpio.
* **Bloqueos activos:** Ninguno.

## Estado de Compuertas de Auditoría
* [x] **Compuerta 1 (Datos Crudos):** Aprobada al 100% (`raw_market_ohlcv`, `raw_macro_series` Point-in-Time ALFRED/VIX y `fundamental_events` Point-in-Time SEC EDGAR verificados en TimescaleDB y `pipeline_audit_log`).
* [ ] **Compuerta 2 (Point-in-Time y Features):** Pendiente (cero fuga de futuro, *warm-up* de 50 días, cero `NaN` en filas válidas).
* [ ] **Compuerta 3 (Paridad PyTorch vs. ONNX en Rust):** Pendiente (Fase 3).

## Siguiente Tarea Atómica (Sesión 4)
1. Crear crate `feature-engine` en el workspace Rust (`rust/Cargo.toml`) para calcular el catálogo `v1.0` de `DATA_CONTRACTS.md` (A: 14 técnicos NVDA, B: 10 ecosistema/correlaciones, C: macro Point-in-Time con `release_date <= t` y *forward-fill*, D: fundamentales/calendario Point-in-Time con `filing_date <= t` + targets `t+5`).
2. Implementar las validaciones de **Compuerta 2** (*warm-up* de 50 días hábiles con `is_valid_row = false`, cero `NaN`/`Inf` en filas válidas, auditoría Point-in-Time) y escribir en `engineered_features` + `pipeline_audit_log`.
3. Ejecutar el cálculo histórico completo de `engineered_features` (`v1.0`) contra TimescaleDB y verificar conteos, cobertura y Compuerta 2.

## Contexto Mínimo para la Próxima Sesión
* Leer únicamente: `CURRENT_STATE.md`, `DATA_CONTRACTS.md` (completo), `DECISIONS.md` (ADR-001, ADR-002, ADR-006), `infra/migrations/001_hypertables.sql` (`engineered_features`), `rust/Cargo.toml` y `rust/crates/shared-types/src/lib.rs`.
