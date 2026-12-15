# CURRENT STATE — NVDA Quant Engine

> **Regla de relevo:** Este archivo debe mantenerse corto (máx. 1 página) y actualizarse obligatoriamente al cierre de cada sesión en Antigravity CLI.

## Estado General
* **Fase actual:** **Fase 1 (Infraestructura y Datos)** en curso.
* **Último hito completado (Sesión 1):** Estructura base del repositorio (`infra/`, `rust/crates/`, `python/src/`, `artifacts/`), `.gitignore`, `.env.example`, `infra/docker-compose.yml` (con montaje en `/docker-entrypoint-initdb.d/`) y migraciones SQL (`001_hypertables.sql`, `002_metadata_and_audit.sql`) verificadas sin errores ni warnings sobre `timescale/timescaledb:latest-pg16` (6 tablas, 3 *hypertables*, 9 activos sembrados en `assets_metadata`).
* **Bloqueos activos:** Red bridge (`veth`) de Docker deshabilitada en el host por desfase de kernel tras actualización de CachyOS (`7.3.7-2-cachyos` en ejecución vs. módulos `7.3.8-1-cachyos` instalados). Requiere reinicio del host para levantar `docker compose -f infra/docker-compose.yml up -d`.

## Estado de Compuertas de Auditoría
* [ ] **Compuerta 1 (Datos Crudos):** Pendiente (calendario NYSE, ajuste de *splits*, unicidad).
* [ ] **Compuerta 2 (Point-in-Time y Features):** Pendiente (cero fuga de futuro, *warm-up* de 50 días, cero `NaN`).
* [ ] **Compuerta 3 (Paridad PyTorch vs. ONNX en Rust):** Pendiente (Fase 3).

## Siguiente Tarea Atómica (Sesión 2)
1. Tras reiniciar el host, levantar `docker compose -f infra/docker-compose.yml up -d` y confirmar conexión a PostgreSQL/TimescaleDB en `localhost:5432`.
2. Inicializar el workspace de Rust (`rust/Cargo.toml`) con los crates `shared-types` e `ingest-core`.
3. Implementar el conector de ingesta de precios diarios hacia `raw_market_ohlcv` (Yahoo Finance / Stooq) y las validaciones iniciales de la Compuerta 1.

## Contexto Mínimo para la Próxima Sesión
* Leer únicamente: `CURRENT_STATE.md`, `ARCHITECTURE.md` (secciones 2 y 3), `DECISIONS.md` (ADR-002 y ADR-004) e `infra/migrations/001_hypertables.sql`.
