# CURRENT STATE — NVDA Quant Engine

> **Regla de relevo:** Este archivo debe mantenerse corto (máx. 1 página) y actualizarse obligatoriamente al cierre de cada sesión en Antigravity CLI.

## Estado General
* **Fase actual:** Transición de Fase 0 (Diseño) -> **Fase 1 (Infraestructura y Datos)**.
* **Último hito completado:** Diseño conceptual cerrado (features, esquema DB, arquitectura Rust/Python/ONNX, red multi-tarea, benchmark, reglas de *Paper Trading* y estructura de directorios).
* **Bloqueos activos:** Ninguno.

## Estado de Compuertas de Auditoría
* [ ] **Compuerta 1 (Datos Crudos):** Pendiente (calendario NYSE, ajuste de *splits*, unicidad).
* [ ] **Compuerta 2 (Point-in-Time y Features):** Pendiente (cero fuga de futuro, *warm-up* de 50 días, cero `NaN`).
* [ ] **Compuerta 3 (Paridad PyTorch vs. ONNX en Rust):** Pendiente (Fase 3).

## Siguiente Tarea Atómica (Sesión 1)
1. Inicializar la estructura base de directorios del repositorio (`infra/`, `rust/`, `python/`, `docs/memory/`, `artifacts/`), `.gitignore` y `.env.example`.
2. Configurar `infra/docker-compose.yml` con PostgreSQL + TimescaleDB y redactar las migraciones iniciales (`001_hypertables.sql`, `002_metadata_and_audit.sql`).
3. Verificar que el contenedor levante limpio y que las tablas e *hypertables* se creen sin errores.

## Contexto Mínimo para la Próxima Sesión
* Leer únicamente: `CURRENT_STATE.md` y `ARCHITECTURE.md` (sección 3).