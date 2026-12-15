# NVDA Quant Engine (`v1.0.0`)

Motor cuantitativo determinista para **NVDA** con horizonte semanal (**t+5**, enfoque multi-tarea: dirección, retorno logarítmico y volatilidad) y control estricto *Point-in-Time*.

La arquitectura separa estrictamente dos planos desacoplados ([ARCHITECTURE.md](docs/memory/ARCHITECTURE.md), [DECISIONS.md](docs/memory/DECISIONS.md)):
* **Plano de Ejecución (100% Rust — `rust/crates/`):** `shared-types`, `ingest-core`, `feature-engine`, `inference-runtime`, `sim-engine` y `tui-monitor`.
* **Plano de Entrenamiento (Python — `python/src/`):** *benchmarks* en `scikit-learn`, entrenamiento PyTorch *Walk-Forward* con purga de 5 días y exportación a `model.onnx` + `manifest.json`.

---

## Requisitos Previos

* **Rust** (edición 2021, `cargo` y `clippy`).
* **Docker + Docker Compose** para PostgreSQL / TimescaleDB.
* Archivo `.env` en la raíz del repositorio basado en [`.env.example`](.env.example):

```bash
cp .env.example .env
# Configurar FRED_API_KEY y SEC_EDGAR_USER_AGENT para ingesta externa
```

---

## 1. Levantar TimescaleDB

```bash
docker compose -f infra/docker-compose.yml up -d
```

Las migraciones SQL en `infra/migrations/` se aplican automáticamente al inicializar el contenedor.

---

## 2. Ejecución Diaria End-to-End

El script [`scripts/run_daily.sh`](scripts/run_daily.sh) encadena todo el Plano de Ejecución en Rust (`ingest-core` → `feature-engine` → `sim-engine` → opcional `tui-monitor`):

```bash
# Flujo diario completo (ingesta + features + snapshot Parquet + simulación)
./scripts/run_daily.sh

# Omitir ingesta externa (útil offline o para recalcular sobre datos ya en BD)
./scripts/run_daily.sh --skip-ingest

# Ejecutar en modo --release y abrir el monitor TUI al terminar
./scripts/run_daily.sh --release --open-tui

# Evaluar una ventana estrictamente out-of-sample (posterior al cutoff de v1.0.0)
./scripts/run_daily.sh --skip-ingest --sim-start-date 2026-12-12
```

Consulta todas las opciones con `./scripts/run_daily.sh --help`.

---

## 3. Ejecución Manual por Módulo (Rust)

```bash
# 1) Ingesta (OHLCV, FRED ALFRED/VIX y SEC EDGAR Point-in-Time)
cargo run --manifest-path rust/Cargo.toml --bin ingest-core -- --mode all

# 2) Features Point-in-Time + Compuerta 2 + exportación de snapshot Parquet
cargo run --manifest-path rust/Cargo.toml --bin feature-engine -- --export-snapshot --overwrite-snapshot

# 3) Simulación determinista Long-Only + Efectivo (ADR-007)
cargo run --manifest-path rust/Cargo.toml --bin sim-engine -- \
  --snapshot-path artifacts/snapshots/features_v1.0_2026-12.parquet \
  --model-dir artifacts/models/v1.0

# 4) Monitor en terminal (Catppuccin Latte, ratatui)
cargo run --manifest-path rust/Cargo.toml --bin tui-monitor
```

### Atajos de `tui-monitor`
* `Tab` / `1` `2` `3`: Cambiar entre `1:Resumen`, `2:Señales & Drift` y `3:Portafolio & Auditoría`.
* `j` / `k` (o flechas): Desplazarse por tablas (`pipeline_audit_log`, drift KS/PSI, operaciones).
* `g` / `Home`: Volver al inicio del scroll.
* `r`: Recargar datos en vivo desde TimescaleDB, Parquet y ONNX.
* `q` / `Esc`: Salir restaurando la terminal.

---

## 4. Verificación y Calidad

```bash
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace
```

---

## Documentación de Referencia

* [docs/memory/CURRENT_STATE.md](docs/memory/CURRENT_STATE.md) — Estado actual y cierre de hitos.
* [docs/memory/ARCHITECTURE.md](docs/memory/ARCHITECTURE.md) — Arquitectura de dos planos y contratos de artefactos.
* [docs/memory/DECISIONS.md](docs/memory/DECISIONS.md) — ADRs cerrados (ADR-001 a ADR-007).
* [docs/memory/DATA_CONTRACTS.md](docs/memory/DATA_CONTRACTS.md) — Contratos de tablas y features.
