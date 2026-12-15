# NVDA Quant Engine (`v1.0.0`)

Motor cuantitativo determinista **End-of-Day** para **NVDA** (horizonte semanal **$t+5$**, multi-tarea: dirección, retorno logarítmico y volatilidad) con control estricto *Point-in-Time*.

- **Plano de Ejecución (`100% Rust`):** ingesta (Yahoo/Stooq, FRED ALFRED, SEC EDGAR), 38 *features* PIT, exportación Parquet, inferencia ONNX (`ort`), detección de *drift* KS/PSI, *Circuit Breakers*, simulador *Long-Only + Efectivo* y dashboard TUI (`ratatui`, Catppuccin Latte).
- **Plano de Entrenamiento (`Python`):** validación *Walk-Forward* (32 pliegues, purga de 5 días), *benchmarks* `scikit-learn` vs. PyTorch (`GRU + Atención`) y exportación `model.onnx` + `manifest.json`.
- **Champion `v1.0.0`:** `BM-02` (`HistGradientBoosting`, OOS MCC `+0.0747`, Spearman IC `+0.1228`, paridad Rust/Python `<= 1.788e-7`).

> **Aviso:** Sistema de investigación y *Paper Trading* determinista (*End-of-Day*). **No opera dinero real.** Las simulaciones previas al corte `2026-12-11` solapan datos de entrenamiento (*in-sample*).

---

## Requisitos

- **Rust** (edición 2021, `cargo`, `clippy`)
- **Docker + Docker Compose** (PostgreSQL 16 + TimescaleDB)
- *(Opcional, solo reentrenamiento)* **Python >= 3.11**

---

## Inicio Rápido

```bash
# 1. Configurar credenciales (.env)
cp .env.example .env
# Definir FRED_API_KEY y SEC_EDGAR_USER_AGENT en .env

# 2. Levantar TimescaleDB (aplica migraciones SQL automáticamente)
docker compose -f infra/docker-compose.yml up -d

# 3. Ejecutar pipeline diario E2E (ingesta -> features -> simulación)
./scripts/run_daily.sh
```

---

## Comandos Útiles

```bash
# Ejecutar sin ingesta externa (offline / datos ya en BD)
./scripts/run_daily.sh --skip-ingest

# Modo --release y abrir dashboard TUI al terminar
./scripts/run_daily.sh --release --open-tui

# Evaluar ventana estrictamente out-of-sample (post-cutoff v1.0.0)
./scripts/run_daily.sh --skip-ingest --sim-start-date 2026-12-12

# Abrir únicamente el monitor TUI (Tab/1-3 vistas, j/k scroll, r recargar, q salir)
cargo run --manifest-path rust/Cargo.toml --bin tui-monitor
```

---

## Pruebas y Calidad

```bash
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace
python/.venv/bin/pytest python/tests -v
```

---

## Documentación

- **Documentación técnica completa (PDF / LaTeX):** [`docs/latex/main.pdf`](docs/latex/main.pdf) · [`docs/latex/main.tex`](docs/latex/main.tex)
- **Arquitectura, ADRs y contratos:** [`docs/memory/ARCHITECTURE.md`](docs/memory/ARCHITECTURE.md) · [`docs/memory/DECISIONS.md`](docs/memory/DECISIONS.md) · [`docs/memory/DATA_CONTRACTS.md`](docs/memory/DATA_CONTRACTS.md) · [`docs/memory/EXPERIMENTS.md`](docs/memory/EXPERIMENTS.md)
