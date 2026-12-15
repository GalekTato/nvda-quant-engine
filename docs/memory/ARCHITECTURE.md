# ARCHITECTURE — NVDA Quant Engine

Documento fuente de verdad sobre la arquitectura del sistema. Cualquier cambio en módulos, tablas o contratos debe actualizarse aquí antes de modificar código.

## 1. Principio de Diseño: Dos Planos Desacoplados
El sistema separa estrictamente la ejecución diaria del entrenamiento de IA. Rust y Python nunca se llaman en memoria; se comunican únicamente mediante **PostgreSQL/TimescaleDB**, archivos **Parquet** y artefactos **ONNX + `manifest.json`**.

* **Plano de Ejecución (100% Rust):** Ingesta, cálculo de features, inferencia, detección de drift, *paper trading* y monitoreo TUI. Corre a diario con consumo mínimo de recursos.
* **Plano de Entrenamiento (Python):** Experimentación, *benchmark* en `scikit-learn`, entrenamiento en PyTorch con validación *Walk-Forward* y exportación a ONNX. Corre semanalmente o bajo alerta de *Concept Drift*.

---

## 2. Organización de Módulos

### Workspace de Rust (`rust/crates/`)
* `shared-types`: Structs comunes, configuración, errores y esquema de `manifest.json`.
* `ingest-core`: Conectores asíncronos (Yahoo Finance/Stooq, FRED, SEC EDGAR) hacia tablas `raw_*`.
* `feature-engine`: Limpieza, reglas *Point-in-Time*, cálculo de 34+ features (Polars/Arrow), auditoría y exportación de *snapshots* Parquet.
* `inference-runtime`: Carga de `.onnx` + `manifest.json`, escalado idéntico al de entrenamiento, inferencia diaria, detectores de drift (KS/PSI, Page-Hinkley/ADWIN) y *circuit breakers*.
* `sim-engine`: Motor determinista de *backtesting* y *Paper Trading* (Long-Only, ejecución en `open` de $t+1$, comisiones, *slippage*, *Volatility Targeting* y *Stop-Loss*).
* `tui-monitor`: Interfaz ligera en terminal (`ratatui`) para estado del pipeline, alertas y portafolio.

### Entorno de Entrenamiento (`python/src/`)
* `data_loader`: Lectura de *snapshots* Parquet y construcción de tensores 3D `(Batch, W, F)` o matrices 2D para `scikit-learn`.
* `benchmark_suite`: Escalera de modelos base (Naïve, Lineales, `HistGradientBoosting`).
* `nn_trainer`: Red Multi-Tarea (GRU + Atención Temporal + 3 cabezas) bajo *Walk-Forward* con purga de 5 días.
* `model_exporter`: Exportación a ONNX, generación de `manifest.json` y prueba de paridad numérica contra PyTorch.

---

## 3. Esquema de Base de Datos (PostgreSQL + TimescaleDB)

### Hypertables (Series Temporales)
* `raw_market_ohlcv`: Precios históricos y diarios sin alterar (`timestamp`, `ticker`, OHLCV, `adj_close`, `source`, `ingested_at`).
* `raw_macro_series`: Series de FRED y VIX (`observation_date`, `series_id`, `value`, `release_date`, `source`).
* `engineered_features`: *Feature Store* alineado por día hábil de NVDA (`timestamp`, `feature_set_version`, 34+ columnas de features, `target_dir_5d`, `target_ret_5d`, `target_vol_5d`, `is_valid_row`).

### Tablas Relacionales Estándar
* `assets_metadata`: Catálogo de activos y su rol (`target`, `proveedor`, `competidor`, `cliente`, `indice`).
* `fundamental_events`: Reportes 10-Q/10-K y *earnings* con `filing_date` (control *Point-in-Time*) y `raw_payload` (`JSONB`).
* `pipeline_audit_log`: Salud de datos por ejecución (`run_id`, `module`, `status`, `missing_rows_count`, `anomalies_detected`).

---

## 4. Contratos de Intercambio (`artifacts/`)
* **Rust -> Python:** `artifacts/snapshots/features_vX_YYYY-MM.parquet` (inmutable).
* **Python -> Rust:** `artifacts/models/vX.Y/` conteniendo:
  * `model.onnx`: Grafo congelado de inferencia.
  * `manifest.json`: Versión de `feature_set`, orden exacto de columnas, parámetros del `RobustScaler` (mediana/IQR), distribuciones base para KS/PSI y métricas *out-of-sample*.