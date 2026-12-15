#!/usr/bin/env bash
# End-to-end daily execution pipeline for NVDA Quant Engine (ADR-004 / ADR-007).
# Chains: ingest-core -> feature-engine -> sim-engine (inference-runtime) -> [optional] tui-monitor.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SKIP_INGEST=0
SKIP_FEATURES=0
SKIP_SIM=0
OPEN_TUI=0
RELEASE_MODE=0
SIM_JSON=0

MODEL_DIR="artifacts/models/v1.0"
SNAPSHOT_DIR="artifacts/snapshots"
SNAPSHOT_PATH=""
INGEST_START_DATE=""
SIM_START_DATE=""
SIM_END_DATE=""

usage() {
    cat <<'EOF'
Uso: scripts/run_daily.sh [OPCIONES]

Orquesta el Plano de Ejecución diario en Rust:
  1) ingest-core --mode all          (OHLCV, FRED ALFRED/VIX, SEC EDGAR)
  2) feature-engine --export-snapshot (Point-in-Time + Compuerta 2 + Parquet)
  3) sim-engine                       (Inferencia ONNX + Paper Trading Long-Only)
  4) tui-monitor                      (Opcional con --open-tui)

Opciones:
  --skip-ingest                 Omite la etapa de ingesta externa (ingest-core)
  --skip-features               Omite el recálculo de features y exportación Parquet
  --skip-sim                    Omite el reporte CLI de sim-engine
  --open-tui                    Abre tui-monitor al finalizar el pipeline
  --release                     Compila y ejecuta los binarios de Rust con --release
  --model-dir <DIR>             Directorio del modelo ONNX (default: artifacts/models/v1.0)
  --snapshot-dir <DIR>          Directorio de snapshots Parquet (default: artifacts/snapshots)
  --snapshot-path <FILE>        Ruta explícita a un snapshot Parquet (omite autodetección)
  --ingest-start-date <DATE>    Fecha inicial YYYY-MM-DD para ingest-core
  --sim-start-date <DATE>       Fecha inicial YYYY-MM-DD para sim-engine y tui-monitor
  --sim-end-date <DATE>         Fecha final YYYY-MM-DD para sim-engine y tui-monitor
  --json                        Emite la salida de sim-engine en formato JSON
  -h, --help                    Muestra esta ayuda
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-ingest)
            SKIP_INGEST=1
            shift
            ;;
        --skip-features)
            SKIP_FEATURES=1
            shift
            ;;
        --skip-sim)
            SKIP_SIM=1
            shift
            ;;
        --open-tui)
            OPEN_TUI=1
            shift
            ;;
        --release)
            RELEASE_MODE=1
            shift
            ;;
        --json)
            SIM_JSON=1
            shift
            ;;
        --model-dir)
            MODEL_DIR="$2"
            shift 2
            ;;
        --snapshot-dir)
            SNAPSHOT_DIR="$2"
            shift 2
            ;;
        --snapshot-path)
            SNAPSHOT_PATH="$2"
            shift 2
            ;;
        --ingest-start-date)
            INGEST_START_DATE="$2"
            shift 2
            ;;
        --sim-start-date)
            SIM_START_DATE="$2"
            shift 2
            ;;
        --sim-end-date)
            SIM_END_DATE="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Opción desconocida: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

CARGO_BASE=(cargo run --manifest-path rust/Cargo.toml)
if [[ "$RELEASE_MODE" -eq 1 ]]; then
    CARGO_BASE+=(--release)
fi

log_step() {
    echo ""
    echo "============================================================================"
    echo " [$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $1"
    echo "============================================================================"
}

# 1. Ingesta diaria (OHLCV + Macro FRED/VIX + SEC EDGAR)
if [[ "$SKIP_INGEST" -eq 0 ]]; then
    log_step "1/4 — Ejecutando ingest-core (--mode all)"
    INGEST_ARGS=(--mode all)
    if [[ -n "$INGEST_START_DATE" ]]; then
        INGEST_ARGS+=(--start-date "$INGEST_START_DATE")
    fi
    "${CARGO_BASE[@]}" --bin ingest-core -- "${INGEST_ARGS[@]}"
else
    log_step "1/4 — ingest-core omitido (--skip-ingest)"
fi

# 2. Cálculo de features Point-in-Time, Compuerta 2 y exportación de snapshot Parquet
if [[ "$SKIP_FEATURES" -eq 0 ]]; then
    log_step "2/4 — Ejecutando feature-engine (--export-snapshot --overwrite-snapshot)"
    "${CARGO_BASE[@]}" --bin feature-engine -- \
        --export-snapshot \
        --overwrite-snapshot \
        --snapshot-dir "$SNAPSHOT_DIR"
else
    log_step "2/4 — feature-engine omitido (--skip-features)"
fi

# Resolver automáticamente el snapshot Parquet más reciente si no se indicó explícitamente
if [[ -z "$SNAPSHOT_PATH" ]]; then
    SNAPSHOT_PATH="$(find "$SNAPSHOT_DIR" -maxdepth 1 -type f -name 'features_v*.parquet' | sort -r | head -n 1 || true)"
fi

if [[ -z "$SNAPSHOT_PATH" || ! -f "$SNAPSHOT_PATH" ]]; then
    echo "[ERROR] No se encontró un snapshot Parquet válido en '$SNAPSHOT_DIR'." >&2
    exit 1
fi

echo "Snapshot activo : $SNAPSHOT_PATH"
echo "Modelo ONNX     : $MODEL_DIR"

# 3. Inferencia ONNX + Simulación determinista (sim-engine / inference-runtime)
if [[ "$SKIP_SIM" -eq 0 ]]; then
    log_step "3/4 — Ejecutando sim-engine (inference-runtime + Paper Trading)"
    SIM_ARGS=(--snapshot-path "$SNAPSHOT_PATH" --model-dir "$MODEL_DIR")
    if [[ -n "$SIM_START_DATE" ]]; then
        SIM_ARGS+=(--start-date "$SIM_START_DATE")
    fi
    if [[ -n "$SIM_END_DATE" ]]; then
        SIM_ARGS+=(--end-date "$SIM_END_DATE")
    fi
    if [[ "$SIM_JSON" -eq 1 ]]; then
        SIM_ARGS+=(--json)
    fi
    "${CARGO_BASE[@]}" --bin sim-engine -- "${SIM_ARGS[@]}"
else
    log_step "3/4 — sim-engine omitido (--skip-sim)"
fi

# 4. Monitor TUI opcional
if [[ "$OPEN_TUI" -eq 1 ]]; then
    log_step "4/4 — Lanzando tui-monitor"
    TUI_ARGS=(--snapshot-path "$SNAPSHOT_PATH" --model-dir "$MODEL_DIR")
    if [[ -n "$SIM_START_DATE" ]]; then
        TUI_ARGS+=(--start-date "$SIM_START_DATE")
    fi
    if [[ -n "$SIM_END_DATE" ]]; then
        TUI_ARGS+=(--end-date "$SIM_END_DATE")
    fi
    "${CARGO_BASE[@]}" --bin tui-monitor -- "${TUI_ARGS[@]}"
else
    log_step "4/4 — Pipeline diario completado (usa --open-tui para abrir tui-monitor)"
fi
