# DECISIONS (ADRs) — NVDA Quant Engine

Registro de decisiones arquitectónicas cerradas. Antigravity CLI debe respetar estas decisiones y no reabrirlas salvo instrucción explícita del usuario.

### ADR-001: Horizonte de predicción semanal (t+5) con enfoque Multi-Tarea
* **Decisión:** Predecir simultáneamente dirección binaria, retorno logarítmico acumulado y volatilidad realizada en ventanas móviles de 5 días hábiles.
* **Razón:** Los reportes trimestrales tienen muy pocas muestras (~40 en 10 años, alto *overfitting*) y el intradía introduce ruido extremo. Los *earnings* se modelan como features de calendario/evento, no como horizonte.

### ADR-002: Fuentes 100% gratuitas en Fase 1 y control estricto Point-in-Time
* **Decisión:** Usar Yahoo Finance/Stooq, FRED y SEC EDGAR. Toda unión con datos macro o fundamentales exige `release_date <= t` o `filing_date <= t`, y todos los precios se ajustan por *splits*.
* **Razón:** Maximizar valor antes de pagar APIs y eliminar cualquier fuga de futuro (*look-ahead bias*).

### ADR-003: PostgreSQL + TimescaleDB sobre MongoDB
* **Decisión:** Usar PostgreSQL con extensión TimescaleDB (en Docker) como almacenamiento principal.
* **Razón:** Los datos financieros requieren *joins* temporales eficientes y consistencia estricta; `JSONB` cubre la flexibilidad necesaria para respuestas crudas de APIs y futuras noticias.

### ADR-004: Desacoplamiento Rust (Ejecución) + Python (Entrenamiento) vía ONNX
* **Decisión:** Python solo entrena y exporta; Rust ejecuta ingesta, features, inferencia ONNX, *paper trading* y TUI.
* **Razón:** Aprovechar el rendimiento y bajo consumo de RAM/CPU de Rust en ejecución diaria sin perder el ecosistema de PyTorch y `scikit-learn`.

### ADR-005: Arquitectura Objetivo GRU + Atención Temporal vs. Benchmark scikit-learn
* **Decisión:** Establecer piso de referencia con `HistGradientBoosting` (y modelos Naïve/Lineales). La red neuronal (GRU + Atención + 3 cabezas con `BCEWithLogits`, `Huber` y `Softplus`/`Pinball` + *Uncertainty Weighting*) solo pasa a producción si supera al *benchmark* en el promedio *out-of-sample* y en al menos 60% de los pliegues.
* **Razón:** Principio de parsimonia y control de sobreajuste en series financieras medianas. Si `HistGradientBoosting` gana, se exporta a ONNX con la misma infraestructura.

### ADR-006: Validación Walk-Forward con purga de 5 días y RobustScaler aislado
* **Decisión:** Usar ventanas móviles/expansivas (3–4 años Train, 6 meses Val, 3 meses Test) con brecha de purga de 5 días hábiles entre cortes. El `RobustScaler` se ajusta solo en Train de cada pliegue.
* **Razón:** Evitar fuga temporal por solapamiento de etiquetas t+5 y resistir *outliers* de NVIDIA.

### ADR-007: Reentrenamiento controlado y Paper Trading conservador
* **Decisión:** Evitar *online learning* peso-a-peso (riesgo de olvido catastrófico). Usar reentrenamiento semanal o por *Concept Drift* bajo esquema *Champion vs. Challenger*. El simulador inicia *Long-Only + Efectivo*, ejecutando en `open` de t+1 con comisiones, *slippage*, *Volatility Targeting* y *Circuit Breakers* deterministas en Rust.
* **Razón:** Proteger el capital simulado ante cambios de régimen y fallos de datos.