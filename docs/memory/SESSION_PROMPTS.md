# SESSION PROMPTS — Antigravity CLI

## 1. Prompt de Apertura de Sesión

Iniciamos una nueva sesión de trabajo en `nvda-quant-engine`.

Reglas estrictas de contexto:
1. Lee ÚNICAMENTE `docs/memory/CURRENT_STATE.md` y los archivos específicos indicados en su sección "Contexto Mínimo para la Próxima Sesión". No escanees el resto del repositorio a menos que sea estrictamente necesario para la tarea actual.
2. Respeta todas las decisiones cerradas en `docs/memory/DECISIONS.md` (ADRs). No propongas cambios de arquitectura, stack o horizonte salvo que yo lo pida explícitamente.
3. Si la tarea toca features, tablas o contratos, verifica primero `docs/memory/DATA_CONTRACTS.md` y `docs/memory/ARCHITECTURE.md`.

Antes de modificar o crear cualquier archivo:
- Confirma en máximo 5 líneas qué entendiste como la tarea atómica de hoy.
- Lista exactamente qué archivos vas a leer, crear o modificar.
- Espera mi confirmación para ejecutar.

---

## 2. Prompt de Cierre de Sesión

Vamos a cerrar la sesión. Actualiza la memoria persistente en `docs/memory/` siguiendo estas reglas:

1. `CURRENT_STATE.md` (obligatorio, máximo 1 página):
   - Actualiza el último hito completado y el estado de las Compuertas de Auditoría si hubo avances.
   - Registra cualquier bloqueo o pendiente exacto.
   - Define la "Siguiente Tarea Atómica" para la próxima sesión (un solo objetivo verificable).
   - Especifica el "Contexto Mínimo para la Próxima Sesión" (solo los archivos estrictamente necesarios).

2. Actualizaciones condicionales (solo si aplica a lo hecho hoy):
   - `DECISIONS.md`: Agrega un nuevo ADR breve si tomamos una decisión técnica relevante.
   - `ARCHITECTURE.md` o `DATA_CONTRACTS.md`: Actualiza solo si cambió algún módulo, tabla, feature o contrato.
   - `EXPERIMENTS.md`: Registra métricas (media ± desviación estándar) si corrimos benchmarks o validaciones.

Al terminar, muéstrame un resumen breve de qué archivos de `docs/memory/` modificaste y cuál quedó como siguiente tarea atómica.