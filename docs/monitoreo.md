# Plan de monitoreo del modelo

Este documento describe cómo se vigila el modelo de fuga de clientes en producción. Cubre dos frentes:

- **Data drift**, que ya está implementado y corre en cada ejecución del batch.
- **Model drift y concept drift**, para cuando lleguen las etiquetas reales.

## 1. Punto de partida (línea base)

El modelo `champion` actual es LightGBM, versión 2 en el Model Registry. Sus métricas en el conjunto de test (30 % de train, estratificado) son:

| Métrica | Valor en test | Uso |
|---|---|---|
| AUC | 0.836 | Capacidad de ordenar clientes por riesgo |
| Gini | 0.673 | Equivalente a 2·AUC − 1, estándar en banca |
| KS | 0.513 | Separación máxima entre fugados y no fugados |
| % de fugas capturadas en el top 10 % | 40.1 % (lift 4.0) | **Métrica de negocio principal**: el área de retención contacta primero al decil de mayor riesgo |
| % de fugas capturadas en el top 20 % | 59.9 % (lift 3.0) | Capacidad de campaña ampliada |

Estas cifras son la referencia contra la que se compara el modelo cada mes.

La AUC en train (0.925) es bastante mayor que en test (0.836). Esa diferencia indica algo de sobreajuste, y es una razón más para vigilar el desempeño real.

## 2. Data drift: implementado

Cada ejecución del batch mensual (Lambda `bank-attrition-batch`, lanzada por EventBridge Scheduler el día 1 de cada mes) calcula lo siguiente:

- **PSI por variable** entre la población de entrenamiento y la de aplicación, con 10 bins.
- **PSI sobre la distribución del score**.
- Un **semáforo** por variable y para el score, según el PSI:

  | PSI | Estado |
  |---|---|
  | < 0.10 | Estable |
  | 0.10 – 0.25 | Alerta |
  | > 0.25 | Crítico |

- Dónde queda el resultado:
  - El reporte completo, en `s3://<bucket>/monitoring/<codmes>/psi_variables.csv`.
  - En MLflow, las métricas `psi_score`, `n_vars_alerta` y `n_vars_critico`, junto con el tag `estado_score`.

**Último resultado** (ejecución automática del 25/11/2026, OOT 202408): PSI del score de 0.0008 (estable), sin variables en alerta ni críticas.

El data drift solo indica que **la población cambió**. No dice si el modelo **sigue acertando**. Para eso hacen falta las etiquetas.

### 2.1 Prueba del monitor con lotes sintéticos

Los docentes publicaron lotes simulados (Kaggle, versión 3: `Lote_1_Sep-Dic_2024.xlsx`, `Lote_2_Ene-Feb_2025.xlsx` y la guía `Guia_drift_attrition.docx`) con 1.200 clientes por mes y sus etiquetas, que llegan dos meses después del corte (`FECHA_DISPONIBLE`). El módulo [`drift_lotes.py`](../src/bank_attrition/drift_lotes.py) los procesa así:

1. Calcula las features de cada mes con el mismo código del pipeline y las puntúa con el modelo `champion` del Registry, sin reentrenarlo.
2. Usa **septiembre–noviembre 2024 como referencia** de las entradas y **diciembre como control** para las etiquetas.
3. **Al puntuar** (sin etiquetas): PSI de todas las variables y del score, cambio del % de clientes de provincia en puntos porcentuales (umbral 10 pp) y prueba KS de los accesos al canal 2 (p < 0.01).
4. **Con etiquetas**: solo usa las disponibles a la fecha de evaluación. Calcula tasa real, probabilidad media, AUC, captura del top 10 % y tasa de fuga por rango de antigüedad, y las compara con diciembre.
5. Guarda `resumen.csv`, `alertas.csv`, `psi_variables.csv` y `tasa_antiguedad.csv` en `s3://<bucket>/monitoring/drift_lotes/<fecha_evaluacion>/`, registra un run `drift_lotes_<fecha>` en MLflow y, si existe el topic `ALERTAS_SNS_TOPIC_ARN`, envía un correo con las alertas críticas.

```bash
python -m bank_attrition.drift_lotes --fecha-evaluacion 2025-05-01
```

**Resultados con el `champion` v2** (fecha de evaluación 2025-05-01, con todas las etiquetas de los lotes 1 y 2):

| Mes | Rol | % provincia | PSI canal 2 | PSI score | Variables críticas | Prob. media | Tasa real | AUC | Captura top 10 % |
|---|---|---|---|---|---|---|---|---|---|
| 2024-09 | referencia | 37.2 | 0.001 | 0.004 | 0 | 0.331 | 0.149 | 0.721 | 0.207 |
| 2024-10 | referencia | 38.0 | 0.001 | 0.007 | 0 | 0.312 | 0.125 | 0.699 | 0.267 |
| 2024-11 | referencia | 38.8 | 0.001 | 0.005 | 0 | 0.339 | 0.158 | 0.735 | 0.290 |
| 2024-12 | control | 37.8 | 0.001 | 0.006 | 0 | 0.330 | 0.151 | 0.727 | 0.249 |
| 2025-01 | monitoreo | **67.3** | **0.210** | 0.009 | 1 | 0.338 | 0.164 | 0.747 | 0.244 |
| 2025-02 | monitoreo | **63.4** | **0.260** | 0.013 | 2 | 0.316 | 0.151 | 0.736 | 0.265 |

Lectura:

- **Diciembre (control) no genera alertas:** el monitor no da falsas alarmas en un mes estable.
- **Enero y febrero se detectan al puntuar**, sin esperar etiquetas: el % de provincia sube 29 y 25 pp, la prueba KS del canal 2 da p < 1e-40, y `FLAG_LIMA_PROVINCIA` y `NRO_ACCES_CANAL2_MENOS0` encabezan el ranking de PSI.
- **El cambio no afecta al modelo:** el PSI del score sigue estable y el AUC de enero y febrero (0.75 y 0.74) no cae frente al control (0.73). Es una alerta de datos que se investiga, pero no cumple los criterios de reentrenamiento.
- **El concept drift solo se ve con etiquetas.** Un cambio en la relación entre antigüedad y fuga, como el que la guía anuncia para marzo–abril, no mueve las entradas: se detecta cuando llegan las etiquetas, con la tasa por rango de antigüedad y el AUC frente al control. Los docentes confirmaron que ese tercer lote no se publicará, así que el caso se probó con una simulación propia (sección 2.2).
- **Limitación:** el modelo usa conteos de requerimientos por `DICTAMEN`, que la guía sugiere excluir de los predictores. Se mantuvo el modelo fijo, como pide la prueba.

### 2.2 Simulación propia de concept drift (marzo–abril 2025)

Como el lote de marzo–abril no se publicó, `drift_lotes.py --simular-concept-drift` lo genera a partir de diciembre 2024 (parámetros en `config.yaml`, sección `drift_lotes.simulacion_concept_drift`, semilla fija):

- **Entradas sin cambios:** los clientes y requerimientos de diciembre se copian con un ID nuevo y se corren 3 y 4 meses en el tiempo. Las features quedan idénticas a las de diciembre.
- **Relación antigüedad–fuga invertida:** en las etiquetas, los clientes con antigüedad 0 pasan a fugar con probabilidad 10 % (en diciembre, 23 %) y los de 6 años o más, con 30 % (en diciembre, 5 %). El resto conserva sus etiquetas reales.
- Las etiquetas llegan dos meses después (marzo el 2025-05-01, abril el 2025-06-01). Todo queda marcado como simulación: carpeta `monitoring/drift_lotes/<fecha>_simulacion_concept_drift/`, run `drift_lotes_<fecha>_simulacion_concept_drift` con el tag `simulacion=concept_drift` y asunto del correo con `[SIMULACIÓN]`.

```bash
python -m bank_attrition.drift_lotes --fecha-evaluacion 2025-06-01 --simular-concept-drift
```

**Resultado** (champion v2):

| Mes | Rol | PSI score | Variables críticas | Tasa real | AUC | Captura top 10 % | Alertas |
|---|---|---|---|---|---|---|---|
| 2024-12 | control | 0.006 | 0 | 0.151 | 0.727 | 0.249 | — |
| 2025-03 | simulado | 0.006 | 0 | 0.131 | **0.449** | **0.064** | 4, todas con etiquetas |
| 2025-04 | simulado | 0.006 | 0 | 0.130 | **0.421** | **0.045** | 4, todas con etiquetas |

- **Al puntuar no hay ninguna alerta:** las entradas son las de diciembre, así que el PSI y el % de provincia no cambian. Es el punto ciego del data drift.
- **Con etiquetas saltan todas:** caída del AUC (−0.28 y −0.31), caída de la captura del top 10 % y cambio de la tasa por antigüedad (rango 0: 9 % vs 23 %; rango 6+: 32 % vs 5 %). Según la sección 3.3, corresponde reentrenar.
- La simulación es extrema a propósito (invierte la relación), para mostrar con claridad qué alertas necesitan esperar las etiquetas.

**Resumen de la prueba:**

| Escenario | Detectado al puntuar | Detectado con etiquetas |
|---|---|---|
| Dic 2024, control | No hay alertas (correcto) | No hay alertas (correcto) |
| Ene–feb 2025, cambio en las entradas | Sí: % provincia, KS canal 2, PSI | Sin caída de desempeño: no se reentrena |
| Mar–abr 2025, concept drift (simulado) | No: las entradas no cambian | Sí: AUC, captura y tasa por antigüedad |

## 3. Model drift y concept drift: plan

### 3.1 Cuándo hay etiquetas

El modelo predice la fuga en los **próximos 6 meses**. La etiqueta real de los clientes scoreados en el mes *M* recién se conoce en el mes *M + 6*. Por ejemplo, los clientes scoreados en 202408 tienen etiqueta en 202502.

Por eso el monitoreo de desempeño trabaja siempre con un **rezago de 6 meses**. Cada mes se evalúa la cohorte scoreada 6 meses antes.

### 3.2 Métricas y frecuencia

| Qué se mide | Cómo | Frecuencia |
|---|---|---|
| **Desempeño (model drift)** | AUC, KS y % de fugas capturadas en el top 10 % de la cohorte *M − 6*, comparando sus scores guardados en `scores/<codmes>/` con las fugas reales | Mensual, cuando se cierra la etiqueta |
| **Calibración** | Probabilidad media predicha vs. tasa de fuga observada, global y por decil | Mensual |
| **Concept drift** | Cambio en la tasa de fuga observada y en la relación entre variables y fuga: se compara la importancia de variables de un modelo reentrenado con datos recientes contra la del `champion` | Trimestral |
| **Señales tempranas** (mientras no hay etiquetas) | PSI de variables y del score (ya implementado); % de clientes en segmento de riesgo alto; resultados de las campañas de retención que reporte el negocio | Mensual, en cada batch |

Los resultados se registran como un run `monitoreo_<codmes>` en el mismo experimento de MLflow, para ver su evolución en el tiempo.

### 3.3 Criterios para reentrenar

Se dispara un reentrenamiento si se cumple **cualquiera** de estas condiciones. Los umbrales de desempeño se comparan contra un **período de control** etiquetado y estable, no contra el test: la prueba con lotes sintéticos (sección 2.1) mostró que el nivel de AUC y de captura cambia con la población, aunque el modelo no se degrade.

| Condición | Umbral |
|---|---|
| Caída de desempeño | AUC del mes < AUC del control − 0.05 |
| Caída en la métrica de negocio | Captura en el top 10 % < 80 % de la del control |
| Concept drift | La tasa de fuga de un rango de antigüedad cambia ≥ 5 pp frente al control (rangos con ≥ 100 clientes) |
| Descalibración | La razón probabilidad media / tasa real cambia > 30 % frente al control |
| Data drift sostenido | PSI del score > 0.25 (crítico) **o** más de 3 variables en estado crítico durante 2 meses seguidos |
| Mantenimiento preventivo | Cada 12 meses, aunque no se cumpla nada de lo anterior |

La descalibración se mide como cambio y no como valor absoluto porque el `champion` sobrestima la probabilidad por diseño: LightGBM se entrenó con `is_unbalance: true`, que mejora el orden de los clientes pero infla las probabilidades (en los lotes sintéticos predice 33 % de fuga media frente a 15 % real). Para el negocio importa el orden; si se necesitara la probabilidad real, se calibraría el modelo (p. ej. con `CalibratedClassifierCV`).

### 3.4 Procedimiento de reentrenamiento

1. Se suben los datos nuevos a `raw/<yyyymm>/` y se actualiza el manifiesto y `config.yaml`.
2. Se ejecuta el workflow `train.yml` (GitHub Actions). Entrena los 3 modelos y registra el mejor.
3. **Champion/challenger:** el nuevo modelo solo pasa a `champion` si supera la AUC mínima (0.70) **y** la AUC del `champion` actual. Si no, queda como `challenger`.
4. Antes de promover a mano un `challenger`, se comparan ambos sobre la cohorte etiquetada más reciente. Esto evita elegir con un test desactualizado.
5. Al integrar a `master`, `cd.yml` despliega la API con el nuevo `champion`. El batch lo toma en su siguiente ejecución.
6. **Rollback:** si el nuevo modelo empeora, se reasigna el alias `champion` a la versión anterior en el Registry.

## 4. Responsables

| Rol | Responsabilidad |
|---|---|
| Equipo MLOps | Revisar cada mes el reporte de PSI y el run de MLflow, y lanzar el reentrenamiento cuando se cumpla un criterio |
| Equipo de Analytics | Proveer las etiquetas reales a los 6 meses y validar la calibración |
| Área de retención | Reportar resultados de campañas como señal temprana |

## 5. Mejoras futuras

- **Alertas automáticas:** `drift_lotes.py` ya publica en SNS las alertas críticas y escribe una línea `ALERTA_DRIFT` por alerta en CloudWatch. Falta extenderlo al batch mensual y crear una alarma si el batch falla.
- **Reentrenamiento automático:** lanzar `train.yml` desde el batch cuando se cumpla un criterio de la sección 3.3, con promoción champion/challenger automática.
- **Dashboard de drift:** evolución mensual del PSI y del desempeño por cohorte.
