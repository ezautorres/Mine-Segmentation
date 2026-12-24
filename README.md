# Pipeline Minas

Cómo funciona el paquete `src/models`, etapa por etapa, y qué tocar exactamente para cada cambio.

ABT a nivel `(fiidcuadrilla, week)` · ventana de 6 semanas · paso 1 · Spark 3.2

### Dónde está cada cosa

Cada archivo de `src/models` solo importa de los que están arriba en esta tabla.

| Archivo | Contenido |
|---|---|
| `constants.py` | `ORIENTATION`, `RATIOS`, `POSTERIOR_METRICS`, `SEED`, `SHRINK_M`, `CONFIRM_WEEKS`. Los catálogos del ABT vienen de `data/constants.py` |
| `specs.py` | `ShrinkSpec` y `default_shrink_specs` |
| `features.py` | `add_eligibility`, `compute_priors`, `build_features`, `fit_caps`, `apply_caps`, `feature_denominators`, `availability` |
| `pipeline.py` | `validate_block_weights`, `select_blocks`, `flatten_blocks`, `block_scaling_vector`, `build_pipeline` |
| `segmenter.py` | `Segmenter`: todo lo que viaja del fit al score, con `save` y `load` |
| `stability.py` | `canonical_mapping`, `stabilize_labels` y `stabilize_week` |
| `labels.py` | `fit_labels` y `rank_segments`: etiqueta de cada segmento, de Carbon a Diamante |
| `training.py` | `prepare_training_set` y `fit_segmenter` |
| `scoring.py` | `score`, `assign_non_eligible`, `add_nearest_cluster` y `add_centroid_distances` |
| `evaluation.py` | `segment_sizes`, `perfil_clusters`, `check_rf`, `label_report`, `stability_report` y `partial_assignment_report` |
| `exploration.py` | `feature_analysis` y `select_k`. Solo se importa en modo entrenamiento |
| `model.py` | Orquestación que usa `main.py`: `get_model`, `run_infer`, `run_week`, `evaluate_model` |

Fuera de `src/models`, `data/labels_table.py` lee la historia de la tabla publicada.

En la salida, `segment` (etiqueta de la semana) y `final_segment` (estabilizada) traen la etiqueta del segmento (Carbon, Bronce, Plata, Oro, Diamante) para todas las cuadrillas de la cosecha, y `segment_origin` dice de dónde salió la etiqueta de la semana. En producción, `segment` sale como el código de esa etiqueta en la tabla publicada (1 = Carbon … 5 = Diamante).

### Cuadrillas no elegibles

El modelo solo califica a las elegibles. A las demás se les asigna el centroide más cercano, midiendo la distancia en el espacio del modelo (mismo scaler y pesos por bloque) pero solo con las variables que tienen datos. Una variable tiene datos cuando su denominador es positivo (`feature_denominators`); si no, `build_features` la rellena con el prior o el límite inferior del cap, y ese valor no dice nada de la cuadrilla.

| `segment_origin` | Cuadrilla | Cómo se califica |
|---|---|---|
| `MODELO` | Elegible: al menos `MIN_CLIENTS` (20) clientes de antigüedad, con solicitudes y planes | El modelo, igual que siempre |
| `PARCIAL` | Con clientes de antigüedad, sin solicitudes o sin planes | Centroide más cercano sin las variables que le faltan |
| `POCOS_CLIENTES` | Con solicitudes y planes, pero menos de `MIN_CLIENTS` clientes de antigüedad | Centroide más cercano con todas las variables que tienen datos; casi siempre coincide con lo que daría el modelo. No entra al entrenamiento |
| `SIN_ANTIGUEDAD` | Sin ningún cliente con `min_weeks` semanas | La cosecha agrega todos sus clientes (`has_features = 0`) y se asigna igual que `PARCIAL` |
| `SIN_DATOS` | Ninguna variable con datos | Queda `NO_ELIGIBLE`. Con la cosecha actual no debería pasar; sí pasa en tablas cosechadas antes de este cambio |

Ninguna no elegible entra al entrenamiento. Las `SIN_ANTIGUEDAD` tampoco entran a la mediana semanal de la deflactación, que solo usa filas con `has_features = 1`, así que no cambian las variables de las demás.

### Corrida semanal en producción

Con `"production_mode": true` en `config/params.json`, cada corrida:

1. Cosecha solo `week` con `get_dataset`, con el mismo `min_weeks` del entrenamiento. Mientras haya menos de `CONFIRM_WEEKS` semanas propias publicadas (las primeras corridas oficiales) cosecha además las `CONFIRM_WEEKS + 1` semanas anteriores, que solo se usan para estabilizar: se entrega únicamente `week`.
2. Lee de `ma_bdbaz.ml_cyc_clasificacion_minas` las últimas `CONFIRM_WEEKS` filas de cada cuadrilla anteriores a `week` y publicadas por este modelo, es decir, con `adicional_1_int = LABELS_VERSION` (`get_label_history`): `sgmto_mina` es la etiqueta final y `fitipo_mina` el código de la etiqueta de la semana, que `run_week` convierte de vuelta a etiqueta.
3. Hace el scoring y aplica la regla de `CONFIRM_WEEKS` a la semana nueva (`run_week` → `stabilize_week`).

La salida ya trae los valores de esa tabla: `final_segment` corresponde a `sgmto_mina` y `segment` a `fitipo_mina`, con el código de `LABEL_CODES` (1 = Carbon … 5 = Diamante). `segment` queda nulo en las `NO_ELIGIBLE`, que no tienen código. Cuando la regla de `CONFIRM_WEEKS` frena un cambio, `segment` y `final_segment` no coinciden: uno es la semana y el otro lo publicado.

Corrida semana tras semana, da el mismo `final_segment` que `stabilize_labels` sobre todo el historial. La excepción son las `NO_ELIGIBLE`: como se publican sin código, no confirman un cambio y la cuadrilla conserva su última etiqueta. El arranque es limpio: las filas del proceso anterior tienen `adicional_1_int` nulo y nunca se leen. Con `CONFIRM_WEEKS = 3`, las tres primeras corridas oficiales se estabilizan con las semanas extra que cosechan; desde la cuarta se usa la historia publicada. Una cuadrilla nueva, con menos de `CONFIRM_WEEKS` filas, toma la etiqueta de la semana tal como sale. Si `adicional_1_int` no se carga en la tabla publicada, todas las corridas cosechan las semanas extra; el log muestra cuántas semanas propias encontró. Para volver a arrancar limpio tras un reentrenamiento, sube `LABELS_VERSION` en `data/constants.py`.

Con `"production_mode": false` se corre la evaluación sobre la tablota. `perfil.csv`, `rf.csv` y `etiquetas.csv` usan solo las cuadrillas con origen `MODELO`, para seguir midiendo qué significa cada etiqueta. `tamanos_segment.csv`, `origen.csv`, `cambios_semana.csv` y `transiciones.csv` usan todas, porque describen lo que se publica. `validacion_parcial.csv` mide qué tan confiable es la etiqueta de las no elegibles (`partial_assignment_report`).

---

## 1. El modelo mental

Tres ideas sostienen todo el módulo. Si las tienes claras, el resto es mecánica.

### Una fila es una cuadrilla en una semana

El ABT llega a nivel `(fiidcuadrilla, week)`. Cada fila resume la ventana de *n* semanas hacia atrás desde esa semana pivote. Con paso 1, filas consecutivas de la misma cuadrilla comparten *n−1* semanas: son casi la misma observación. Eso no estorba al scorear; sí importa al entrenar, y es lo que resuelve el muestreo.

### Nada se calcula dos veces

Todo lo que es una *estadística* —medias, desviaciones, priors, centroides— se calcula una vez sobre el conjunto de entrenamiento y se congela. En scoring nunca se recalcula nada: si se recalculara, las etiquetas de una semana dependerían de esa semana y dejarían de ser comparables entre semanas.

### Los nulos no son huecos

En este ABT los nulos son **estructurales**: una cuadrilla sin solicitudes en la ventana no tiene una tasa de aprobación faltante, simplemente no tiene tasa. El módulo nunca imputa con la media global. Separa esos casos a segmentos reservados y, para las tasas condicionales, usa encogimiento contra un prior.

---

## 2. Fit y score

Las dos rutas comparten el mismo código de features. Lo que cambia es que una calcula y la otra consume.

| Ruta de entrenamiento | Ruta de scoring |
|---|---|
| `add_eligibility` — marca antigüedad (`MIN_CLIENTS`), solicitudes y planes | `add_eligibility` — mismo código, mismas reglas |
| filtro: solo semanas de train, solo elegibles | no elegibles → centroide más cercano con las variables que tienen datos (`assign_non_eligible`) |
| `compute_priors` — tasa agregada de cada razón | *priors congelados, vienen del fit* |
| `build_features` — intensidades · tasas encogidas · ILR | `build_features` — misma función, mismos argumentos |
| `pipeline.fit` — assembler → scaler → pesos → kmeans | *`model.transform` — medias, desviaciones y centroides congelados* |
| `canonical_mapping` — prediction → segment | *mapping congelado del fit* |

**Lo que viaja del fit al score** está todo dentro del objeto `Segmenter`: los `priors`, los `caps`, los `specs` y el `shrink_m` con que se construyeron las features, el `PipelineModel` (que carga las medias y desviaciones del scaler y los centroides), el `cluster_to_segment`, el `scaling_vec` y la etiqueta de cada segmento (`segment_label`) con su calificación y sus métricas. Se guardan juntos con `.save()` en la carpeta local de `model_path` (`../trained`, relativa a `src/`): el pipeline en `pipeline/` y el resto en `meta.json`. Spark ML escribe y lee el pipeline desde los executors, así que al guardar y al cargar pasa por una carpeta temporal en tu home de HDFS, que se borra al terminar. Si alguna de esas piezas se separa de las otras, las etiquetas dejan de significar lo mismo.

---

## 3. Etapa por etapa

### `add_eligibility(df)` — fit + score

Agrega tres banderas: `_tiene_cartera` (`n_clients > 0` y `sld_capital > 0`), `_tiene_solicitudes` (`n_reqs > 0`) y `_elegible` (ambas). En tu ABT eso reparte 89.4 % elegibles, 10.0 % con cartera pero sin solicitudes, 0.55 % sin cartera.

- **Por qué:** las cuadrillas sin actividad tienen nulos en cascada. Imputarlas con la media las manda al centro del espacio y contamina los centroides con un comportamiento que no ocurrió.
- **Si cambias:** mueves la frontera de qué entra al modelo. Subir el umbral (p.ej. `n_reqs >= 5`) limpia los centroides pero manda más cuadrillas a un segmento reservado.

### `compute_priors(df, specs)` — solo fit

Para cada `ShrinkSpec` calcula `sum(numerador) / sum(denominador)` sobre el train. Razón de sumas, no media de razones: el prior debe ser la tasa agregada de la cartera, no el promedio de cuadrillas con exposición distinta.

- **Salida:** un dict de 11 números, p.ej. `rt_aprobacion: 0.880`, `rt_digital: 0.207`, `rt_aprobacion_digital: 0.651`.
- **Cuidado:** se calcula *después* de elegir la muestra de entrenamiento. Calcularlo sobre todo el ABT metería información de las semanas de scoring dentro del modelo.

### `build_features(df, priors, …)` — fit + score

Es la función central y la razón de que esto sea un módulo y no un notebook: fit y score la llaman con los mismos argumentos, así que es imposible que las features se construyan distinto en cada lado. Hace tres cosas:

**Intensidades.** Convierte todo lo que escala con el tamaño en razones por cliente, con `log1p` porque son de cola pesada. Agrega `rt_abono_sld` (tasa de cobranza) y `rt_interes_sld` (rendimiento implícito), que no son redundantes con las anteriores. El tamaño en sí —`n_clients`— queda fuera del espacio: si entra, el primer eje del k-means es "cuadrilla grande vs chica" y ya.

**Tasas encogidas.** Por cada `ShrinkSpec`, reconstruye la tasa desde conteos y la encoge:

```
rate = (aprobadas + m·prior) / (solicitudes + m)
```

Con cero solicitudes devuelve exactamente el prior, que es la respuesta honesta de "no hay evidencia". Con muchas solicitudes el prior desaparece y queda la tasa observada. `m = 20` es el punto donde se equilibran: una cuadrilla necesita ~20 solicitudes de un producto para que su tasa pese más que el prior.

**ILR de las composiciones.** `pct_sld_*` son 8 proporciones que suman 1: rango 7, no 8, y la distancia euclidiana no es la métrica correcta en el símplex. Las coordenadas ILR son 7 ejes ortonormales donde la distancia euclidiana *sí* equivale a la distancia de Aitchison entre composiciones. Lo mismo con los 3 colores → 2 coordenadas.

- **Devuelve:** `(df, blocks)` — el dataframe con las columnas nuevas y el dict que dice qué feature pertenece a qué bloque.
- **Agregar feature:** créala aquí con `withColumn` y añádela a la lista del bloque que le corresponda. Si no la metes a un bloque, no entra al modelo.

### `build_pipeline(features, scaling_vec, k, …)` — solo fit

Cuatro etapas, guardadas como un solo objeto:

```python
VectorAssembler    handleInvalid="error"   # truena si hay nulo
StandardScaler     withMean, withStd       # cada feature: media 0, var 1
ElementwiseProduct scalingVec              # pesa cada bloque
KMeans             featuresCol="features"
```

- **error, no keep:** con `keep` un nulo entra como NaN, el scaler lo propaga y la asignación sale basura en silencio. Prefieres que reviente.
- **tol y semilla:** `tol=1e-6` con `k-means||`: que converja. Un tol grande hace que el resultado dependa de la semilla y no de los datos.

### `fit_segmenter(abt, k, …)` — solo fit

Orquesta todo lo anterior en **un solo `fit`**. El orden importa: primero se elige la muestra, luego se calculan los priors sobre esa muestra, después se construyen las features, y solo entonces se ajusta. El objeto que se perfila es el mismo que se guarda.

- **Devuelve:** un `Segmenter`: modelo, features, pesos, priors, mapping, perfiles, *k*, semilla y semanas de entrenamiento.

### `score(abt, seg, …)` — solo score

Parte el ABT en elegibles y no elegibles. Los elegibles pasan por el modelo y reciben como `segment` la etiqueta de su cluster. Los demás reciben la etiqueta del centroide más cercano con las variables que tienen datos (ver «Cuadrillas no elegibles»). Se unen con `unionByName` para que **toda** combinación cuadrilla-semana salga con fila: un panel operativo no puede tener huecos.

`segment_origin` dice cómo se obtuvo cada etiqueta. `prediction` es el número de cluster de k-means; úsalo solo para análisis, porque cambia al reentrenar.

---

## 4. Bloques y pesos

La palanca más importante que tienes, y la que más cambia el resultado.

Las features se agrupan en seis bloques conceptuales. Después del `StandardScaler` cada feature tiene varianza 1, así que un bloque de 7 columnas aporta 7 unidades de varianza y uno de 3 aporta 3: **el ancho del bloque decide su influencia, por accidente de conteo**. El `ElementwiseProduct` corrige eso multiplicando cada feature por `sqrt(w_b / p_b)`, con lo que el bloque aporta exactamente `w_b`.

| Bloque | Cols | Qué mide |
|---|---|---|
| `intensidad` | 7 | Saldo, abono, interés y volumen por cliente; tasa de cobranza |
| `mix_sld` | 7 | Mezcla de producto en la cartera (ILR de 8 partes) |
| `color` | 2 | Reparto del semáforo (ILR de 3 partes) |
| `aprobacion` | 3 | Tasa global, penetración digital, aprobación digital |
| `aprobacion_producto` | 5 | Tasa de aprobación por producto |
| `aprobacion_color` | 3 | Tasa de aprobación por color |

Con pesos iguales le estás pidiendo al k-means que reconcilie seis conceptos a la vez, y por eso la silueta sale plana. Si la pregunta de negocio es riesgo y cobranza, el resto diluye:

```python
block_weights = {
    "intensidad": 2.0, "color": 2.0, "aprobacion": 1.0,
    "mix_sld": 0.5, "aprobacion_producto": 0.25, "aprobacion_color": 0.5,
}
seg = fit_segmenter(abt, k=5, depth=6, sampling="weighted",
                    block_weights=block_weights)
```

---

## 5. Estabilidad de etiquetas

Son dos problemas distintos con dos soluciones distintas. Es fácil confundirlos.

### Entre reestimaciones — `canonical_mapping`

El número de cluster que devuelve k-means es arbitrario: al reestimar, el "3" de hoy puede ser el "1" de mañana, y cualquier tablero o regla de negocio que dependa del número se invierte sin avisar.

La solución: el módulo calcula el perfil de cada cluster sobre las columnas de `ORIENTATION` (`pct_red`, `pct_yellow`, `pct_green`, `rt_aprobacion`, `pct_sld_TOR`), construye un índice de severidad sumando z-scores orientados *entre* clusters, y ordena. El segmento 0 es siempre el perfil más sano; el *k*−1 el más deteriorado. Ese orden sale de los datos, no del azar de la inicialización.

Y si le pasas el modelo anterior con `previous=`, en vez de reordenar hace un emparejamiento húngaro entre los perfiles nuevos y los viejos: el segmento 3 de la reestimación es el heredero del 3 anterior, aunque su perfil se haya movido.

### Entre semanas — `stabilize_labels`

Con ventanas que comparten *n*−1 semanas, un salto de segmento de una semana casi nunca es un cambio de negocio: es la frontera del cluster cortando la trayectoria de la cuadrilla. La regla exige `confirm_weeks` semanas consecutivas en el nuevo segmento antes de mover a nadie, y mientras tanto arrastra el último confirmado.

En tus datos bajó el churn de 15.7 % a 8.8 %. Ten en cuenta que las primeras `confirm_weeks` semanas del panel son calentamiento: se aceptan crudas porque no hay historia, así que el churn de ese tramo no es interpretable.

> **No confundir.** El muestreo (`disjoint` / `weighted`) **no** da estabilidad de etiqueta. Corrige la ponderación por antigüedad en los centroides. La estabilidad viene de estas dos piezas y de nada más.

---

## 6. Qué tocar para qué

| Quiero… | Toco |
|---|---|
| Que el riesgo pese más que la mezcla de producto | `block_weights` en `config/params.json`; truena si un bloque no existe |
| Agregar o quitar una tasa condicional | `default_shrink_specs()` en `specs.py` — un `ShrinkSpec` por tasa, con su bloque |
| Cambiar qué define "sano" vs "deteriorado" | `ORIENTATION` en `constants.py` — columnas y signos |
| Cambiar cómo se ordenan las etiquetas | `LABEL_METRICS` en `constants.py` — métricas y pesos (positivo = más alto es mejor) |
| Cambiar los nombres de las etiquetas | `LABELS` en `constants.py`, de peor a mejor |
| Ver cuánto cambian las etiquetas de una semana a otra | `cambios_semana.csv` y `transiciones.csv`, que escribe `evaluate_model` |
| Cambiar la tabla publicada o el nombre de sus columnas | `get_label_history` en `data/labels_table.py` |
| Cambiar el mínimo de clientes de antigüedad para que el modelo califique a una cuadrilla | `MIN_CLIENTS` en `constants.py`; aplica igual al entrenar y al calificar |
| Agregar una variable de intensidad | `build_features` y su denominador en `INTENSITY_DENOMINATORS` (`features.py`) |
| Que las tasas con poca evidencia se peguen más al prior | `SHRINK_M` en `constants.py`, súbelo (40, 60…) |
| Cambiar cuánto tarda una cuadrilla en moverse de segmento | `CONFIRM_WEEKS` en `constants.py` |
| Usar la mezcla de colocación en vez de la de saldo | `mix_source="monto"` |
| Meter las dos mezclas | `include_both_mixes=True` — 14 coordenadas para un concepto, mídelo antes |
| Agregar una feature nueva | `build_features` + asignarla a un bloque en `blocks` |
| Cambiar *k* | `fit_segmenter(k=…)`; ver la nota de abajo |
| Cambiar qué cuenta como "sin actividad" | `add_eligibility` |
| Renombrar columnas de conteo | `default_shrink_specs()` en `specs.py` — los campos `num` y `den` |
| Ver si el modelo se aplica fuera de su espacio | `score(…, with_distances=True)` + `drift_report` |

> **Cambiar k.** Con *k* distinto no hay continuidad posible de segmento: `canonical_mapping` lo rechaza a propósito en vez de inventar un emparejamiento. Un cambio de *k* es una versión nueva del modelo y hay que comunicarlo a quien consume las etiquetas.

---

## 7. Lo que no se toca

Cinco invariantes. Cada uno corresponde a un error que ya estaba en el modelo anterior.

1. **Un solo `fit`.** El notebook viejo ajustaba el k-means para perfilarlo y después hacía un `pipeline.fit` distinto para guardar. Nada garantizaba que el modelo guardado fuera el evaluado. Aquí el objeto que se perfila es el que se guarda.
2. **Los priors se calculan en train y se congelan.** Recalcularlos en scoring es fuga: las asignaciones de una semana dependerían de esa semana.
3. **`handleInvalid="error"`.** Un nulo debe tronar, no convertirse en NaN silencioso.
4. **`prediction` no sale del módulo.** Solo `segment`. Si alguien aguas abajo mapea el número de cluster a un nombre de negocio, la próxima reestimación invierte los segmentos.
5. **El set de features es parte del modelo.** Si cambias qué features entran, el `Segmenter` guardado deja de ser aplicable — no es que empeore, es que sus centroides están expresados en otras coordenadas. Toca reentrenar.

---

## 8. Sobre "weighted"

Quitaste todo lo que no fuera paso 1 y te quedaste con `sampling="weighted"`. Eso hace una cosa concreta: `add_cuadrilla_weights` pone `w = 1/n_semanas` por cuadrilla, de modo que una cuadrilla presente en las 7 semanas pesa lo mismo que una presente en 2. Sin eso, el k-means pondera por antigüedad sin que nadie lo haya decidido.

Lo que **sí** te da: centroides honestos, usando todas las semanas.

Lo que **no** te da, y conviene que lo tengas claro antes de defenderlo:

- **No da estabilidad de etiqueta.** Eso viene de `canonical_mapping` y `stabilize_labels`. Son piezas independientes.
- **No arregla la dependencia entre filas.** Las réplicas de una cuadrilla siguen siendo casi idénticas. La silueta sigue optimista, así que `select_k` se corre sobre la muestra disjunta aunque el modelo final se entrene con pesos.

La formulación que sí sostiene el argumento que te pidieron: *"entrenamos con todas las semanas pero ponderando para que cada cuadrilla cuente una sola vez, de modo que los centroides no dependan de cuánto tiempo lleva operando cada zona"*. Eso es cierto y es defendible. Decir que el muestreo estabiliza las etiquetas no lo es, y es la clase de frase que alguien va a picar.
