# TransMex — Die Wieners | Integrantes 3 y 4

Código de optimización basado en `handoff_ga_sa.pdf`, `decision_base_datos.pdf`, `plan_entrenamiento.pdf`, `resultados_red.pdf`, `train_nn.py` y la configuración/pesos reales de F_COM_LOG_L_s42. No reentrena ni modifica la red. El paquete contiene el modelo y la tabla fusionada de features entregados en los ZIP, no los dos parquet operativos completos (no estaban en los ZIP).


> **Nota del repositorio:** por confidencialidad no se incluyen los parquet, el modelo entrenado (`modelo.keras` y su `config.json`, que guarda el vocabulario con nombres reales) ni los archivos por despacho de los resultados (asignaciones, histórico, intervalos, ventanas, compromisos). Los códigos de terminal se reemplazaron por `TERMINAL_A` y `TERMINAL_B`, así que `--terminal` debe pasarse con el código real. `test_ga.py` y `validar_red.py` no venían en el paquete entregado.

## 1. VS Code: ejecutar primero

Abra la carpeta extraída `GA_Transmex` en VS Code. En la terminal integrada (Python 3.11 o 3.12 recomendado):

```sh
python -m venv .venv
```
Windows PowerShell: `.venv\Scripts\Activate.ps1` (si el sistema bloquea scripts, use directamente `.venv\Scripts\python.exe` en lugar de `python`). macOS/Linux: `source .venv/bin/activate`.

```sh
python -m pip install -r requirements_keras.txt
python test_ga.py
python ga_transmex.py --demo --population 10 --generations 5 --sa-steps 20 --seeds 42,7 --out demo
```
Si TensorFlow no se instala, `python -m pip install -r requirements.txt` y use `--backend numpy` en las ejecuciones reales. Este backend realiza inferencia con las capas y pesos del archivo .keras, sin entrenar; comprobar equivalencia con Keras cuando esté disponible. El backend predeterminado es Keras.

## 2. Datos requeridos

Copie los dos archivos del integrante 1 en la raíz de esta carpeta:

```
GA_Transmex/
  ga_transmex.py
  test_ga.py
  validar_red.py
  requirements.txt
  requirements_keras.txt
  base_fusionada.parquet                 # agregar
  base_fusionada_limpia.parquet          # agregar
  entrenamiento_nn/dataset_nn.parquet   # incluido
  F_COM_LOG_L_s42/modelo.keras          # incluido
  F_COM_LOG_L_s42/config.json            # incluido
```

También se aceptan rutas explícitas `--full "ruta/base_fusionada.parquet" --clean "ruta/base_fusionada_limpia.parquet" --features "ruta/dataset_nn.parquet" --model "ruta/F_COM_LOG_L_s42"`.

**Alternativa si aún no tienen los dos parquet:** usar el CSV original autorizado (el que corresponde al SOURCE_ROW de su fusión) y Location Keys. No reconstruye las ventanas crudas: usa las variables nuevas ya fusionadas en `dataset_nn.parquet`. Se valida correspondencia de población, identificador, objetivos, ciudades, bandera DH, fechas/tractor entre tablas operativas; si no coincide, se detiene. No se infieren correspondencias de nombres enmascarados. Este modo no sustituye la base fusionada canónica, y debe usarse solo si SOURCE_ROW proviene del mismo orden de filas original.

```sh
python ga_transmex.py --original-csv "Transmex_Data(1).csv" --locations "Location Keys.csv" --backend numpy --population 20 --generations 20 --seeds 42 --out piloto
```

## 3. Confirmar la red ganadora

```sh
python validar_red.py
```
Esperado según resultados_red.pdf: MAE vacías aproximadamente 8.60, R² 0.641, sesgo agregado 1.8%; MAE cargadas aproximadamente 76.0. Si los resultados difieren materialmente, detener el uso del modelo y revisar versiones de features/config/pesos. `python validar_red.py --backend numpy` usa inferencia alternativa; `--compare` (requiere TensorFlow) contrasta ambos backends sobre 512 filas. El test se utiliza para comprobar la reproducción del modelo ya seleccionado, no para seleccionar hiperparámetros.

## 4. Primer caso real (rápido)

```sh
python ga_transmex.py --terminal TERMINAL_A --start 2026-08-03 --days 3 --population 20 --generations 20 --sa-steps 50 --seeds 42 --out piloto
```
El programa usa solo despachos comerciales de la terminal y split test, posteriores al 22 de julio. La instancia es un replay retrospectivo con tareas conocidas, no una prueba prospectiva. El estado inicial se obtiene del último despacho positivo terminado antes del inicio, sin cancelados. Se excluyen tractores sin estado conocido y, por defecto, tractores con compromisos ajenos al subconjunto durante el horizonte hasta terminar las tareas seleccionadas. Se consideran reasignables los DH de esa terminal completamente dentro de la ventana; no se garantizan compromisos finales de posicionamiento. Los tractores candidatos incluyen los de la asignación histórica (información retrospectiva) y otros activos en los siete días anteriores.

Si el histórico resulta no factible, NO reportar reducción histórica. Revisar `inst_00_historico_violaciones.csv`. Esto puede ocurrir por traslapes diarios, restricciones conservadoras, compromisos externos o posiciones iniciales faltantes. No se soluciona subiendo generaciones.

`--single-leg` restringe a órdenes de un solo despacho para reducir ambigüedad geográfica. `--strict-day` obliga a liberar el tractor al siguiente día calendario. `--allow-same-day` es una aproximación exploratoria que admite secuencias con inicio el mismo día y costo físico cero en el orden cronológico convencional; no demuestra horas de conducción ni ausencia de traslapes intradía. `--scope-only` ignora compromisos externos y sirve SOLO como escenario exploratorio, no como factibilidad real. No utilizar ambos --strict-day y --allow-same-day como justificación de tiempos exactos. `--cost distance` permite un control sin MLP. Si no hay una instancia posible, se registra el motivo; no se inventan ubicaciones ni tractores.

## 5. Sensibilidad en VALIDACIÓN, antes de prueba definitiva

```sh
python ga_transmex.py --split validation --start 2026-04-01 --terminal TERMINAL_A --days 3 --sensitivity --population 40 --generations 60 --seeds 42,7,123,1,2 --out sensibilidad_val
```
Ventanas completas entre 8 de marzo y 13 de mayo: no incluyen despachos de órdenes de entrenamiento posteriores al corte. Se cambian población, generaciones, cruce, mutaciones esperadas y enfriamiento individualmente. Priorizar frecuencia de factibilidad, después costo promedio y dispersión y número de evaluaciones. El archivo `corridas.csv` tiene valores efectivamente utilizados. No escoger parámetros con resultados test. Las opciones no constituyen una búsqueda exhaustiva. Si el tiempo es corto, usar dos semillas para piloto; cinco como mínimo para evaluación final.

## 6. Evaluación de 10 ventanas con parámetros congelados

Sustituir los valores por los elegidos en validación. No asumir que los valores de ejemplo son óptimos.

```sh
python ga_transmex.py --terminal TERMINAL_A --start 2026-08-03 --days 3 --instances 10 --population 40 --generations 60 --cross 0.8 --mutation 1 --sa-steps 200 --alpha 0.98 --seeds 42,7,123,1,2 --out evaluacion_test
```
Si hay una terminal más grande, reducir días o usar el límite `--max-tasks`. No truncar tareas dentro de una instancia para mejorar resultados. La memoria de costos escala aproximadamente K(N+K)N. El programa limita instancias demasiado grandes y registra por qué. Se escribe `corridas.csv` después de cada ventana. El tiempo depende de tamaño y CPU.

## 7. Modelo y parámetros

- Cromosoma: permutación de N tareas. Decodificador: inserción de cada tarea por prioridad en una ruta de tractor ordenada por fecha fija, evaluando el incremento de costo incluyendo el sucesor; no se reordenan fechas históricas. A diferencia de un decodificador que únicamente añade al final, puede insertar tareas anteriores. Un tractor puede aparecer en múltiples tareas, siempre que pasen restricciones.
- Costos: misma ciudad-estado = 0 millas de reposicionamiento interurbano (no significa cero millas locales); en otro caso, MLP con variables del tractor candidato y contexto recalculado, predicción calibrada por `expm1(clip(z*scale,0,12))*factor`. La salida de millas cargadas no se usa para alterar carga histórica. Si faltan coordenadas/categorías críticas o la predicción excede el máximo comercial observado en entrenamiento, se usa costo físico aproximado. Cada asignación registra fuente. La MLP fue entrenada observacionalmente; no demuestra causalidad ni distancia física. Las predicciones para nuevas combinaciones pueden ser extrapolaciones.
- Distancia para factibilidad: mediana histórica de DH de una sola pierna (mínimo 3, entrenamiento terminado antes del corte) o Haversine por 1.2 / 1.609344 según handoff. Cuando hay ambas, se impone al menos la distancia geodésica. El factor 1.2 es una hipótesis del handoff, no calibración nueva; `--road` permite sensibilidad. No usar millas predichas por MLP como tiempo físico. Tiempo de reposicionamiento = ceil(millas / 450). 450 = 45 mph × 10 h; supuesto del handoff, no cumplimiento comprobado de normativa de horas. Se exige misma división; las ventanas originales están a nivel orden. Se usan sus features para MLP, pero **no se reprograman ni se garantizan ventanas horarias en el GA**; el modelo usa fechas de despacho históricas fijas.
- Objetivo lexicográfico (tareas no asignadas, millas): es más seguro que penalización fija. Se registra penalización equivalente superior a N por el mayor costo finito, con piso 10,000, pero el comparador usa la tupla. Una solución parcial nunca genera ahorro ni empty ratio optimizado. Decodificador es heurístico y no garantiza encontrar toda solución existente; GA tampoco demuestra optimalidad global.
- GA: torneo de 3, OX, elitismo 2. Población 40, generaciones 60, cruce 0.8 son valores iniciales. Mutación es número de movimientos swap/insertion ~ Poisson(lambda) por cromosoma (lambda=1); no probabilidad por gen. Permutaciones siempre válidas. Comparación de poblaciones y generaciones no usa presupuesto fijo: registrar número de evaluaciones y costo computacional.
- SA: swap/insertion, temperatura inicial de mediana de incrementos positivos entre 30 vecinos con misma cobertura, T0=-mediana/log(.8); si no hay incrementos positivos, T0=0 (sin aceptación cuesta arriba apreciable). Enfriamiento geométrico alfa .98, 200 pasos inicialmente. No acepta empeorar cobertura; preserva mejor solución. Comparar GA/GA-SA y su presupuesto; no concluir superioridad intrínseca sin igualar evaluaciones.
- Benchmark: histórico usa las mismas tareas, matriz y restricciones; también se reportan millas observadas del subconjunto comercial, que son una magnitud distinta de reposicionamiento estimado. Se incluye greedy cronológico como referencia adicional. Una reducción frente a histórico solo se reporta si ambas soluciones cubren todas las tareas y cumplen restricciones del modelo. No es ahorro global de TransMex ni ahorro de todos los DH.

## 8. Monte Carlo opcional (integrante 4)

```sh
python ga_transmex.py --terminal TERMINAL_A --start 2026-08-03 --days 3 --population 40 --generations 60 --seeds 42,7,123,1,2 --mc 20 --out robustez
```
Escenarios hipotéticos: alternar eliminación y adición aleatoria de 10–20% de tareas (adiciones son copias de solicitudes, con ID sintético) y retrasar un día al 15% de tractores en promedio. Se recalculan costos, factibilidad y contexto. Se compara GA-SA con greedy cronológico sobre exactamente el mismo escenario, no con histórico inexistente de demandas nuevas. Se reporta factibilidad y distribución de reducción condicional a ambas políticas completas. No interpretar frecuencia como probabilidad operativa calibrada. Aumentar a 100+ escenarios si hay recursos y revisar convergencia. No incluir simultáneamente --sensitivity y --mc.

## 9. Resultados

- `config.json`: argumentos reproducibles.
- `corridas.csv`: por instancia, configuración, semilla, método GA/GA-SA, costos, cobertura, tiempo, reducción comparable, miles evitadas por orden, empty ratios y referencia greedy. `partial_miles` solo diagnóstico de solución incompleta. `seconds` es tiempo conjunto GA-SA; `evals` incluye ambos y cache de evaluaciones.
- `resumen.csv`: medias/desviaciones entre semillas (costos solo de soluciones completas, comparar junto a factibilidad).
- `inst_*_convergencia.csv`: mejor costo y no asignadas por generación.
- `inst_*_mejor.json`, `inst_*_asignacion.csv`: mejor solución según objetivo lexicográfico, procedencia de costos y secuencias.
- `inst_*_historico.csv` o `inst_*_historico_violaciones.csv`: comparación/diagnóstico.
- `instancias_no_evaluadas.csv` si aplica; `sensibilidad.png`.
- `monte_carlo.csv`, `monte_carlo_resumen.csv` si se solicita. Percentiles de escenarios comparables, no IC de la media.

**Confidencialidad:** los archivos de asignación operativos contienen IDs de orden/tractor y son de uso interno autorizado. Para presentar, usar resultados agregados y reemplazar terminales/ciudades/clientes por códigos no identificables, conforme a decisión_base_datos.pdf. No enviar el paquete con datos o modelos fuera del equipo autorizado.

## 10. Límites y pruebas

Se probaron sintéticamente unicidad, reutilización, traslapes, compatibilidad, OX/mutación y comparación con enumeración de 2^3 asignaciones. Se ejecutaron GA-SA, sensibilidad y dos escenarios MC sintéticos. Se abrió el archivo real .keras y se comprobó inferencia NumPy sobre una entrada artificial; no se contrastó contra TensorFlow en este entorno. No se pudo ejecutar la instancia real porque los dos parquet fusionados no se adjuntaron y el entorno de construcción carece de PyArrow/TensorFlow. Los resultados del demo no son cifras de TransMex. Los tiempos diarios, geografía a nivel orden, compromisos posteriores, remolques, tiempos de solicitud y horas exactas siguen siendo limitaciones. La prueba con base completa y `validar_red.py` debe realizarse en el equipo antes de presentar cifras. No afirmar factibilidad física ni ahorro causal garantizado.
