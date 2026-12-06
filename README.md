# wieners-empty_miles

Código y documentación del reto de Procesos Estocásticos (Die Wieners): reducción de millas vacías en el despacho de tractores de TransMex con un modelo híbrido de red neuronal (MLP), algoritmo genético y recocido simulado (GA-SA).

Las bases de datos de la empresa son confidenciales y **no están en el repositorio**. Los scripts esperan encontrarlas localmente con los nombres indicados abajo.

## Flujo

1. **Exploración inicial** (`datos/base_datos.ipynb`): tipos de identificadores, validación de fechas, duración de despachos y órdenes por mes.
2. **Fusión de bases** (`datos/merge_bases.py`): une la base anterior (`data.csv`) con el extracto enmascarado del 17 de noviembre y agrega coordenadas desde `Location_Keys.csv`. Salidas: `base_fusionada.parquet`, `fusion_resumen.csv`, `fusion_diccionarios.csv`.
3. **Limpieza y partición** (`datos/limpiar_fusion.py`): quita despachos con 0 millas totales, órdenes con estatus distinto de E y fechas inválidas; partición 80/10/10 por fecha del primer despacho de cada orden. Salidas: `base_fusionada_limpia.parquet`, `split_ordenes_fusion.csv`, `exclusiones_fusion.csv`, `dh_resumen_fusion.csv`.
   - `datos/split_y_dh.py` es la versión previa, sobre la base anterior sola (`exclusiones_v2.csv`, `dh_resumen.csv`, `dh_por_anio.csv`).
4. **Red neuronal** (`red_neuronal/`):
   - `preparar_dataset_nn.py` construye `dataset_nn.parquet` con las variables de entrada.
   - `train_nn.py` entrena una configuración (48 configuraciones × 3 semillas).
   - `run_cola.py` reparte las corridas entre varias computadoras: `python run_cola.py --maquina N --maquinas 6 --procesos 2 --horas 1.25`.
   - `recolectar.py` junta los resultados y los ordena por MAE de validación.
   - `predecir.py` carga una corrida entrenada y predice millas vacías y cargadas calibradas.
   - `resultados_referencia/` tiene métricas e historial de entrenamiento de tres corridas de prueba.
5. **Optimización GA-SA**: ver `docs/handoff_ga_sa.pdf` para el cálculo del costo tractor-carga con la red y el respaldo por distancia.

## Documentos (`docs/`)

| Archivo | Contenido |
|---|---|
| `decision_base_datos` | Comparación de las dos bases y decisión de fusionarlas |
| `plan_entrenamiento` | Diseño de la malla de configuraciones y entrenamiento distribuido |
| `resultados_red` | Sección de resultados de la red para el reporte |
| `handoff_ga_sa` | Guía para implementar el GA-SA con la red como función de costo |

## Resultados agregados (`resultados/`)

Conteos de exclusiones por regla, resumen de despachos DH por partición y por año, y calidad de la fusión. No contienen identificadores individuales.

## Requisitos

```
pip install -r red_neuronal/requirements.txt
```

Leer parquet requiere `pandas` y `pyarrow`.
