# Evidencia visual de R13

Para reconstruir las seis figuras y sus tablas derivadas, ejecutar desde la raíz del repositorio:

```sh
python -m pip install -r analysis/requirements.txt
python analysis/graficas.py
```

El script lee las métricas originales archivadas en `evidence/` y no entrena una red, no simula resultados ni requiere imágenes privadas. Genera PNG, SVG y PDF vectoriales, además de CSV destinados a facilitar comprobaciones independientes de los cálculos. Esta reproducción de las figuras no sustituye una repetición independiente del experimento.

- `Metricas_R13.json`: historial de adaptación, inventario de clases y particiones, comparación R12–R13 por condición de iluminación y grupo.
- `Resumen_pruebas.json`: recuentos y matrices totales de R13.
- `Mezclas_externas.json`: muestra externa de nueve mezclas.

La pérdida corresponde al entrenamiento y el macro-F1 a validación; no son la exactitud de la prueba. Cada matriz tiene un total de 2,101 imágenes; los porcentajes se normalizan por clase real. Se excluyen los grupos solapados Alpha restos y Alpha plátano para sumar los conjuntos de prueba sin duplicar sus recuentos; las cáscaras se muestran por separado. La oscuridad y atenuación son condiciones de evaluación simuladas. Los envíos representan decisiones del modelo: separación física, tiempo de inferencia y funcionamiento del mecanismo en hardware no se verifican aquí.

La cobertura corresponde a las decisiones de enviar una imagen a uno de los dos destinos; el riesgo de envío corresponde a la proporción de envíos incorrectos entre las imágenes enviadas (no se define sin envíos). Retener no es equivalente a acertar la clase real: puede significar que no se tomó una decisión de separación. 

La composición por fuente y etiqueta original está en `inventario_etiquetas.csv`; las decisiones por clase (con retención distinguida de envío correcto) se registran en `decisiones_por_clase.csv`; los umbrales y precisión de calibración, junto con número de predicciones y fotos distintas, en `calibracion.csv`. La precisión de calibración no estima por sí misma el desempeño de prueba. Se utiliza IBM Plex Sans incluida en assets/fonts, con su licencia OFL; los PDF incrustan la fuente y los SVG contienen trazados para preservar la composición.
