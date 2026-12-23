# Índice de comprobación

Este documento permite que una persona o un programa encuentre el origen de cada afirmación importante sin depender de resúmenes.

| Afirmación | Archivo o campo de origen | Cómo comprobar |
| --- | --- | --- |
| 37,585 parámetros | evidence/Metricas_R13.json → params | verificar_evidencia.py |
| 23,122 entrenamiento, 658 validación, 537 calibración, 2,101 prueba | evidence/Metricas_R13.json → counts | verificar_evidencia.py |
| Distribución por fuente y clase | evidence/Metricas_R13.json → inventory | analysis/graficas.py |
| Cuatro épocas de adaptación | evidence/Metricas_R13.json → training | evidence/epocas_R13.csv |
| Matrices y rutas en tres condiciones de luz | evidence/Metricas_R13.json → comparison | analysis/verificar_evidencia.py |
| Prueba externa de nueve mezclas | evidence/Mezclas_externas.json | results.R12 y results.R13 |
| Dimensiones de la carcasa digital | design/geometria_v4.json → bounds | analysis/verificar_evidencia.py, o extraer desde Blender |
| Evidencia visual del diseño | renders/*.png | contrastar con design/Clasificador_Compacto_V4.blend |
| Planos | docs/Plano_arquitectonico_V4.pdf | 19 láminas, A-01 a A-19 |
| 164 mallas con coordenadas | design/registro_piezas_v4.csv | extraer despiece y generar planos |
| Ausencia de hashes repetidos en manifiestos archivados | evidence/Auditoria_manifiestos_R13.json | analysis/auditar_manifiestos.py con ZIP autorizado |
| Repetición real de 357 fotos | evidence/replica_RealWaste_R13.json | analysis/repetir_realwaste.py con fuentes autorizadas |
| Pruebas ejecutadas de modelo CPU | evidence/pruebas_modelo_cpu_R13.json | analysis/pruebas_modelo_cpu.py con checkpoint |
| Simulación previa a integración ESP32-CAM | evidence/simulacion_ESP32_CAM_R13.json y evidence/simulacion_ESP32_CAM_R13_recorte.json | analysis/simular_esp32_cam.py, con ZIP UCI e índices públicos |
| Ablación de preprocesamiento de cámara | evidence/ablacion_preprocesamiento_camara.json | analysis/ablacion_preprocesamiento_camara.py |
| Intersecciones de malla y visibilidad | evidence/auditoria_digital_V4.json | design/auditar_movimiento.py en Blender |
| Identidad del checkpoint R13 | evidence/Auditoria_manifiestos_R13.json | analysis/comprobar_modelo.py con checkpoint autorizado |

No confundir las métricas de validación con la exactitud de prueba; ni las decisiones de software con una separación física realizada. El registro de entrenamiento no constituye una repetición independiente. Aunque el checkpoint R13 está incluido, sin los pesos iniciales R12 y las imágenes fuente no se puede reproducir de extremo a extremo el entrenamiento R13.

El resumen de resultados y el programa de gráficas excluyen los subconjuntos solapados de AlphaTrash en las sumas globales y los conservan por separado en la evaluación específica.
