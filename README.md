# IA clasificadora de residuos

Prototipo de un contenedor inteligente para separar residuos orgánicos e inorgánicos mediante visión artificial, orientado inicialmente a cafeterías escolares.

![Vista del diseño compacto V4](renders/01_tres_cuartos.png)

El proyecto combina un diseño mecánico en Blender y un clasificador experimental entrenado en Python con PyTorch. El dispositivo contempla una cámara superior, iluminación interna controlada, una bandeja de inspección y distribución, y dos depósitos extraíbles. La clasificación tiene tres posibles respuestas: orgánico, inorgánico o retener cuando la identificación no es suficientemente fiable.

## Estado del proyecto

La revisión V4 mide aproximadamente 64.4 × 55.9 × 106.3 cm (ancho, fondo, alto). La entrada admite una pieza a la vez. El diseño incluye estados de inspección, retención, descarga A/B y servicio. No se ha construido ni validado el equipo físico; el archivo .blend representa el diseño, no una máquina certificada.

R13 tiene 37,585 parámetros y recibe imágenes RGB de 96 × 96 píxeles. Se entrenó a partir de R12 con 23,122 imágenes distintas y se evaluó con 2,101 imágenes de prueba, separadas de las de entrenamiento. El 4.0 % de las imágenes de entrenamiento son orgánicas; existe un desbalance considerable. La salida física permanece desactivada.

El proyecto ha alcanzado un avance significativo en el desarrollo del clasificador y en la definición digital del mecanismo de separación. Como equipo de estudiantes, continuamos perfeccionando el sistema dentro de los recursos, conocimientos y medios de experimentación a nuestro alcance.

**Prioridad actual.** Nos centramos en mejorar de manera significativa el desempeño del reconocimiento de residuos mediante la optimización del preprocesamiento, los filtros convolucionales y la arquitectura del modelo. Buscamos reducir los errores de clasificación de materiales orgánicos, objetos mezclados y escenas con iluminación adversa, manteniendo un comportamiento conservador ante la incertidumbre y una inferencia eficiente. R13 adaptó las capas de salida; las mejoras del codificador se someterán a comparaciones controladas y pruebas reproducibles antes de incorporarlas al sistema.

**Línea de investigación futura.** Una vez consolidada esta etapa, se contempla explorar el aumento de datos sintéticos mediante modelos generativos de imágenes cuyas licencias y condiciones de uso permitan expresamente utilizar sus resultados para el entrenamiento de otros modelos. La finalidad es complementar las fotografías reales con representaciones diversas de residuos, especialmente clases subrepresentadas y situaciones de difícil reconocimiento. Las imágenes generadas se identificarán como sintéticas y se limitarán al entrenamiento: las particiones de validación y prueba conservarán fotografías reales independientes. Su utilidad se comprobará mediante una comparación controlada entre entrenamiento exclusivamente con datos reales y entrenamiento con datos reales complementados por imágenes sintéticas. Esta metodología todavía no se ha aplicado a R13; constituye una opción de investigación futura, no una mejora ya demostrada. Como antecedente metodológico, véase Azizi et al., [Synthetic Data from Diffusion Models Improves ImageNet Classification](https://arxiv.org/abs/2304.08466) (2023).

La propuesta inicial de cuatro clases y cuatro depósitos con 320 fotografías por recolectar corresponde a una etapa conceptual. V4/R13 es una revisión posterior: dos depósitos físicos, tres decisiones y una colección de entrenamiento ampliada con fuentes externas.

## Contenido

- `src/`: arquitectura, preprocesamiento, entrenamiento, calibración y demostración de inferencia.
- `design/`: archivo Blender V4 editable, con animaciones del ciclo mecánico.
- `renders/`: cinco renders originales de V4 producidos el 23 de diciembre de 2026.
- `evidence/`: métricas, matrices de confusión y auditorías agregadas.
- `docs/`: ficha técnica, tarjeta del modelo y procedencia de datos.

El [checkpoint R13 original](src/IA_clasificadora_R13.pt) está incluido y permite ejecutar la demostración de inferencia sin descargar pesos adicionales. No se redistribuyen fotografías de terceros. Para verificar la identidad del archivo, consulte su SHA-256 en la auditoría de manifiestos. Reproducir el entrenamiento requiere adicionalmente los datos preparados y pesos de R12; el repositorio por sí solo no reconstruye el conjunto completo. No incluye firmware operativo de la revisión R13.

![Puerta de servicio abierta](renders/04_depositos.png)

Consultar [la tarjeta del modelo](docs/TARJETA_MODELO.md) y [las fuentes de datos](docs/FUENTES_Y_LICENCIAS.md). Para la versión en inglés, véase [README.en.md](README.en.md).

## Resultados y límites

| Condición de luz | Rutas correctas | Rutas erróneas | Retenciones | Total |
| --- | ---: | ---: | ---: | ---: |
| Normal | 1,083 | 83 | 935 | 2,101 |
| Atenuada (simulada) | 595 | 15 | 1,491 | 2,101 |
| Sin luz visible (simulada) | 0 | 0 | 2,101 | 2,101 |

En luz normal, R13 envió el 55.5% de las imágenes a un destino; el 92.88% de esos envíos fueron correctos. El porcentaje de aciertos de clase sin la política de retención fue 82.72%. No son la misma métrica. R13 aumentó la cobertura respecto a R12, pero también el riesgo de envío incorrecto; acertó solo 4 de 13 cáscaras de plátano y produjo 3 envíos erróneos en 9 mezclas externas. Estos resultados son de software, no mediciones de separación física.

## Verificación realizada en esta revisión

- Se cargó y ejecutó el checkpoint R13 original (SHA-256 verificado); 37,585 parámetros. Se comprobó el preprocesamiento, determinismo y retención de entradas sintéticas sin luz.
- Se repitió la evaluación de 357 imágenes originales de RealWaste (UCI), verificadas por hash: las matrices y recuentos coincidieron exactamente en las tres condiciones de luz.
- Se regeneraron las seis figuras de forma idéntica y las tres extracciones de geometría del Blender.
- Se inspeccionaron 192 fotogramas y 35 segmentos geométricos entre lente y bandeja. Se detectaron ocho pares de cruces de malla; los posibles contactos e interferencias están documentados, no se han certificado como seguros.

[Informe de verificación completo](docs/VERIFICACION_DIGITAL.md) · [Guía de reproducción](docs/REPRODUCIBILIDAD.md)

## Simulación previa a la integración de la cámara

Se simuló el flujo QVGA/JPEG utilizando fotos originales de RealWaste y el checkpoint R13. La [simulación de adquisición ESP32-CAM](docs/SIMULACION_ESP32_CAM.md) documenta los escenarios, tiempos de software en CPU, errores, retenciones y la comparación de preprocesamientos. No sustituye un ensayo en la placa física.

## Evidencia gráfica y planos

[Plano arquitectónico V4 de 19 láminas A3](docs/Plano_arquitectonico_V4.pdf). Contiene alzados, planta, sección longitudinal, despiece de seis conjuntos, 12 piezas en tres vistas, cotas, instrucciones de ensamble, arquitectura funcional eléctrica y protocolo de pruebas y verificación digital. [Registro dimensional de 164 mallas](design/registro_piezas_v4.csv). No es un plano certificado para fabricación.

![Historia de adaptación](evidence/figures/01_entrenamiento.png)
![Particiones y balance de clases](evidence/figures/02_datos.png)
![Matrices de confusión](evidence/figures/03_confusion.png)
![Decisiones por clase](evidence/figures/04_decisiones_clase.png)
![Cobertura comparativa y riesgo](evidence/figures/05_cobertura_comparativa.png)
![Calibración y casos críticos](evidence/figures/06_calibracion_casos.png)

Para reproducir las figuras sin pesos o imágenes fuente:

```sh
python -m pip install -r analysis/requirements.txt
python analysis/graficas.py
python analysis/verificar_evidencia.py
```

El verificador contrasta los recuentos de los grupos disjuntos, las matrices, las particiones y las huellas SHA-256 de los registros originales y del modelo Blender. Esto verifica correspondencia e integridad de los registros, no establece por sí solo la veracidad de la captura original ni sustituye una repetición independiente del entrenamiento.

La extracción geométrica se puede repetir con Blender 4.3.2:
```sh
blender -b design/Clasificador_Compacto_V4.blend -P design/exportar_geometria.py
```

Para encontrar rápidamente la evidencia de cada afirmación, consulte [el índice de comprobación](docs/MAPEO_EVIDENCIA.md) y el resumen legible por máquina [project.json](project.json).

## Reproducción independiente

La [guía de reproducibilidad](docs/REPRODUCIBILIDAD.md) enumera los comandos, insumos exactos, huellas y limitaciones de cada nivel de prueba. La auditoría agregada de los seis manifiestos conserva el recuento por clase y partición, además de la huella del checkpoint R13. El código y el diseño pueden revisarse, pero el entrenamiento exacto exige los activos privados que no se redistribuyen.

## Licencia

El trabajo original del equipo se publica bajo [MIT](LICENSE). El material de terceros conserva sus licencias; véase [alcance de publicación](docs/PUBLICACION.md).
