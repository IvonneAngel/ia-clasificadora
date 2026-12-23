# Tarjeta del modelo R13

Arquitectura: red convolucional ligera con convoluciones separables en profundidad y conexiones residuales. Entrada RGB 96 × 96. 37,585 parámetros. Cuatro épocas de adaptación sobre características del codificador de R12; las capas de salida se seleccionaron con la partición de validación.

Particiones: entrenamiento 23,122 (925 orgánicas, 21,400 inorgánicas, 797 retener), validación 658, calibración 537, prueba 2,101. No hay duplicados exactos entre particiones según los registros; eso no garantiza independencia de espécimen o escena.

## Evaluación de prueba

Las cifras se obtienen sumando los grupos disjuntos de Metricas_R13.json, sin contar de nuevo los subconjuntos de AlphaTrash. La iluminación degradada y la oscuridad son simulaciones. Las filas y columnas de las matrices siguen el orden orgánico, inorgánico, retener.

- Luz normal: 1,083 rutas correctas, 83 rutas equivocadas, 935 retenidas. Acertó el 92.88% de las 1,166 decisiones de ruta; esto no equivale a exactitud global. Top-1 sin política de retención: 1,738/2,101 (82.72%).
- Luz atenuada: 595 rutas correctas, 15 equivocadas y 1,491 retenidas.
- Sin luz visible: las 2,101 imágenes se retuvieron, sin clasificar físicamente.
- Cáscaras de plátano con iluminación normal: R13 acertó 4 de 13; se retuvieron las demás. Mezclas externas: 3 envíos equivocados de 9 frente a 1 de 9 en R12.

La distribución de datos está fuertemente desbalanceada y estas pruebas no son un sustituto de un ensayo en el producto físico. R13 no se instaló como controlador de compuerta. Faltan mediciones de inferencia en ESP32, validación de atascos, protección contra pellizcos y retorno seguro ante fallos.

El checkpoint R13 está incluido; los datos individuales y el firmware quedan fuera de esta publicación. Los resultados originales se conservan en evidence/.

## Repetición de la evaluación

En la revisión del 23/12/2026 se ejecutaron las 357 imágenes de prueba originales de RealWaste, descargadas de UCI y verificadas por SHA-256, con el checkpoint R13 original. Las matrices y recuentos de las tres condiciones coincidieron exactamente. No se repitió el conjunto completo ni el entrenamiento. Véase [VERIFICACION_DIGITAL.md](VERIFICACION_DIGITAL.md).

La [simulación de adquisición QVGA/JPEG](SIMULACION_ESP32_CAM.md) identifica una caída de cobertura en orgánicos y un candidato de recorte central que debe validarse con la cámara física. No se han cambiado los pesos ni instalado firmware.
