# Simulación de adquisición de imagen para ESP32-CAM

**Fecha:** 23/12/2026. **Modelo:** R13 (checkpoint original, sin reentrenamiento).  

La placa, la cámara y los componentes físicos aún no se han adquirido. Se ejecuta una simulación de la **ruta de imagen** en computadora para identificar posibles problemas de integración antes del montaje. No es una emulación electrónica del procesador ESP32, no incluye firmware operativo y no mide el rendimiento del sensor OV2640 ni de la placa.

## Método

Se descargaron las fotografías de [RealWaste, UCI](https://archive.ics.uci.edu/dataset/908/realwaste) (Single, Iranmanesh y Raad, 2023; DOI 10.24432/C5SS4G, CC BY 4.0). Las 357 escenas de prueba (101 orgánicas y 256 inorgánicas) se verificaron por SHA-256. Se conservaron separadas 363 fotografías de validación (103 orgánicas y 260 inorgánicas) para el estudio exploratorio de preprocesamiento. No son fotografías capturadas en el prototipo.

Se utilizó **Python 3.12.16, PyTorch 2.7.0+cpu, Pillow 13.0.0 y NumPy 2.3.5**, en CPU x86-64, dos hilos. Pillow simula el redimensionamiento de cámara, la compresión JPEG, pequeñas traslaciones, exposición y desenfoque. El modelo R13 clasifica cada imagen; no se modificaron los pesos. La configuración de QVGA (320 × 240) y una ruta que decodifica JPEG en RGB se inspiran en el [controlador oficial esp32-camera de Espressif](https://github.com/espressif/esp32-camera). Los valores de calidad JPEG usados por Pillow no son los registros de calidad de OV2640.

Cada una de las 357 escenas se transforma en tres fotogramas por condición, con desplazamiento de −2 a +2 píxeles y ganancia de exposición de 0.98 a 1.02 alrededor del nivel indicado. Se ensayaron seis condiciones, para un total de **6,426 fotogramas por método**, 12,852 en ambas variantes. Son versiones relacionadas de 357 fotos, no 12,852 fotografías independientes. Se configuró una cadencia virtual de 10 fotogramas/s para describir un posible flujo; no se midió esa frecuencia en hardware.

| Condición | Ganancia base | Calidad JPEG Pillow | Característica adicional |
| --- | ---: | ---: | --- |
| Normal | 1.00 | 82 | Traslación leve |
| JPEG intenso | 1.00 | 30 | Mayor compresión |
| Atenuada | 0.38 | 72 | Ruido simulado, σ 3 niveles RGB |
| Sombra lateral | 0.80 | 72 | Gradiente de ganancia 0.35 a 1 y ruido |
| Movimiento | 0.96 | 65 | Desenfoque gaussiano de radio 2 a 2.8 píxeles, ruido |
| Sin luz | 0.00 | 70 | Fotograma negro |

El desenfoque gaussiano es una aproximación, no una simulación física de obturador; no se modelan autoexposición, balance de blancos, respuesta del sensor, ruido electrónico real ni óptica. El método de base usa el preprocesamiento R13 existente con bandas de relleno. El método alternativo recorta el centro de 240 × 240 píxeles antes de aplicar el preprocesamiento. El recorte requiere verificar que la cámara cubra toda la zona útil.

## Resultados: fotogramas y consenso temporal

Se evaluaron las salidas R13 por fotograma y una política experimental que exige tres decisiones consecutivas, idénticas y no retenidas para autorizar un destino. Si falta una imagen, hay discrepancia o alguna decisión es retener, la secuencia se retiene. La política temporal no está instalada en firmware.

Las tasas de error se calculan exclusivamente sobre las rutas emitidas; con cero envíos, no están definidas. La retención no cuenta como acierto de ruta.

### Ajuste con bandas

| Condición | Rutas correctas / erróneas / retenidas por fotograma (n=1,071) | Rutas correctas / erróneas / retenidas por secuencia (n=357) | Cobertura por secuencia | Error entre envíos por secuencia |
| --- | ---: | ---: | ---: | ---: |
| Normal | 818 / 9 / 244 | 252 / 1 / 104 | 70.87% | 0.40% |
| JPEG intenso | 823 / 14 / 234 | 251 / 1 / 105 | 70.59% | 0.40% |
| Luz atenuada | 741 / 13 / 317 | 233 / 2 / 122 | 65.83% | 0.85% |
| Sombra lateral | 743 / 11 / 317 | 239 / 2 / 116 | 67.51% | 0.83% |
| Movimiento | 667 / 8 / 396 | 195 / 1 / 161 | 54.90% | 0.51% |
| Sin luz | 0 / 0 / 1071 | 0 / 0 / 357 | 0.00% | No definido |

### Recorte central (candidato)

| Condición | Rutas correctas / erróneas / retenidas por fotograma (n=1,071) | Rutas correctas / erróneas / retenidas por secuencia (n=357) | Cobertura por secuencia | Error entre envíos por secuencia |
| --- | ---: | ---: | ---: | ---: |
| Normal | 933 / 15 / 123 | 292 / 2 / 63 | 82.35% | 0.68% |
| JPEG intenso | 927 / 17 / 127 | 288 / 3 / 66 | 81.51% | 1.03% |
| Luz atenuada | 795 / 8 / 268 | 245 / 0 / 112 | 68.63% | 0.00% |
| Sombra lateral | 811 / 8 / 252 | 249 / 0 / 108 | 69.75% | 0.00% |
| Movimiento | 798 / 25 / 248 | 248 / 4 / 105 | 70.59% | 1.59% |
| Sin luz | 0 / 0 / 1071 | 0 / 0 / 357 | 0.00% | No definido |

![Cobertura y tasa de error con y sin consenso temporal](../evidence/figures/07_simulacion_camara.png)

![Rutas correctas por clase y preprocesamiento](../evidence/figures/08_recorte_camara.png)

## Ablación de preprocesamiento (validación)

Se compararon cuatro alternativas con una escena por foto en la partición de validación RealWaste (363). No se usó la prueba para elegir estos preprocesamientos ni se reentrenó la red. Los resultados son exploratorios y señalan un cambio de distribución; una nueva colección propia deberá realizar la aceptación definitiva.

| Método | Correctas | Erróneas | Retenidas | Orgánicos correctos (de 103) | Inorgánicos correctos (de 260) |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 323 | 9 | 31 | 83 | 240 |
| qvga letterbox | 272 | 11 | 80 | 34 | 238 |
| qvga recorte central | 303 | 10 | 50 | 84 | 219 |
| qvga estiramiento | 318 | 12 | 33 | 83 | 235 |

En validación, el recorte central recuperó 84 de 103 orgánicos frente a 34 de 103 con bandas; los inorgánicos correctos disminuyeron de 238 a 219. El estiramiento también recuperó orgánicos, pero deforma la geometría. Se ensayó después el recorte central como candidato sobre las mismas escenas de prueba previamente archivadas. En luz normal y con consenso de tres, los orgánicos correctos pasaron de 15/101 a 83/101; los inorgánicos correctos pasaron de 237/256 a 209/256. Los envíos erróneos pasaron de 1 a 2. El resultado identifica un posible ajuste de la ruta de imagen, no una mejora confirmada en la máquina ni una política lista para su activación.

## Recursos y tiempos

Se midió el tiempo de decodificación JPEG, preprocesamiento e inferencia en la computadora, después del calentamiento. Se excluyen síntesis del fotograma, transmisión, espera de captura, retardo de la política temporal, movimiento mecánico y carga física.

| Condición | JPEG mediano (bytes) | JPEG máximo (bytes) | CPU base p50 / p95 (ms) | CPU recorte p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Normal | 20341 | 35719 | 4.049 / 5.163 | 3.724 / 5.072 |
| JPEG intenso | 7336 | 14664 | 4.149 / 5.714 | 3.559 / 4.858 |
| Luz atenuada | 8547 | 16006 | 4.568 / 6.078 | 3.883 / 5.607 |
| Sombra lateral | 10282 | 19575 | 4.798 / 7.374 | 4.008 / 5.337 |
| Movimiento | 4769 | 8936 | 4.314 / 5.956 | 4.491 / 6.351 |
| Sin luz | 1827 | 1827 | 3.626 / 4.826 | 4.030 / 6.309 |

Tamaños teóricos de buffer: QVGA RGB888 = 230,400 bytes; RGB565 = 153,600 bytes; entrada uint8 96 × 96 × 3 = 27,648 bytes; archivo checkpoint = 192,603 bytes. El archivo PyTorch no es un binario ejecutable en ESP32 y estos valores no miden el pico de RAM, activaciones, decodificador o PSRAM. A 10 fps virtuales, tres fotogramas cubrirían nominalmente 200 ms entre el primero y el tercero, antes de otros retardos.

Se comprobó el rechazo de 357 fotogramas ausentes y 357 JPEG truncados en cada método. Ocho casos unitarios de la política temporal (faltantes, discrepancias, retención y acuerdo) devolvieron la decisión esperada. Esto verifica lógica de software, no una protección mecánica certificada.

## Reproducción y pendientes

Descargar el archivo RealWaste desde UCI: https://archive.ics.uci.edu/static/public/908/realwaste.zip. Los [índices de prueba](../evidence/RealWaste_test_index.csv) y [validación](../evidence/RealWaste_val_index.csv) se publican bajo CC BY 4.0 como referencias de archivos públicos; no se incluyen fotos. Ejecutar desde la raíz del repositorio con el checkpoint R13 incluido:

```sh
python -m pip install -r requirements.txt
python -m pip install -r analysis/requirements.txt
python analysis/simular_esp32_cam.py --source-zip realwaste.zip
python analysis/ablacion_preprocesamiento_camara.py --source-zip realwaste.zip
python analysis/simular_esp32_cam.py --source-zip realwaste.zip --preprocessing center_square --out evidence/simulacion_ESP32_CAM_R13_recorte.json
python analysis/grafica_simulacion_camara.py
python analysis/grafica_recorte_camara.py
```

Registros: [simulación base](../evidence/simulacion_ESP32_CAM_R13.json), [simulación recorte](../evidence/simulacion_ESP32_CAM_R13_recorte.json) y [ablación](../evidence/ablacion_preprocesamiento_camara.json).

Al adquirir los materiales serán necesarias las pruebas físicas: identificación exacta de placa y sensor, medición de RAM/PSRAM y flash, conversión y ejecución del modelo en un runtime compatible, latencia de captura e inferencia, campo visual real, enfoque, control de iluminación, validación con nuevos residuos de cafetería, estabilidad energética y seguridad del mecanismo. No se afirma que el modelo se ejecute actualmente en ESP32-CAM.
