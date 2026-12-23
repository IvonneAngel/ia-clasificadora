# Informe de verificación digital

**Fecha:** 23/12/2026  
**Revisiones:** modelo R13, diseño Blender V4.

El propósito es distinguir evidencia archivada, resultados efectivamente repetidos y requisitos que dependen de la fabricación del prototipo. La verificación no se limita a comparar dos tablas: se ha ejecutado la red con el checkpoint original y con imágenes descargadas de la fuente RealWaste.

## 1. Pruebas de IA ejecutadas

### Identidad del modelo y comportamiento en software

Se utilizó PyTorch 2.7.0+cpu, Python 3.12.16 y dos hilos de CPU x86-64. El programa verificó el SHA-256 del checkpoint antes de cargarlo estrictamente. Confirmó 37,585 parámetros y un archivo de 192,603 bytes. Se procesaron cinco combinaciones de dimensiones y modos de imagen para constatar la conversión RGB uint8 de 96 × 96.

Se probaron 128 entradas sintéticas en cinco condiciones (normal, atenuada, sombra lateral, tinte cálido y sin luz visible), 640 evaluaciones por pasada. Todas las salidas fueron finitas, las probabilidades sumaron uno y los resultados de una segunda ejecución fueron idénticos. Las 128 entradas por condición se retuvieron; estas entradas no tenían etiquetas ni constituían residuos reales. Se comprobó por separado la lógica de decisiones con probabilidades y visibilidad controladas. Las seis decisiones coincidieron con la expectativa. El programa de demostración también se ejecutó con una imagen negra, en modo normal y degradado: en ambos casos devolvió retener pese a una alta probabilidad de la clase inorgánica. Esto verifica la política de visibilidad, no seguridad mecánica.

En 300 ciclos de software posteriores a 40 de calentamiento, una entrada ya preparada tardó:

| Medida | Tiempo (ms) |
|---|---:|
| Mediana | 2.1576 |
| Percentil 95 | 3.4186 |
| Percentil 99 | 9.9870 |
| Mínimo | 1.7239 |
| Máximo | 13.9091 |

No incluye cámara, decodificación del archivo, hardware ESP32, comunicaciones ni actuadores. Los tiempos dependen del equipo y no son una garantía de despliegue.

Registro: [pruebas_modelo_cpu_R13.json](../evidence/pruebas_modelo_cpu_R13.json). Script: [pruebas_modelo_cpu.py](../analysis/pruebas_modelo_cpu.py).

### Repetición de RealWaste

Se descargó [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) del repositorio UCI (Single, Iranmanesh y Raad, 2023, DOI 10.24432/C5SS4G, licencia CC BY 4.0). Se seleccionaron las 357 entradas de la partición test original mediante el manifiesto archivado. Cada archivo coincidió con su huella SHA-256 antes del preprocesamiento. Se ejecutó el checkpoint R13 sin modificar los pesos y se aplicaron los umbrales y transformaciones de luz registrados.

| Condición | Correctas | Erróneas | Retenidas | Top-1 | Comparación con el registro |
|---|---:|---:|---:|---:|---|
| Normal | 328 | 3 | 26 | 342/357 | Coincidencia exacta |
| Atenuada simulada | 288 | 1 | 68 | 341/357 | Coincidencia exacta |
| Sin luz visible simulada | 0 | 0 | 357 | 256/357 | Coincidencia exacta |

Coincidieron todos los recuentos y las nueve celdas de cada matriz de confusión. Esto reproduce **357/2,101 imágenes (16.99%)** de la partición total, no una evaluación independiente de un conjunto nuevo. No se repitió el entrenamiento. Las fuentes restantes requieren los archivos correspondientes y revisión de derechos.

Registro: [replica_RealWaste_R13.json](../evidence/replica_RealWaste_R13.json). Script: [repetir_realwaste.py](../analysis/repetir_realwaste.py).

### Verificación documental

- Se auditaron los seis manifiestos: 26,418 hashes únicos, sin duplicados exactos observados entre ellos; conteos por clase y partición coinciden. No equivale a comprobar todos los archivos de imagen ni su independencia de escena.
- Los conteos y las matrices globales se recalcularon con el script de consistencia; se excluyeron los subconjuntos solapados de AlphaTrash.
- Se reconstruyeron las seis figuras y se compararon píxel por píxel con las PNG entregadas: coincidieron las seis.
- Todos los archivos Python se analizaron sintácticamente. No se afirma que todos los scripts históricos se hayan ejecutado.

## 2. Geometría y movimiento

Las tres extracciones geométricas del modelo Blender 4.3.2 se ejecutaron nuevamente; las tres salidas JSON fueron idénticas byte a byte. El registro contiene 164 objetos de malla, no 164 piezas comerciales.

| Magnitud | Resultado digital |
|---|---:|
| Envolvente X/Y/Z | 644 × 559.5 × 1063 mm |
| Separación X entre cuerpos de cubeta | 20 mm |
| Separación X entre pestañas de carga | 16 mm |
| Margen X de pestañas respecto al cassette | 26 mm a cada lado |
| Diferencia Z de límite inferior de cubeta respecto al superior del riel | 2 mm |

Las separaciones se calcularon con los límites de las cajas envolventes. No representan tolerancias de fabricación, ajuste real ni holguras durante deformaciones.

Se inspeccionaron los 192 fotogramas completos del rango 1–192. Para cuatro cuerpos móviles principales se comprobó cruce de superficies trianguladas mediante BVH con los demás objetos del ensamble. Se evaluaron 2,050 parejas candidatas por solapamiento de cajas. Ocho pares de objetos presentaron cruces:

| Cuerpo / objeto | Fotogramas con intersección | Interpretación preliminar |
|---|---:|---|
| Bandeja / eje | 192 | Posible unión giratoria prevista |
| Distribuidor / eje | 192 | Posible unión giratoria prevista |
| Protector / eje | 192 | Posible unión giratoria prevista |
| Protector / pasador | 129 | Revisar concepto de enclavamiento |
| Protector / pestaña izquierda | 65 | Revisar holgura y recorrido |
| Protector / pestaña derecha | 65 | Revisar holgura y recorrido |
| Puerta / umbral | 191 | Revisar ajuste y trayectoria |
| Puerta / casco | 191 | Revisar ajuste y trayectoria |

Los cruces no se han eliminado en el modelo V4. No se deduce profundidad de penetración, fuerza, colisión dinámica, contacto dentro de un sólido ni interferencia entre fotogramas. No se certifican las uniones giratorias ni el movimiento físico a partir de este ensayo.

En F64 se trazaron 35 segmentos desde el centro inferior geométrico de la lente hacia una retícula dentro de la bandeja. Los 35 quedaron libres de las restantes mallas. Esto no mide campo visual, aberración, enfoque, reflectancia, exposición ni luz real.

Registro: [auditoria_digital_V4.json](../evidence/auditoria_digital_V4.json). Script: [auditar_movimiento.py](../design/auditar_movimiento.py). Véase la lámina A-19 del [plano](Plano_arquitectonico_V4.pdf).

## 3. Pruebas pendientes y criterios

| Elemento | Pendiente | Método propuesto |
|---|---|---|
| Diseño detallado de fabricación | Material, espesores y tolerancias | Seleccionar piezas y materiales reales; cotar desarrollos, calcular esfuerzos y revisar holguras |
| Estructura | Carga, estabilidad, deformación | Ensayar con carga definida y registrar desplazamiento, estabilidad y deformación |
| Mecanismo | Atascos, roces y ciclos A/B | Ensayo manual sin energía, después banco con protecciones, registrar destinos reales y fallos |
| Protección | Pellizcos, manos, bloqueo, fallo de señal | Ensayos controlados con responsable técnico; no ajustar con manos en mecanismo energizado |
| Alimentación | Consumo, temperatura, protecciones | Medir corriente de arranque y operación, elevar carga gradualmente y comprobar seguridad |
| Cámara | Enfoque, iluminación y suciedad reales | Captura de muestras reales en distintas ubicaciones y condiciones; repetir matrices y tiempos |
| Hardware objetivo | ESP32-CAM y control de ciclo | Medir memoria, inferencia, comunicación, tiempo extremo a extremo y retorno seguro |
| Validación independiente | Desempeño con residuos de cafetería | Recopilar nueva muestra propia, registrar verdad de referencia y separar grupos de captura |
| Evaluación original restante | 1,744 imágenes de otras fuentes | Obtener archivos autorizados, verificar huellas y repetir prueba |
| Entrenamiento completo | R12, matrices preparadas y anotaciones R8 | Recuperar insumos originales autorizados; ejecutar entrenamiento exacto y comparar nuevas métricas |

No se ha fabricado, energizado ni certificado el prototipo. Las pruebas realizadas no sustituyen las pruebas físicas.

## 4. Convenciones de documentación

La presentación de los planos se revisó a partir de las guías de organización, escalas, notas y cajetines del [Instituto Real de Arquitectura de Canadá (RAIC)](https://chop.raic.ca/appendix-d-drawings) y la [plantilla de dibujo de la Universidad de Houston](https://www.pos.uh.edu/facilities-planning-construction/vendor-resources/cad-standards/pdf-24-inch-x-36-inch.pdf). Se adaptó su lógica de identificación, marco, cotas y organización al formato A3. No se afirma conformidad con una normativa profesional ni se usa ningún sello de certificación.

## 5. Simulación posterior del flujo de cámara

Se incorporó una simulación de fotogramas QVGA/JPEG en CPU, con 357 fotografías reales verificadas y dos métodos de preprocesamiento; se documentan resultados y límites en [SIMULACION_ESP32_CAM.md](SIMULACION_ESP32_CAM.md). No modifica la auditoría anterior ni sustituye los ensayos físicos.
