# Guía de reproducción y revisión independiente

El repositorio separa cuatro niveles de evidencia. La comprobación documental y la reconstrucción gráfica son posibles con los archivos publicados. Repetir el entrenamiento completo y validar el equipo físico requieren material adicional.

## 1. Comprobar registros y reconstruir figuras

Desde la raíz:

```sh
python -m pip install -r analysis/requirements.txt
python analysis/verificar_evidencia.py
python analysis/graficas.py
```

La primera prueba revisa conteos, matrices de confusión, dimensiones de la geometría y huellas SHA-256 de los registros seleccionados. La segunda genera las seis figuras y tablas de datos a partir de los JSON originales. No genera métricas nuevas ni simula entrenamiento.

Los seis manifiestos originales del paquete R13 se auditaron localmente por SHA-256: 26,418 entradas únicas, 23,122 de entrenamiento, 658 de validación, 537 de calibración y 2,101 de prueba. No se encontraron hashes exactos repetidos entre los seis archivos. La auditoría agregada y las huellas de cada manifiesto están en `evidence/Auditoria_manifiestos_R13.json`. Con acceso autorizado al archivo original/renombrado:

```sh
python analysis/auditar_manifiestos.py "IA clasificadora R13.zip"
```

La salida debe coincidir con el JSON agregado. Este procedimiento audita metadatos, no inspecciona directamente las fotos ni demuestra independencia de escenas. Para reexaminar las fotos hace falta adquirir las fuentes con sus licencias.

## 2. Verificar arquitectura e inferencia

```sh
python -m pip install -r requirements.txt
python analysis/comprobar_modelo.py
python analysis/comprobar_modelo.py --checkpoint src/IA_clasificadora_R13.pt
```

La primera prueba verifica estructura y retención de imágenes sintéticas sin luz; la segunda comprueba también la identidad exacta del checkpoint con su huella, lo carga estrictamente y repite la prueba. No implica una medición de exactitud. Se ejecutaron ambas rutas de carga con el checkpoint original y PyTorch 2.7.0+cpu, y se añadieron pruebas de preprocesamiento, determinismo, retención y latencia de software. Véase el [informe de verificación](VERIFICACION_DIGITAL.md).

Para la demostración de una imagen nueva, utilizar el checkpoint R13 incluido en `src/IA_clasificadora_R13.pt` y ejecutar:

```sh
python src/demo_R13.py imagen.jpg
```

La salida es exclusivamente una decisión en software, sin actuadores.

## 3. Repetir el subconjunto RealWaste

Se descargó el dataset de UCI y se reconstruyó la partición test original verificando hashes de 357 imágenes. Las tres matrices fueron idénticas a las archivadas. El índice de prueba RealWaste, con rutas públicas y hashes, se incluye bajo CC BY 4.0. Basta descargar el ZIP oficial de UCI; el checkpoint ya está incluido:

```sh
python analysis/repetir_realwaste.py --source-zip realwaste.zip --checkpoint src/IA_clasificadora_R13.pt
python analysis/pruebas_modelo_cpu.py --checkpoint src/IA_clasificadora_R13.pt
```

No se necesita redistribuir las fotos. La evaluación completa sigue condicionada a recuperar las otras fuentes.

### Simulación de fotogramas de cámara

```sh
python analysis/simular_esp32_cam.py --source-zip realwaste.zip
python analysis/ablacion_preprocesamiento_camara.py --source-zip realwaste.zip
python analysis/simular_esp32_cam.py --source-zip realwaste.zip --preprocessing center_square --out evidence/simulacion_ESP32_CAM_R13_recorte.json
python analysis/grafica_simulacion_camara.py
python analysis/grafica_recorte_camara.py
```

Cada simulación usa 357 escenas reales y produce 6,426 fotogramas QVGA/JPEG derivados; la ablación usa 363 fotos de validación distintas. Consulte [simulación de adquisición](SIMULACION_ESP32_CAM.md). Los tiempos de CPU de escritorio varían; no representan FPS ni latencia real de ESP32-CAM.


## 4. Repetir entrenamiento y evaluación originales

`src/train_r13.py` conserva el entrenamiento de adaptación a partir de R12. Los registros indican cuatro épocas, encoder congelado y optimización de las capas de salida. Usa semillas 90157 y 90158; lr 0.00019, AdamW y lotes de 128 características. Se conserva la arquitectura y los scripts auxiliares de las etapas anteriores.

Material original requerido, en la carpeta `src/`:

- `r12/IA_clasificadora_R12.pt` y `r12/Metricas_R12.json`: pesos y política previa.
- `real.ndjson`, `alpha.ndjson`, `thai.ndjson`, `gd_clean.ndjson`, `ivl_clean.ndjson`, `psu_clean.ndjson`, y sus matrices `.npy` correspondientes, en idéntico orden. Cada entrada es RGB de 96 × 96, disposición CHW uint8.
- `r8/Prueba_focal_R8.json`: anotaciones originales para la evaluación de cáscaras de plátano.
- Para la evaluación externa: `uc_eval.ndjson` y fotos autorizadas bajo `uc/`.

Las matrices preparadas, los pesos R12, la anotación R8 y las fotos originales no están en el paquete público. Los manifiestos originales se conservan en el paquete privado entregado al equipo; no se redistribuyen. El checkpoint R13 original también se incluye en este repositorio. El repositorio incluye `expand.py` y `thai_replay.py` para la expansión y revisión de registros cuando estén disponibles las entradas originales, pero no reconstruye todos los datasets desde cero.

En una copia de trabajo con todas las dependencias y activos autorizados:

```sh
cd src
python train_r13.py real alpha thai gd_clean ivl_clean psu_clean
python eval_uc_r13.py
```

Los comandos generan pesos y métricas nuevos en `src/`. Comparar con los archivos archivados, registrar versiones de software y hardware, y explicar cualquier discrepancia. No sobrescribir el registro público con una nueva ejecución sin etiquetar su revisión.

## 5. Reproducir el diseño V4 y planos

Con Blender 4.3.2 y Python con ReportLab:

```sh
blender -b design/Clasificador_Compacto_V4.blend -P design/exportar_geometria.py
blender -b design/Clasificador_Compacto_V4.blend -P design/exportar_despiece.py
blender -b design/Clasificador_Compacto_V4.blend -P design/exportar_detalles.py
python -m pip install -r design/requirements.txt
blender -b design/Clasificador_Compacto_V4.blend -P design/auditar_movimiento.py
python design/crear_planos.py
```

Las tres extracciones reconstruyen alzados, planos, proyecciones de los conjuntos y detalles. La última produce el PDF de 19 láminas y el registro dimensional de 164 mallas. Los archivos de fuentes tipográficas se distribuyen con su licencia OFL. Imprimir en A3 al 100% para las escalas indicadas; prevalecen siempre las cotas escritas.

La geometría representa una propuesta digital. Antes de fabricar se requiere selección de materiales, espesores, uniones, accionamientos y protecciones, diseño de la instalación eléctrica y ensayos físicos de las láminas A-12 a A-14. No se presenta un firmware operativo de ESP32 ni se declara que la máquina haya clasificado residuos físicamente.
