# Licencia y alcance de publicación

El proyecto se publica bajo la licencia [MIT](../LICENSE) para el código, documentación, archivos de diseño y renders originales del equipo. Se permite utilizar, modificar, redistribuir y comercializar el material sujeto a MIT, conservando el aviso de derechos y la licencia en copias sustanciales.

Las fuentes tipográficas IBM Plex Sans conservan su propia [licencia OFL](../assets/fonts/OFL.txt). Los conjuntos de datos de terceros están sujetos a sus respectivas condiciones, detalladas en [FUENTES_Y_LICENCIAS.md](FUENTES_Y_LICENCIAS.md). Se incluye únicamente el checkpoint R13 entrenado por el equipo, con su huella verificable; no se redistribuyen fotografías ni manifiestos completos de fuentes externas. Únicamente se incluyen dos índices derivados de RealWaste bajo CC BY 4.0 para facilitar las pruebas reproducibles. La licencia MIT del trabajo original no concede derechos sobre las fuentes externas ni certifica sus condiciones. Las huellas y resultados agregados se incluyen como evidencia, no como licencia de material externo.

Demostración (checkpoint R13 incluido):

```sh
python -m pip install -r requirements.txt
python src/demo_R13.py imagen.jpg
```

La demostración nunca activa componentes físicos. La publicación no certifica la seguridad ni la idoneidad del prototipo para fabricación o uso.
