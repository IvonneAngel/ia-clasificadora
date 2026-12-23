# Waste classification AI

An experimental smart-bin design for organic and inorganic waste, initially intended for school cafeterias. The Blender V4 prototype combines a top camera, controlled lighting, an inspection tray and two removable bins. The AI makes three decisions: organic, inorganic or hold when uncertain.

The R13 classifier uses Python and PyTorch, has 37,585 parameters and accepts 96 × 96 RGB images. It was trained on 23,122 distinct images and assessed on 2,101 separately held-out test images. Only 4.0% of training images are organic. The model still struggles with banana peels and mixed waste. The hardware, ESP32 deployment and physical sorting have not been validated.

The project has made significant progress in classifier development and digital definition of the sorting mechanism. As a student team, we continue to improve the system within the resources, knowledge and experimental facilities available to us. Next steps include improving data representativeness, investigating convolutional filter (kernel) and architecture optimization, reducing errors in challenging conditions, and evaluating inference efficiency on the target hardware. Each improvement will be documented and checked through reproducible testing before integration. R13 adapted the output heads; optimization of encoder filters remains future work.

The initial concept of four classes and four compartments with 320 images to collect was superseded by this later design iteration: two physical bins, three decisions and a larger collection from external datasets.

See the editable Blender file, the five newly rendered views, training and inference source, and aggregate evaluation records. Source photographs are not redistributed. The exact [R13 checkpoint](src/IA_clasificadora_R13.pt) is included, so the demo needs no additional weights; reproducing training also requires separately prepared data and R12 weights. No working R13 firmware is included.

![V4 prototype](renders/01_tres_cuartos.png)

Scientific figures are reproducible with `analysis/graficas.py`; `analysis/verificar_evidencia.py` checks reported counts, confusion matrices and the integrity of selected source records. This checks internal consistency, not independent replication of training. The [19-sheet construction drawing set](docs/Plano_arquitectonico_V4.pdf) is based on the actual Blender geometry, not a certified fabrication drawing.

See the [reproducibility guide](docs/REPRODUCIBILIDAD.md) for explicit inputs, commands, scope, and outstanding validation.

The exact R13 checkpoint was executed under PyTorch CPU, and the archival test partition of RealWaste was independently rerun from 357 SHA-256-verified original photos. All three confusion matrices exactly matched. This reproduces one subset, not the whole experiment. See [digital verification report](docs/VERIFICACION_DIGITAL.md); physical tests remain pending.

## License

The team’s original work is released under the [MIT License](LICENSE). Third-party materials retain their own terms; see [publication scope](docs/PUBLICACION.md).

A QVGA/JPEG camera-stream simulation using RealWaste photos and the original R13 checkpoint is documented in [the camera simulation report](docs/SIMULACION_ESP32_CAM.md). Desktop CPU measurements are not hardware benchmarks.
