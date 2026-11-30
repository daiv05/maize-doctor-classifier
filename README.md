# DoctorMaíz - Detección de Enfermedades, Plagas y Deficiencias Nutricionales en Cultivos de Maíz

> **Clasificación mediante Deep Learning en Dispositivos Móviles (Edge AI Offline)**

---

## Descripción

DoctorMaíz es un sistema de clasificación de enfermedades foliares, plagas y deficiencias nutricionales en cultivos de maíz, pensado para pequeños agricultores de subsistencia en zonas rurales sin conectividad. Utiliza un modelo de Deep Learning cuantizado (TensorFlow Lite Int8) embebido en una aplicación Android que clasifica sin conexión.

Este repositorio contiene el pipeline de datos, entrenamiento, evaluación, interpretabilidad y exportación. La aplicación móvil vive en [`maize-doctor-app`](https://github.com/Edenilson-Molina/maize-doctor-app), el backend opcional en [`maize-doctor-api`](https://github.com/daiv05/maize-doctor-api) y el segmentador de hoja en [`maize-doctor-segmenter-leaf`](https://github.com/abner-rivas/maize-doctor-segmenter-leaf).

### Problema

El punto de partida es el peso que tiene el maíz en El Salvador y lo expuesto que está a perderse sin un diagnóstico oportuno:

- El maíz representa una fuente crítica de alimentación en El Salvador, donde la agricultura aporta el **5.6% del PIB**
- El **82.1% de los productores** son pequeños agricultores con acceso limitado a asistencia técnica
- Las enfermedades, plagas y deficiencias nutricionales pueden destruir hasta el **70% de una cosecha**
- El diagnóstico actual depende de experiencia empírica y no de análisis técnico objetivo

### Solución

Una aplicación móvil que, dada una fotografía de hoja de maíz, identifica la enfermedad, plaga o deficiencia nutricional presente y orienta al agricultor sobre el tratamiento adecuado, sin necesidad de conexión a internet.

---

## Resultados principales

Las cifras siguientes pertenecen a protocolos y momentos distintos; el estado se muestra para evitar compararlas como si fueran una sola tabla de clasificación:

| Configuración evaluada | Macro F1 | Accuracy | Entorno de aplicación |
|---|:---:|:---:|---|
| **`EfficientNet-Lite0` `20260921_204608`** | **0.9480** | **97.81 %** | Modelo oficial (FP32); `seed_42` estratificado |
| `EfficientNet-Lite0` `20260921_204608`, TFLite int8 | 0.9489 | 97.87 % | Desplegado en la app (3.74 MB); mismo test completo, acuerdo con PyTorch 99.74 % |
| `EfficientNet-Lite0` `20260812_221429` | 0.9468 | 97.91 % | HISTÓRICO: artefacto desplegado en móvil hasta el 2026-11-01 |
| Ensamble Soft Voting (3 modelos) | 0.9567 | 98.29 % | HISTÓRICO: test estratificado, inferencia en servidor |
| CV agrupada por fuente, configuración base | 0.6026 ± 0.1240 | 79.69 % ± 11.95 pp | HISTÓRICO: cinco pliegues, 5–8 clases presentes por pliegue; ± es semiancho del IC95 y el Macro F1 promedia solo las clases presentes (sobre las 9 clases: 0.4359) |

La distancia entre el protocolo estratificado y la CV agrupada muestra una brecha de dominio histórica. No es una comparación pareada del baseline actual ni un resultado LOSO: cambian particiones, soporte de clases y unidad aislada.

**Estabilidad histórica entre semillas.** La configuración entonces desplegada produjo 0.9468 (s=42), 0.9448 (s=1) y 0.9375 (s=2): media 0.9430, SD muestral 0.0049. No sustituye al multiseed baseline contra HPO, que está incompleto (2 de 10 entrenamientos, solo validación) y cuya diferencia no es interpretable.

**Equidad.** Sobre el checkpoint de agosto, macro F1 de 0.9215 en campo real y 0.9423 en laboratorio; la prueba de atajos marca `shortcut_detected=true` (la accuracy cae de 0.9791 a 0.4225 al ocultar la periferia de la imagen). Detalle y limitaciones en [docs/es/resultados/generalizacion.md](docs/es/resultados/generalizacion.md).

**Fotos de campo externas.** En 97 fotos ajenas al corpus (`Imagenes/`, no versionadas) el modelo oficial acierta 41 (42 %) y las reglas de rechazo detienen 56, entre ellas 42 de las 56 que habría diagnosticado mal. Es la limitación principal: la generalización fuera de las fuentes de entrenamiento es mucho menor que la del test estratificado (ver [validación agrupada por fuente](docs/es/resultados/generalizacion.md#benchmark-source-grouped)).

**Alcance: clase, no severidad.** El clasificador dice qué tiene la hoja, pero no cuánto. Nunca se entrenó para medir el grado de daño y la razón es que las imágenes de `data/clean/` vienen etiquetadas por clase, sin ninguna anotación de severidad. Ponérsela no sería limpiar datos, sino sentar a un fitopatólogo a calificar imagen por imagen con la escala que corresponda a cada patógeno; y aun así, repartir en tres grados las clases más pequeñas (621 a 938 imágenes en las deficiencias nutricionales, 106 de campo en la roya común) dejaría celdas con pocos cientos de imágenes o menos. La app cubre el hueco de otra manera, mostrando los niveles del catálogo de severidad reescritos en lenguaje llano para que el agricultor compare su hoja y decida, sin que el sistema afirme un nivel que no midió.

---

## Clases Objetivo

### Enfermedades y plagas foliares

| Clase | Patógeno/Agente | Síntomas | Lab | Real | Total |
|---|---|---|---:|---:|---:|
| Roya común *(Common Rust)* | *Puccinia sorghi* | Pústulas anaranjadas en ambas caras | 2 150 | 106 (escasa) | 2 256 |
| Tizón foliar del norte *(NCLB)* | *Exserohilum turcicum* | Lesiones alargadas grisáceas | 888 | 5 942 | 6 830 |
| Mancha gris *(GLS)* | *Cercospora zeae-maydis* | Lesiones rectangulares grises | 513 | 1 417 | 1 930 |
| Necrosis letal *(MLN)* | Complejo viral (MCMV + potyvirus) | Rayado clorótico, necrosis progresiva y muerte de la planta | 0 | 6 415 | 6 415 |
| Hoja sana *(Healthy)* | - | Sin síntomas visibles | 0 | 8 740 | 8 740 |
| Gusano cogollero *(Fall Armyworm)* | *Spodoptera frugiperda* | Daño por masticación, excrementos en cogollo | 0 | 4 853 | 4 853 |

> `aphids_pest` (áfidos) se evaluó pero se descartó del alcance: solo ~77 imágenes disponibles, insuficientes para augmentation viable.

### Deficiencias nutricionales

| Clase | Síntomas | Lab | Real | Total |
|---|---|---:|---:|---:|
| Deficiencia de nitrógeno *(Nitrogen)* | Amarillamiento en "V" desde puntas de hojas inferiores | 0 | 846 (escasa) | 846 |
| Deficiencia de fósforo *(Phosphorus)* | Bordes y puntas moradas/rojizas en hojas jóvenes | 0 | 938 (escasa) | 938 |
| Deficiencia de potasio *(Potassium)* | Necrosis marginal en hojas más viejas | 0 | 621 (escasa) | 621 |

> "(escasa)" señala clases con pocas imágenes disponibles, candidatas prioritarias a data augmentation.

Los conteos de la tabla corresponden a la materialización vigente: **33 437 archivos descubiertos y válidos**, ocho exclusiones explícitas por cuatro conflictos de contenido idéntico con etiquetas distintas y **33 429 muestras elegibles** (3 551 lab + 29 878 campo real). El split resultante es 23 400 / 5 014 / 5 015 y no presenta solapamientos de `sample_id`, SHA-256 ni grupo efectivo. Esta ejecución no activó deduplicación perceptual, por lo que no demuestra ausencia de imágenes casi duplicadas. El inventario de **33 438** se conserva en páginas históricas como la instantánea ampliada de agosto anterior a estas exclusiones.

---

## Objetivos Técnicos

| Métrica | Meta | Resultado |
|---|---|---|
| Macro F1 Score | ≥ 0.85 | 0.9489 en el modelo desplegado (int8, test completo); 0.9567 en el ensamble histórico |
| Tamaño del modelo (post Int8) | ≤ 20 MB | 3.74 MB (`efficientnet_lite0`) |
| Latencia (preprocesado + inferencia) | ≤ 300 ms/imagen | Medianas de 98 ms de preprocesado (p95 279 ms) y 23 ms de inferencia en Dimensity 7030 |
| Dispositivo objetivo | Android ≥ 4 GB RAM, Snapdragon 6xx | Probado en un Motorola edge 40 neo (Dimensity 7030) |
| Arquitectura desplegada | - | `efficientnet_lite0` `20260921_204608` Int8, tres salidas (logits, features y bloque 5); umbral OOD 106.37 y filtro de hoja de maíz |

---

## Datasets

El corpus vigente reúne 33 429 imágenes de 11 fuentes públicas (`source_id` en `master_manifest.csv`), con imágenes de laboratorio y de campo. La tabla de fuentes con licencia, conteo, clases, entorno y cita está en [Fuentes de datos](docs/es/datasets/index.md).

Una partición estratificada deja imágenes del mismo repositorio a ambos lados del split e infla las métricas. [Generalización entre fuentes](docs/es/resultados/generalizacion.md) mide ese efecto con particiones agrupadas por fuente y *leave-one-source-out*.

---

## Metodología

El proyecto avanza en fases iterativas siguiendo el marco **CRISP-DM**:

1. **Comprensión del negocio**: definición del problema agrícola y restricciones de despliegue
2. **Comprensión de datos**: consolidación y auditoría; 11 `source_id` en el manifest vigente
3. **Preparación**: limpieza, estandarización (224x224 px), deduplicación, augmentation
4. **Modelado**: baselines para comparar barato, luego pipeline principal con optimización bayesiana
5. **Evaluación**: Macro F1 ≥ 0.85 en conjunto independiente, validación cruzada y auditoría de equidad
6. **Despliegue**: TFLite Int8 en la app Android, con detector fuera de dominio y filtro de hoja de maíz

---

## Pipeline de Machine Learning

El código vive en `src/` (librería instalable, `pip install -e .`) y `scripts/` (entrypoints). Sobre el mismo dataset limpio (`clean/`) conviven dos pipelines paralelos:

- **Baselines** (`scripts/pipeline/train_baselines.py`): entrenado sobre el perfil `baseline` (`config/dataset.yaml -> baseline:`, 9 clases, cap de 1 500 imágenes por clase) con tres arquitecturas canónicas pensadas para comparar rápido y barato; ver [Baselines](docs/es/baselines/index.md).
- **Pipeline principal** (`scripts/pipeline/train.py`): entrenamiento completo sobre el corpus, con optimización de hiperparámetros vía Optuna, ensamble por voto suave, validación cruzada K-Fold, auditoría de equidad y exportación a ONNX/TFLite.

Guía de instalación local (venv, `.env`, dataset) en [LOCAL.md](LOCAL.md).

### Del checkpoint al teléfono

`export.py` convierte el `best.pth` a ONNX y TFLite, validando paridad numérica entre runtimes. Para la app se exporta con `--gate-block 5`, que expone **tres salidas**: los logits, las features pooled que alimentan el detector fuera de dominio y las features del bloque 5 que alimentan el filtro de hoja. `compute_ood_stats.py` calcula, sobre las features normalizadas a norma L2 y proyectadas con PCA (182 componentes, 99.01 % de varianza), los centroides, la covarianza y el umbral de la distancia de Mahalanobis relativa que la app usa para rechazar imágenes fuera de dominio. Para el modelo oficial el umbral es 106.37 (percentil 95 de validación, 5 de 5 imágenes sintéticas rechazadas, 3.8 % de falsos rechazos sobre 500 de test). `train_leaf_gate.py` ajusta sobre las salidas del `.tflite` una regresión logística que separa hojas de maíz de imágenes ajenas, descargadas con `download_gate_negatives.py`, y escribe `leaf_gate.json`. Con las tres reglas se rechaza en promedio el 98.2 % de las imágenes ajenas reservadas y el 5.1 % del test (ver [Evaluación del detector OOD](docs/es/experimentos/ood-evaluacion.md)). `sync_mobile_model.py` copia `.tflite`, `labels.json`, `ood_stats.json` y `leaf_gate.json` a la app y verifica el SHA-256 del modelo contra el registrado en `export_summary` y en `leaf_gate.json`.

| Arquitectura | TFLite FP32 | TFLite int8 | Reducción |
|---|:---:|:---:|:---:|
| `shufflenet_v2_x1_0` | 5.17 MB | 1.49 MB | 71 % |
| `efficientnet_lite0` (oficial, desplegada) | 13.56 MB | 3.74 MB | 72 % |
| `efficientnet_b0` | 16.24 MB | 4.66 MB | 71 % |

Tamaños en MB decimales de los exports de los runs de la etapa 2 (`shufflenet_v2_x1_0` `20260812_185239`, `efficientnet_b0` `20260811_211306`) y del oficial. El `best.pth` de Lite0 pesa 13.79 MB.

---|:---:|:---:|:---:|
| `shufflenet_v2_x1_0` | 4.93 MB | 1.42 MB | 71 % |
| `efficientnet_lite0` (oficial, desplegada) | 13.79 MB | 3.74 MB | 73 % |
| `efficientnet_b0` | 15.48 MB | 4.44 MB | 71 % |

---

## Comandos

Todos los comandos usan `make` (detecta Windows/Linux automáticamente). El nombre del target dice dónde corre y sobre qué pipeline: prefijo `modal-` = GPU en la nube (sin prefijo = local), sufijo `-baselines` = runs de baselines (variable `MODELS`), sufijo `-main` = runs del pipeline principal (variable `MAIN_MODELS`). `make help` los lista agrupados.

Variables comunes: `MODELS` / `MAIN_MODELS` (nombre o "all"), `EPOCHS` / `MAIN_EPOCHS`, `NO_CAP=1` / `MAX_PER_CLASS=<n>` (override del tope de imágenes por clase del perfil baseline), `RUN` (run_id específico), `SAMPLE_SIZE`.

### Locales: setup y datos

```bash
make install                         # pip install -e ".[dev,analysis,xai,cloud,tuning]"
make download-dataset                # clean/ (HF Hub, fallback Google Drive)
make upload-dataset STAGE_DIR=<dir>  # empaqueta clean/ en shards .tar y publica en HF

make splits                          # splits completos (9 clases) -> outputs/splits/seed_42/
make splits-baseline [NO_CAP=1 | MAX_PER_CLASS=<n>]   # perfil baseline -> outputs/splits/seed_42_baseline/

make clean-outputs                   # borra outputs/ (splits, runs, reportes - todo regenerable)
make summary / make test-loader / make test / make lint / make fmt / make check
make compile-tesina                  # 3 pasadas de pdflatex en reports/tesina
```

### Locales: baselines (`outputs/baselines/`)

```bash
make train-baselines [MODELS=<nombre>] [NO_CAP=1 | MAX_PER_CLASS=<n>]

make explain-visual-baselines [MODELS=<nombre> RUN=<id> IMAGE=<ruta> OUTPUT=<ruta>]
make explain-fidelity-baselines [MODELS=<nombre> RUN=<id> SAMPLE_SIZE=<n> NUM_SAMPLES=<n>]
make explain-errors-baselines [MODELS=<nombre> RUN=<id> NUM_SAMPLES=<n>]
```

### Locales: pipeline principal (`outputs/main/`)

```bash
make train-main [MAIN_MODELS=<nombre> MAIN_EPOCHS=<n> CLAHE=1 CLASS_WEIGHTS=<estrategia>]
                [EXPORT_FORMATS=onnx,tflite]          # alias: make train
make tune-main N_TRIALS=20 MAIN_EPOCHS=30 PRUNER=median     # HPO exploratorio; el baseline sale de tuning_study salvo BASELINE_F1
make hpo-main                                                # protocolo HPO formal Lite0 seed 42 (25 intentos)
make tune-dashboard                                          # optuna-dashboard en el puerto 8080 (extra tuning)
make evaluate-ensemble [MODELS=<lista>]                      # voto suave sobre test.csv; alias: make ensemble
make cross-validate [MODEL=<nombre> K_FOLDS=<n>]             # alias: make kfold
make fairness-report [MODEL=<nombre> CHECKPOINT=<ruta>]      # equidad + Grad-CAM + test de atajos

make export-main [EXPORT_FORMATS=onnx,tflite QUANTIZE=int8 GATE_BLOCK=5]
make compute-ood-stats [MAIN_MODELS=<nombre> RUN=<id> PERCENTILE=<p> NUM_WORKERS=<n>]
make eval-export-main [EXPORT_FORMATS=tflite QUANTIZE=int8]  # mide el exportado sobre test completo
make download-gate-negatives                                  # imagenes ajenas al maiz
make train-leaf-gate RUN_DIR=<dir> SPLITS_DIR=<dir>           # filtro de hoja sobre el .tflite
make sync-mobile-model RUN_DIR=<dir> DEST=<dir de la app>

make predict IMAGE=<ruta> [MODEL=ensemble TOP_K=4]           # predicción rápida (MODEL por defecto: efficientnet_b0; ensemble = voto suave)
make inference MODEL=<nombre> IMAGE=<ruta> [STABILITY_RUNS=<n>]   # reporte de inferencia

make explain-visual-main [MAIN_MODELS=<nombre> RUN=<id>]
make explain-fidelity-main [MAIN_MODELS=<nombre> RUN=<id> SAMPLE_SIZE=<n>]
make explain-errors-main [MAIN_MODELS=<nombre> RUN=<id> NUM_SAMPLES=<n>]
make explain-compare-main [MAIN_MODELS=<nombre> RUN=<id> SAMPLE_SIZE=<n>]   # panel LIME | SHAP | Grad-CAM
make explain-global-main [MAIN_MODELS=<nombre> RUN=<id> SAMPLE_SIZE=<n>]    # perfil global con SHAP
```

### Modal (GPU en la nube)

Misma CLI que los comandos locales: cualquier combinación de banderas que funcione en local funciona igual en Modal. Detalle completo en [docs/es/deployment/modal.md](docs/es/deployment/modal.md).

```bash
make modal-seed                    # sube clean/ al Volume (una vez); FORCE=1 lo vacía y re-descarga
make modal-splits                  # regenera splits tras actualizar el dataset
make modal-clean-outputs           # vacía el Volume corn-outputs
make modal-pull                    # trae outputs-remote/ con runs + reportes

# dataset pre-segmentado (usa el checkpoint de maize-doctor-segmenter)
make modal-segment-dataset
make modal-splits-segmented
make modal-train SEGMENTED=1

# baselines (/outputs/baselines)
make modal-train-baselines [MODELS=<nombre>] [NO_CAP=1 | MAX_PER_CLASS=<n>]
make modal-explain-visual-baselines / modal-explain-fidelity-baselines / modal-explain-errors-baselines

# pipeline principal (/outputs/main)
make modal-train-main [MAIN_MODELS=<nombre> MAIN_EPOCHS=<n> CLAHE=1]   # alias: modal-train
make modal-tune / modal-tune-dashboard
make modal-ensemble / modal-cross-validate / modal-fairness
make modal-export-main / modal-compute-ood-stats / modal-eval-export-main
make modal-explain-visual-main / modal-explain-fidelity-main / modal-explain-errors-main
make modal-explain-compare-main / modal-explain-global-main

# procedencia y fuga entre fuentes
make provenance-audit                                  # local, sin GPU
make modal-provenance-leak / modal-loso / modal-aligned-loso / modal-pull-provenance
```

---

## Documentación canónica

- [Pipeline de datos, identidad y manifests](docs/es/metodologia/pipeline-datos.md)
- [Protocolos experimentales](docs/es/metodologia/protocolos-experimentales.md)
- [Resultados](docs/es/resultados/index.md)
- [Baseline actual `20260921_204608`](docs/es/resultados/run-20260921-efficientnet-lite0.md)
- [Registro de evidencias](docs/es/reproducibilidad/evidencias.md)

Los informes y páginas históricas se preservan con su contexto; no sustituyen estas fuentes vigentes.

---

## Equipo

| Nombre | Carné |
|---|---|
| Josias Abner Rivas Fuentes | RF20010 |
| David Alejandro Deras Cerros | DC19019 |
| Elmer Edenilson Rosales Molina | RM20001 |

---

## Estructura del Proyecto

```
maize-doctor-classifier/
├── config/
│   ├── dataset.yaml           # Clases, tamaño de imagen, seed, perfil "baseline", LIME/SHAP
│   ├── dataset.segmented.yaml # Variante sobre el corpus segmentado
│   └── dataset_exclusions.csv # Exclusiones explícitas por contenido idéntico con etiquetas distintas
├── docs/es/                   # Documentación (VitePress): datos, EDA, pipeline, resultados
├── experiments/               # Experimento de CLAHE
├── notebooks/                 # Análisis exploratorio
├── reports/                   # Informes LaTeX/HTML de cada entrega
├── scripts/
│   ├── checks/                # Verificaciones puntuales (estabilidad de LIME, detector OOD, smoke del loader)
│   ├── cleanup/               # Scripts de limpieza por clase
│   ├── dataset/               # Subida/descarga de clean/ (Hugging Face Hub, Google Drive)
│   ├── experiments/           # Evidencia reproducible: auditoría de píxeles, análisis por fuente, LOSO, estabilidad entre semillas, ensamble LOSO, procedencia y fuga, empaquetado de checkpoints
│   ├── modal/                 # Entrenamiento, exportación y explicabilidad en GPU de Modal
│   └── pipeline/              # splits, train, tune, ensemble, fairness, export, ood, explain
├── src/
│   ├── analysis/              # Resumen de dataset, equidad, análisis de predicciones
│   ├── cleanup/               # Búsqueda de duplicados perceptuales
│   ├── data/                  # CornDataset, loader, splitter, transforms, dedupe, procedencia
│   ├── explainability/        # LIME + Grad-CAM + SHAP, acuerdo, perfil global, máscara foliar
│   ├── export/                # ONNX/TFLite, paridad entre runtimes, evaluación del exportado
│   ├── models/                # Registro de modelos, ensamble, FeatureExposedModel
│   ├── segmentation/          # Consumo del segmentador de hoja
│   └── training/              # Loop de entrenamiento, balanceo, versionado de runs
├── tests/                     # Pruebas pytest por área (analysis, data, experiments, export, explainability, models, pipeline, training)
├── .gitattributes             # Finales de línea LF para los artefactos con hash fijado
├── Makefile
└── pyproject.toml
```

Documentación completa construida con VitePress (`npm install && npm run docs:dev`, disponible en `http://localhost:5173`).

---

## Estado del Proyecto

- [x] Documentación de datasets consolidados (11 `source_id` vigentes, 9 clases)
- [x] Scripts de limpieza y organización de datos en `data/clean/`
- [x] Análisis exploratorio de datos (EDA)
- [x] Pipeline de preparación de datos (splits estratificados, perfil baseline configurable)
- [x] Data augmentation para clases minoritarias (pipeline extendido por clase en `transforms.py`)
- [x] Baselines sobre 9 clases + entrenamiento en GPU de Modal
- [x] Explicabilidad post-hoc (LIME + Grad-CAM + SHAP, análisis de errores, fidelidad y perfil global)
- [x] Pipeline principal de entrenamiento (`scripts/pipeline/train.py`)
- [x] Optimización bayesiana de hiperparámetros con Optuna
- [x] Ensamble por voto suave de tres arquitecturas
- [x] Validación cruzada K-Fold y experimento 2x2 de particiones
- [x] Auditoría de procedencia, fuga entre fuentes y leave-one-source-out
- [x] Análisis de sesgos, equidad y ética ([docs/es/resultados/generalizacion.md](docs/es/resultados/generalizacion.md))
- [x] Exportación a ONNX/TFLite Int8 con validación de paridad entre runtimes
- [x] Detector fuera de dominio (Mahalanobis relativo) y sincronización con la app
- [x] Aplicación Android con TensorFlow Lite que despliega el modelo oficial `20260921_204608`, validada en dispositivo físico
- [x] Guía de severidad en lenguaje llano dentro de la app, para suplir la falta de etiquetas de nivel de daño

---

## Licencia

Código propiedad de la Universidad de El Salvador, bajo licencia propietaria (todos los derechos reservados). Ver [LICENSE](LICENSE). Para adquirirlo se debe presentar una solicitud formal a la Escuela de Ingeniería de Sistemas Informáticos.

La licencia cubre **el código y la documentación propios, no los datos ni los modelos**:

- Las fuentes de datos y las imágenes incluidas conservan sus licencias. Ver [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Los modelos entrenados y sus exportaciones se rigen por CC BY-NC-SA 4.0. Ver [MODEL_LICENSE.md](MODEL_LICENSE.md).

Proyecto académico desarrollado en la Universidad de El Salvador.
