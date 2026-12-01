# Evaluación del detector OOD

Evaluación del detector del modelo oficial `20260921_204608` y de las alternativas de diseño. La descripción del detector está en [Detección OOD](/es/deep-learning/ood-detection).

## Datos

| Conjunto | Imágenes | Origen | Papel |
|---|---:|---|---|
| Macetas | 389 | COCO 2017 | Ajeno al maíz |
| Flores | 500 | Oxford 102 Flowers | Ajeno al maíz |
| Frijol | 261 | iBeans | Ajeno al maíz |
| Objetos | 500 | Imagenette | Ajeno al maíz |
| Hojas de otros cultivos | 722 | PlantDoc | Ajeno al maíz |
| Personas | 300 | COCO val2017 | Ajeno al maíz |
| Manos | 91 | `s17660101713/hagrid-subset` | Ajeno al maíz |
| Animales | 112 | COCO val2017 | Ajeno al maíz |
| Interiores | 300 | COCO val2017 | Ajeno al maíz |
| Suelo | 300 | [SoilClass](https://data.mendeley.com/datasets/6mx34nshm4) | Ajeno al maíz |
| Caña de azúcar | 300 | `Project-AgML/sugarcane_leaf_disease_classification` | Gramínea |
| Arroz | 300 | `Project-AgML/rice_leaf_disease_classification` | Gramínea |
| Sorgo y maleza | 300 | `Project-AgML/sorghum_weed_classification` | Gramínea |
| Prueba del corpus | 5,015 | Split oficial (`0db3ff3e…`) | Maíz |
| Maíz de PlantDoc | 345 | PlantDoc, sin repetidas ni imágenes del corpus | Maíz de otro origen |
| Fotos externas | 97 | Recopiladas de internet | Maíz de otro origen |

`config/gate_negatives_manifest.csv` fija el SHA-256 de cada imagen ajena al maíz.

## Rendimiento

Porcentaje rechazado con el modelo int8. «Sin filtro» aplica solo las reglas de confianza y distancia. En las categorías reservadas el filtro vio otras imágenes de la misma categoría, con un 20 % apartado. En las no vistas se ajustó sin esa categoría.

| Categoría | Reservadas, sin filtro | Reservadas, con filtro | No vista, sin filtro | No vista, con filtro |
|---|---:|---:|---:|---:|
| Macetas | 57.7 | 98.7 | 56.6 | 98.7 |
| Flores | 61.0 | 99.0 | 53.0 | 97.0 |
| Frijol | 69.2 | 98.1 | 57.4 | 89.5 |
| Objetos | 34.0 | 96.0 | 49.0 | 96.0 |
| Hojas de otros cultivos | 68.1 | 97.2 | 66.8 | 91.7 |
| Personas | 73.3 | 100.0 | 74.2 | 99.6 |
| Manos | 77.8 | 100.0 | 57.5 | 100.0 |
| Animales | 54.5 | 95.5 | 55.6 | 100.0 |
| Interiores | 56.7 | 100.0 | 50.4 | 99.2 |
| Suelo | 23.3 | 100.0 | 28.7 | 98.8 |
| Caña de azúcar | 83.3 | 98.3 | 87.1 | 91.7 |
| Arroz | 65.0 | 96.7 | 65.8 | 69.2 |
| Sorgo y maleza | 35.0 | 96.7 | 49.6 | 91.7 |
| Promedio | 58.4 | 98.2 | 57.8 | 94.1 |

En la prueba del corpus el filtro lleva el rechazo de 4.5 % a 5.1 %. Las clases más afectadas son `fall_armyworm` (de 4.5 a 7.0 %), `potassium_deficiency` (de 25.8 a 28.0 %) y `nitrogen_deficiency` (de 15.0 a 17.3 %). En las 97 fotos externas, con el modelo FP32, las tres reglas rechazan 56, entre ellas 42 de las 56 que se habrían diagnosticado mal y 14 que se habrían acertado.

## En el teléfono

En un Motorola edge 40 neo se procesaron 287 imágenes. La clase coincide con la calculada en la computadora en 285 y la decisión de rechazo en 286.

| Conjunto | Imágenes | Rechazadas |
|---|---:|---:|
| Ajenas al maíz, reservadas | 130 | 129 |
| Maíz de la prueba del corpus | 60 | 1 |
| Fotos externas | 97 | 57 |

Las medianas son de 97 ms de preprocesado y 23 ms de inferencia. En 11 fotos tomadas con la cámara de objetos, flores y una mano, las 11 se rechazan. Sin el filtro todas se diagnostican como `fall_armyworm`, con distancias entre 7 y 25, muy por debajo del umbral de 106.37.

## Por qué hace falta el filtro

Las mediciones de esta sección y de las siguientes comparan diseños con el modelo FP32.

**Sesgo hacia `fall_armyworm`.** Sin filtro, el 90 % de las imágenes ajenas aceptadas sale como esa clase. Es la única cuyo entrenamiento incluye manos, suelo, personas, collages y larvas en primer plano, y la imagen de entrenamiento más parecida a una maceta, flor u objeto es de esa clase en el 85.3 % de los casos.

**Umbral de distancia holgado.** La distancia a la clase más cercana tiene una cola muy larga en el propio maíz: en validación la mediana es 105.2 y el percentil 95 es 848.8. Las imágenes ajenas tienen medianas entre 952 y 1,787.

## Puntuaciones sobre la penúltima capa

Cada umbral es el percentil 95 de validación. El AUROC enfrenta la prueba del corpus con macetas, flores, frijol y objetos.

| Puntuación | Prueba rechazada | Macetas | Flores | Frijol | Objetos | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Distancia relativa | 4.9 | 61.7 | 61.0 | 64.4 | 50.8 | 0.942 |
| Mahalanobis sin fondo | 4.9 | 65.0 | 64.0 | 64.4 | 54.8 | 0.941 |
| 10 vecinos más cercanos | 4.9 | 65.6 | 65.6 | 65.9 | 56.2 | 0.944 |
| Residual de PCA | 4.9 | 58.9 | 58.6 | 59.4 | 46.2 | 0.933 |
| Energía | 5.2 | 48.8 | 56.0 | 60.5 | 39.0 | 0.757 |
| Probabilidad máxima | 5.1 | 57.3 | 56.2 | 68.6 | 47.8 | 0.745 |

## Variantes de la distancia

Cada variante usa el umbral que rechaza en validación un 4.3 %. «No maíz» promedia macetas, flores, frijol, objetos, hojas de otros cultivos, personas, animales e interiores.

| Variante | No maíz | Caña | Arroz | Prueba del corpus |
|---|---:|---:|---:|---:|
| Distancia relativa, umbral global | 57.4 | 86.7 | 68.0 | 4.2 |
| Umbral por clase predicha | 52.0 | 73.3 | 46.0 | 4.4 |
| PCA al 99.9 % | 65.4 | 90.3 | 70.7 | 4.3 |
| Covarianza más regularizada | 59.2 | 87.7 | 63.7 | 3.8 |
| PCA al 95 % | 44.8 | 81.0 | 59.7 | 3.9 |
| Sin normalización L2 | 47.8 | 81.7 | 61.7 | 4.1 |
| Mahalanobis sobre el bloque 5 | 82.4 | 89.3 | 62.3 | 4.0 |
| Media de la distancia relativa y los siete bloques | 78.4 | 93.0 | 75.3 | 4.3 |

## Dónde colocar el filtro

Porcentaje rechazado sumando cada filtro a las reglas de confianza y distancia. Cada categoría de «No maíz» se evalúa con un filtro que no la vio. En caña y arroz el filtro vio otras fotos de ambas gramíneas.

| Configuración | No maíz | Caña | Arroz | Prueba del corpus | Añade al teléfono |
|---|---:|---:|---:|---:|---|
| Sin filtro | 57.4 | 86.7 | 68.0 | 4.2 |  |
| Sobre la penúltima capa | 90.2 | 94.7 | 80.3 | 4.7 | Una regresión de 1,280 valores |
| Sobre el bloque 5 | 97.2 | 98.7 | 93.7 | 4.9 | Una regresión de 192 valores |
| Sobre MobileNetV3-small preentrenado | 99.4 | 100.0 | 97.3 | 5.0 | Una segunda red de 1.52 millones de parámetros |
| Sobre EfficientNet-Lite0 preentrenado | 99.9 | 100.0 | 98.7 | 5.3 | Una segunda red de 3.37 millones de parámetros |
| Sobre DINOv2 ViT-S | 100.0 | 100.0 | 100.0 | 5.2 | Una segunda red de unos 22 millones de parámetros |

El bloque 5 se usa porque se acerca a una segunda red sin añadir otro modelo ni tiempo de inferencia. DINOv2 ViT-S rechaza todas las categorías ajenas, pero su tamaño no es viable en el teléfono.

## Diagnósticos erróneos sobre maíz

Rechazar lo que no es maíz y rechazar un diagnóstico equivocado sobre una hoja de maíz son tareas distintas. Aquí cada puntuación acepta la misma proporción de imágenes: el 96 % de 1,500 de la prueba del corpus y el 45 % de las de otro origen. El AUROC mide cuánto separa la puntuación los errores de los aciertos, y 0.5 equivale al azar.

| Puntuación | Prueba: AUROC / errores aceptados | PlantDoc (345): AUROC / errores aceptados | Externas (80 sin repetidas): AUROC / errores aceptados |
|---|---:|---:|---:|
| Distancia relativa | 0.835 / 20 | 0.593 / 67 | 0.797 / 11 |
| Mahalanobis sin fondo | 0.932 / 20 | 0.646 / 63 | 0.854 / 10 |
| Probabilidad máxima | 0.671 / 17 | 0.580 / 68 | 0.718 / 13 |
| Confianza media de 8 vistas | 0.826 / 15 | 0.548 / 71 | 0.750 / 11 |
| Conjunto de 3 semillas | 0.831 / 17 | 0.606 / 64 | 0.805 / 8 |
| 3 semillas y 8 vistas | 0.881 / 15 | 0.605 / 67 | 0.850 / 8 |

En maíz de otro origen ninguna puntuación mejora de forma consistente. El clasificador acierta entre 42 % y 49 % en esas fotos y el límite está ahí más que en la puntuación de rechazo.

## Alcance

- Las imágenes ajenas al maíz provienen de conjuntos públicos y el maíz del corpus, así que parte de la separación puede deberse a diferencias de origen.
- El bloque 5 se eligió entre siete comparando resultados sobre las mismas categorías, por lo que sus cifras pueden ser optimistas.
- `compute_ood_stats.py` calibra el umbral de distancia con la clase verdadera de cada imagen de validación, mientras la app compara la distancia a la clase más cercana, cuyo percentil 95 es 76.75.
- No se midió pasto, las manos aparecen en personas fotografiadas a distancia y no hay fotos de hojas de maíz tomadas con la cámara del teléfono.

## Reproducir

La exportación y la lectura del modelo int8 requieren Linux o WSL con los extras `export` y `gate`. El split oficial es el del manifiesto `0db3ff3e…`.

```bash
make download-gate-negatives
make export-main MAIN_MODELS=efficientnet_lite0 EXPORT_FORMATS=tflite QUANTIZE=int8 GATE_BLOCK=5
make train-leaf-gate RUN_DIR=<run_dir> SPLITS_DIR=<splits_dir>
make evaluate-ood-detector RUN_DIR=<run_dir> SPLITS_DIR=<splits_dir>
make compare-ood-designs RUN_DIR=<run_dir> SPLITS_DIR=<splits_dir>
```

El equipo conserva una copia privada en Drive, en la carpeta `DoctorMaiz-respaldo-ood`, con las imágenes ajenas al maíz, el maíz de otro origen, el checkpoint, las semillas y el modelo exportado. Con la carpeta descargada se restaura y verifica contra `config/ood_assets_manifest.csv`:

```bash
python scripts/pipeline/backup_ood_assets.py restore --dir <carpeta del respaldo>
```

| Resultado | Evidencia |
|---|---|
| Rendimiento por categoría, prueba del corpus y fotos externas | [ood_evaluation.json](../reproducibilidad/evidencia/ood_20260921_204608/ood_evaluation.json) |
| Comparaciones de diseño | [ood_design_comparison.json](../reproducibilidad/evidencia/ood_20260921_204608/ood_design_comparison.json) |
| Medición en el teléfono, que requiere el dispositivo | [telefono_287.csv](../reproducibilidad/evidencia/ood_20260921_204608/telefono_287.csv) y [camara_objetos.csv](../reproducibilidad/evidencia/ood_20260921_204608/camara_objetos.csv) |

## Referencias

- [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset)
- [A Bayesian Nonparametric Perspective on Mahalanobis Distance for Out of Distribution Detection](https://arxiv.org/pdf/2502.08695)
