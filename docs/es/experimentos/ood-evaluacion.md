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

**Sesgo hacia `fall_armyworm`.** Sin filtro, el 90 % de las imágenes ajenas aceptadas sale como esa clase. Es la única cuyo entrenamiento incluye manos, suelo, personas, collages y larvas en primer plano, y la imagen de entrenamiento más parecida a una maceta, flor u objeto es de esa clase en el 86.7 % de los casos.

**Umbral de distancia holgado.** La distancia a la clase más cercana tiene una cola muy larga en el propio maíz: en validación la mediana es 106.6 y el percentil 95 es 805.9. Las imágenes ajenas tienen medianas entre 950 y 1,340.

## Puntuaciones sobre la penúltima capa

Cada umbral es el percentil 95 de validación. El AUROC enfrenta la prueba del corpus con macetas, flores, frijol y objetos.

| Puntuación | Prueba rechazada | Macetas | Flores | Frijol | Objetos | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Distancia relativa | 5.4 | 65.8 | 63.4 | 67.0 | 54.4 | 0.941 |
| Mahalanobis sin fondo | 5.1 | 66.3 | 66.0 | 65.5 | 57.2 | 0.942 |
| 10 vecinos más cercanos | 5.2 | 67.1 | 67.8 | 67.0 | 57.4 | 0.944 |
| Residual de PCA | 5.1 | 61.7 | 61.2 | 61.3 | 48.6 | 0.935 |
| Energía | 5.0 | 48.8 | 56.0 | 60.5 | 39.0 | 0.758 |
| Probabilidad máxima | 5.0 | 57.3 | 56.2 | 69.0 | 47.8 | 0.745 |

## Variantes de la distancia

Cada variante usa el umbral que rechaza en validación un 4.1 %. «No maíz» promedia macetas, flores, frijol, objetos, hojas de otros cultivos, personas, animales e interiores.

| Variante | No maíz | Caña | Arroz | Prueba del corpus |
|---|---:|---:|---:|---:|
| Distancia relativa, umbral global | 57.5 | 87.0 | 68.0 | 4.0 |
| Umbral por clase predicha | 63.6 | 77.0 | 49.3 | 4.5 |
| PCA al 99.9 % | 65.8 | 91.3 | 71.0 | 4.3 |
| Covarianza más regularizada | 59.7 | 87.0 | 65.0 | 4.1 |
| PCA al 95 % | 42.6 | 80.3 | 60.3 | 4.2 |
| Sin normalización L2 | 45.4 | 81.7 | 58.0 | 4.0 |
| Mahalanobis sobre el bloque 5 | 83.9 | 91.7 | 66.3 | 4.0 |
| Media de la distancia relativa y los siete bloques | 79.3 | 93.0 | 76.0 | 4.2 |

## Dónde colocar el filtro

Porcentaje rechazado sumando cada filtro a las reglas de confianza y distancia. Cada categoría de «No maíz» se evalúa con un filtro que no la vio.

| Configuración | No maíz | Caña | Arroz | Prueba del corpus | Añade al teléfono |
|---|---:|---:|---:|---:|---|
| Sin filtro | 57.3 | 86.7 | 68.0 | 4.0 | |
| Sobre la penúltima capa | 89.8 | 95.0 | 82.0 | 4.3 | Una regresión de 1,280 valores |
| Sobre el bloque 5 | 97.6 | 98.7 | 93.3 | 4.8 | Una regresión de 192 valores |
| Sobre MobileNetV3-small preentrenado | 99.4 | 100.0 | 97.7 | 4.9 | Una segunda red de 1.52 millones de parámetros |
| Sobre EfficientNet-Lite0 preentrenado | 99.8 | 100.0 | 98.3 | 5.0 | Una segunda red de 3.37 millones de parámetros |

El bloque 5 se usa porque se acerca a una segunda red sin añadir otro modelo ni tiempo de inferencia. DINOv2 ViT-S rechaza el 100 % de las categorías ajenas, pero con unos 22 millones de parámetros no es viable en el teléfono.

## Diagnósticos erróneos sobre maíz

Rechazar lo que no es maíz y rechazar un diagnóstico equivocado sobre una hoja de maíz son tareas distintas. Aquí cada puntuación acepta la misma proporción de imágenes: el 96 % de 1,500 de la prueba del corpus y el 45 % de las de otro origen. El AUROC mide cuánto separa la puntuación los errores de los aciertos, y 0.5 equivale al azar.

| Puntuación | Prueba: AUROC / errores aceptados | PlantDoc (345): AUROC / errores aceptados | Externas (80 sin repetidas): AUROC / errores aceptados |
|---|---:|---:|---:|
| Distancia relativa | 0.962 / 15 | 0.593 / 67 | 0.797 / 11 |
| Mahalanobis sin fondo | 0.945 / 15 | 0.646 / 63 | 0.854 / 10 |
| Probabilidad máxima | 0.803 / 13 | 0.580 / 68 | 0.718 / 13 |
| Confianza media de 8 vistas | 0.946 / 6 | 0.548 / 71 | 0.750 / 11 |
| Conjunto de 3 semillas | 0.933 / 8 | 0.606 / 64 | 0.805 / 8 |
| 3 semillas y 8 vistas | 0.951 / 6 | 0.605 / 67 | 0.850 / 8 |

En maíz de otro origen ninguna puntuación mejora de forma consistente. El clasificador acierta entre 42 % y 49 % en esas fotos y el límite está ahí más que en la puntuación de rechazo.

## Alcance

- Las imágenes ajenas al maíz provienen de conjuntos públicos y el maíz del corpus, así que parte de la separación puede deberse a diferencias de origen.
- El bloque 5 se eligió entre siete comparando resultados sobre las mismas categorías, por lo que sus cifras pueden ser optimistas.
- Las comparaciones de diseño usan una partición distinta del split oficial, con un 6.9 % de su prueba presente en el entrenamiento.
- `compute_ood_stats.py` calibra el umbral de distancia con la clase verdadera de cada imagen de validación, mientras la app compara la distancia a la clase más cercana, cuyo percentil 95 es 63.59.
- No se midió pasto, las manos aparecen en personas fotografiadas a distancia y no hay fotos de hojas de maíz tomadas con la cámara del teléfono.

## Referencias

- [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset)
- [A Bayesian Nonparametric Perspective on Mahalanobis Distance for Out of Distribution Detection](https://arxiv.org/pdf/2502.08695)
