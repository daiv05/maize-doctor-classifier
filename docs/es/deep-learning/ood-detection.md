# Detección de imágenes fuera de dominio (OOD)

Un clasificador asigna siempre una de sus clases, aunque la foto sea de una maceta, del suelo o de una mano. El modelo conoce nueve diagnósticos de hojas de maíz y su función softmax reparte el 100 % de la probabilidad entre ellos. DoctorMaíz decide antes de mostrar un diagnóstico si la imagen se parece a lo que el modelo conoce.

## Tres reglas de rechazo

La app muestra «Imagen no reconocida» si se cumple cualquiera de estas reglas:

| Regla | Condición | Qué detiene |
|---|---|---|
| Confianza | Probabilidad máxima menor que 0.6, o menos de 0.15 de diferencia entre las dos primeras clases | Capturas ambiguas |
| Distancia | Distancia de Mahalanobis relativa mayor que 106.37 | Imágenes de maíz atípicas, donde el diagnóstico suele fallar |
| Filtro de hoja | Puntuación de `leaf_gate.json` mayor que su umbral | Imágenes que no son hojas de maíz |

El modelo exportado entrega tres salidas: los 9 logits, el vector de la penúltima capa (1,280 valores) y la salida del bloque 5 promediada espacialmente (192 valores).

## Distancia de Mahalanobis relativa

El vector de 1,280 valores se normaliza a norma L2 y se proyecta con PCA a 182 dimensiones, que conservan el 99.01 % de la varianza. La distancia relativa resta a la distancia hasta la clase más cercana la distancia hasta una gaussiana ajustada sobre todo el entrenamiento. El umbral es el percentil 95 de validación y las estadísticas viven en `ood_stats.json`.

La confianza softmax por sí sola no basta, porque mide cuánto prefiere el modelo una clase frente a las otras ocho y no cuánto se parece la imagen al maíz.

## Filtro de hoja de maíz

Al especializarse en enfermedades, la última capa del clasificador pierde buena parte de la información que distingue un objeto cualquiera de una hoja de maíz. El bloque 5 todavía la conserva. Sobre esos 192 valores, normalizados a norma L2, se ajusta una regresión logística que separa hojas de maíz de trece categorías ajenas: objetos, flores, macetas, personas, manos, animales, interiores, suelo, hojas de otros cultivos, frijol, caña, arroz, y sorgo con maleza.

El umbral es el percentil 99 de validación. El ajuste usa las salidas del mismo `model_int8.tflite` que ejecuta la app, y no modifica el modelo ni sus diagnósticos.

```bash
make download-gate-negatives
make export-main MAIN_MODELS=efficientnet_lite0 EXPORT_FORMATS=tflite QUANTIZE=int8 GATE_BLOCK=5
make train-leaf-gate RUN_DIR=<run_dir> SPLITS_DIR=<splits_dir>
```

## Desempeño

Con las tres reglas juntas y el modelo int8:

| Conjunto | Rechazado |
|---|---:|
| Imágenes ajenas al maíz reservadas, promedio de trece categorías | 98.2 % |
| Categoría que el filtro no vio al ajustarse, promedio | 94.1 % |
| Prueba del corpus (5,015) | 5.1 % |

El punto débil son las gramíneas de hoja fina: si el filtro no ha visto arroz, rechaza el 69.2 %. El rechazo sobre el maíz del corpus se concentra en las deficiencias de nutrientes, con 28.0 % en potasio. La evaluación completa está en [Evaluación del detector OOD](/es/experimentos/ood-evaluacion).

## Límites

El detector reduce los diagnósticos sobre imágenes ajenas, pero no convierte en confiable un diagnóstico sobre maíz fotografiado en condiciones distintas a las del corpus. En fotos de maíz de otro origen el clasificador acierta menos de la mitad y las tres reglas retienen solo una parte de sus errores.

## Referencias

- Lee, K., Lee, K., Lee, H., & Shin, J. (2018). A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks. *NeurIPS*.
- Ren, J., Fort, S., Liu, J., et al. (2021). A Simple Fix to Mahalanobis Distance for Improving Near-OOD Detection. *arXiv:2106.09022*.
