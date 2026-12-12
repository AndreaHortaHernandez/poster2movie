# 🎬 Poster2Movie · Equipo 1 · Clasificador de géneros por cartel

> **Reporte de resultados del Equipo 1** (tarea 6 de la integración)
> **Elaboró:** Quecholac Flores Miguel Ángel · **Fecha:** 4 de diciembre de 2026

| | |
|---|---|
| **Módulo** | B. Clasificador: cartel → géneros (`p2m/clasificador.py`) |
| **Rama** | `equipo1-migracion` |
| **Repo de trabajo** | [11909/Poster2Movie-Clasificador](https://github.com/11909/Poster2Movie-Clasificador) |
| **Modelo entregado** | Release [v0.4.0](https://github.com/11909/Poster2Movie-Clasificador/releases/tag/v0.4.0) · `D3_l14_mapdeb_semillas_u.pt` |
| **Integrantes** | Méndez Rosales Miguel Ángel (líder) · Quecholac Flores Miguel Ángel · Ruiz Estrella Gabriel · Valadez Chavarria Bruno Antonio · De la Guerra Gonzalez Diego Alejandro · Ramos Sanchez Jared |
| **Anexos** | 8 archivos CSV en [`resultados_equipo1/`](https://github.com/AndreaHortaHernandez/poster2movie/tree/equipo1-migracion/resultados_equipo1) |

---

## 📌 En resumen

- **Subimos el F1 macro de 0.537 a 0.613 (+0.075)** en test, con las mismas 6,237 películas que la base.
- **Subimos el promedio de los cuatro géneros débiles de 0.348 a 0.425 (+0.076).** Los cuatro mejoran:
  Misterio +0.053, Historia +0.079, Fantasía +0.083 y Crimen +0.091.
- **La interfaz no cambia:** `Clasificador.predecir(imagen)` regresa lo mismo que en el sistema base.
- **Registramos 31 intentos** contra su referencia: **8 forman parte del modelo final** y los demás los
  documentamos con el porqué de su fallo. En total quedaron 77 evaluaciones guardadas.
- **Viendo solo el cartel, nuestro modelo ya le gana a la mayoría de 3 personas** (0.548 contra 0.508 en
  débiles). Lo que falta para seguir subiendo es texto, no un mejor modelo de imagen.
- **Integración:** las seis tareas (1 a 6) están hechas
  ([sección 7](#7-integración-en-el-repo-principal)).

---

## Contenido

1. [La base contra cada versión que publicamos](#1-la-base-contra-cada-versión-que-publicamos)
2. [El modelo que entregamos](#2-el-modelo-que-entregamos)
3. [Cómo medimos](#3-cómo-medimos)
4. [Bitácora completa de intentos](#4-bitácora-completa-de-intentos)
5. [Lo que aprendimos de lo que no funcionó](#5-lo-que-aprendimos-de-lo-que-no-funcionó)
6. [¿Hasta dónde se puede llegar con el cartel?](#6-hasta-dónde-se-puede-llegar-con-el-cartel)
7. [Integración en el repo principal](#7-integración-en-el-repo-principal)
8. [Cómo reproducirlo](#8-cómo-reproducirlo)

---

## 1. La base contra cada versión que publicamos

**Medición:** test, 6,237 películas, en el repo del clasificador. Cada versión agrega algo sobre la anterior.
Los releases se midieron antes de la tarea 4, así que este test incluye 120 películas que agregaron los equipos;
con solo las películas base son 6,117 (ver [sección 3](#3-cómo-medimos)).

| Versión | Qué agregamos | Misterio | Historia | Fantasía | Crimen | Prom. débiles | F1 macro | F1 micro | mAP |
|---|---|---|---|---|---|---|---|---|---|
| v0.1.0 | Base: CLIP B/32 + capa lineal | 0.270 | 0.333 | 0.363 | 0.428 | **0.348** | **0.537** | 0.598 | 0.532 |
| v0.2.0 | CLIP L/14 + MLP + Focal Loss | 0.306 | 0.359 | 0.465 | 0.499 | **0.407** | **0.598** | 0.646 | 0.617 |
| v0.3.0 | + ensamble de 3 semillas y umbrales estables | 0.313 | 0.388 | 0.453 | 0.504 | **0.415** | **0.608** | 0.653 | 0.630 |
| v0.4.0 | + paro temprano por AP de los débiles | 0.322 | 0.412 | 0.446 | 0.519 | **0.425** | **0.613** | 0.657 | 0.636 |
| **v0.4.0 − base** |  | +0.053 | +0.079 | +0.083 | +0.091 | **+0.076** | **+0.075** | +0.059 | +0.103 |

### Los 17 géneros, de peor a mejor en la base

Los cuatro débiles están marcados. **Documental** es el que más sube (+0.148) y **Drama** el que menos (+0.035).

| Género | Películas en test | Base | v0.2.0 | v0.3.0 | v0.4.0 | v0.4.0 − base |
|---|---|---|---|---|---|---|
| **Misterio** (débil) | 376 | 0.270 | 0.306 | 0.313 | 0.322 | +0.053 |
| **Historia** (débil) | 244 | 0.333 | 0.359 | 0.388 | 0.412 | +0.079 |
| **Fantasía** (débil) | 411 | 0.363 | 0.465 | 0.453 | 0.446 | +0.083 |
| **Crimen** (débil) | 727 | 0.428 | 0.499 | 0.504 | 0.519 | +0.091 |
| Guerra | 149 | 0.439 | 0.526 | 0.558 | 0.559 | +0.120 |
| Documental | 306 | 0.441 | 0.558 | 0.593 | 0.589 | +0.148 |
| Aventura | 491 | 0.468 | 0.499 | 0.508 | 0.527 | +0.059 |
| Ciencia ficción | 429 | 0.490 | 0.597 | 0.601 | 0.598 | +0.107 |
| Romance | 1,029 | 0.549 | 0.581 | 0.590 | 0.600 | +0.050 |
| Thriller | 1,124 | 0.563 | 0.605 | 0.612 | 0.618 | +0.056 |
| Western | 82 | 0.590 | 0.698 | 0.703 | 0.706 | +0.116 |
| Familia | 465 | 0.609 | 0.668 | 0.668 | 0.675 | +0.066 |
| Acción | 1,115 | 0.653 | 0.698 | 0.707 | 0.711 | +0.058 |
| Terror | 733 | 0.673 | 0.740 | 0.755 | 0.755 | +0.082 |
| Comedia | 1,874 | 0.675 | 0.699 | 0.709 | 0.713 | +0.037 |
| Drama | 2,964 | 0.721 | 0.749 | 0.755 | 0.756 | +0.035 |
| Animación | 426 | 0.868 | 0.914 | 0.917 | 0.910 | +0.042 |

---

## 2. El modelo que entregamos

| Pieza | Base (v0.1.0) | Nuestro modelo (v0.4.0) |
|---|---|---|
| Codificador | CLIP ViT-B/32 congelado | **CLIP ViT-L/14** congelado (`clip_l14__centro`, vectores de 768) |
| Cabeza | Una capa lineal | **MLP 768 → 512 → 256 → 17**, con LayerNorm, GELU y dropout 0.5 en cada capa oculta |
| Pérdida | BCE con `pos_weight` | **Focal Loss** (γ = 2, sin `pos_weight`) |
| Paro temprano | F1 macro a umbral 0.5 | **AP promedio de los 4 débiles** en val |
| Semillas | Una | **Tres**, con sus probabilidades promediadas |
| Umbrales | Calibrados en val | Calibrados en **train fuera de pliegue + val**, con la curva de F1 suavizada (ventana 5) |

- **El `.pt` describe su propia arquitectura** (`vectores`, `arquitectura`, `miembros`), como pide la regla 7 de
  `GUIA_EQUIPOS.md`. Así el repo principal sabe qué codificador y qué cabeza construir sin cambiar la interfaz.
- **Receta:** `experimentos/D3_l14_mapdeb*.yaml` del repo del clasificador.
- **Verificación del archivo:** sha256 `5e45cfd8…ad2fc`, el mismo que fijó la tarea 2 en `RELEASE_CLASIFICADOR`.

---

## 3. Cómo medimos

Para no engañarnos usamos tres formas de medir. **Un número solo se compara con los de su misma tabla.**

| Medición | Dónde la usamos | Qué tiene de especial |
|---|---|---|
| **Test** | Sección 1 | Solo al publicar un release. Los releases v0.1.0 a v0.4.0 se midieron con todo el split (6,237 películas, con las de los equipos). El repo principal ya evaluaba solo con películas base (6,117); desde la tarea 4 (commit `e049bff`) el repo del clasificador también |
| **Validación** | Ronda 1 | Los umbrales se calibraban y se medían con las mismas películas de val: los números salen un poco inflados |
| **Validación sin trampa** | Rondas 2, 3 y 4 | Los umbrales se calibran con unas películas y se miden con otras (val en mitades por franquicia, varias particiones). Con ella decidimos cada release desde v0.3.0 |

**Nuestra regla para publicar:** el F1 macro no puede bajar y el promedio de los cuatro débiles (Misterio,
Historia, Fantasía y Crimen) tiene que subir. Si ningún intento lo cumple, no publicamos.

---

## 4. Bitácora completa de intentos

En "¿Entró?", ✅ significa que llegó al modelo publicado y ❌ que lo descartamos. Δ es la diferencia contra la
referencia de esa misma tabla. Todas las filas están en [`01_base_vs_cada_intento.csv`](https://github.com/AndreaHortaHernandez/poster2movie/blob/equipo1-migracion/resultados_equipo1/01_base_vs_cada_intento.csv).

### Ronda 1 · Las siete ideas (validación)

**Referencia:** la base en val. Las ideas 1 a 5 usan CLIP B/32; la 7a, el ensamble, el apilamiento y el cierre
usan CLIP L/14.

| Intento | Experimento | F1 macro (Δ) | Prom. débiles (Δ) | ¿Entró? | Qué pasó |
|---|---|---|---|---|---|
| Base | `base` | 0.544 | 0.384 | — | Referencia de la ronda |
| 1 · Multi-recorte: 3 recortes (arriba, centro, abajo) | `A1_3recortes` | 0.563 (+0.019) | 0.391 (+0.008) | ❌ | Ayudó en B/32; en L/14 quedó por debajo del cierre |
| 1 · Multi-recorte: rellenar a cuadrado | `A1_relleno` | 0.534 (-0.010) | 0.356 (-0.027) | ❌ | Empeoró |
| 1 · Multi-recorte con L/14: 3 recortes | `A1_l14_3recortes` | 0.611 (+0.067) | 0.441 (+0.057) | ❌ | Por debajo del cierre, que usa el recorte del centro |
| 2 · OCR con EasyOCR (2,000 carteles) | `A2_ocr` | 0.521 (-0.023) | no comparable | ❌ | No comparable: solo 195 películas de val |
| 7a · Codificador CLIP ViT-L/14 | `A7_l14` | 0.605 (+0.061) | 0.429 (+0.045) | ✅ | El salto más grande del proyecto |
| 7a · Codificador SigLIP | `A7_siglip` | 0.560 (+0.016) | 0.379 (-0.005) | ❌ | Por debajo de L/14 |
| 3 · Cabeza MLP 512×256, GELU, LayerNorm, dropout 0.5 | `B3_512x256_gelu_d0.5_lr0.0003_wd0.001_ln` | 0.548 (+0.004) | 0.388 (+0.004) | ✅ | Sola, mejora del tamaño del ruido entre semillas |
| 4 · Focal Loss γ=1 | `B4_focal_g1` | 0.544 (±0.000) | 0.383 (-0.001) | ❌ | Con cabeza lineal no mejora los débiles |
| 4 · Focal Loss γ=2 | `B4_focal_g2` | 0.544 (±0.000) | 0.383 (-0.001) | ❌ | Con cabeza lineal no mejora los débiles |
| 4 · Focal Loss γ=3 | `B4_focal_g3` | 0.543 (-0.001) | 0.381 (-0.003) | ❌ | Con cabeza lineal no mejora los débiles |
| 4 · Focal Loss γ=2 sin pos_weight | `B4_focal_g2_sinpw` | 0.549 (+0.005) | 0.384 (±0.000) | ✅ | La variante que entró, junto con el MLP |
| 5 · Zero-shot, cabeza lineal | `B5_zeroshot` | 0.544 (±0.000) | 0.384 (±0.000) | ❌ | Sin cambio: las pistas son lineales en la imagen |
| 5 · Zero-shot, cabeza MLP | `B5_zeroshot_mlp` | 0.535 (-0.009) | 0.363 (-0.021) | ❌ | Sobreajustó |
| 3+4 · MLP + Focal Loss | `B_combinado` | 0.555 (+0.011) | 0.394 (+0.010) | ✅ | La mejor combinación con B/32 |
| 3+4 · MLP + Focal Loss sin pos_weight (semilla 1) | `B_combinado_sinpw_s1` | 0.554 (+0.010) | 0.399 (+0.016) | ✅ | La receta que se llevó a L/14 |
| 7b · Ensamble de los dos mejores modelos | `C7_top2` | 0.614 (+0.070) | 0.434 (+0.050) | ❌ | Empató en F1 macro, no superó en débiles |
| 6 · Apilamiento sobre el mejor modelo | `C6_mejor` | 0.614 (+0.070) | 0.447 (+0.063) | ❌ | Empató en F1 macro, no superó en débiles |
| 6 · Apilamiento sobre todos los codificadores | `C6_todos` | 0.609 (+0.065) | 0.435 (+0.051) | ❌ | Por debajo del mejor modelo solo |
| **Cierre · L/14 + MLP + Focal Loss** | `B_l14_combinado_sinpw` | 0.614 (+0.070) | 0.451 (+0.067) | ✅ | Publicado como v0.2.0 |

> **Sobre el ruido entre semillas:** la misma receta cambia de semilla a semilla. MLP + Focal Loss, por ejemplo,
> va de 0.548 a 0.555 en F1 macro entre 4 semillas ([`07_todas_las_corridas.csv`](https://github.com/AndreaHortaHernandez/poster2movie/blob/equipo1-migracion/resultados_equipo1/07_todas_las_corridas.csv)).
> Por eso una mejora de +0.004 no basta para decir que algo funciona.

### Ronda 2 · Descubrimos que los resultados de validación estaban inflados

Al publicar v0.2.0 vimos que Misterio caía de 0.383 en val a 0.306 en test, e Historia de 0.460 a 0.359. Hubo dos
causas, y corregimos cada una:

| Problema | Qué hicimos |
|---|---|
| Publicamos la semilla con mejor Misterio en val: la que tuvo suerte con esas películas | Promediamos 3 semillas del mismo modelo |
| Los umbrales se calibraban y se medían con las mismas películas (solo 233 de Historia) | Los calibramos con unas 5 veces más películas (train fuera de pliegue, 5 pliegues por franquicia) y creamos la medición sin trampa |

| Intento | Misterio | Historia | Fantasía | Crimen | Prom. débiles | Δ débiles | F1 macro | Δ F1 macro | ¿Entró? |
|---|---|---|---|---|---|---|---|---|---|
| v0.2.0 con su estrategia original de umbrales (val, ventana 1) | 0.374 | 0.442 | 0.473 | 0.466 | 0.439 | — | 0.604 | — | — |
| **Ensamble de 3 semillas + umbrales con train fuera de pliegue y val (ventana 5)** | 0.365 | 0.456 | 0.495 | 0.480 | 0.449 | +0.010 | 0.616 | +0.012 | ✅ |

### Ronda 3 · Fase de géneros débiles (validación sin trampa)

**Referencia:** v0.3.0. El script de release eligió al ganador de forma automática con la regla de la sección 3.

| Intento | Misterio | Historia | Fantasía | Crimen | Prom. débiles | Δ débiles | F1 macro | Δ F1 macro | ¿Entró? |
|---|---|---|---|---|---|---|---|---|---|
| v0.3.0 (referencia) | 0.365 | 0.456 | 0.495 | 0.480 | 0.449 | — | 0.616 | — | — |
| **D3 · Paro temprano por AP de débiles** | 0.368 | 0.478 | 0.484 | 0.492 | 0.456 | +0.007 | 0.618 | +0.002 | ✅ |
| D3 · Paro temprano por mAP | 0.364 | 0.469 | 0.487 | 0.488 | 0.452 | +0.003 | 0.619 | +0.002 | ❌ |
| D4 · Destilación con sinopsis (alumno) | 0.366 | 0.482 | 0.473 | 0.477 | 0.450 | +0.001 | 0.618 | +0.002 | ❌ |
| D4 · Destilación con paro por mAP | 0.354 | 0.477 | 0.476 | 0.481 | 0.447 | -0.002 | 0.618 | +0.002 | ❌ |
| D2 · Especialistas con negativos difíciles | 0.359 | 0.460 | 0.484 | 0.492 | 0.449 | ±0.000 | 0.616 | ±0.000 | ❌ |

### Ronda 4 · Después de v0.4.0 (validación sin trampa)

**Referencia:** v0.4.0. Ningún intento la superó, así que no publicamos otra versión.

| Intento | Misterio | Historia | Fantasía | Crimen | Prom. débiles | Δ débiles | F1 macro | Δ F1 macro | ¿Entró? |
|---|---|---|---|---|---|---|---|---|---|
| v0.4.0 (referencia) | 0.368 | 0.478 | 0.484 | 0.492 | 0.456 | — | 0.618 | — | — |
| 1e · Ensamble de criterios (semillas de v0.3.0 + v0.4.0) | 0.357 | 0.466 | 0.492 | 0.484 | 0.450 | -0.006 | 0.617 | -0.001 | ❌ |
| 1d · Pérdida ASL (γ− 4, clip 0.05) | 0.357 | 0.470 | 0.496 | 0.485 | 0.452 | -0.004 | 0.618 | ±0.000 | ❌ |
| 1d · Pérdida ASL (γ− 2, clip 0.10) | 0.367 | 0.465 | 0.496 | 0.479 | 0.452 | -0.004 | 0.619 | +0.001 | ❌ |

El apilamiento no tiene predicciones fuera de pliegue honestas, así que lo medimos con umbrales de una sola mitad
de val. En esa misma tabla, v0.4.0 se vuelve a medir para compararlo justo:

| Intento | Misterio | Historia | Fantasía | Crimen | Prom. débiles | Δ débiles | F1 macro | Δ F1 macro | ¿Entró? |
|---|---|---|---|---|---|---|---|---|---|
| v0.4.0 (referencia, umbrales solo de val) | 0.359 | 0.475 | 0.481 | 0.485 | 0.450 | — | 0.614 | — | — |
| 1c · Apilamiento que no toca val (etapa 2 lineal) | 0.359 | 0.466 | 0.457 | 0.484 | 0.442 | -0.008 | 0.610 | -0.004 | ❌ |
| 1c · Apilamiento que no toca val (etapa 2 MLP) | 0.356 | 0.461 | 0.456 | 0.482 | 0.439 | -0.011 | 0.608 | -0.006 | ❌ |

**Piloto de OCR:** en 2,000 carteles de train y val comparamos "solo imagen" contra "imagen + texto del cartel"
(codificador de texto de CLIP L/14, validación cruzada por franquicia). Este piloto mide AP, no F1. El AP de los
débiles cambió **-0.016**, ninguno de los cuatro subió y solo 34 % de los carteles trae texto además del título
(en la mediana, una palabra). Por eso no corrimos el OCR completo.

### ¿La mejora de v0.4.0 es real?

Con bootstrap pareado por franquicia (2,000 remuestreos) calculamos el intervalo de 95 % de cada diferencia contra
v0.4.0 ([`03_intervalos_bootstrap.csv`](https://github.com/AndreaHortaHernandez/poster2movie/blob/equipo1-migracion/resultados_equipo1/03_intervalos_bootstrap.csv)):

| Intento | Δ débiles (intento − v0.4.0) | IC 95 % de la diferencia | Prob. de ser mejor que v0.4.0 | ¿Cruza el cero? |
|---|---|---|---|---|
| ASL (γ− 4, clip 0.05) | -0.004 | [-0.013, +0.006] | 24% | Sí |
| ASL (γ− 2, clip 0.10) | -0.004 | [-0.012, +0.004] | 18% | Sí |
| v0.3.0 | -0.006 | [-0.017, +0.005] | 14% | Sí |
| Paro por mAP | -0.004 | [-0.011, +0.004] | 17% | Sí |
| Ensamble de criterios | -0.006 | [-0.013, +0.002] | 9% | Sí |

Δ es el intento menos v0.4.0: un número negativo quiere decir que v0.4.0 fue mejor. Todos los intervalos cruzan el
cero. Por ejemplo, v0.3.0 queda 0.006 por debajo de v0.4.0, con intervalo [-0.017, +0.005]. En test, v0.4.0 sí sube +0.010 los débiles contra v0.3.0, pero en
validación esa mejora no se distingue del ruido. **Lo reportamos tal cual: v0.4.0 cumple la regla de publicación,
pero su ventaja sobre v0.3.0 es pequeña.**

---

## 5. Lo que aprendimos de lo que no funcionó

1. **Un mejor codificador vale más que cualquier truco.** Pasar de CLIP B/32 a L/14 dio +0.061 de F1 macro en val;
   ninguna idea con B/32 se le acercó (la mejor, multi-recorte, dio +0.019).
2. **Focal Loss sola no sirve con una capa lineal.** Con γ = 1, 2 o 3 los débiles no se movieron. Con tan poca
   capacidad no hay nada que enfocar; solo aportó junto con el MLP.
3. **Las pistas zero-shot no agregan información.** Las 17 similitudes con frases como "poster of a mystery film"
   son una función lineal del mismo vector de la imagen. La cabeza lineal ya podía calcularlas, y con MLP solo
   sirvieron para sobreajustar.
4. **Ensamblar y apilar no ayudó a los débiles.** Empataron en F1 macro, y ante un empate preferimos el modelo más
   simple. El apilamiento que no toca val empeoró.
5. **Elegir "la mejor semilla" es hacerse trampa.** Gana la que tuvo suerte con las películas de val. Promediar
   semillas y calibrar con más películas fue lo que hizo que val se pareciera a test.
6. **Los especialistas no separaron Misterio de Thriller.** Darle más peso a esas confusiones no sirve si el cartel
   no trae la información para distinguirlas.
7. **La sinopsis sí sabe, pero el cartel no lo puede heredar.** En la destilación, el maestro (cartel + sinopsis)
   era mejor, pero el alumno que solo ve el cartel no aprendió esa diferencia.
8. **Las etiquetas faltantes no eran el problema.** La pérdida ASL, pensada para eso, subió Fantasía pero bajó los
   otros tres débiles.
9. **El texto del cartel casi nunca dice nada nuevo.** Casi todos los carteles tienen el título, pero solo un tercio
   trae algo más, y agregarlo bajó el AP de los débiles.

---

## 6. ¿Hasta dónde se puede llegar con el cartel?

Para saber si valía la pena seguir, medimos qué tan bien acierta **una persona viendo solo el cartel**. Tres
personas etiquetamos 224 carteles de test (unos 40 de cada género débil); usamos los 205 que nadie reconoció, y el
modelo contestó los mismos. Como son carteles de test, este resultado solo sirve para el reporte, no para elegir
modelos.

| Quién | Prom. débiles | Δ contra la mayoría | F1 macro | Δ contra la mayoría |
|---|---|---|---|---|
| Persona 1 · Quecholac Flores Miguel Ángel (Quecho) | 0.493 | -0.015 | 0.379 | -0.072 |
| Persona 2 · RodriguezGuarnerosHectorDaniel | 0.411 | -0.097 | 0.469 | +0.018 |
| Persona 3 · el_maik | 0.401 | -0.106 | 0.388 | -0.063 |
| Consenso de las 3 personas (3 de 3) | 0.148 | -0.359 | 0.282 | -0.169 |
| Mayoría de 3 personas (2 de 3) | 0.508 | — | 0.451 | — |
| **Nuestro modelo v0.4.0 (solo cartel)** | 0.548 | +0.041 | 0.567 | +0.116 |
| Alumno de destilación (solo cartel) | 0.557 | +0.050 | 0.572 | +0.121 |
| Maestro de destilación (cartel + sinopsis) | 0.629 | +0.121 | 0.648 | +0.197 |

**Qué tan de acuerdo estamos las personas** (kappa de Cohen entre cada par; 0 es azar y 1 es acuerdo total):

| Género débil | Kappa entre personas (mín – máx) | F1 mayoría humana | F1 v0.4.0 | F1 maestro (cartel + sinopsis) |
|---|---|---|---|---|
| Crimen | 0.25 – 0.51 | 0.579 | 0.650 | 0.762 |
| Fantasía | 0.14 – 0.26 | 0.520 | 0.435 | 0.500 |
| Historia | 0.15 – 0.34 | 0.453 | 0.576 | 0.732 |
| Misterio | 0.07 – 0.11 | 0.479 | 0.533 | 0.522 |

- **El modelo ya supera a las personas:** 0.548 contra 0.508 en débiles y 0.567 contra 0.451 en F1
  macro.
- **La excepción es Fantasía:** ahí la mayoría humana (0.520) le gana al modelo (0.435).
- **Los débiles son ambiguos incluso para nosotros.** En Misterio el acuerdo es casi el del azar.
- **Lo que falta es texto.** Con la sinopsis, el maestro llega a 0.629 en débiles (+0.081 sobre v0.4.0).

**Conclusión:** con solo el cartel ya estamos arriba del techo humano que medimos. Los géneros débiles solo
mejorarían de verdad si el módulo recibiera la sinopsis, y eso cambiaría la interfaz de `Clasificador.predecir`,
que solo recibe el cartel. Detalle por género en [`04_techo_humano_por_genero.csv`](https://github.com/AndreaHortaHernandez/poster2movie/blob/equipo1-migracion/resultados_equipo1/04_techo_humano_por_genero.csv).

---

## 7. Integración en el repo principal

Estado al 4 de diciembre de 2026 ([`05_estado_de_las_tareas.csv`](https://github.com/AndreaHortaHernandez/poster2movie/blob/equipo1-migracion/resultados_equipo1/05_estado_de_las_tareas.csv)):

| # | Responsable | Qué es | Estado | Evidencia |
|---|---|---|---|---|
| 1 | Ruiz Estrella Gabriel | El repo principal carga el modelo nuevo: codificador CLIP L/14 y cabeza con GELU y LayerNorm | ✅ Hecha | Commit f6ba527 en equipo1-migracion (4 dic 2026), con los cambios que entregó. Probado: v0.4.0 carga y da las mismas probabilidades que el repo del clasificador |
| 2 | Ramos Sanchez Jared | La demo usa v0.4.0 en lugar de v0.1.0 | ✅ Hecha | Commit 54a259a en equipo1-migracion (3 dic 2026). El sha256 coincide con el .pt del release v0.4.0 |
| 3 | De la Guerra Gonzalez Diego Alejandro | Comprobar en Colab: medir (≈ 0.613) y correr la demo completa | ✅ Hecha | Base medido: F1 macro 0.537. v0.4.0 medido: F1 macro 0.612 en 6,117 películas base (0.613 en el repo del clasificador, con 6,237). Demo completa (géneros, sinopsis y cartel nuevo): primero con el modelo base, antes de la tarea 1, y de nuevo con v0.4.0 después de ella |
| 4 | Valadez Chavarria Bruno Antonio | El test del repo del clasificador usa solo películas base (fuente == 'base') | ✅ Hecha | Commit e049bff en el repo del clasificador (4 dic 2026). Las 170 pruebas del repo pasan, incluidas sus 4 nuevas |
| 5 | Mendez Rosales Miguel Angel | Abrir el Pull Request de equipo1-migracion a main, con estos resultados como evidencia | ✅ Hecha | El Pull Request se abrió después de subir este reporte y sus archivos CSV a equipo1-migracion |
| 6 | Quecholac Flores Miguel Ángel | Reporte con la tabla de la base contra cada intento, incluidos los que no funcionaron | ✅ Hecha | Este reporte y sus 8 archivos CSV (índice + 7 tablas) |


### Lo que ya comprobamos en Colab (tarea 3)

| Prueba | Resultado | ¿Bien? |
|---|---|---|
| Medir el base en el repo principal | F1 macro **0.537** (6,237 películas, sin el filtro de películas base) | ✅ Igual que en el repo del clasificador |
| Correr la demo completa | Géneros, sinopsis y cartel nuevo | ✅ Corre de principio a fin |
| La demo usa v0.4.0 | Antes de la tarea 1 usó el **modelo base**; después de la tarea 1 se volvió a correr con **v0.4.0** | ✅ Corre completa con v0.4.0 |
| Medir v0.4.0 en el repo principal | F1 macro **0.612** (6,117 películas base) | ✅ Coincide con el 0.613 del repo del clasificador; la diferencia son las 120 películas de los equipos que aquí no entran |

**¿Cómo supimos que la primera corrida de la demo usó el base?** Con el cartel de *The Avengers* eligió Acción, Aventura y Ciencia
ficción, y dejó fuera Fantasía con 76 %. El umbral de Fantasía es 0.83 en el base y 0.40 en v0.4.0: con v0.4.0,
Fantasía sí se habría elegido. Después de la tarea 1 la demo se volvió a correr y ya usa v0.4.0. Detalle de la primera corrida en [`06_prueba_de_la_demo.csv`](https://github.com/AndreaHortaHernandez/poster2movie/blob/equipo1-migracion/resultados_equipo1/06_prueba_de_la_demo.csv).

### Lo que falta para cerrar

- [x] **Tarea 1:** `"clip_l14": "openai/clip-vit-large-patch14"` en `CODIFICADORES` (`p2m/codificadores.py`)
  y `construir_cabeza` lee `activacion` y `layernorm` del `.pt` y arma cada capa oculta como
  Linear → LayerNorm → GELU → Dropout, igual que `clasificador/cabezas.py` (commit f6ba527).
- [x] **Tarea 3:** volver a correr la medición de v0.4.0 y la demo, y llenar esta tabla:

| Medido en el repo principal (Colab, T4) | F1 macro | Prom. débiles | Modelo de la demo |
|---|---|---|---|
| Base | 0.537 | 0.348 | — |
| v0.4.0 | 0.612 | 0.423 | v0.4.0 |

El base se midió con 6,237 películas (una versión del repo sin el filtro de películas base) y v0.4.0 con 6,117
(solo películas base). Para compararlos en el mismo test, el base se puede volver a medir con la rama actual.

- [x] **Tarea 5:** Pull Request de `equipo1-migracion` a `main` con estos resultados como evidencia. Se abrió
  después de subir este reporte y sus archivos CSV.

---

## 8. Cómo reproducirlo

```bash
# En el repo principal, rama equipo1-migracion, Colab con GPU T4
python -m p2m.evaluar_clasificador --nombre equipo1_base                     # base: 0.537
python -m p2m.evaluar_clasificador --modelo <ruta del .pt v0.4.0> --nombre equipo1_v040
python -m p2m.demo                                                          # la demo, con el release fijado
```

| Qué buscan | Dónde está (repo del clasificador) |
|---|---|
| La receta de cada intento | `experimentos/*.yaml` |
| Las métricas de cada intento | `resultados/<experimento>/` |
| Tablas sin trampa e intervalos | `resultados/comparacion_sin_trampa.csv`, `P_comparacion*.csv`, `E_comparacion*.csv` |
| Piloto de OCR y techo humano | `resultados/ocr_piloto/`, `resultados/techo_humano_v1/` |
| Por qué se hizo cada cambio | `CHANGELOG.md` |
| Los notebooks de cada idea (Colab y Kaggle) | `notebooks/` |


---

<sub>Reporte elaborado por **Quecholac Flores Miguel Ángel** para el Equipo 1 de Poster2Movie. Todos los números
salen de los archivos de métricas del repo del clasificador y de la comprobación en Colab de la tarea 3.</sub>
