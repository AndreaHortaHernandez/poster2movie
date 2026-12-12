# Poster2Movie · Reporte final del proyecto

> Rol A (Datos y reporte), Equipo 3. Junta lo que hizo cada equipo contra el sistema base.
> Fuentes: `RESULTADOS_*.md` de las ramas `equipo1-migracion`, `equipo2-cartel` y `equipo4-resena`, y
> el dataset de la rama `equipo3-datos`. Las tablas de cada equipo se copian tal cual; el detalle de
> cada intento está en su archivo de resultados.

## 1. Resumen

| Módulo | Equipo | Métrica principal | Base | Final | Cambio |
|---|---|---|---|---|---|
| B. Clasificador (cartel → géneros) | 1 | F1 macro, test (6,237) | 0.537 | **0.613** | +0.075 |
| C. Reseña (cartel → sinopsis) | 4 | BERTScore, test (200) | 0.102 | **0.163** | +0.061 (+60 %) |
| D. Cartel (géneros + sinopsis → cartel) | 2 | F1 de género, test (500) | 0.506 | **0.576** | +0.071 [IC95 +0.046, +0.095] |
| A. Datos | 3 | Películas aportadas por los equipos | 3,145 | **6,062** | +2,917 |

Los tres módulos mejoran su métrica principal sin cambiar la interfaz que usa la demo
(`Clasificador.predecir`, `Resenador.generar`, `Cartelista.generar`).

## 2. Clasificador (Equipo 1)

**Modelo final (v0.4.0):** CLIP ViT-L/14 congelado + MLP 768→512→256→17 (LayerNorm, GELU, dropout 0.5),
Focal Loss, paro temprano por AP de los géneros débiles, ensamble de 3 semillas y umbrales calibrados
fuera de pliegue.

| Versión | Qué se agregó | Misterio | Historia | Fantasía | Crimen | Prom. débiles | F1 macro | F1 micro | mAP |
|---|---|---|---|---|---|---|---|---|---|
| v0.1.0 | Base: CLIP B/32 + capa lineal | 0.270 | 0.333 | 0.363 | 0.428 | 0.348 | 0.537 | 0.598 | 0.532 |
| v0.2.0 | CLIP L/14 + MLP + Focal Loss | 0.306 | 0.359 | 0.465 | 0.499 | 0.407 | 0.598 | 0.646 | 0.617 |
| v0.3.0 | + ensamble de 3 semillas | 0.313 | 0.388 | 0.453 | 0.504 | 0.415 | 0.608 | 0.653 | 0.630 |
| **v0.4.0** | + paro temprano por AP de débiles | 0.322 | 0.412 | 0.446 | 0.519 | **0.425** | **0.613** | 0.657 | 0.636 |

- Los 17 géneros mejoran; los que más, Documental (+0.148), Guerra (+0.120) y Western (+0.116).
- 31 intentos registrados, 8 forman parte del modelo final; los demás están documentados con el
  porqué de su fallo.
- Viendo solo el cartel, el modelo supera a la mayoría de 3 personas en los géneros débiles
  (0.548 contra 0.508): lo que falta para seguir subiendo es texto, no un mejor modelo de imagen.

## 3. Reseña (Equipo 4)

**Modelo final:** Qwen3-VL-2B-Instruct con dos rondas de LoRA fusionadas
([`GadiGG/poster2movie-resena-equipo4-v2`](https://huggingface.co/GadiGG/poster2movie-resena-equipo4-v2)),
decodificación con `no_repeat_ngram_size=3` y MBR de 8 muestras.

| Versión | ROUGE-L | BERTScore | Palabras generada / real |
|---|---|---|---|
| Base (zero-shot) | 0.140 | 0.102 | 66 / 58 |
| Prompt mejorado (zero-shot) | 0.134 | 0.106 | 47 / 58 |
| LoRA ronda 1 (greedy) | 0.145 | 0.154 | 30 / 58 |
| **Final: ronda 2 + no-repetir + MBR** | **0.151** | **0.163** | **38 / 58** |

- Intentos que no funcionaron: forzar `min_new_tokens` (repetía frases), dos pasadas borrador+expandir
  y beam search (inventaban trama), ronda 2 sola (bucles de repetición).
- MBR elige la candidata de consenso con BERTScore, así que puede inflar un poco esa métrica; que
  ROUGE-L también suba indica que la mejora es real.

## 4. Cartel (Equipo 2)

**Modelo final:** SDXL-Turbo (2 pasos, 512×768) con estilos visuales por género, filtro de anatomía
(MediaPipe, primera semilla sin defectos de hasta 6) y segunda pasada img2img a 768×1152 con salvaguarda.

| Medida (500 películas de test) | Base (SD-Turbo) | Final | Final − base, IC95 % |
|---|---|---|---|
| CLIPScore | 27.415 | 26.885 | −0.531 [−0.796, −0.267] |
| F1 de género (juez fijo) | 0.506 | **0.576** | **+0.071 [+0.046, +0.095]** |
| Segundos por cartel (T4) | 0.61 | 7.08 | — |
| Memoria pico de GPU | 3.57 GB | 9.95 GB | — |

- En F1 de género el cartel generado **empata con los carteles reales** (0.576 contra 0.576).
- Baja el CLIPScore a propósito: elegir por CLIPScore favorecía carteles recargados con caras y
  cuerpos repetidos. La versión v1 (mejor de 4 por CLIPScore) tenía 27.685 y se descartó.
- Carteles con defectos de anatomía detectados: 19.4 % sin filtro → 3.6 % en la versión final.

## 5. Dataset (Equipo 3)

### 5.1 Qué se hizo

1. **Acomodo de lo ya subido.** El `metadata.csv` de equipo3 tenía 4,412 películas de todos los géneros:
   se dejaron en equipo3 solo las de sus géneros, se quitaron 2,549 repetidas y 659 nuevas se movieron a
   la carpeta del equipo de su primer género (184 → equipo1, 40 → equipo2, 435 → equipo4).
2. **Películas específicas.** De los ~120 títulos revisados, faltaban 11. Quedaron 10 en el dataset
   (*Grave of the Fireflies*, *Blue Lock: Episode Nagi*, *Mononoke: Phantom in the Rain*, *The Fantastic
   4: First Steps*, *Pedro Páramo*, *Sujo*, *La Cocina*, *Harbin*, *Stree 2* y *Laapataa Ladies*, que en
   TMDB se llama *Lost Ladies*). Falta *The Conjuring: Last Rites* (ver 5.4).
3. **Películas nuevas por categoría** (con `scripts/descargar_tmdb.py`):

| Categoría | Meta | Entraron | Por equipo (1 / 2 / 3 / 4) |
|---|---|---|---|
| Acomodo de la Parte 1 (nuevas de equipo3) | — | 861 | 184 / 34 / 208 / 435 |
| Películas específicas | 11 | 7 | 1 / 2 / 1 / 3 |
| Anime | 250 | 250 | 0 / 250 / 0 / 0 |
| Cine japonés de otros géneros | 100 | 100 | 40 / 0 / 30 / 30 |
| Estrenos 2024–2026 | 600 | 600 | 150 / 150 / 150 / 150 |
| Coreano, indio, chino, mexicano/latino | 600 | 600 | 150 / 150 / 150 / 150 |
| Géneros débiles (Misterio, Historia, Fantasía, Crimen) | 400 | 400 | 100 / 100 / 100 / 100 |
| Muy votadas que faltaban | 100 | 100 | 25 / 25 / 25 / 25 |
| **Total agregado en la rama** | ~2,050 | **2,918** | |

`scripts/validar.py` da OK en los 4 equipos.

### 5.2 Películas aportadas por los equipos

| Equipo | Películas | Año (mediana) | Desde 2023 | Palabras de sinopsis (media) | Con franquicia | Idiomas principales |
|---|---|---|---|---|---|---|
| equipo1 | 1,345 | 2021 | 46 % | 47.2 | 22 % | en 744, es 82, zh 78, ja 77, ko 64, hi 63 |
| equipo2 | 1,461 | 2024 | 67 % | 50.5 | 24 % | en 556, ja 315, fr 96, es 77, zh 67, hi 56 |
| equipo3 | 1,663 | 2022 | 49 % | 45.4 | 12 % | en 975, es 125, fr 78, ko 70, hi 61, it 60 |
| equipo4 | 1,593 | 2024 | 64 % | 45.6 | 6 % | en 628, es 245, fr 116, zh 84, ja 83, ko 65 |

El dataset base casi no tiene películas desde 2023; ahora hay 3,071 de 2024–2026 aportadas por los equipos,
y cerca de la mitad (52 %) de las películas de los equipos no son en inglés.

### 5.3 Balance de géneros (etiquetas en las películas de los equipos)

| Género | Antes (main) | Después | | Género | Antes (main) | Después |
|---|---|---|---|---|---|---|
| Drama | 1,205 | 2,568 | | Mystery | 484 | 817 |
| Thriller | 806 | 1,564 | | Romance | 387 | 719 |
| Comedy | 637 | 1,325 | | Adventure | 433 | 688 |
| Action | 452 | 1,196 | | Science Fiction | 448 | 677 |
| Crime | 456 | 946 | | Fantasy | 352 | 673 |
| Horror | 447 | 939 | | Animation | 216 | 568 |
| Family | 345 | 483 | | History | 261 | 459 |
| War | 262 | 335 | | Western | 210 | 240 |
| Documentary | 146 | 231 | | | | |

Los cuatro géneros débiles del clasificador crecen: Misterio +69 %, Historia +76 %, Fantasía +91 %,
Crimen +107 %. Gráfica por equipo: `generos_por_equipo.png`.

![Géneros por equipo](generos_por_equipo.png)

### 5.4 Pendiente

- *The Conjuring: Last Rites* (TMDB 1038392): falta bajarla. Con la API key de TMDB:
  `python scripts/descargar_tmdb.py --ids 1038392` (la opción `--ids` se agregó para esto; manda la
  película a la carpeta del equipo de su primer género).
- Volver a correr `00_construir_dataset` en Colab con la rama ya integrada a main (las películas que ya
  estaban conservan su split).

## 6. Conclusiones

- **El cuello de botella de todo el sistema es el cartel como única entrada.** El clasificador ya le gana
  a personas viendo solo el cartel, y la reseña mejora sobre todo cuando el modelo reconoce el título.
- **Las métricas automáticas no siempre miden lo que importa.** El equipo 2 bajó el CLIPScore a propósito
  porque premiaba carteles defectuosos; el equipo 4 advierte que MBR puede inflar el BERTScore.
- **Comparabilidad.** Todos midieron con el split de test fijo, la muestra fija (solo películas base) y el
  clasificador base como juez del cartel, así que las mejoras se pueden comparar con la base.
