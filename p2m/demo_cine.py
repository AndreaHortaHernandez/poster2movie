"""
Demo de Poster2Movie con tema de cine: taquilla, sala de proyección, marquesina y créditos.

    python -m p2m.demo_cine                    # en Colab imprime un link público (gradio.live)
    P2M_DEMO_SIMULADA=1 python -m p2m.demo_cine  # sin modelos ni GPU: solo para ver la interfaz
    P2M_SIN_HIRES=1 python -m p2m.demo_cine      # fuerza el cartel sin segunda pasada
    P2M_SIN_HIRES=0 python -m p2m.demo_cine      # fuerza la segunda pasada aunque la GPU sea chica

Hecha para presentar: no debe tronar. Por eso, a diferencia de `p2m/demo.py`:
  * La segunda pasada del cartel (768x1152, se nota mucho en caras y detalle) se prende sola si la
    GPU tiene 20 GB o más (Colab Pro: L4 o A100). En una T4 (15 GB) viene apagada porque con los tres
    modelos finales no cabe bien; el cartel sale a 512x768.
  * Si un paso se queda sin memoria, libera y lo reintenta en modo ligero (reseña sin MBR); si aun así
    falla, muestra lo que sí salió con un aviso, en vez de un error.

Usa los tres módulos tal cual (`Clasificador.predecir`, `Resenador.generar`, `Cartelista.generar`),
igual que `p2m/demo.py`: si un equipo mejora su módulo, esta demo lo usa sin cambios. Si el
`Cartelista` acepta `titulo` (versión del equipo 2), aparece la opción de escribir el título.
"""

import html
import inspect
import os
import random
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _gpu_grande(minimo_gb=20):
    try:
        import torch

        return torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= minimo_gb * 1e9
    except Exception:
        return False


# Segunda pasada: sola en GPUs de 20 GB o más; P2M_SIN_HIRES=0/1 lo decide a mano (ver arriba).
os.environ.setdefault("P2M_SIN_HIRES", "0" if _gpu_grande() else "1")

import gradio as gr
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from p2m.config import GENEROS_ES

SIMULADA = os.environ.get("P2M_DEMO_SIMULADA") == "1"
RAIZ = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- modelos
if SIMULADA:
    print("Modo simulado: no se cargan modelos (las salidas son de ejemplo).")
    clasificador = resenador = cartelista = None
    ACEPTA_TITULO = True
else:
    import torch

    from p2m.cartel import Cartelista
    from p2m.clasificador import Clasificador
    from p2m.resena import Resenador

    import torch

    _gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sin GPU"
    print(f"GPU: {_gpu}. Segunda pasada del cartel: "
          f"{'NO (512x768)' if os.environ['P2M_SIN_HIRES'] == '1' else 'SÍ (768x1152)'}")
    print("Cargando los tres modelos (la primera vez se descargan, ~8 GB)...")
    clasificador = Clasificador()
    resenador = Resenador()
    cartelista = Cartelista()
    ACEPTA_TITULO = "titulo" in inspect.signature(cartelista.generar).parameters
    # Filtro de anatomía del equipo 2, si está en esta versión del repo.
    if os.environ.get("P2M_SIN_FILTRO") != "1":
        try:
            import mediapipe  # noqa: F401
            from p2m import mejor_de_n

            mejor_de_n.activar(n=6, anatomia=True, max_caras=2, usar_clip=False,
                               hires=os.environ.get("P2M_SIN_HIRES") != "1")
        except Exception as error:
            print(f"AVISO: filtro de anatomía desactivado ({type(error).__name__}). Sigue sin él.")


def _simular(cartel, semilla):
    rnd = random.Random(int(semilla) + cartel.size[0] * 7 + cartel.size[1])
    generos = list(GENEROS_ES)
    probs = {g: round(rnd.random() ** 3, 3) for g in generos}
    elegidos = [g for g, p in sorted(probs.items(), key=lambda x: -x[1])[:2]]
    resena = ("When a forgotten reel is found in the basement of an old movie palace, a young "
              "projectionist discovers that every film it shows rewrites the lives of the audience. "
              "As the screenings grow stranger, she must decide whether to finish the story or burn it.")
    nuevo = ImageOps.posterize(cartel.filter(ImageFilter.GaussianBlur(2)), 3)
    nuevo = ImageEnhance.Color(nuevo).enhance(1.6).resize((512, 768))
    return elegidos, probs, resena, nuevo


# ---------------------------------------------------------------- piezas HTML
def html_generos(generos, probs):
    chips = "".join(f'<span class="chip">{html.escape(GENEROS_ES.get(g, g))}</span>' for g in generos)
    filas = []
    for g, p in sorted(probs.items(), key=lambda x: -x[1])[:6]:
        cls = "barra on" if g in generos else "barra"
        filas.append(
            f'<div class="fila"><span class="gnom">{html.escape(GENEROS_ES.get(g, g))}</span>'
            f'<div class="{cls}"><div style="width:{max(p, 0.02) * 100:.0f}%"></div></div>'
            f'<span class="gpct">{p * 100:.0f}%</span></div>')
    return (f'<div class="tarjeta"><div class="rotulo">GÉNERO EN CARTELERA</div>'
            f'<div class="chips">{chips or "<em>Sin género claro</em>"}</div>'
            f'<div class="rotulo chico">Probabilidad por género</div>{"".join(filas)}</div>')


def html_resena(resena):
    return (f'<div class="guion"><div class="rotulo">SINOPSIS · ESCENA 1</div>'
            f'<p>{html.escape(resena)}</p><div class="fin">— FADE OUT —</div></div>')


VACIO_GENEROS = ('<div class="tarjeta vacia"><div class="rotulo">GÉNERO EN CARTELERA</div>'
                 '<p>La función aún no empieza. Sube un cartel y compra tu boleto.</p></div>')
VACIO_RESENA = ('<div class="guion vacia"><div class="rotulo">SINOPSIS · ESCENA 1</div>'
                '<p>Aquí aparecerá la sinopsis que escriba el modelo.</p></div>')


def _liberar():
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _intentar(nombre, paso, ligero=None):
    """Corre un paso; si falla, libera memoria y lo reintenta (en modo ligero si hay). None si no sale."""
    for intento, funcion in enumerate([paso, ligero or paso]):
        try:
            return funcion()
        except Exception as error:  # en la presentación nada debe tumbar la demo
            print(f"[demo_cine] {nombre}, intento {intento + 1}: {type(error).__name__}: {error}")
            _liberar()
            if hasattr(cartelista, "_vae_en_tipo"):
                try:
                    cartelista._vae_en_tipo()
                except Exception:
                    pass
    return None


def _resena_sin_mbr(cartel, generos):
    mbr = getattr(resenador, "mbr", 0)
    resenador.mbr = 0  # solo la greedy: mucha menos memoria
    try:
        return resenador.generar(cartel, generos)
    finally:
        resenador.mbr = mbr


def proyectar(cartel, semilla, titulo=""):
    if cartel is None:
        raise gr.Error("Primero sube un cartel en la taquilla.")
    cartel = cartel.convert("RGB")
    semilla = int(semilla or 0)
    if SIMULADA:
        generos, probs, resena, nuevo = _simular(cartel, semilla)
        return html_generos(generos, probs), html_resena(resena), nuevo

    clasificacion = _intentar("clasificador", lambda: clasificador.predecir(cartel))
    if clasificacion is None:
        gr.Warning("No se pudo clasificar este cartel; sigue sin géneros.")
        generos, probs = [], {}
    else:
        generos, probs = clasificacion["generos"], clasificacion["probabilidades"]
    _liberar()

    resena = _intentar("reseña", lambda: resenador.generar(cartel, generos),
                       ligero=lambda: _resena_sin_mbr(cartel, generos))
    if resena is None:
        gr.Warning("No se pudo escribir la sinopsis de este cartel.")
    _liberar()

    extra = {"titulo": (titulo or "").strip() or None} if ACEPTA_TITULO else {}
    nuevo = _intentar("cartel", lambda: cartelista.generar(generos, resena or "A cinematic story.",
                                                          semilla=semilla, **extra))
    if nuevo is None:
        gr.Warning("No se pudo generar el cartel nuevo. Prueba otra función (otra semilla).")
    _liberar()
    return (html_generos(generos, probs),
            html_resena(resena) if resena else VACIO_RESENA, nuevo)


def otra_version(cartel, semilla, titulo=""):
    semilla = int(semilla or 0) + 1
    return (semilla, *proyectar(cartel, semilla, titulo))


# ---------------------------------------------------------------- contenido fijo
MARQUESINA = """
<div class="marquesina">
  <div class="focos"></div>
  <div class="ahora">AHORA EN CARTELERA</div>
  <h1>POSTER<span>2</span>MOVIE</h1>
  <div class="sub">Un cartel entra a la sala… y sale con género, sinopsis y un cartel nuevo.</div>
  <div class="focos"></div>
</div>
"""

PROGRAMA = """
<div class="programa">
  <div class="cuadro"><b>1 · Clasificador</b><span>CLIP ViT-L/14 + MLP</span><small>cartel → géneros</small></div>
  <div class="flecha">▶</div>
  <div class="cuadro"><b>2 · Reseña</b><span>Qwen3-VL-2B + LoRA</span><small>cartel → sinopsis</small></div>
  <div class="flecha">▶</div>
  <div class="cuadro"><b>3 · Cartel</b><span>SDXL-Turbo</span><small>géneros + sinopsis → cartel</small></div>
</div>
"""

TAQUILLA = """
<div class="boletos">
  <div class="boleto"><div class="mod">CLASIFICADOR · Equipo 1</div><div class="met">F1 macro</div>
    <div class="num">0.537 <i>→</i> <b>0.613</b></div><div class="delta">+0.075 · 6,237 películas de test</div></div>
  <div class="boleto"><div class="mod">RESEÑA · Equipo 4</div><div class="met">BERTScore</div>
    <div class="num">0.102 <i>→</i> <b>0.163</b></div><div class="delta">+60 % · 200 carteles de test</div></div>
  <div class="boleto"><div class="mod">CARTEL · Equipo 2</div><div class="met">F1 de género</div>
    <div class="num">0.506 <i>→</i> <b>0.576</b></div><div class="delta">empata con los carteles reales</div></div>
  <div class="boleto"><div class="mod">DATOS · Equipo 3</div><div class="met">Películas nuevas</div>
    <div class="num">3,145 <i>→</i> <b>6,062</b></div><div class="delta">anime, estrenos 2024-26, cine internacional</div></div>
</div>
"""

CREDITOS = """
<div class="creditos">
  <div class="rodillo">
    <p class="cargo">UNA PRODUCCIÓN DE</p><p class="nombre">Machine Learning · IPN</p>
    <p class="cargo">CLASIFICADOR DE GÉNEROS</p><p class="nombre">Equipo 1</p>
    <p class="cargo">DIRECCIÓN DE ARTE (CARTEL)</p><p class="nombre">Equipo 2</p>
    <p class="cargo">DATOS Y REPORTE</p><p class="nombre">Equipo 3</p>
    <p class="cargo">GUION (RESEÑA)</p><p class="nombre">Equipo 4</p>
    <p class="cargo">REPARTO</p><p class="nombre">~100,000 carteles de TMDB</p>
    <p class="cargo">EFECTOS VISUALES</p><p class="nombre">CLIP · Qwen3-VL · SDXL-Turbo</p>
    <p class="fin">FIN</p>
  </div>
</div>
"""

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Courier+Prime&family=Inter:wght@400;600&display=swap');
:root { --oro:#e8b64c; --oro2:#ffd36e; --rojo:#7a0f1c; --rojo2:#a3172a; --negro:#0b0a0c; --gris:#1a171c; }
body, .gradio-container { background:
    radial-gradient(ellipse at top, rgba(163,23,42,.35), transparent 60%),
    repeating-linear-gradient(90deg, #4a0912 0 18px, #5e0c17 18px 30px, #3c070e 30px 44px) !important;
  color:#f4ede0 !important; font-family:'Inter',sans-serif; }
.gradio-container { max-width:1200px !important; margin:auto; }
.gradio-container > .main, .contain { background:rgba(11,10,12,.92); border-radius:18px;
  box-shadow:0 0 60px rgba(0,0,0,.8), inset 0 0 0 1px rgba(232,182,76,.25); padding:18px !important; }
.marquesina { text-align:center; padding:14px 10px 8px; border:3px solid var(--oro); border-radius:14px;
  background:linear-gradient(#1b1015,#0b0a0c); box-shadow:0 0 30px rgba(232,182,76,.35); margin-bottom:6px; }
.marquesina h1 { font-family:'Bebas Neue',sans-serif; font-size:72px; letter-spacing:8px; margin:0; color:var(--oro2);
  text-shadow:0 0 10px rgba(255,211,110,.8), 0 0 30px rgba(232,182,76,.5); }
.marquesina h1 span { color:#ff4d5e; text-shadow:0 0 12px #ff4d5e; }
.marquesina .ahora { font-family:'Bebas Neue'; letter-spacing:6px; color:#ff4d5e; font-size:20px; }
.marquesina .sub { color:#d9cdb8; font-size:15px; margin-top:2px; }
.focos { height:14px; margin:6px 0; background:radial-gradient(circle, #fff6c8 0 3px, #e8b64c 4px, transparent 5px) 0 0/22px 14px repeat-x;
  animation:parpadeo 1.2s steps(2) infinite; }
@keyframes parpadeo { 50% { filter:brightness(.45); } }
.programa { display:flex; align-items:stretch; justify-content:center; gap:8px; margin:10px 0 4px; flex-wrap:wrap; }
.programa .cuadro { background:var(--gris); border:1px solid rgba(232,182,76,.4); border-radius:10px; padding:8px 14px;
  display:flex; flex-direction:column; min-width:180px; text-align:center; }
.programa b { font-family:'Bebas Neue'; letter-spacing:2px; font-size:20px; color:var(--oro2); }
.programa span { font-size:13px; } .programa small { color:#a89e8c; }
.programa .flecha { align-self:center; color:var(--oro); font-size:22px; }
.rotulo { font-family:'Bebas Neue'; letter-spacing:3px; color:var(--oro); font-size:20px; margin-bottom:6px; }
.rotulo.chico { font-size:15px; margin-top:12px; color:#c9a75b; }
.tarjeta, .guion { background:var(--gris); border-radius:12px; padding:14px 16px; border:1px solid rgba(232,182,76,.3); }
.vacia p { color:#8d8473; font-style:italic; }
.chips { display:flex; gap:8px; flex-wrap:wrap; }
.chip { background:linear-gradient(var(--rojo2),var(--rojo)); color:#fff; padding:6px 14px; border-radius:999px;
  font-family:'Bebas Neue'; letter-spacing:2px; font-size:20px; border:1px solid var(--oro); }
.fila { display:grid; grid-template-columns:120px 1fr 44px; align-items:center; gap:8px; margin:4px 0; font-size:14px; }
.barra { height:10px; background:#2b262e; border-radius:6px; overflow:hidden; }
.barra div { height:100%; background:#6b6270; border-radius:6px; }
.barra.on div { background:linear-gradient(90deg,var(--oro),var(--oro2)); box-shadow:0 0 8px var(--oro); }
.gpct { text-align:right; color:#c9bfae; }
.guion { font-family:'Courier Prime',monospace; background:#f3ecdc; color:#1d1a16; border:none;
  box-shadow:0 6px 20px rgba(0,0,0,.5); }
.guion .rotulo { color:var(--rojo) !important; } .guion p { font-size:16px; line-height:1.55; margin:0; color:#1d1a16 !important; }
.guion.vacia p { color:#7a6f5c !important; }
.guion .fin { text-align:right; margin-top:10px; font-weight:bold; color:#6b5f4c; }
.pantalla img { border:6px solid #111; outline:3px solid var(--oro); box-shadow:0 0 40px rgba(232,182,76,.4); }
.cinta { border-top:14px solid #111; border-bottom:14px solid #111; border-image:
  repeating-linear-gradient(90deg,#111 0 10px,#e9e3d3 10px 18px,#111 18px 28px) 14; padding:6px !important; }
button.primary, .boton-boleto { background:linear-gradient(var(--oro2),var(--oro)) !important; color:#2a1606 !important;
  font-family:'Bebas Neue' !important; letter-spacing:3px; font-size:22px !important; border:2px dashed #6b3d0a !important;
  border-radius:8px !important; }
button.secondary { font-family:'Bebas Neue' !important; letter-spacing:2px; font-size:18px !important; }
.boletos { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin-top:8px; }
.boleto { position:relative; background:linear-gradient(135deg,#f6e2a8,#e8b64c); color:#2a1606; border-radius:10px;
  padding:14px 18px; border-left:3px dashed #7a4a10; box-shadow:0 6px 18px rgba(0,0,0,.5); }
.boleto::before, .boleto::after { content:''; position:absolute; left:-12px; width:22px; height:22px; border-radius:50%;
  background:var(--negro); } .boleto::before { top:-11px; } .boleto::after { bottom:-11px; }
.boleto .mod { font-family:'Bebas Neue'; letter-spacing:2px; font-size:18px; color:var(--rojo); }
.boleto * { color:#2a1606 !important; } .boleto .mod { color:var(--rojo) !important; }
.boleto .met { font-size:13px; } .boleto .num { font-family:'Bebas Neue'; font-size:34px; }
.boleto .num i { font-style:normal; color:#7a4a10 !important; } .boleto .delta { font-size:13px; font-weight:600; }
.creditos { height:420px; overflow:hidden; background:#000; border-radius:12px; position:relative; }
.rodillo { position:absolute; width:100%; text-align:center; animation:subir 22s linear infinite; }
@keyframes subir { from { top:100%; } to { top:-130%; } }
.rodillo .cargo { color:#a89e8c; letter-spacing:4px; font-size:13px; margin:22px 0 2px; }
.rodillo .nombre { font-family:'Bebas Neue'; color:#f4ede0; font-size:30px; letter-spacing:3px; margin:0; }
.rodillo .fin { font-family:'Bebas Neue'; color:var(--oro2); font-size:60px; margin-top:60px; }
.aviso { text-align:center; color:#ff9aa5; font-size:13px; }
"""


# ---------------------------------------------------------------- interfaz
def ejemplos():
    """Algunos carteles del repo para probar con un clic (si están en esta copia)."""
    ids = {"equipo2": [12477, 1104844], "equipo1": [533535], "equipo3": [574475], "equipo4": [1064213, 1069387]}
    rutas = [RAIZ / "contribuciones" / eq / "posters" / f"{i}.jpg" for eq, lista in ids.items() for i in lista]
    return [str(r) for r in rutas if r.exists()]


def construir(**estilo):
    with gr.Blocks(title="Poster2Movie · Función de hoy", **estilo) as demo:
        gr.HTML(MARQUESINA)
        if SIMULADA:
            gr.HTML('<div class="aviso">Modo simulado: las salidas son de ejemplo, no del modelo.</div>')
        with gr.Tabs():
            with gr.Tab("🎬 Sala 1 · Proyección"):
                gr.HTML(PROGRAMA)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        gr.HTML('<div class="rotulo">🎟️ TAQUILLA</div>')
                        entrada = gr.Image(type="pil", label="Tu cartel", height=420, elem_classes="cinta")
                        if ACEPTA_TITULO:
                            titulo = gr.Textbox(label="Título para el cartel nuevo (opcional)",
                                                placeholder="Vacío = cartel sin texto")
                        else:
                            titulo = gr.Textbox(visible=False)
                        semilla = gr.Number(value=0, precision=0, label="Función (semilla del cartel nuevo)")
                        boton = gr.Button("🎟️  Comprar boleto y proyectar", variant="primary",
                                          elem_classes="boton-boleto")
                        ej = ejemplos()
                        if ej:
                            gr.Examples(ej, inputs=entrada, label="Cartelera de ejemplo")
                    with gr.Column(scale=4):
                        salida_generos = gr.HTML(VACIO_GENEROS)
                        salida_resena = gr.HTML(VACIO_RESENA)
                    with gr.Column(scale=4):
                        gr.HTML('<div class="rotulo">🎞️ ESTRENO: CARTEL NUEVO</div>')
                        nuevo = gr.Image(label="Cartel generado", height=520, elem_classes="pantalla",
                                         interactive=False)
                        otra = gr.Button("🔁  Otra función (otra versión)", variant="secondary")
                boton.click(proyectar, [entrada, semilla, titulo], [salida_generos, salida_resena, nuevo])
                otra.click(otra_version, [entrada, semilla, titulo],
                           [semilla, salida_generos, salida_resena, nuevo])
            with gr.Tab("🏆 Detrás de cámaras"):
                gr.HTML('<div class="rotulo">SISTEMA BASE → VERSIÓN FINAL (TEST)</div>' + TAQUILLA)
                gr.HTML('<div class="rotulo" style="margin-top:18px">CÓMO FUNCIONA</div>' + PROGRAMA)
                gr.Markdown(
                    "- **Clasificador:** CLIP congelado + MLP, ensamble de 3 semillas; mejora los 17 géneros.\n"
                    "- **Reseña:** Qwen3-VL afinado con LoRA en dos rondas; MBR elige la sinopsis de consenso.\n"
                    "- **Cartel:** SDXL-Turbo con estilos por género, filtro de anatomía y segunda pasada.\n"
                    "- **Datos:** +2,900 películas de los equipos: anime, estrenos 2024-2026, cine coreano, "
                    "indio, chino y mexicano, y más ejemplos de los géneros difíciles.")
            with gr.Tab("🎞️ Créditos"):
                gr.HTML(CREDITOS)
    return demo


def lanzar():
    estilo = {"css": CSS, "theme": gr.themes.Base(primary_hue="amber", neutral_hue="stone")}
    # Gradio 6 recibe css/tema en launch(); Gradio 4-5 en Blocks.
    if "css" in inspect.signature(gr.Blocks.launch).parameters:
        construir().launch(share=not SIMULADA, **estilo)
    else:
        construir(**estilo).launch(share=not SIMULADA)


if __name__ == "__main__":
    lanzar()
