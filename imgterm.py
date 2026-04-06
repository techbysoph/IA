#!/usr/bin/env python3
"""
imgterm.py — Image-to-Terminal renderer con soporte ASCII, binario,
             color ANSI, detección de bordes y mejoras heurísticas de IA.

Autor  : Generado con Claude (Anthropic)
Uso    : python imgterm.py imagen.jpg [opciones]
"""

import sys
import os
import math
import argparse
import shutil
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageOps

# ─────────────────────────────────────────────────────────────────────────────
# MAPAS DE CARACTERES
# De menor a mayor densidad visual (oscuro → claro)
# ─────────────────────────────────────────────────────────────────────────────

CHAR_MAPS = {
    # Estándar: 10 niveles, buen equilibrio
    "standard": " .:-=+*#%@",

    # Extendido: 70 caracteres, alta fidelidad
    "extended": (
        " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
    ),

    # Minimal: solo luz y sombra
    "minimal": " ░▒▓█",

    # Bloques Unicode (pseudo-subpíxel)
    "blocks": " ▏▎▍▌▋▊▉█",

    # Puntos Braille para simular mayor resolución
    "braille": " ⠁⠃⠇⠿⣿",

    # Binario: 0 representa claro, 1 oscuro
    "binary": "01",

    # Solo dígitos (efecto matriz)
    "matrix": "0123456789",

    # Denso manual
    "dense": " `.-':_,^=;><+!rc*/z?sLTv)J7(|Fi{C}fI31tlu[neoZ5Yxjya]2ESwqkP6h9d4VpOGbUAKXHm8RD#$Bg0MNWQ%&@",
}

# ─────────────────────────────────────────────────────────────────────────────
# DETECCIÓN DE ANCHO DE TERMINAL
# ─────────────────────────────────────────────────────────────────────────────

def get_terminal_size() -> tuple[int, int]:
    """Devuelve (columnas, filas) del terminal actual."""
    size = shutil.get_terminal_size(fallback=(120, 40))
    return size.columns, size.lines


# ─────────────────────────────────────────────────────────────────────────────
# CARGA Y PREPROCESAMIENTO DE IMAGEN
# ─────────────────────────────────────────────────────────────────────────────

def load_image(path: str) -> Image.Image:
    """
    Carga una imagen JPG o PNG desde disco.
    Lanza FileNotFoundError si no existe.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No se encontró el archivo: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        raise ValueError(f"Formato no soportado: {ext}")
    img = Image.open(path)
    img.load()  # fuerza decodificación completa
    return img


def resize_to_terminal(
    img: Image.Image,
    target_cols: int,
    target_rows: int,
    char_aspect: float = 0.45,
) -> Image.Image:
    """
    Redimensiona la imagen para caber en el terminal.

    char_aspect: relación ancho/alto de un carácter de terminal.
                 Los caracteres suelen ser el doble de altos que anchos,
                 por eso escalamos la altura × 0.45 para que no se deforme.
    """
    orig_w, orig_h = img.size
    # Ancho disponible en columnas = píxeles horizontales
    max_w = target_cols
    # Ajuste de aspecto: cada "fila" cubre más píxeles en Y
    max_h = int(target_rows / char_aspect)

    scale = min(max_w / orig_w, max_h / orig_h)
    new_w = max(1, int(orig_w * scale))
    new_h = max(1, int(orig_h * scale * char_aspect))
    return img.resize((new_w, new_h), Image.LANCZOS)


def auto_contrast(img: Image.Image, clip_percent: float = 1.0) -> Image.Image:
    """
    Estiramiento de histograma con recorte de percentiles.
    clip_percent: porcentaje de píxeles a saturar en cada extremo (0–100).
    """
    if img.mode != "L":
        img = img.convert("L")
    arr = np.array(img, dtype=np.float32)
    lo = np.percentile(arr, clip_percent)
    hi = np.percentile(arr, 100 - clip_percent)
    if hi - lo < 1:
        return img
    arr = np.clip((arr - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def enhance_contrast(img: Image.Image, factor: float = 1.5) -> Image.Image:
    """Aumenta el contraste multiplicativamente con Pillow."""
    enhancer = ImageEnhance.Contrast(img)
    return enhancer.enhance(factor)


# ─────────────────────────────────────────────────────────────────────────────
# DETECCIÓN DE BORDES (HEURÍSTICA IA)
# ─────────────────────────────────────────────────────────────────────────────

def detect_edges(gray: np.ndarray, threshold: float = 30.0) -> np.ndarray:
    """
    Aplica el operador Sobel manualmente con convolución NumPy.
    Devuelve mapa booleano: True = píxel de borde.
    """
    # Kernels Sobel
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    from numpy.lib.stride_tricks import sliding_window_view

    # Padding
    padded = np.pad(gray.astype(np.float32), 1, mode="edge")
    windows = sliding_window_view(padded, (3, 3))
    gx = np.sum(windows * kx, axis=(-2, -1))
    gy = np.sum(windows * ky, axis=(-2, -1))
    magnitude = np.sqrt(gx**2 + gy**2)
    return magnitude > threshold


def blend_edges(
    gray: np.ndarray,
    edges: np.ndarray,
    boost: float = 40.0,
) -> np.ndarray:
    """
    Oscurece los píxeles de borde para resaltarlos visualmente.
    """
    result = gray.astype(np.float32)
    result[edges] = np.clip(result[edges] - boost, 0, 255)
    return result.astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# SELECCIÓN DE CARÁCTER — HEURÍSTICA LOCAL (MINI IA)
# ─────────────────────────────────────────────────────────────────────────────

def build_intensity_lut(char_map: str) -> list[str]:
    """
    Construye una tabla de búsqueda (LUT) de 256 entradas mapeando
    intensidad 0-255 → carácter del mapa dado.
    Los caracteres se asignan de mayor a menor densidad visual,
    ya que 0 = negro (más denso) y 255 = blanco (menos denso).
    """
    chars = list(char_map)
    n = len(chars)
    lut = []
    for i in range(256):
        idx = int((255 - i) / 255 * (n - 1) + 0.5)
        lut.append(chars[idx])
    return lut


def context_aware_char(
    lut: list[str],
    gray: np.ndarray,
    edges: np.ndarray,
    row: int,
    col: int,
    edge_char: str = "#",
) -> str:
    """
    Selección contextual de carácter:
      - Si el píxel es borde → carácter de borde denso
      - Si la varianza local es alta → se mantiene el carácter del LUT
      - Si la zona es uniforme → simplifica hacia espacio o bloque sólido

    Esta función implementa la heurística de "aprendizaje local":
    analiza la vecindad 3×3 para decidir si el carácter debe ser
    más detallado o más simple.
    """
    if edges[row, col]:
        return edge_char

    intensity = gray[row, col]

    # Calcular varianza local 3×3
    r0, r1 = max(0, row - 1), min(gray.shape[0], row + 2)
    c0, c1 = max(0, col - 1), min(gray.shape[1], col + 2)
    neighborhood = gray[r0:r1, c0:c1].astype(np.float32)
    variance = float(np.var(neighborhood))

    # Zona muy uniforme → simplifica visualmente
    if variance < 5 and intensity > 200:
        return " "
    if variance < 5 and intensity < 50:
        return lut[0]  # carácter más denso

    return lut[intensity]


# ─────────────────────────────────────────────────────────────────────────────
# CONVERSIÓN A TEXTO ASCII / BINARIO
# ─────────────────────────────────────────────────────────────────────────────

def image_to_ascii(
    gray: np.ndarray,
    edges: np.ndarray,
    char_map: str,
    use_context: bool = True,
) -> list[str]:
    """
    Convierte la matriz de grises en líneas de texto ASCII.
    Si use_context=True usa la heurística contextual local.
    """
    lut = build_intensity_lut(char_map)
    rows, cols = gray.shape
    lines = []
    edge_char = char_map[-1] if len(char_map) > 1 else "#"

    for r in range(rows):
        line = []
        for c in range(cols):
            if use_context:
                ch = context_aware_char(lut, gray, edges, r, c, edge_char)
            else:
                ch = lut[gray[r, c]]
            line.append(ch)
        lines.append("".join(line))
    return lines


def image_to_binary(gray: np.ndarray, threshold: int = 128) -> list[str]:
    """
    Convierte la imagen a representación binaria 0/1.
    0 = oscuro, 1 = claro (invertible con --invert).
    """
    binary = (gray >= threshold).astype(np.uint8)
    lines = []
    for row in binary:
        lines.append("".join(str(p) for p in row))
    return lines


def image_to_braille(gray: np.ndarray) -> list[str]:
    """
    Convierte la imagen a caracteres Braille Unicode (U+2800–U+28FF).
    Cada carácter Braille representa un bloque de 2×4 píxeles,
    simulando una resolución 2× horizontal y 4× vertical.

    Mapa de bits Braille:
      col0  col1
       1     8    ← fila 0
       2    16    ← fila 1
       4    32    ← fila 2
      64   128    ← fila 3
    """
    BIT_MAP = [
        [0x01, 0x08],
        [0x02, 0x10],
        [0x04, 0x20],
        [0x40, 0x80],
    ]
    h, w = gray.shape
    # Ajustar a múltiplos de 4 y 2
    ph = ((h + 3) // 4) * 4
    pw = ((w + 1) // 2) * 2
    padded = np.pad(gray, ((0, ph - h), (0, pw - w)), mode="constant", constant_values=255)

    lines = []
    for br in range(0, ph, 4):
        row_chars = []
        for bc in range(0, pw, 2):
            block = padded[br:br+4, bc:bc+2]
            bits = 0
            for r in range(4):
                for c in range(2):
                    if block[r, c] < 128:  # oscuro → punto Braille
                        bits |= BIT_MAP[r][c]
            row_chars.append(chr(0x2800 + bits))
        lines.append("".join(row_chars))
    return lines


# ─────────────────────────────────────────────────────────────────────────────
# SOPORTE COLOR ANSI
# ─────────────────────────────────────────────────────────────────────────────

def make_ansi_color(r: int, g: int, b: int, char: str) -> str:
    """Envuelve un carácter con código ANSI de color de 24 bits."""
    return f"\033[38;2;{r};{g};{b}m{char}\033[0m"


def image_to_colored_ascii(
    color_img: Image.Image,
    gray: np.ndarray,
    edges: np.ndarray,
    char_map: str,
    use_context: bool = True,
) -> list[str]:
    """
    Versión con color: usa los valores RGB del píxel original
    para pintar cada carácter ASCII con ANSI truecolor.
    """
    lut = build_intensity_lut(char_map)
    color_arr = np.array(color_img, dtype=np.uint8)
    rows, cols = gray.shape
    lines = []
    edge_char = char_map[-1] if len(char_map) > 1 else "#"

    for r in range(rows):
        line = []
        for c in range(cols):
            if use_context:
                ch = context_aware_char(lut, gray, edges, r, c, edge_char)
            else:
                ch = lut[gray[r, c]]
            pr, pg, pb = int(color_arr[r, c, 0]), int(color_arr[r, c, 1]), int(color_arr[r, c, 2])
            line.append(make_ansi_color(pr, pg, pb, ch))
        lines.append("".join(line))
    return lines


# ─────────────────────────────────────────────────────────────────────────────
# IMPRESIÓN EN TERMINAL
# ─────────────────────────────────────────────────────────────────────────────

def print_to_terminal(lines: list[str], clear_screen: bool = False) -> None:
    """
    Imprime las líneas de arte ASCII en la terminal.
    Si clear_screen=True limpia antes de imprimir.
    """
    if clear_screen:
        os.system("clear")
    output = "\n".join(lines)
    sys.stdout.write(output + "\n")
    sys.stdout.flush()


def save_to_file(lines: list[str], path: str) -> None:
    """Guarda el resultado en un archivo de texto (sin códigos ANSI)."""
    # Eliminar secuencias ANSI para el archivo
    import re
    ansi_escape = re.compile(r"\033\[[0-9;]*m")
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            clean = ansi_escape.sub("", line)
            f.write(clean + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def process_image(
    image_path: str,
    mode: str = "ascii",
    char_map_name: str = "standard",
    width: Optional[int] = None,
    height: Optional[int] = None,
    contrast: float = 1.0,
    auto_contrast_clip: float = 1.0,
    edge_boost: bool = True,
    edge_threshold: float = 30.0,
    color: bool = False,
    invert: bool = False,
    context_aware: bool = True,
    output_file: Optional[str] = None,
    clear_screen: bool = False,
) -> list[str]:
    """
    Pipeline completo:
      1. Carga imagen
      2. Redimensiona al terminal
      3. Preprocesa (contraste, bordes)
      4. Convierte al modo elegido
      5. Imprime o guarda
    """
    # ── 1. Carga ──────────────────────────────────────────────────────────
    img = load_image(image_path)
    original_color = img.convert("RGB")  # guardar copia RGB para color

    # ── 2. Redimensionado ─────────────────────────────────────────────────
    term_cols, term_rows = get_terminal_size()
    target_w = width if width else term_cols
    target_h = height if height else (term_rows - 3)  # margen de 3 filas

    img_resized = resize_to_terminal(img, target_w, target_h)
    color_resized = original_color.resize(img_resized.size, Image.LANCZOS)

    # ── 3. Conversión a escala de grises ──────────────────────────────────
    gray_img = img_resized.convert("L")

    # ── 4. Mejora de contraste ────────────────────────────────────────────
    gray_img = auto_contrast(gray_img, clip_percent=auto_contrast_clip)
    if contrast != 1.0:
        gray_img = enhance_contrast(gray_img, factor=contrast)

    gray = np.array(gray_img, dtype=np.uint8)

    if invert:
        gray = 255 - gray

    # ── 5. Detección de bordes ────────────────────────────────────────────
    edges = detect_edges(gray, threshold=edge_threshold) if edge_boost else np.zeros_like(gray, dtype=bool)

    if edge_boost:
        gray = blend_edges(gray, edges, boost=40.0)

    # ── 6. Selección de mapa de caracteres ───────────────────────────────
    char_map = CHAR_MAPS.get(char_map_name, CHAR_MAPS["standard"])

    # ── 7. Conversión al modo elegido ─────────────────────────────────────
    if mode == "binary":
        lines = image_to_binary(gray, threshold=128)

    elif mode == "braille":
        lines = image_to_braille(gray)

    elif mode == "color":
        lines = image_to_colored_ascii(color_resized, gray, edges, char_map, use_context=context_aware)

    else:  # ascii (default)
        lines = image_to_ascii(gray, edges, char_map, use_context=context_aware)

    # ── 8. Salida ─────────────────────────────────────────────────────────
    print_to_terminal(lines, clear_screen=clear_screen)
    if output_file:
        save_to_file(lines, output_file)
        print(f"\n[Guardado en: {output_file}]")

    return lines


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIÓN DE APRENDIZAJE: calibración de caracteres por densidad
# ─────────────────────────────────────────────────────────────────────────────

def calibrate_char_density(char_map: str, samples: int = 10) -> dict:
    """
    Función experimental: mide la 'densidad visual' de cada carácter
    renderizándolo en una imagen con Pillow y calculando el promedio
    de píxeles oscuros. Útil para construir mapas de caracteres
    ordenados por densidad real, no estimada.

    Devuelve un dict {carácter: densidad_0_a_1}.
    """
    try:
        from PIL import ImageFont, ImageDraw
    except ImportError:
        return {}

    density_map = {}
    try:
        font = ImageFont.load_default()
    except Exception:
        return {}

    for ch in char_map:
        # Renderizar carácter en imagen 10×20 px
        img = Image.new("L", (10, 20), color=255)
        draw = ImageDraw.Draw(img)
        draw.text((0, 0), ch, fill=0, font=font)
        arr = np.array(img)
        # Densidad = fracción de píxeles oscuros (< 128)
        density = float(np.mean(arr < 128))
        density_map[ch] = density

    # Ordenar por densidad creciente
    sorted_chars = sorted(density_map.items(), key=lambda x: x[1])
    print("\n[Calibración de densidad de caracteres]")
    print(f"{'Char':>6} | {'Densidad':>8}")
    print("-" * 18)
    for ch, d in sorted_chars:
        bar = "█" * int(d * 20)
        label = repr(ch) if ch == " " else ch
        print(f"{label:>6} | {d:>8.3f}  {bar}")
    return dict(sorted_chars)


# ─────────────────────────────────────────────────────────────────────────────
# CLI — ARGUMENTOS
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="imgterm — Convierte imágenes a arte ASCII en terminal Linux",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python imgterm.py foto.jpg
  python imgterm.py foto.jpg --mode color --map extended
  python imgterm.py foto.jpg --mode braille --width 160
  python imgterm.py logo.png --mode binary --invert
  python imgterm.py foto.jpg --mode ascii --map dense --contrast 1.8 --save out.txt
  python imgterm.py foto.jpg --calibrate extended
        """,
    )
    p.add_argument("image", help="Ruta a la imagen (jpg, png, bmp, webp)")
    p.add_argument(
        "--mode", "-m",
        choices=["ascii", "binary", "braille", "color"],
        default="ascii",
        help="Modo de conversión (default: ascii)",
    )
    p.add_argument(
        "--map", "-c",
        choices=list(CHAR_MAPS.keys()),
        default="standard",
        help="Mapa de caracteres (default: standard)",
    )
    p.add_argument("--width", "-W", type=int, default=None, help="Ancho en columnas (default: ancho terminal)")
    p.add_argument("--height", "-H", type=int, default=None, help="Alto en filas (default: alto terminal)")
    p.add_argument("--contrast", type=float, default=1.2, help="Factor de contraste (default: 1.2)")
    p.add_argument("--clip", type=float, default=1.0, help="Clip de percentil para autocontraste (default: 1.0)")
    p.add_argument("--no-edges", action="store_true", help="Desactivar detección y resalte de bordes")
    p.add_argument("--edge-threshold", type=float, default=30.0, help="Umbral Sobel para bordes (default: 30)")
    p.add_argument("--no-context", action="store_true", help="Desactivar heurística contextual local")
    p.add_argument("--invert", action="store_true", help="Invertir brillo (imagen negativa)")
    p.add_argument("--clear", action="store_true", help="Limpiar pantalla antes de imprimir")
    p.add_argument("--save", "-s", metavar="FILE", help="Guardar resultado en archivo de texto")
    p.add_argument("--calibrate", metavar="CHARMAP", help="Mostrar densidad de cada carácter en el mapa dado y salir")
    p.add_argument("--list-maps", action="store_true", help="Listar mapas de caracteres disponibles y salir")
    return p


# ─────────────────────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = build_parser()
    args = parser.parse_args()

    # Listar mapas
    if args.list_maps:
        print("\nMapas de caracteres disponibles:\n")
        for name, chars in CHAR_MAPS.items():
            preview = chars[:40] + ("…" if len(chars) > 40 else "")
            print(f"  {name:<12} ({len(chars):>3} chars)  {preview}")
        print()
        return

    # Calibración
    if args.calibrate:
        cmap = CHAR_MAPS.get(args.calibrate, args.calibrate)
        calibrate_char_density(cmap)
        return

    # Pipeline principal
    try:
        process_image(
            image_path=args.image,
            mode=args.mode,
            char_map_name=args.map,
            width=args.width,
            height=args.height,
            contrast=args.contrast,
            auto_contrast_clip=args.clip,
            edge_boost=not args.no_edges,
            edge_threshold=args.edge_threshold,
            color=(args.mode == "color"),
            invert=args.invert,
            context_aware=not args.no_context,
            output_file=args.save,
            clear_screen=args.clear,
        )
    except FileNotFoundError as e:
        print(f"[Error] {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"[Error] {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[Interrumpido]")


if __name__ == "__main__":
    main()
