#!/usr/bin/env python3
"""
test_imgterm.py — Genera imagen de prueba sintética y ejecuta todos los modos.
Ejecutar: python test_imgterm.py
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import subprocess
import sys
import os

def generate_test_image(path: str = "test_image.png", size: int = 256):
    """Genera una imagen de prueba con gradientes, círculos y texto."""
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Gradiente de fondo
    for y in range(size):
        for x in range(size):
            r = int(255 * x / size)
            g = int(255 * y / size)
            b = int(128 + 127 * np.sin(x * y / 5000))
            img.putpixel((x, y), (r, g, b))

    # Círculos concéntricos
    for radius in range(10, size // 2, 20):
        draw.ellipse(
            [size//2 - radius, size//2 - radius,
             size//2 + radius, size//2 + radius],
            outline=(0, 0, 0), width=2
        )

    # Rectángulo blanco + texto
    draw.rectangle([10, 10, size - 10, 50], fill=(0, 0, 0, 180))
    try:
        font = ImageFont.load_default()
        draw.text((20, 20), "imgterm test", fill=(255, 255, 255), font=font)
    except Exception:
        pass

    img.save(path)
    print(f"[Test] Imagen generada: {path} ({size}x{size})")
    return path


def run_demo(image_path: str):
    """Ejecuta imgterm en varios modos y muestra resultados."""
    script = os.path.join(os.path.dirname(__file__), "imgterm.py")

    demos = [
        ("ASCII estándar + bordes", ["--mode", "ascii", "--map", "standard", "--width", "80"]),
        ("ASCII extendido",         ["--mode", "ascii", "--map", "extended", "--width", "80"]),
        ("Binario",                 ["--mode", "binary", "--width", "80"]),
        ("Braille",                 ["--mode", "braille", "--width", "80"]),
        ("Mapa minimal (bloques)",  ["--mode", "ascii", "--map", "minimal", "--width", "80"]),
    ]

    for label, extra_args in demos:
        print(f"\n{'='*60}")
        print(f"  Modo: {label}")
        print("="*60)
        cmd = [sys.executable, script, image_path] + extra_args
        result = subprocess.run(cmd, capture_output=False)
        if result.returncode != 0:
            print(f"[Error] código de salida {result.returncode}")
        input("\n[Presiona Enter para continuar...]")


if __name__ == "__main__":
    img_path = generate_test_image("test_image.png", size=200)
    run_demo(img_path)
