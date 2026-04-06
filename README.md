# imgterm — Image-to-Terminal ASCII Renderer

Convierte cualquier imagen JPG/PNG en arte ASCII, binario, Braille o color
ANSI directamente en tu terminal Linux, con detección de bordes y heurísticas
de IA para maximizar la calidad visual.

---

## Instalación

```bash
pip install Pillow numpy
# Opcional para detección de bordes más avanzada:
pip install opencv-python
```

---

## Uso básico

```bash
python imgterm.py foto.jpg
```

## Ejemplos completos

```bash
# ASCII estándar (ajuste automático al ancho del terminal)
python imgterm.py foto.jpg

# Color ANSI true-color con mapa extendido
python imgterm.py foto.jpg --mode color --map extended

# Puntos Braille (mayor densidad de "píxeles")
python imgterm.py foto.jpg --mode braille --width 120

# Binario 0/1 con imagen invertida
python imgterm.py logo.png --mode binary --invert

# Máximo detalle: mapa denso + contraste alto + guardar archivo
python imgterm.py foto.jpg --map dense --contrast 1.8 --save resultado.txt

# Sin detección de bordes ni heurística contextual (más rápido)
python imgterm.py foto.jpg --no-edges --no-context

# Calibrar densidad visual de un mapa de caracteres
python imgterm.py foto.jpg --calibrate extended

# Listar todos los mapas disponibles
python imgterm.py foto.jpg --list-maps
```

---

## Opciones CLI

| Opción              | Valores                              | Default    | Descripción                                  |
|---------------------|--------------------------------------|------------|----------------------------------------------|
| `--mode`            | ascii, binary, braille, color        | ascii      | Modo de conversión                            |
| `--map`             | standard, extended, minimal, blocks, braille, binary, matrix, dense | standard | Mapa de caracteres |
| `--width`           | número entero                        | ancho terminal | Ancho en columnas                         |
| `--height`          | número entero                        | alto terminal  | Alto en filas                             |
| `--contrast`        | float (ej. 1.5)                      | 1.2        | Factor multiplicativo de contraste            |
| `--clip`            | float 0–50                           | 1.0        | Percentil de recorte para autocontraste       |
| `--no-edges`        | flag                                 | off        | Desactiva detección de bordes                 |
| `--edge-threshold`  | float                                | 30.0       | Sensibilidad Sobel para bordes                |
| `--no-context`      | flag                                 | off        | Desactiva heurística contextual               |
| `--invert`          | flag                                 | off        | Invierte el brillo                            |
| `--clear`           | flag                                 | off        | Limpia la pantalla antes de imprimir          |
| `--save`            | ruta de archivo                      | —          | Guarda resultado en .txt (sin ANSI)           |
| `--calibrate`       | nombre de mapa                       | —          | Muestra densidad visual de cada carácter      |
| `--list-maps`       | flag                                 | off        | Lista los mapas disponibles                   |

---

## Arquitectura del código

```
imgterm.py
│
├── CHAR_MAPS                   # Diccionario con 8 mapas de caracteres
│
├── get_terminal_size()         # Detecta columnas × filas del terminal
│
├── load_image()                # Carga JPG/PNG con validación
├── resize_to_terminal()        # Redimensiona compensando el aspecto del carácter
├── auto_contrast()             # Estiramiento de histograma por percentiles
├── enhance_contrast()          # Multiplicador de contraste Pillow
│
├── detect_edges()              # Operador Sobel con NumPy (sin OpenCV)
├── blend_edges()               # Oscurece píxeles de borde para resaltarlos
│
├── build_intensity_lut()       # LUT 256-entradas intensidad→carácter
├── context_aware_char()        # Heurística local: varianza 3×3 → mejor carácter
│
├── image_to_ascii()            # Convierte a texto ASCII con heurística
├── image_to_binary()           # Convierte a 0/1
├── image_to_braille()          # Convierte a Braille Unicode (bloques 2×4)
├── image_to_colored_ascii()    # ASCII + códigos ANSI truecolor
│
├── print_to_terminal()         # Imprime en stdout
├── save_to_file()              # Guarda sin secuencias ANSI
│
├── calibrate_char_density()    # Mide densidad visual real de cada carácter
│
├── process_image()             # Pipeline maestro completo
└── main()                      # CLI con argparse
```

---

## Cómo funciona la "mini IA"

### 1. Detección de bordes (Sobel)
Aplica los kernels Sobel Gx y Gy manualmente con `numpy.lib.stride_tricks.sliding_window_view`
para evitar la dependencia de OpenCV. Los píxeles con gradiente > umbral se marcan como bordes
y reciben el carácter más denso del mapa.

### 2. Heurística contextual local
Para cada píxel analiza la vecindad 3×3:
- **Varianza baja + zona clara** → espacio `' '` (evita ruido en áreas uniformes)
- **Varianza baja + zona oscura** → carácter sólido
- **Varianza alta** → carácter del LUT (preserva detalle)

### 3. Autocontraste adaptativo
Estira el histograma recortando el 1% más oscuro y el 1% más claro, maximizando
el rango dinámico disponible sin saturar los extremos.

### 4. Calibración de densidad
`calibrate_char_density()` renderiza cada carácter con Pillow y mide la fracción
de píxeles oscuros. Esto permite construir mapas de caracteres ordenados por
densidad visual real, no estimada manualmente.

### 5. Modo Braille (subpíxeles)
Cada carácter Braille representa un bloque de 2×4 píxeles, lo que permite
una resolución efectiva 2× horizontal y 4× vertical respecto al ASCII normal.
El mapa de bits Unicode (U+2800–U+28FF) codifica 8 puntos independientes.

---

## Rendimiento

| Imagen       | Modo    | Tiempo aprox. |
|--------------|---------|---------------|
| 1920×1080    | ASCII   | ~0.3 s        |
| 1920×1080    | Color   | ~0.5 s        |
| 1920×1080    | Braille | ~0.4 s        |

*En CPU de uso general. La mayor parte del tiempo es el resize LANCZOS.*
