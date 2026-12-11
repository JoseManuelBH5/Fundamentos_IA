import heapq
import json
import os
import random
import shutil
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Set, Tuple
import urllib.error
import urllib.request
import webbrowser

from ml4k_client import clasificar_imagen_ml4k

try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import winsound
    WINSOUND_AVAILABLE = sys.platform.startswith("win")
except ImportError:
    WINSOUND_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NOMBRE_ARCHIVO_SB3 = "semaforo_inteligente.sb3"

# Configuración API de Machine Learning for Kids (Clasificador de frases)
FRASES_API_KEY = "b8fd4d10-f2b0-11f1-91fd-cb3bbb99c1cce10e2cb9-6add-499f-a06c-e92f65ed086b"
FRASES_ENDPOINT_URL = f"https://machinelearningforkids.co.uk/api/scratch/{FRASES_API_KEY}/classify"
UMBRAL_CONFIANZA = 50.0

EXPLICACIONES_BUSQUEDA = {
    "busqueda_no_informada": "Búsqueda No Informada (Ciega): Expande el árbol sin heurísticas ni estimaciones del destino (ej. BFS, DFS).",
    "busqueda_informada": "Búsqueda Informada (Heurística): Usa funciones de costo y estimación h(n) para guiarse (ej. A*, Greedy).",
    "busqueda_evolutiva": "Búsqueda Evolutiva: Optimización basada en biología, cruce, mutación y selección (ej. Algoritmos Genéticos).",
    "busqueda_adversario": "Búsqueda por Adversario: Toma decisiones en escenarios competitivos o juegos de turnos (ej. Minimax, Alfa-Beta).",
    "sin_clasificar": "Sin Clasificar: La palabra o frase ingresada no pertenece a las categorías de algoritmos de búsqueda entrenadas.",
    "desconocido": "Sin Clasificar: El término o frase no coincide claramente con las categorías entrenadas de búsqueda.",
}

PALABRAS_CLAVE_BUSQUEDA = [
    (
        ("no_informada", "no informada", "ciega", "bfs", "dfs", "anchura", "profundidad"),
        "Búsqueda No Informada (Ciega): Explora el espacio de estados sin información heurística del objetivo (ej. BFS, DFS).",
    ),
    (
        ("informada", "heuristica", "heurística", "a*", "a_star", "greedy", "voraz"),
        "Búsqueda Informada (Heurística): Usa una función heurística para acercarse más rápido a la meta (ej. A*, Búsqueda Voraz).",
    ),
    (
        ("evolutiva", "genetica", "genética", "genetico", "genético", "poblacion", "mutacion", "cruce"),
        "Búsqueda Evolutiva: Optimiza soluciones mediante selección, cruce y mutación inspirados en la evolución (ej. Algoritmos Genéticos).",
    ),
    (
        ("adversario", "adversarial", "minimax", "alfa", "beta", "juego", "turno"),
        "Búsqueda por Adversario: Decide movimientos considerando respuestas de un oponente o rival (ej. Minimax, Poda Alfa-Beta).",
    ),
    (
        ("sin_clasificar", "sin clasificar", "desconocido", "otro", "ninguno", "fuera"),
        "Sin Clasificar: La palabra o frase ingresada no pertenece a las categorías de algoritmos de búsqueda entrenadas.",
    ),
]


def _obtener_descripcion_algoritmo(etiqueta: str, nombre_legible: str) -> str:
    clave = etiqueta.strip().lower().replace("-", "_").replace(" ", "_")

    if clave in EXPLICACIONES_BUSQUEDA:
        return EXPLICACIONES_BUSQUEDA[clave]

    texto_busqueda = f"{etiqueta.lower()} {nombre_legible.lower()}"
    for pistas, explicacion in PALABRAS_CLAVE_BUSQUEDA:
        if any(pista in texto_busqueda for pista in pistas):
            return explicacion

    return (
        f"Categoría '{nombre_legible}': etiqueta detectada por el modelo entrenado "
        "para clasificar términos o conceptos ingresados."
    )


def reproducir_pitido(frecuencia: int = 880, duracion_ms: int = 90) -> None:
    """Emite un pitido corto sin bloquear la interfaz gráfica."""
    if not WINSOUND_AVAILABLE:
        return

    def _beep():
        try:
            winsound.Beep(int(frecuencia), int(duracion_ms))
        except Exception:
            pass

    threading.Thread(target=_beep, daemon=True).start()


# ==============================================================================
# LÓGICA PRODUCTO 2: BÚSQUEDA HEURÍSTICA A*
# ==============================================================================
Coord = Tuple[int, int]


def manhattan_distance(a: Coord, b: Coord) -> int:
    """Heurística admisible para cuadrícula con movimiento en 4 direcciones."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def reconstruct_path(came_from: Dict[Coord, Coord], current: Coord) -> List[Coord]:
    """Reconstruye el camino desde el inicio hasta la meta."""
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def a_star_search(
    grid: List[List[int]], start: Coord, goal: Coord
) -> Tuple[Optional[List[Coord]], int, Set[Coord], Set[Coord]]:
    """
    Ejecuta A* en una cuadrícula (0 = libre, 1 = obstáculo).
    Retorna: (ruta, nodos_expandidos, nodos_cerrados, frontera_restante)
    """
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0

    def is_valid(pos: Coord) -> bool:
        r, c = pos
        return 0 <= r < rows and 0 <= c < cols and grid[r][c] == 0

    open_heap: List[Tuple[int, int, Coord]] = []
    counter = 0
    g_score: Dict[Coord, int] = {start: 0}
    f_score: Dict[Coord, int] = {start: manhattan_distance(start, goal)}
    came_from: Dict[Coord, Coord] = {}
    closed_set: Set[Coord] = set()

    heapq.heappush(open_heap, (f_score[start], counter, start))
    nodes_expanded = 0
    directions: List[Coord] = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while open_heap:
        _, _, current = heapq.heappop(open_heap)

        if current in closed_set:
            continue

        closed_set.add(current)
        nodes_expanded += 1

        if current == goal:
            path = reconstruct_path(came_from, current)
            frontier = {item[2] for item in open_heap if item[2] not in closed_set}
            return path, nodes_expanded, closed_set, frontier

        for dr, dc in directions:
            neighbor = (current[0] + dr, current[1] + dc)
            if not is_valid(neighbor) or neighbor in closed_set:
                continue

            tentative_g = g_score[current] + 1
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + manhattan_distance(neighbor, goal)
                counter += 1
                heapq.heappush(open_heap, (f_score[neighbor], counter, neighbor))

    frontier = {item[2] for item in open_heap if item[2] not in closed_set}
    return None, nodes_expanded, closed_set, frontier


class AStarWarehousePanel(tk.Frame):
    """Panel embebible para visualizar y probar A* en un entorno de almacén."""

    COLORS = {
        "bg_main": "#0F172A",
        "bg_panel": "#1E293B",
        "text_primary": "#F8FAFC",
        "text_muted": "#94A3B8",
        "cell_free": "#FFFFFF",
        "cell_border": "#CBD5E1",
        "cell_wall": "#334155",
        "cell_start": "#10B981",
        "cell_goal": "#EF4444",
        "cell_closed": "#BAE6FD",
        "cell_frontier": "#FDE68A",
        "cell_path": "#2563EB",
    }

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, bg=self.COLORS["bg_panel"])
        self.rows = 12
        self.cols = 16
        self.cell_size = 38
        self.mode = tk.StringVar(value="wall")
        self.animate_var = tk.BooleanVar(value=True)
        self.speed_var = tk.IntVar(value=25)

        self.animation_job: Optional[str] = None
        self.is_animating = False

        self.grid: List[List[int]] = []
        self.start: Coord = (1, 1)
        self.goal: Coord = (self.rows - 2, self.cols - 2)
        self.last_path: Optional[List[Coord]] = None
        self.last_closed: Set[Coord] = set()
        self.last_frontier: Set[Coord] = set()

        self._configurar_estilos_panel()
        self._build_layout()
        self._init_default_warehouse()
        self._draw_grid()
        self.bind("<Destroy>", self._on_destroy, add="+")

    def _on_destroy(self, _event: tk.Event) -> None:
        self._stop_animation()

    def _configurar_estilos_panel(self) -> None:
        style = ttk.Style(self)
        style.configure("AStar.Panel.TFrame", background=self.COLORS["bg_panel"])
        style.configure(
            "AStar.Section.TLabel",
            background=self.COLORS["bg_panel"],
            foreground=self.COLORS["text_primary"],
            font=("Segoe UI", 10, "bold"),
        )
        style.configure(
            "AStar.Mode.TRadiobutton",
            background=self.COLORS["bg_panel"],
            foreground=self.COLORS["text_primary"],
            font=("Segoe UI", 9),
        )
        style.map(
            "AStar.Mode.TRadiobutton",
            background=[("active", self.COLORS["bg_panel"])],
        )

    def _build_layout(self) -> None:
        tk.Label(
            self,
            text="Heurística: Distancia Manhattan  |  Movimientos: 4 direcciones (costo unitario)",
            bg=self.COLORS["bg_panel"],
            fg=self.COLORS["text_muted"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=16, pady=(12, 6))

        main_frame = tk.Frame(self, bg=self.COLORS["bg_panel"], padx=16, pady=6)
        main_frame.pack(fill="both", expand=True)

        canvas_container = tk.Frame(
            main_frame, bg=self.COLORS["bg_main"], padx=10, pady=10
        )
        canvas_container.pack(side="left", padx=(0, 14), anchor="n")

        self.canvas = tk.Canvas(
            canvas_container,
            width=self.cols * self.cell_size,
            height=self.rows * self.cell_size,
            bg=self.COLORS["cell_free"],
            highlightthickness=1,
            highlightbackground="#475569",
        )
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)

        sidebar = ttk.Frame(main_frame, style="AStar.Panel.TFrame", padding=12)
        sidebar.pack(side="left", fill="y", expand=True)

        ttk.Label(sidebar, text="Herramienta de edición", style="AStar.Section.TLabel").pack(anchor="w")
        tools = [
            ("Agregar obstáculo (#)", "wall"),
            ("Borrar obstáculo (.)", "erase"),
            ("Colocar Inicio (S)", "start"),
            ("Colocar Meta (G)", "goal"),
        ]
        for label, val in tools:
            ttk.Radiobutton(
                sidebar,
                text=label,
                value=val,
                variable=self.mode,
                style="AStar.Mode.TRadiobutton",
            ).pack(anchor="w", pady=1)

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=8)

        ttk.Label(sidebar, text="Tamaño de cuadrícula", style="AStar.Section.TLabel").pack(anchor="w")
        size_row = tk.Frame(sidebar, bg=self.COLORS["bg_panel"])
        size_row.pack(fill="x", pady=(4, 6))

        tk.Label(size_row, text="Filas:", bg=self.COLORS["bg_panel"], fg=self.COLORS["text_primary"], font=("Segoe UI", 9)).pack(side="left")
        self.rows_spin = tk.Spinbox(size_row, from_=6, to=20, width=4, font=("Segoe UI", 9))
        self.rows_spin.delete(0, "end")
        self.rows_spin.insert(0, str(self.rows))
        self.rows_spin.pack(side="left", padx=(4, 8))

        tk.Label(size_row, text="Cols:", bg=self.COLORS["bg_panel"], fg=self.COLORS["text_primary"], font=("Segoe UI", 9)).pack(side="left")
        self.cols_spin = tk.Spinbox(size_row, from_=6, to=24, width=4, font=("Segoe UI", 9))
        self.cols_spin.delete(0, "end")
        self.cols_spin.insert(0, str(self.cols))
        self.cols_spin.pack(side="left", padx=(4, 6))

        tk.Button(
            size_row,
            text="Aplicar",
            command=self._resize_grid,
            bg="#334155",
            fg="#FFFFFF",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
        ).pack(side="right")

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=8)

        ttk.Label(sidebar, text="Ejecución", style="AStar.Section.TLabel").pack(anchor="w")
        tk.Checkbutton(
            sidebar,
            text="Animar búsqueda paso a paso",
            variable=self.animate_var,
            bg=self.COLORS["bg_panel"],
            fg=self.COLORS["text_primary"],
            selectcolor=self.COLORS["bg_main"],
            activebackground=self.COLORS["bg_panel"],
            activeforeground=self.COLORS["text_primary"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(4, 2))

        speed_row = tk.Frame(sidebar, bg=self.COLORS["bg_panel"])
        speed_row.pack(fill="x", pady=(0, 6))
        tk.Label(speed_row, text="Retraso (ms):", bg=self.COLORS["bg_panel"], fg=self.COLORS["text_muted"], font=("Segoe UI", 8)).pack(side="left")
        tk.Scale(
            speed_row,
            from_=5,
            to=120,
            orient="horizontal",
            variable=self.speed_var,
            bg=self.COLORS["bg_panel"],
            fg=self.COLORS["text_primary"],
            highlightthickness=0,
            length=120,
        ).pack(side="right")

        btn_grid = tk.Frame(sidebar, bg=self.COLORS["bg_panel"])
        btn_grid.pack(fill="x")

        tk.Button(
            btn_grid,
            text="▶ Buscar Ruta (A*)",
            command=self.run_search,
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=5,
            cursor="hand2",
        ).pack(fill="x", pady=(0, 5))

        row_actions = tk.Frame(btn_grid, bg=self.COLORS["bg_panel"])
        row_actions.pack(fill="x", pady=(0, 5))

        tk.Button(
            row_actions,
            text="Mapa Aleatorio",
            command=self.generate_random_maze,
            bg="#0D9488",
            fg="#FFFFFF",
            activebackground="#0F766E",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            pady=4,
            cursor="hand2",
        ).pack(side="left", expand=True, fill="x", padx=(0, 3))

        tk.Button(
            row_actions,
            text="Limpiar Ruta",
            command=self.clear_search_visuals,
            bg="#475569",
            fg="#FFFFFF",
            activebackground="#64748B",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            pady=4,
            cursor="hand2",
        ).pack(side="left", expand=True, fill="x", padx=(3, 0))

        tk.Button(
            btn_grid,
            text="Borrar Todo el Mapa",
            command=self.clear_all,
            bg="#991B1B",
            fg="#FFFFFF",
            activebackground="#B91C1C",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            pady=4,
            cursor="hand2",
        ).pack(fill="x")

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=8)

        ttk.Label(sidebar, text="Métricas de ejecución", style="AStar.Section.TLabel").pack(anchor="w", pady=(0, 3))
        self.metrics_var = tk.StringVar(
            value="Estado: Listo\nLongitud ruta: -\nNodos expandidos: -\nTiempo: -"
        )
        tk.Label(
            sidebar,
            textvariable=self.metrics_var,
            bg=self.COLORS["bg_main"],
            fg="#E2E8F0",
            font=("Consolas", 9),
            justify="left",
            anchor="nw",
            padx=8,
            pady=6,
        ).pack(fill="x")

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=8)

        ttk.Label(sidebar, text="Leyenda", style="AStar.Section.TLabel").pack(anchor="w", pady=(0, 3))
        legend_items = [
            (self.COLORS["cell_start"], "Inicio (S)"),
            (self.COLORS["cell_goal"], "Meta (G)"),
            (self.COLORS["cell_wall"], "Obstáculo"),
            (self.COLORS["cell_path"], "Ruta óptima"),
            (self.COLORS["cell_closed"], "Nodos expandidos"),
            (self.COLORS["cell_frontier"], "Frontera abierta"),
        ]
        for color, text in legend_items:
            row = tk.Frame(sidebar, bg=self.COLORS["bg_panel"])
            row.pack(fill="x", pady=1)
            swatch = tk.Canvas(
                row, width=12, height=12, bg=color, highlightthickness=1, highlightbackground="#64748B"
            )
            swatch.pack(side="left", padx=(0, 6))
            tk.Label(row, text=text, bg=self.COLORS["bg_panel"], fg=self.COLORS["text_muted"], font=("Segoe UI", 8)).pack(side="left")

    def _init_default_warehouse(self) -> None:
        self.grid = [[0 for _ in range(self.cols)] for _ in range(self.rows)]
        self.start = (1, 1)
        self.goal = (self.rows - 2, self.cols - 2)
        for r in range(2, self.rows - 2):
            for c in range(3, self.cols - 3, 3):
                if r != self.rows // 2:
                    self.grid[r][c] = 1
        self.grid[self.start[0]][self.start[1]] = 0
        self.grid[self.goal[0]][self.goal[1]] = 0

    def _stop_animation(self) -> None:
        if self.animation_job is not None:
            try:
                self.after_cancel(self.animation_job)
            except Exception:
                pass
            self.animation_job = None
        self.is_animating = False

    def _resize_grid(self) -> None:
        self._stop_animation()
        try:
            new_rows = int(self.rows_spin.get())
            new_cols = int(self.cols_spin.get())
        except ValueError:
            messagebox.showwarning("Valor inválido", "Ingresa números enteros válidos.")
            return

        self.rows = max(6, min(20, new_rows))
        self.cols = max(6, min(24, new_cols))
        self.cell_size = min(38, max(24, 620 // max(self.rows, self.cols)))
        self.canvas.config(width=self.cols * self.cell_size, height=self.rows * self.cell_size)
        self.grid = [[0 for _ in range(self.cols)] for _ in range(self.rows)]
        self.start = (0, 0)
        self.goal = (self.rows - 1, self.cols - 1)
        self.clear_search_visuals()

    def clear_search_visuals(self) -> None:
        self._stop_animation()
        self.last_path = None
        self.last_closed = set()
        self.last_frontier = set()
        self.metrics_var.set("Estado: Listo\nLongitud ruta: -\nNodos expandidos: -\nTiempo: -")
        self._draw_grid()

    def clear_all(self) -> None:
        self._stop_animation()
        self.grid = [[0 for _ in range(self.cols)] for _ in range(self.rows)]
        self.clear_search_visuals()

    def generate_random_maze(self) -> None:
        self._stop_animation()
        density = 0.28
        self.grid = [
            [1 if random.random() < density else 0 for _ in range(self.cols)]
            for _ in range(self.rows)
        ]
        self.grid[self.start[0]][self.start[1]] = 0
        self.grid[self.goal[0]][self.goal[1]] = 0
        self.clear_search_visuals()

    def _cell_from_event(self, event: tk.Event) -> Optional[Coord]:
        c = event.x // self.cell_size
        r = event.y // self.cell_size
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return (r, c)
        return None

    def _on_canvas_click(self, event: tk.Event) -> None:
        if self.is_animating:
            return
        pos = self._cell_from_event(event)
        if pos is not None:
            self._apply_tool_at(pos)

    def _on_canvas_drag(self, event: tk.Event) -> None:
        if self.is_animating or self.mode.get() not in ("wall", "erase"):
            return
        pos = self._cell_from_event(event)
        if pos is not None:
            self._apply_tool_at(pos)

    def _apply_tool_at(self, pos: Coord) -> None:
        r, c = pos
        tool = self.mode.get()
        if tool == "start" and pos != self.goal:
            self.start = pos
            self.grid[r][c] = 0
        elif tool == "goal" and pos != self.start:
            self.goal = pos
            self.grid[r][c] = 0
        elif tool == "wall" and pos not in (self.start, self.goal):
            self.grid[r][c] = 1
        elif tool == "erase":
            self.grid[r][c] = 0

        self.last_path = None
        self.last_closed = set()
        self.last_frontier = set()
        self._draw_grid()

    def run_search(self) -> None:
        self._stop_animation()
        t0 = time.perf_counter()
        path, expanded, closed_set, frontier = a_star_search(self.grid, self.start, self.goal)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if self.animate_var.get() and closed_set:
            self._animate_result(path, expanded, closed_set, frontier, elapsed_ms)
        else:
            self.last_path = path
            self.last_closed = closed_set
            self.last_frontier = frontier
            self._update_metrics(path, expanded, elapsed_ms, found=path is not None)
            self._draw_grid()

    def _animate_result(
        self,
        path: Optional[List[Coord]],
        expanded: int,
        closed_set: Set[Coord],
        frontier: Set[Coord],
        elapsed_ms: float,
    ) -> None:
        self.is_animating = True
        self.last_path = None
        self.last_closed = set()
        self.last_frontier = set()
        ordered_closed = sorted(closed_set, key=lambda p: manhattan_distance(self.start, p))
        idx = 0
        delay = max(5, self.speed_var.get())

        def step() -> None:
            nonlocal idx
            if not self.is_animating:
                return
            if idx < len(ordered_closed):
                self.last_closed.add(ordered_closed[idx])
                idx += 1
                self._draw_grid()
                self.animation_job = self.after(delay, step)
            else:
                self.last_frontier = frontier
                self.last_path = path
                self.is_animating = False
                self.animation_job = None
                self._update_metrics(path, expanded, elapsed_ms, found=path is not None)
                self._draw_grid()

        step()

    def _update_metrics(
        self, path: Optional[List[Coord]], expanded: int, elapsed_ms: float, found: bool
    ) -> None:
        if found and path is not None:
            steps = len(path) - 1
            status = "Ruta óptima hallada"
        else:
            steps = "-"
            status = "Sin ruta disponible"

        self.metrics_var.set(
            f"Estado: {status}\n"
            f"Longitud ruta: {steps}\n"
            f"Nodos expandidos: {expanded}\n"
            f"Tiempo: {elapsed_ms:.2f} ms"
        )

    def _draw_grid(self) -> None:
        self.canvas.delete("all")
        path_set = set(self.last_path) if self.last_path else set()

        for r in range(self.rows):
            for c in range(self.cols):
                pos = (r, c)
                x1, y1 = c * self.cell_size, r * self.cell_size
                x2, y2 = x1 + self.cell_size, y1 + self.cell_size

                if pos == self.start:
                    fill = self.COLORS["cell_start"]
                elif pos == self.goal:
                    fill = self.COLORS["cell_goal"]
                elif self.grid[r][c] == 1:
                    fill = self.COLORS["cell_wall"]
                elif pos in path_set:
                    fill = self.COLORS["cell_path"]
                elif pos in self.last_closed:
                    fill = self.COLORS["cell_closed"]
                elif pos in self.last_frontier:
                    fill = self.COLORS["cell_frontier"]
                else:
                    fill = self.COLORS["cell_free"]

                self.canvas.create_rectangle(
                    x1, y1, x2, y2, fill=fill, outline=self.COLORS["cell_border"], width=1
                )

                if pos == self.start:
                    self.canvas.create_text(
                        (x1 + x2) / 2, (y1 + y2) / 2, text="S", fill="#FFFFFF",
                        font=("Segoe UI", max(9, self.cell_size // 3), "bold"),
                    )
                elif pos == self.goal:
                    self.canvas.create_text(
                        (x1 + x2) / 2, (y1 + y2) / 2, text="G", fill="#FFFFFF",
                        font=("Segoe UI", max(9, self.cell_size // 3), "bold"),
                    )


# ==============================================================================
# PANEL CLASIFICADOR DE ALGORITMOS DE BÚSQUEDA POR FRASES (PALETA ÍNDIGO/VIOLETA)
# ==============================================================================
class ClasificadorFrasesPanel(tk.Frame):
    """Clasifica frases o conceptos de búsqueda mediante Machine Learning for Kids."""

    THEME = {
        "bg_outer": "#1e1b4b",
        "bg_card": "#312e81",
        "bg_input": "#17153b",
        "border": "#818cf8",
        "accent": "#c084fc",
        "btn_probar": "#9333ea",
        "btn_probar_h": "#7e22ce",
        "btn_borrar": "#be185d",
        "btn_borrar_h": "#9d174d",
        "text_main": "#faf5ff",
        "text_muted": "#ddd6fe",
        "ok": "#86efac",
        "info": "#fde047",
        "warn": "#fb923c",
        "error": "#fda4af",
    }

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, bg=self.THEME["bg_outer"], padx=24, pady=20)
        self._construir_interfaz()

    def _construir_interfaz(self) -> None:
        tarjeta = tk.Frame(
            self,
            bg=self.THEME["bg_card"],
            padx=28,
            pady=24,
            highlightbackground=self.THEME["border"],
            highlightthickness=2,
        )
        tarjeta.pack(fill="both", expand=True)

        tk.Label(
            tarjeta,
            text="Clasificador de Algoritmos de Búsqueda (ML for Kids)",
            font=("Segoe UI", 15, "bold"),
            bg=self.THEME["bg_card"],
            fg=self.THEME["accent"],
        ).pack(pady=(0, 6))

        tk.Label(
            tarjeta,
            text="Ingresa una frase, algoritmo o palabra:",
            font=("Segoe UI", 10, "bold"),
            bg=self.THEME["bg_card"],
            fg=self.THEME["text_main"],
        ).pack(anchor="w", pady=(8, 4))

        self.entrada_texto = tk.Entry(
            tarjeta,
            font=("Segoe UI", 11),
            bg=self.THEME["bg_input"],
            fg=self.THEME["text_main"],
            insertbackground=self.THEME["accent"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=self.THEME["border"],
        )
        self.entrada_texto.pack(fill="x", ipady=7, pady=(0, 12))
        self.entrada_texto.bind("<Return>", lambda _e: self.probar_frase())

        frame_botones = tk.Frame(tarjeta, bg=self.THEME["bg_card"])
        frame_botones.pack(pady=(0, 12))

        tk.Button(
            frame_botones,
            text="Probar",
            command=self.probar_frase,
            bg=self.THEME["btn_probar"],
            fg="#ffffff",
            activebackground=self.THEME["btn_probar_h"],
            activeforeground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padx=18,
            pady=6,
            relief="flat",
            cursor="hand2",
        ).grid(row=0, column=0, padx=10)

        tk.Button(
            frame_botones,
            text="Borrar",
            command=self.borrar_datos,
            bg=self.THEME["btn_borrar"],
            fg="#ffffff",
            activebackground=self.THEME["btn_borrar_h"],
            activeforeground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padx=18,
            pady=6,
            relief="flat",
            cursor="hand2",
        ).grid(row=0, column=1, padx=10)

        tk.Frame(tarjeta, height=2, bg=self.THEME["border"]).pack(fill="x", pady=10)

        box_res = tk.Frame(
            tarjeta,
            bg=self.THEME["bg_input"],
            padx=18,
            pady=14,
            highlightbackground=self.THEME["border"],
            highlightthickness=1,
        )
        box_res.pack(fill="both", expand=True)

        self.lbl_tipo = tk.Label(
            box_res,
            text="Esperando consulta...",
            font=("Segoe UI", 12, "bold"),
            bg=self.THEME["bg_input"],
            fg=self.THEME["text_muted"],
        )
        self.lbl_tipo.pack(pady=(2, 4))

        self.lbl_porcentaje = tk.Label(
            box_res,
            text="",
            font=("Segoe UI", 11, "bold"),
            bg=self.THEME["bg_input"],
            fg=self.THEME["info"],
        )
        self.lbl_porcentaje.pack(pady=(0, 6))

        self.lbl_detalle = tk.Label(
            box_res,
            text="",
            font=("Segoe UI", 10, "italic"),
            bg=self.THEME["bg_input"],
            fg=self.THEME["text_main"],
            wraplength=680,
            justify="center",
        )
        self.lbl_detalle.pack(pady=2)

    def probar_frase(self) -> None:
        """Envía el texto a Machine Learning for Kids y muestra los resultados."""
        texto = self.entrada_texto.get().strip()

        if not texto:
            messagebox.showwarning("Campo Vacío", "Por favor escribe una frase o palabra para evaluar.")
            return

        if not FRASES_API_KEY.strip() or FRASES_API_KEY == "TU_API_KEY_AQUI":
            messagebox.showerror("Configuración Incompleta", "Debes configurar la clave de Machine Learning for Kids.")
            return

        self.lbl_tipo.config(text="Procesando datos...", fg=self.THEME["info"])
        self.lbl_porcentaje.config(text="")
        self.lbl_detalle.config(text="")
        self.update_idletasks()

        try:
            payload = json.dumps({"data": texto}).encode("utf-8")
            headers = {"Content-Type": "application/json", "User-Agent": "Python-Client"}
            req = urllib.request.Request(FRASES_ENDPOINT_URL, data=payload, headers=headers)

            with urllib.request.urlopen(req, timeout=8) as response:
                resultado_json = json.loads(response.read().decode("utf-8"))

                if isinstance(resultado_json, list) and len(resultado_json) > 0:
                    prediccion = resultado_json[0]
                    etiqueta = prediccion.get("class_name", "Desconocido")
                    confianza = float(prediccion.get("confidence", 0.0))
                    if confianza <= 1.0:
                        confianza *= 100.0

                    clave_norm = etiqueta.strip().lower().replace("-", "_").replace(" ", "_")

                    if confianza < UMBRAL_CONFIANZA or clave_norm in ("desconocido", "sin_clasificar"):
                        nombre_categoria = "Sin Clasificar (Fuera de Etiquetas)"
                        descripcion = (
                            f"La palabra o frase '{texto}' no coincide con claridad con las categorías "
                            f"entrenadas (certeza: {confianza:.2f}%, umbral: {UMBRAL_CONFIANZA:.0f}%)."
                        )
                        color_tipo = self.THEME["warn"]
                    else:
                        nombre_categoria = etiqueta.replace("_", " ").strip().title()
                        descripcion = _obtener_descripcion_algoritmo(etiqueta, nombre_categoria)
                        color_tipo = self.THEME["ok"]

                    self.lbl_tipo.config(text=f"Tipo: {nombre_categoria}", fg=color_tipo)
                    self.lbl_porcentaje.config(text=f"Porcentaje de Certeza: {confianza:.2f}%", fg=self.THEME["info"])
                    self.lbl_detalle.config(text=descripcion)
                else:
                    self.lbl_tipo.config(text="No se pudo obtener una clasificación.", fg=self.THEME["error"])

        except Exception as exc:
            self.lbl_tipo.config(text="Error de conexión con la API.", fg=self.THEME["error"])
            messagebox.showerror("Error de Red / API", f"Ocurrió un error al consultar el modelo:\n{exc}")

    def borrar_datos(self) -> None:
        """Limpia el cuadro de texto y reinicia las etiquetas de resultado."""
        self.entrada_texto.delete(0, tk.END)
        self.lbl_tipo.config(text="Esperando consulta...", fg=self.THEME["text_muted"])
        self.lbl_porcentaje.config(text="")
        self.lbl_detalle.config(text="")


# ==============================================================================
# PANEL SEMÁFORO PYTHON CON SONIDO ("PITIDO") EN EL CONTEO
# ==============================================================================
 
class SemaforoPythonPanel(tk.Frame):
    """Versión Python del semáforo con tiempo estimado por foto en ciclo auto, bloqueo en no asociadas, parpadeo y audio."""

    ESCENARIOS_AUTO = [
        ("Movilidad_Reducida", 35, "PASE_LARGO", "Ciclo automático"),
        ("Peaton_Estandar", 15, "PASE_NORMAL", "Ciclo automático"),
        ("Sin_Peaton", 10, "CALLE_VACIA", "Ciclo automático"),
    ]

    PISTAS_IMAGEN = {
        "Movilidad_Reducida": ("movilidad", "silla", "ruedas", "muletas", "largo", "accesible"),
        "Peaton_Estandar": ("peaton", "peatón", "caminando", "estandar", "estándar", "cruce"),
        "Sin_Peaton": ("vacia", "vacía", "sin_peaton", "sin peaton", "auto", "autos", "calle"),
    }

    ETIQUETAS_PROYECTO = {"movilidad_reducida", "peaton_estandar", "sin_peaton"}
    ETIQUETAS_NO_ASOCIADAS = {
        "no_asociado",
        "no asociado",
        "no_asociada",
        "no asociada",
        "fuera_de_tema",
        "fuera de tema",
        "logo",
        "otro",
        "desconocido",
        "sin_clasificar",
    }

    ESTILOS_TARJETA = {
        "PASE_LARGO": ("#14532d", "#4ade80", "♿ MOVILIDAD REDUCIDA", "Cruce peatonal extendido"),
        "PASE_NORMAL": ("#1e3a8a", "#93c5fd", "🚶 PEATÓN ESTÁNDAR", "Cruce peatonal regular"),
        "CALLE_VACIA": ("#7f1d1d", "#fca5a5", "🛣️ CALLE VACÍA", "Prioridad vehicular activa"),
        "EMERGENCIA": ("#713f12", "#fde047", "🚑 EMERGENCIA VIAL", "Paso prioritario en curso"),
    }

    def __init__(self, parent: tk.Misc):
        super().__init__(parent, bg="#0f172a")
        self.estado_actual = "ESPERA"
        self.tiempo_restante = 0
        self.timer_id: Optional[str] = None
        self.blink_id: Optional[str] = None
        self.blink_visible = True
        self.ciclo_auto_activo = False
        self.indice_auto = 0
        self.imagen_tk = None
        self.ruta_imagen = None
        self.fotos_auto: Dict[str, str] = {}
        self.tiempos_fotos_auto: Dict[str, int] = {}
        self.confianza_actual = 0.0
        self.sonido_activo = tk.BooleanVar(value=True)
        self.btn_ciclo_auto: Optional[tk.Button] = None

        self._configurar_estilos()
        self._construir_interfaz()
        self._aplicar_estado_inicial()
        self.bind("<Destroy>", self._on_destroy, add="+")

    def _on_destroy(self, _event: tk.Event) -> None:
        self._cancelar_timers()

    def _configurar_estilos(self):
        style = ttk.Style(self)
        style.configure("Sem.TNotebook", background="#0f172a", borderwidth=0)
        style.configure(
            "Sem.TNotebook.Tab",
            background="#1e293b",
            foreground="#cbd5e1",
            padding=[14, 7],
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
        )
        style.map(
            "Sem.TNotebook.Tab",
            background=[("selected", "#2563eb")],
            foreground=[("selected", "#ffffff")],
        )
        style.configure("Sem.Dark.TFrame", background="#0f172a")

    def _construir_interfaz(self):
        top_bar = tk.Frame(self, bg="#111827", padx=16, pady=10)
        top_bar.pack(fill="x")

        tk.Label(
            top_bar,
            text="🚦 SIMULADOR DE CRUCE CON AUDIO",
            font=("Segoe UI", 13, "bold"),
            fg="#f8fafc",
            bg="#111827",
        ).pack(side="left")

        tk.Checkbutton(
            top_bar,
            text="🔊 Pitido en conteo",
            variable=self.sonido_activo,
            font=("Segoe UI", 9, "bold"),
            fg="#93c5fd",
            bg="#111827",
            selectcolor="#1e293b",
            activebackground="#111827",
            activeforeground="#ffffff",
        ).pack(side="right")

        self.notebook = ttk.Notebook(self, style="Sem.TNotebook")
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)

        self.tab_simulador = ttk.Frame(self.notebook, style="Sem.Dark.TFrame")
        self.tab_info = ttk.Frame(self.notebook, style="Sem.Dark.TFrame")

        self.notebook.add(self.tab_simulador, text="  Simulador de Cruce  ")
        self.notebook.add(self.tab_info, text="  Scratch → Python & Mejoras  ")

        self._construir_pestana_simulador()
        self._construir_pestana_info()

    def _construir_pestana_simulador(self):
        contenedor = tk.Frame(self.tab_simulador, bg="#0f172a")
        contenedor.pack(fill="both", expand=True, padx=6, pady=6)

        panel_izq = tk.Frame(
            contenedor, bg="#1e293b", padx=14, pady=14,
            highlightbackground="#334155", highlightthickness=1,
        )
        panel_izq.pack(side="left", fill="both", expand=True, padx=(0, 6))

        tk.Label(panel_izq, text="1. Sensor Visual y Clasificación", font=("Segoe UI", 11, "bold"), fg="#f8fafc", bg="#1e293b").pack(anchor="w")
        tk.Label(panel_izq, text="Carga una imagen o dispara un escenario de prueba (umbral mínimo: 75 %).", font=("Segoe UI", 9), fg="#94a3b8", bg="#1e293b").pack(anchor="w", pady=(2, 8))

        marco_img = tk.Frame(panel_izq, bg="#0b1120", height=140, highlightbackground="#475569", highlightthickness=1)
        marco_img.pack(fill="x", pady=(0, 4))
        marco_img.pack_propagate(False)

        self.lbl_preview = tk.Label(
            marco_img,
            text="Sin imagen cargada\n(Usa los botones de prueba o selecciona un archivo)",
            font=("Segoe UI", 9), fg="#64748b", bg="#0b1120",
        )
        self.lbl_preview.pack(expand=True, fill="both")

        self.lbl_estado_img = tk.Label(
            panel_izq,
            text="Estado de imagen: Sin archivo externo",
            font=("Segoe UI", 8, "italic"),
            fg="#94a3b8",
            bg="#1e293b",
            anchor="w",
        )
        self.lbl_estado_img.pack(fill="x", pady=(0, 8))

        fila_img = tk.Frame(panel_izq, bg="#1e293b")
        fila_img.pack(fill="x", pady=(0, 10))

        btn_cargar = tk.Button(
            fila_img, text="📁 Cargar Imagen",
            font=("Segoe UI", 9, "bold"), fg="#ffffff", bg="#2563eb",
            activebackground="#1d4ed8", activeforeground="#ffffff",
            relief="flat", padx=8, pady=5, cursor="hand2", command=self._cargar_imagen,
        )
        btn_cargar.pack(side="left", fill="x", expand=True, padx=(0, 3))

        btn_fotos_auto = tk.Button(
            fila_img, text="🖼️ Elegir Fotos Auto",
            font=("Segoe UI", 9, "bold"), fg="#ffffff", bg="#7c3aed",
            activebackground="#6d28d9", activeforeground="#ffffff",
            relief="flat", padx=8, pady=5, cursor="hand2", command=self._seleccionar_fotos_ciclo_auto,
        )
        btn_fotos_auto.pack(side="left", fill="x", expand=True, padx=(3, 0))

        tk.Label(panel_izq, text="Simular Detección de Clase:", font=("Segoe UI", 10, "bold"), fg="#e2e8f0", bg="#1e293b").pack(anchor="w", pady=(0, 4))

        grid_clases = tk.Frame(panel_izq, bg="#1e293b")
        grid_clases.pack(fill="x", pady=(0, 8))

        btn_mov = tk.Button(
            grid_clases, text="♿ Movilidad Reducida (35s)",
            font=("Segoe UI", 9, "bold"), fg="#052e16", bg="#4ade80", activebackground="#22c55e",
            relief="flat", pady=6, cursor="hand2",
            command=lambda: self._simular_deteccion("Movilidad_Reducida", 35, "PASE_LARGO", origen="Botón prueba"),
        )
        btn_mov.pack(fill="x", pady=2)

        btn_peaton = tk.Button(
            grid_clases, text="🚶 Peatón Estándar (15s)",
            font=("Segoe UI", 9, "bold"), fg="#052e16", bg="#86efac", activebackground="#4ade80",
            relief="flat", pady=6, cursor="hand2",
            command=lambda: self._simular_deteccion("Peaton_Estandar", 15, "PASE_NORMAL", origen="Botón prueba"),
        )
        btn_peaton.pack(fill="x", pady=2)

        btn_vacia = tk.Button(
            grid_clases, text="🛣️ Calle Vacía — Prioridad Autos (10s rojo)",
            font=("Segoe UI", 9, "bold"), fg="#fef2f2", bg="#ef4444", activebackground="#dc2626",
            relief="flat", pady=6, cursor="hand2",
            command=lambda: self._simular_deteccion("Sin_Peaton", 10, "CALLE_VACIA", origen="Botón prueba"),
        )
        btn_vacia.pack(fill="x", pady=2)

        fila_extra = tk.Frame(panel_izq, bg="#1e293b")
        fila_extra.pack(fill="x", pady=(4, 0))

        self.btn_ciclo_auto = tk.Button(
            fila_extra, text="🔄 Ciclo Auto: OFF",
            font=("Segoe UI", 9, "bold"), fg="#f8fafc", bg="#0284c7", activebackground="#0369a1",
            relief="flat", pady=5, cursor="hand2", command=self._alternar_ciclo_auto,
        )
        self.btn_ciclo_auto.pack(side="left", fill="x", expand=True, padx=(0, 3))

        btn_emergencia = tk.Button(
            fila_extra, text="🚑 Emergencia Vial",
            font=("Segoe UI", 9, "bold"), fg="#1e1b4b", bg="#facc15", activebackground="#eab308",
            relief="flat", pady=5, cursor="hand2", command=self._activar_emergencia,
        )
        btn_emergencia.pack(side="left", fill="x", expand=True, padx=(3, 3))

        btn_detener = tk.Button(
            fila_extra, text="⏹ Detener",
            font=("Segoe UI", 9, "bold"), fg="#f8fafc", bg="#475569", activebackground="#334155",
            relief="flat", pady=5, cursor="hand2", command=self._detener_ciclo,
        )
        btn_detener.pack(side="left", fill="x", expand=True, padx=(3, 0))

        self.lbl_confianza = tk.Label(
            panel_izq, text="Última clase: — | Confianza: —",
            font=("Segoe UI", 9), fg="#cbd5e1", bg="#1e293b",
        )
        self.lbl_confianza.pack(anchor="w", pady=(8, 0))

        panel_der = tk.Frame(
            contenedor, bg="#1e293b", padx=14, pady=14,
            highlightbackground="#334155", highlightthickness=1,
        )
        panel_der.pack(side="right", fill="both", expand=True, padx=(6, 0))

        tk.Label(panel_der, text="2. Control de Señalización en Tiempo Real", font=("Segoe UI", 11, "bold"), fg="#f8fafc", bg="#1e293b").pack(anchor="w", pady=(0, 8))

        semaforos_row = tk.Frame(panel_der, bg="#1e293b")
        semaforos_row.pack(fill="x")

        box_peaton = tk.Frame(semaforos_row, bg="#0b1120", padx=12, pady=10, highlightbackground="#334155", highlightthickness=1)
        box_peaton.pack(side="left", fill="both", expand=True, padx=(0, 5))
        tk.Label(box_peaton, text="PEATONAL", font=("Segoe UI", 9, "bold"), fg="#94a3b8", bg="#0b1120").pack()
        self.canvas_peaton = tk.Canvas(box_peaton, width=84, height=130, bg="#111827", highlightthickness=0)
        self.canvas_peaton.pack(pady=4)
        self.luz_peaton_roja = self.canvas_peaton.create_oval(18, 10, 66, 58, fill="#3f1d1d", outline="#7f1d1d", width=2)
        self.luz_peaton_verde = self.canvas_peaton.create_oval(18, 68, 66, 116, fill="#143322", outline="#166534", width=2)
        self.lbl_estado_peaton = tk.Label(box_peaton, text="ALTO", font=("Segoe UI", 10, "bold"), fg="#f87171", bg="#0b1120")
        self.lbl_estado_peaton.pack()

        box_auto = tk.Frame(semaforos_row, bg="#0b1120", padx=12, pady=10, highlightbackground="#334155", highlightthickness=1)
        box_auto.pack(side="left", fill="both", expand=True, padx=(5, 0))
        tk.Label(box_auto, text="VEHICULAR", font=("Segoe UI", 9, "bold"), fg="#94a3b8", bg="#0b1120").pack()
        self.canvas_auto = tk.Canvas(box_auto, width=84, height=130, bg="#111827", highlightthickness=0)
        self.canvas_auto.pack(pady=4)
        self.luz_auto_roja = self.canvas_auto.create_oval(18, 10, 66, 58, fill="#3f1d1d", outline="#7f1d1d", width=2)
        self.luz_auto_verde = self.canvas_auto.create_oval(18, 68, 66, 116, fill="#143322", outline="#166534", width=2)
        self.lbl_estado_auto = tk.Label(box_auto, text="CIRCULE", font=("Segoe UI", 10, "bold"), fg="#4ade80", bg="#0b1120")
        self.lbl_estado_auto.pack()

        contador_box = tk.Frame(panel_der, bg="#0b1120", padx=12, pady=8, highlightbackground="#334155", highlightthickness=1)
        contador_box.pack(fill="x", pady=10)
        tk.Label(contador_box, text="TIEMPO RESTANTE", font=("Segoe UI", 9, "bold"), fg="#94a3b8", bg="#0b1120").pack()
        self.lbl_tiempo = tk.Label(contador_box, text="0 s", font=("Segoe UI", 24, "bold"), fg="#38bdf8", bg="#0b1120")
        self.lbl_tiempo.pack()
        self.barra_progreso = ttk.Progressbar(contador_box, orient="horizontal", mode="determinate", maximum=35)
        self.barra_progreso.pack(fill="x", pady=(4, 2))

        tk.Label(panel_der, text="Registro de Decisiones", font=("Segoe UI", 10, "bold"), fg="#e2e8f0", bg="#1e293b").pack(anchor="w", pady=(2, 3))
        self.txt_log = tk.Text(panel_der, height=5, bg="#0b1120", fg="#cbd5e1", font=("Consolas", 9), relief="flat", state="disabled", padx=8, pady=5)
        self.txt_log.pack(fill="both", expand=True)

    def _construir_pestana_info(self):
        lienzo_frame = tk.Frame(self.tab_info, bg="#0f172a")
        lienzo_frame.pack(fill="both", expand=True, padx=6, pady=6)

        canvas = tk.Canvas(lienzo_frame, bg="#0f172a", highlightthickness=0)
        scrollbar = ttk.Scrollbar(lienzo_frame, orient="vertical", command=canvas.yview)
        contenido = tk.Frame(canvas, bg="#1e293b", padx=20, pady=18)

        contenido.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=contenido, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        bloques = [
            (
                "Origen del Proyecto en Scratch (Idea Principal)",
                "El proyecto nació en Scratch 3.0 con Machine Learning for Kids para resolver semáforos peatonales de tiempo fijo. "
                "Se entrenaron tres clases visuales —Movilidad_Reducida (35 s de pase), Peaton_Estandar (15 s de pase) y Sin_Peaton "
                "(prioridad vehicular con luz roja peatonal)— separando el objeto que evalúa la imagen del objeto que muestra las luces "
                "mediante mensajes y cuentas regresivas.",
            ),
            (
                "Cómo Mejora Ahora en Python",
                "• Control de tiempo no bloqueante con after() sin congelar la interfaz.\n"
                "• Tiempo estimado configurable por foto en el ciclo automático y bloqueo de conteo en imágenes no asociadas.\n"
                "• Parpadeo preventivo en los últimos 3 segundos y pitido en el conteo.",
            ),
            (
                "Conexión con Machine Learning for Kids",
                "Usa ml4k_client.py para consultar tu endpoint si configuras ML4K_API_KEY, o funciona en modo simulación local si no hay clave.",
            ),
        ]

        for titulo, texto in bloques:
            tk.Label(contenido, text=titulo, font=("Segoe UI", 11, "bold"), fg="#93c5fd", bg="#1e293b", anchor="w").pack(fill="x", pady=(0, 4))
            tk.Label(contenido, text=texto, font=("Segoe UI", 9), fg="#e2e8f0", bg="#1e293b", justify="left", wraplength=740, anchor="w").pack(fill="x", pady=(0, 14))

    def _actualizar_boton_ciclo_auto(self):
        if self.btn_ciclo_auto is None:
            return
        if self.ciclo_auto_activo:
            self.btn_ciclo_auto.config(text="🔄 Ciclo Auto: ON", bg="#16a34a", activebackground="#15803d")
        else:
            self.btn_ciclo_auto.config(text="🔄 Ciclo Auto: OFF", bg="#0284c7", activebackground="#0369a1")

    def _estimar_segundos_desde_nombre(self, nombre_archivo: str, por_defecto: int) -> int:
        bajo = nombre_archivo.lower()
        if any(p in bajo for p in self.PISTAS_IMAGEN["Movilidad_Reducida"]):
            return 35
        if any(p in bajo for p in self.PISTAS_IMAGEN["Sin_Peaton"]):
            return 10
        if any(p in bajo for p in self.PISTAS_IMAGEN["Peaton_Estandar"]):
            return 15
        return por_defecto

    def _es_imagen_asociada(self, nombre_archivo: str, etiqueta: str) -> bool:
        clave_etiqueta = etiqueta.strip().lower().replace("-", "_").replace(" ", "_")
        if clave_etiqueta in self.ETIQUETAS_NO_ASOCIADAS or etiqueta.strip().lower() in self.ETIQUETAS_NO_ASOCIADAS:
            return False

        bajo = nombre_archivo.lower()
        todas_pistas = [p for pistas in self.PISTAS_IMAGEN.values() for p in pistas]
        coincide_nombre = any(p in bajo for p in todas_pistas)
        coincide_etiqueta = clave_etiqueta in self.ETIQUETAS_PROYECTO
        return coincide_nombre and coincide_etiqueta

    def _seleccionar_fotos_ciclo_auto(self):
        from tkinter import simpledialog

        etiquetas_orden = [
            ("Movilidad_Reducida", "Movilidad Reducida", 35),
            ("Peaton_Estandar", "Peatón Estándar", 15),
            ("Sin_Peaton", "Calle Vacía", 10),
        ]
        asignadas = []
        for etiqueta, titulo_escenario, seg_defecto in etiquetas_orden:
            ruta = filedialog.askopenfilename(
                title=f"Elegir foto para: {titulo_escenario}",
                filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"), ("Todos los archivos", "*.*")],
            )
            if ruta:
                nombre_base = os.path.basename(ruta)
                seg_sugerido = self.tiempos_fotos_auto.get(
                    etiqueta, self._estimar_segundos_desde_nombre(nombre_base, seg_defecto)
                )
                seg_elegido = simpledialog.askinteger(
                    "Tiempo estimado de la imagen",
                    f"Segundos estimados para '{nombre_base}' ({titulo_escenario}):",
                    initialvalue=seg_sugerido,
                    minvalue=3,
                    maxvalue=120,
                    parent=self,
                )
                segundos_finales = seg_elegido if seg_elegido is not None else seg_sugerido
                self.fotos_auto[etiqueta] = ruta
                self.tiempos_fotos_auto[etiqueta] = segundos_finales
                asignadas.append(f"{titulo_escenario}: {nombre_base} ({segundos_finales}s)")

        if asignadas:
            self._registrar_log("Fotos y tiempos del ciclo auto actualizados → " + " | ".join(asignadas))
        else:
            self._registrar_log("No se seleccionaron fotos nuevas para el ciclo automático.")

    def _buscar_imagen_local_escenario(self, etiqueta: str) -> Optional[str]:
        if etiqueta in self.fotos_auto and os.path.exists(self.fotos_auto[etiqueta]):
            return self.fotos_auto[etiqueta]

        pistas = self.PISTAS_IMAGEN.get(etiqueta, ())
        extensiones = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")
        try:
            for nombre in sorted(os.listdir(BASE_DIR)):
                bajo = nombre.lower()
                if bajo.endswith(extensiones) and any(p in bajo for p in pistas):
                    return os.path.join(BASE_DIR, nombre)
        except Exception:
            pass
        return None

    def _crear_miniatura_escenario(self, etiqueta: str, estado: str):
        bg_hex, fg_hex, titulo, subtitulo = self.ESTILOS_TARJETA.get(
            estado, ("#1e293b", "#e2e8f0", etiqueta, "Escenario activo")
        )
        if PIL_AVAILABLE:
            try:
                from PIL import ImageDraw
                img = Image.new("RGB", (300, 135), bg_hex)
                draw = ImageDraw.Draw(img)
                draw.rectangle([8, 8, 292, 127], outline=fg_hex, width=2)
                draw.text((20, 35), titulo, fill=fg_hex)
                draw.text((20, 70), subtitulo, fill="#f8fafc")
                self.imagen_tk = ImageTk.PhotoImage(img)
                self.lbl_preview.config(image=self.imagen_tk, text="")
                return
            except Exception:
                pass

        self.imagen_tk = None
        self.lbl_preview.config(
            image="",
            text=f"{titulo}\n{subtitulo}",
            fg=fg_hex,
            bg=bg_hex,
        )

    def _actualizar_imagen_escenario(self, etiqueta: str, estado: str, ruta_forzada: Optional[str] = None) -> None:
        ruta_objetivo = ruta_forzada or self._buscar_imagen_local_escenario(etiqueta)
        if ruta_objetivo and PIL_AVAILABLE:
            try:
                img = Image.open(ruta_objetivo)
                img.thumbnail((300, 135))
                self.imagen_tk = ImageTk.PhotoImage(img)
                self.ruta_imagen = ruta_objetivo
                self.lbl_preview.config(image=self.imagen_tk, text="", bg="#0b1120")
                return
            except Exception:
                pass

        self.ruta_imagen = ruta_objetivo
        self._crear_miniatura_escenario(etiqueta, estado)

    def _registrar_log(self, mensaje):
        self.txt_log.configure(state="normal")
        self.txt_log.insert("end", f"• {mensaje}\n")
        self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    def _aplicar_estado_inicial(self):
        self._cancelar_timers()
        self.estado_actual = "ESPERA"
        self.tiempo_restante = 0
        self._pintar_luces(peaton_verde=False, auto_verde=True)
        self.lbl_estado_peaton.config(text="ALTO", fg="#f87171")
        self.lbl_estado_auto.config(text="CIRCULE", fg="#4ade80")
        self.lbl_tiempo.config(text="0 s", fg="#38bdf8")
        self.barra_progreso.config(maximum=10, value=0)
        self._registrar_log("Sistema iniciado en estado base (Peatonal: Rojo | Vehicular: Verde).")

    def _pintar_luces(self, peaton_verde, auto_verde, peaton_apagado=False, auto_apagado=False):
        if peaton_verde:
            color_p_verde = "#143322" if peaton_apagado else "#22c55e"
            color_p_roja = "#3f1d1d"
        else:
            color_p_verde = "#143322"
            color_p_roja = "#3f1d1d" if peaton_apagado else "#ef4444"

        if auto_verde:
            color_a_verde = "#143322" if auto_apagado else "#22c55e"
            color_a_roja = "#3f1d1d"
        else:
            color_a_verde = "#143322"
            color_a_roja = "#3f1d1d" if auto_apagado else "#ef4444"

        self.canvas_peaton.itemconfig(self.luz_peaton_roja, fill=color_p_roja)
        self.canvas_peaton.itemconfig(self.luz_peaton_verde, fill=color_p_verde)
        self.canvas_auto.itemconfig(self.luz_auto_roja, fill=color_a_roja)
        self.canvas_auto.itemconfig(self.luz_auto_verde, fill=color_a_verde)

    def _detener_parpadeo(self):
        if self.blink_id is not None:
            try:
                self.after_cancel(self.blink_id)
            except Exception:
                pass
            self.blink_id = None
        self.blink_visible = True

    def _paso_parpadeo(self):
        if self.estado_actual == "ESPERA" or self.tiempo_restante > 3:
            self._detener_parpadeo()
            return

        self.blink_visible = not self.blink_visible
        apagado = not self.blink_visible
        peaton_verde = self.estado_actual in ("PASE_LARGO", "PASE_NORMAL")
        auto_verde = not peaton_verde

        self._pintar_luces(
            peaton_verde=peaton_verde,
            auto_verde=auto_verde,
            peaton_apagado=apagado if peaton_verde else False,
            auto_apagado=apagado if auto_verde else False,
        )
        self.blink_id = self.after(180, self._paso_parpadeo)

    def _actualizar_parpadeo(self):
        if self.estado_actual != "ESPERA" and 0 < self.tiempo_restante <= 3:
            if self.blink_id is None:
                self._paso_parpadeo()
        else:
            self._detener_parpadeo()
            if self.estado_actual != "ESPERA":
                peaton_verde = self.estado_actual in ("PASE_LARGO", "PASE_NORMAL")
                self._pintar_luces(peaton_verde=peaton_verde, auto_verde=not peaton_verde)

    def _alternar_ciclo_auto(self):
        self.ciclo_auto_activo = not self.ciclo_auto_activo
        self._actualizar_boton_ciclo_auto()
        if self.ciclo_auto_activo:
            self._registrar_log("Ciclo automático activado.")
            if self.estado_actual == "ESPERA":
                self._lanzar_siguiente_escenario_auto()
        else:
            self._registrar_log("Ciclo automático desactivado.")

    def _lanzar_siguiente_escenario_auto(self):
        if not self.ciclo_auto_activo:
            return
        etiqueta, segundos_base, estado, origen = self.ESCENARIOS_AUTO[self.indice_auto]
        self.indice_auto = (self.indice_auto + 1) % len(self.ESCENARIOS_AUTO)
        segundos = self.tiempos_fotos_auto.get(etiqueta, segundos_base)
        self._simular_deteccion(etiqueta, segundos, estado, origen=origen)

    def _cargar_imagen(self):
        ruta = filedialog.askopenfilename(
            title="Seleccionar imagen de prueba",
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"), ("Todos los archivos", "*.*")],
        )
        if not ruta:
            return

        nombre = os.path.basename(ruta)
        nombre_low = nombre.lower()
        if any(k in nombre_low for k in ("no_asociado", "no asociado", "logo", "otro", "fuera")):
            etiqueta_inferida = "No_Asociado"
        elif "movilidad" in nombre_low or "silla" in nombre_low or "largo" in nombre_low:
            etiqueta_inferida = "Movilidad_Reducida"
        elif "vacia" in nombre_low or "sin" in nombre_low or "auto" in nombre_low:
            etiqueta_inferida = "Sin_Peaton"
        elif "peaton" in nombre_low or "peatón" in nombre_low or "caminando" in nombre_low or "estandar" in nombre_low or "estándar" in nombre_low:
            etiqueta_inferida = "Peaton_Estandar"
        else:
            etiqueta_inferida = "No_Asociado"

        resultado = clasificar_imagen_ml4k(ruta, etiqueta_simulada=etiqueta_inferida)
        etiqueta = resultado["etiqueta"]
        confianza = resultado["confianza"]
        origen = resultado["origen"]

        asociada = self._es_imagen_asociada(nombre, etiqueta)
        if not asociada:
            self._cancelar_timers()
            self.estado_actual = "ESPERA"
            self.tiempo_restante = 0
            self.barra_progreso.config(value=0)
            self.lbl_tiempo.config(text="0 s", fg="#38bdf8")
            self._pintar_luces(peaton_verde=False, auto_verde=True)
            self.lbl_estado_peaton.config(text="ALTO", fg="#f87171")
            self.lbl_estado_auto.config(text="CIRCULE", fg="#4ade80")
            self.lbl_estado_img.config(text=f"Imagen no asociada al proyecto ({nombre})", fg="#fb923c")
            self.lbl_confianza.config(text=f"Última clase: No asociada | Confianza: {confianza}% ({origen})")
            self._registrar_log(f"Imagen no asociada al proyecto ({nombre}): no se inicia conteo.")

            if PIL_AVAILABLE:
                try:
                    img = Image.open(ruta)
                    img.thumbnail((300, 135))
                    self.imagen_tk = ImageTk.PhotoImage(img)
                    self.ruta_imagen = ruta
                    self.lbl_preview.config(image=self.imagen_tk, text="", bg="#0b1120")
                except Exception:
                    self.imagen_tk = None
                    self.lbl_preview.config(image="", text=f"Imagen no asociada al proyecto\n({nombre})", fg="#fb923c", bg="#0b1120")
            else:
                self.imagen_tk = None
                self.lbl_preview.config(image="", text=f"Imagen no asociada al proyecto\n({nombre})", fg="#fb923c", bg="#0b1120")
            return

        self.lbl_estado_img.config(text=f"Imagen asociada: {nombre}", fg="#86efac")
        segs_img = self._estimar_segundos_desde_nombre(nombre, 15)

        if etiqueta == "Movilidad_Reducida":
            self._simular_deteccion("Movilidad_Reducida", max(segs_img, 20), "PASE_LARGO", confianza, origen, ruta_imagen=ruta)
        elif etiqueta == "Sin_Peaton":
            self._simular_deteccion("Sin_Peaton", min(segs_img, 15), "CALLE_VACIA", confianza, origen, ruta_imagen=ruta)
        else:
            self._simular_deteccion("Peaton_Estandar", segs_img, "PASE_NORMAL", confianza, origen, ruta_imagen=ruta)

    def _simular_deteccion(self, etiqueta, segundos, estado, confianza=None, origen="Simulador local", ruta_imagen=None):
        if confianza is None:
            confianza = round(random.uniform(84.0, 97.0), 1)

        if confianza < 75.0:
            self._registrar_log(f"Confianza baja ({confianza}%) en {etiqueta} [{origen}]. Se mantiene estado seguro.")
            return

        self._cancelar_timers()
        self.estado_actual = estado
        self.tiempo_restante = segundos
        self.confianza_actual = confianza
        self.barra_progreso.config(maximum=segundos, value=segundos)
        self.lbl_confianza.config(text=f"Última clase: {etiqueta} | Confianza: {confianza}% ({origen})")
        self._actualizar_imagen_escenario(etiqueta, estado, ruta_forzada=ruta_imagen)

        if ruta_imagen is None:
            encontrada = self._buscar_imagen_local_escenario(etiqueta)
            if encontrada:
                self.lbl_estado_img.config(text=f"Escenario {etiqueta}: {os.path.basename(encontrada)} ({segundos}s)", fg="#93c5fd")
            else:
                self.lbl_estado_img.config(text=f"Escenario {etiqueta}: tarjeta visual ({segundos}s)", fg="#94a3b8")
        else:
            self.lbl_estado_img.config(text=f"Imagen: {os.path.basename(ruta_imagen)} ({segundos}s)", fg="#86efac")

        if estado in ("PASE_LARGO", "PASE_NORMAL"):
            self._pintar_luces(peaton_verde=True, auto_verde=False)
            self.lbl_estado_peaton.config(text="PASE", fg="#4ade80")
            self.lbl_estado_auto.config(text="ALTO", fg="#f87171")
            self.lbl_tiempo.config(fg="#4ade80")
            self._registrar_log(f"{etiqueta} ({confianza}%, {origen}) → Pase peatonal por {segundos}s.")
        else:
            self._pintar_luces(peaton_verde=False, auto_verde=True)
            self.lbl_estado_peaton.config(text="ALTO", fg="#f87171")
            self.lbl_estado_auto.config(text="CIRCULE", fg="#4ade80")
            self.lbl_tiempo.config(fg="#f87171")
            self._registrar_log(f"{etiqueta} ({confianza}%, {origen}) → Prioridad vehicular ({segundos}s rojo peatonal).")

        self._actualizar_cuenta()

    def _activar_emergencia(self):
        if self.ciclo_auto_activo:
            self.ciclo_auto_activo = False
            self._actualizar_boton_ciclo_auto()
        self._cancelar_timers()
        self.estado_actual = "EMERGENCIA"
        self.tiempo_restante = 12
        self.barra_progreso.config(maximum=12, value=12)
        self.lbl_estado_img.config(text="Modo emergencia vial activo", fg="#facc15")
        self._actualizar_imagen_escenario("Emergencia", "EMERGENCIA")
        self._pintar_luces(peaton_verde=False, auto_verde=True)
        self.lbl_estado_peaton.config(text="ALTO", fg="#f87171")
        self.lbl_estado_auto.config(text="EMERGENCIA", fg="#facc15")
        self.lbl_tiempo.config(fg="#facc15")
        self._registrar_log("🚑 Emergencia vial activada: paso libre prioritario por 12s.")
        self._actualizar_cuenta()

    def _detener_ciclo(self):
        if self.ciclo_auto_activo:
            self.ciclo_auto_activo = False
            self._actualizar_boton_ciclo_auto()
        self._cancelar_timers()
        self.estado_actual = "ESPERA"
        self.tiempo_restante = 0
        self.barra_progreso.config(value=0)
        self._pintar_luces(peaton_verde=False, auto_verde=True)
        self.lbl_estado_peaton.config(text="ALTO", fg="#f87171")
        self.lbl_estado_auto.config(text="CIRCULE", fg="#4ade80")
        self.lbl_tiempo.config(text="0 s", fg="#38bdf8")
        self._registrar_log("Ciclo detenido manualmente.")

    def _cancelar_timers(self):
        if self.timer_id is not None:
            try:
                self.after_cancel(self.timer_id)
            except Exception:
                pass
            self.timer_id = None
        self._detener_parpadeo()

    def _emitir_pitido_conteo(self, restante: int) -> None:
        if not self.sonido_activo.get():
            return
        if restante == 0:
            reproducir_pitido(520, 180)
        elif self.estado_actual == "EMERGENCIA":
            reproducir_pitido(1320, 75)
        elif restante <= 3:
            reproducir_pitido(1150, 85)
        elif self.estado_actual in ("PASE_LARGO", "PASE_NORMAL") and restante <= 5:
            reproducir_pitido(1040, 80)
        else:
            reproducir_pitido(780, 60)

    def _actualizar_cuenta(self):
        self.lbl_tiempo.config(text=f"{self.tiempo_restante} s")
        self.barra_progreso.config(value=self.tiempo_restante)
        self._actualizar_parpadeo()
        self._emitir_pitido_conteo(self.tiempo_restante)

        if self.tiempo_restante > 0:
            self.tiempo_restante -= 1
            self.timer_id = self.after(1000, self._actualizar_cuenta)
        else:
            self._detener_parpadeo()
            self._pintar_luces(peaton_verde=False, auto_verde=True)
            self.lbl_estado_peaton.config(text="ALTO", fg="#f87171")
            self.lbl_estado_auto.config(text="CIRCULE", fg="#4ade80")
            self.lbl_tiempo.config(fg="#38bdf8")
            self.estado_actual = "ESPERA"
            self._registrar_log("Ciclo finalizado → Semáforo peatonal en rojo y vía lista.")
            if self.ciclo_auto_activo:
                self.timer_id = self.after(700, self._lanzar_siguiente_escenario_auto)
                
# ==============================================================================
# APLICACIÓN PRINCIPAL INTEGRADA (AppIA)
# ==============================================================================
class AppIA(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Plataforma de Inteligencia Artificial v2.0")
        self.geometry("1220x780")
        self.minsize(1020, 700)
        self.config(bg="#0f172a")

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Vertical.TScrollbar",
            background="#334155",
            troughcolor="#1e293b",
            bordercolor="#1e293b",
            arrowcolor="#f8fafc",
        )

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.sidebar = tk.Frame(self, bg="#1e293b", width=265)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        frame_logo = tk.Frame(self.sidebar, bg="#1e293b")
        frame_logo.pack(fill="x", pady=(18, 12), padx=18)

        tk.Label(frame_logo, text="⚡", font=("Segoe UI", 22), fg="#38bdf8", bg="#1e293b").pack(side="left")
        tk.Label(frame_logo, text="IA Portal", font=("Segoe UI", 18, "bold"), fg="#f8fafc", bg="#1e293b").pack(side="left", padx=10)

        self.content_area = tk.Frame(self, bg="#0f172a")
        self.content_area.grid(row=0, column=1, sticky="nsew", padx=20, pady=18)

        secciones = [
            ("🏠   Inicio / Qué es IA", self.show_ia),
            ("📜   Antecedentes", self.show_antecedentes),
            ("💡   Sistema Inteligente", self.show_sistema_inteligente),
            ("🚦   Semáforo Scratch (.sb3)", self.show_semaforo),
            ("🤖   Producto 2: Ruta A*", self.show_producto2_astar),
            ("🔎   Clasificador por Frases (ML4K)", self.show_clasificador_frases),
            ("🔊   Semáforo Python + Audio", self.show_semaforo_python),
            ("🌿   Ramas de la IA", self.show_ramas),
            ("📊   Clasificación IA", self.show_clasificacion),
            ("🔍   Algoritmos de Búsqueda", self.show_algoritmos_busqueda),
            ("📈   Clasif. de Búsqueda", self.show_clasificacion_busqueda),
            ("📖   Ensayo Académico", self.show_ensayo),
            ("📚   Glosario de Términos", self.show_glosario),
        ]

        self.botones_sidebar = []
        for idx, (texto, comando) in enumerate(secciones):
            btn = tk.Button(
                self.sidebar,
                text=texto,
                command=lambda c=comando, i=idx: self.seleccionar_pestaña(c, i),
                font=("Segoe UI", 9, "bold"),
                fg="#94a3b8",
                bg="#1e293b",
                activebackground="#334155",
                activeforeground="#ffffff",
                relief="flat",
                anchor="w",
                padx=14,
                pady=6,
                cursor="hand2",
                bd=0,
            )
            btn.pack(fill="x", pady=1, padx=8)
            self.botones_sidebar.append(btn)

        self.var_busqueda = tk.StringVar()
        self.var_busqueda.trace_add("write", lambda *args: self.buscar_glosario())

        self.seleccionar_pestaña(self.show_ia, 0)

    def seleccionar_pestaña(self, comando, indice):
        for i, btn in enumerate(self.botones_sidebar):
            btn.config(bg="#0284c7" if i == indice else "#1e293b", fg="#ffffff" if i == indice else "#94a3b8")

        for widget in self.content_area.winfo_children():
            widget.destroy()

        comando()

    def crear_card_base(self, titulo_seccion):
        header_frame = tk.Frame(self.content_area, bg="#0f172a")
        header_frame.pack(fill="x", pady=(0, 12))

        tk.Label(
            header_frame,
            text=titulo_seccion,
            font=("Segoe UI", 19, "bold"),
            fg="#f8fafc",
            bg="#0f172a",
            anchor="w",
        ).pack(side="left")

        card = tk.Frame(self.content_area, bg="#1e293b", bd=0)
        card.pack(fill="both", expand=True)
        return card

    # 1. INICIO / QUÉ ES IA
    def show_ia(self):
        card = self.crear_card_base("¿Qué es la Inteligencia Artificial?")
        contenedor_texto = tk.Frame(card, bg="#1e293b", padx=35, pady=35)
        contenedor_texto.pack(fill="both", expand=True)

        texto_intro = (
            "La Inteligencia Artificial (IA) es un campo interdisciplinario de la ciencia y la tecnología "
            "dedicado al diseño de sistemas capaces de realizar tareas que simulan la inteligencia humana.\n\n"
            "Entre sus aplicaciones destacan la resolución de problemas complejos, el aprendizaje autónomo, "
            "el procesamiento del lenguaje natural, el reconocimiento de patrones visuales y la toma estratégica de decisiones."
        )
        tk.Label(
            contenedor_texto, text=texto_intro, font=("Segoe UI", 12),
            fg="#cbd5e1", bg="#1e293b", wraplength=780, justify="left"
        ).pack(anchor="w", pady=(0, 25))

        frame_link = tk.Frame(contenedor_texto, bg="#0f172a", padx=20, pady=18)
        frame_link.pack(fill="x")
        tk.Label(frame_link, text="📄 Documento académico de referencia:", font=("Segoe UI", 10, "bold"), fg="#38bdf8", bg="#0f172a").pack(anchor="w")

        url = "https://ciencialatina.org/index.php/cienciala/article/view/16468/23559"
        tk.Button(
            frame_link, text=url, font=("Segoe UI", 10, "underline"),
            fg="#f1f5f9", bg="#0f172a", activeforeground="#38bdf8", activebackground="#0f172a",
            bd=0, cursor="hand2", command=lambda: webbrowser.open_new_tab(url)
        ).pack(anchor="w", pady=(5, 0))

    # 2. ANTECEDENTES
    def show_antecedentes(self):
        card = self.crear_card_base("Antecedentes y Línea del Tiempo")
        ruta_img = os.path.join(BASE_DIR, "lineadetiempo.png")
        try:
            img = Image.open(ruta_img)
            img = img.resize((820, 500), Image.Resampling.LANCZOS)
            self.img_linea = ImageTk.PhotoImage(img)
            tk.Label(card, image=self.img_linea, bg="#1e293b").pack(expand=True, pady=10)
        except Exception:
            self.mostrar_placeholder(card, "lineadetiempo.png")

    # 3. SISTEMA INTELIGENTE
    def show_sistema_inteligente(self):
        card = self.crear_card_base("Sistema Inteligente")
        scroll = ttk.Scrollbar(card)
        scroll.pack(side="right", fill="y")

        canvas = tk.Canvas(card, bg="#1e293b", yscrollcommand=scroll.set, highlightthickness=0)
        canvas.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        scroll.config(command=canvas.yview)

        frame_contenido = tk.Frame(canvas, bg="#1e293b")
        canvas.create_window((0, 0), window=frame_contenido, anchor="nw")

        texto_def = (
            "Un sistema inteligente es un sistema capaz de percibir su entorno, "
            "razonar sobre lo que percibe y actuar para lograr un objetivo, mejorando con la experiencia."
        )
        tk.Label(frame_contenido, text=texto_def, font=("Segoe UI", 12, "bold"), fg="#38bdf8", bg="#1e293b", wraplength=760, justify="left").pack(anchor="w", pady=(0, 18))

        caracteristicas = [
            ("Entorno", "Todo lo externo con lo que interactúa (usuarios, objetos, datos, otros sistemas)."),
            ("Percepción", "Recoge información mediante sensores o datos de entrada."),
            ("Razonamiento", "Analiza esa información y decide qué hacer."),
            ("Aprendizaje", "Ajusta sus decisiones con datos y resultados anteriores, y por eso se conecta en ambos sentidos con el razonamiento."),
            ("Acción", "Ejecuta la respuesta sobre el entorno, que a su vez cambia y genera nueva información.")
        ]

        for item, desc in caracteristicas:
            f_item = tk.Frame(frame_contenido, bg="#0f172a", padx=15, pady=10)
            f_item.pack(fill="x", pady=4)
            tk.Label(f_item, text=f"• {item}:", font=("Segoe UI", 10, "bold"), fg="#38bdf8", bg="#0f172a").pack(side="left", anchor="n")
            tk.Label(f_item, text=f"{desc}", font=("Segoe UI", 10), fg="#cbd5e1", bg="#0f172a", wraplength=640, justify="left").pack(side="left", padx=(5, 0), anchor="w")

        frame_esquema = tk.Frame(frame_contenido, bg="#1e293b")
        frame_esquema.pack(fill="x", pady=10)

        def toggle_esquema():
            if frame_esquema.winfo_children():
                for widget in frame_esquema.winfo_children():
                    widget.destroy()
                btn_esquema.config(text="📊 Mostrar Esquema General", bg="#0284c7")
            else:
                ruta_img = os.path.join(BASE_DIR, "SI.png")
                try:
                    img = Image.open(ruta_img)
                    img = img.resize((750, 420), Image.Resampling.LANCZOS)
                    self.img_si = ImageTk.PhotoImage(img)
                    tk.Label(frame_esquema, image=self.img_si, bg="#1e293b").pack(pady=10)
                    btn_esquema.config(text="🙈 Ocultar Esquema", bg="#475569")
                except Exception:
                    self.mostrar_placeholder(frame_esquema, "SI.png")
                    btn_esquema.config(text="🙈 Ocultar Esquema", bg="#475569")
            frame_contenido.update_idletasks()
            canvas.config(scrollregion=canvas.bbox("all"))

        btn_esquema = tk.Button(
            frame_contenido, text="📊 Mostrar Esquema General", command=toggle_esquema,
            font=("Segoe UI", 10, "bold"), fg="#ffffff", bg="#0284c7",
            activebackground="#0369a1", activeforeground="#ffffff", relief="flat", padx=18, pady=8, cursor="hand2"
        )
        btn_esquema.pack(anchor="w", pady=(5, 10))

        frame_contenido.update_idletasks()
        canvas.config(scrollregion=canvas.bbox("all"))

    # 4. PROYECTO SCRATCH (.sb3) + DESCARGA / ENLACE
    def show_semaforo(self):
        card = self.crear_card_base("Proyecto 1: Semáforo Peatonal Inteligente (Scratch + ML4K)")
        scroll = ttk.Scrollbar(card)
        scroll.pack(side="right", fill="y")

        canvas = tk.Canvas(card, bg="#1e293b", yscrollcommand=scroll.set, highlightthickness=0)
        canvas.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        scroll.config(command=canvas.yview)

        frame_contenido = tk.Frame(canvas, bg="#1e293b")
        canvas.create_window((0, 0), window=frame_contenido, anchor="nw")

        texto_intro = (
            "Diseño e implementación de un Semáforo Peatonal Inteligente en Scratch 3.0 impulsado por Machine Learning for Kids. "
            "El sistema interpreta el entorno visual en tiempo real, reconoce las características físicas del peatón en la acera "
            "y adapta dinámicamente el tiempo de cruce para garantizar la movilidad inclusiva y optimizar el flujo vehicular."
        )
        tk.Label(
            frame_contenido, text=texto_intro, font=("Segoe UI", 11, "bold"),
            fg="#38bdf8", bg="#1e293b", wraplength=760, justify="left"
        ).pack(anchor="w", pady=(0, 14))

        puntos_clave = [
            (
                "🔴 Planteamiento del Problema",
                "• Inaccesibilidad: Los semáforos rígidos de 12-15s resultan insuficientes para personas en silla de ruedas, con muletas o adultos mayores.\n"
                "• Ineficiencia Vehicular: Detener autos cuando la calle está vacía genera congestión y emisiones innecesarias de CO2.",
            ),
            (
                "🤖 Modelo de Machine Learning (Machine Learning for Kids)",
                "• Movilidad_Reducida: Sillas de ruedas, muletas o andaderas ➔ Otorga Pase Largo (35 segundos).\n"
                "• Peaton_Estandar: Peatones caminando en condiciones regulares ➔ Otorga Pase Normal (15 segundos).\n"
                "• Sin_Peaton: Aceras vacías ➔ Mantiene luz roja peatonal y otorga prioridad vehicular (20 segundos).",
            ),
            (
                "📦 Paquete de Scratch (.sb3)",
                "El archivo de Scratch contiene project.json con la lógica de bloques, disfraces/fondos (.svg/.jpg) y efectos de audio (.wav) "
                "que puedes descargar a otra carpeta o abrir directamente en el editor de Scratch.",
            ),
        ]

        for titulo, desc in puntos_clave:
            f_item = tk.Frame(frame_contenido, bg="#0f172a", padx=18, pady=12)
            f_item.pack(fill="x", pady=5)
            tk.Label(f_item, text=titulo, font=("Segoe UI", 11, "bold"), fg="#38bdf8", bg="#0f172a").pack(anchor="w")
            tk.Label(f_item, text=desc, font=("Segoe UI", 10), fg="#cbd5e1", bg="#0f172a", wraplength=720, justify="left").pack(anchor="w", pady=(4, 0))

        frame_acciones = tk.Frame(frame_contenido, bg="#0f172a", padx=18, pady=15, highlightthickness=1, highlightbackground="#334155")
        frame_acciones.pack(fill="x", pady=(12, 8))

        ruta_sb3 = os.path.join(BASE_DIR, NOMBRE_ARCHIVO_SB3)
        estado_sb3 = f"Archivo local detectado: {NOMBRE_ARCHIVO_SB3}" if os.path.exists(ruta_sb3) else f"Coloca '{NOMBRE_ARCHIVO_SB3}' en {BASE_DIR} para descargarlo."
        tk.Label(frame_acciones, text=f"💾 Proyecto Scratch (.sb3) — {estado_sb3}", font=("Segoe UI", 10, "bold"), fg="#f8fafc", bg="#0f172a").pack(anchor="w", pady=(0, 8))

        fila_btns = tk.Frame(frame_acciones, bg="#0f172a")
        fila_btns.pack(fill="x")

        def descargar_sb3():
            origen = ruta_sb3 if os.path.exists(ruta_sb3) else filedialog.askopenfilename(
                title="Seleccionar archivo .sb3 de Scratch",
                filetypes=[("Proyectos Scratch", "*.sb3"), ("Todos los archivos", "*.*")],
            )
            if not origen:
                return
            destino = filedialog.asksaveasfilename(
                title="Guardar copia del proyecto Scratch",
                initialfile=os.path.basename(origen),
                defaultextension=".sb3",
                filetypes=[("Proyectos Scratch", "*.sb3")],
            )
            if not destino:
                return
            try:
                shutil.copy2(origen, destino)
                messagebox.showinfo("Descarga completada", f"Proyecto guardado en:\n{destino}")
            except Exception as exc:
                messagebox.showerror("Error al guardar", f"No se pudo copiar el archivo:\n{exc}")

        tk.Button(
            fila_btns, text="⬇ Descargar / Guardar .sb3",
            font=("Segoe UI", 9, "bold"), fg="#ffffff", bg="#16a34a", activebackground="#15803d",
            relief="flat", padx=14, pady=7, cursor="hand2", command=descargar_sb3,
        ).pack(side="left", padx=(0, 8))

        url_scratch = "https://scratch.mit.edu/projects/editor/"
        tk.Button(
            fila_btns, text="🧩 Abrir Editor de Scratch",
            font=("Segoe UI", 9, "bold"), fg="#ffffff", bg="#2563eb", activebackground="#1d4ed8",
            relief="flat", padx=14, pady=7, cursor="hand2", command=lambda: webbrowser.open_new_tab(url_scratch),
        ).pack(side="left", padx=(0, 8))

        url_reporte = "https://docs.google.com/document/d/1SFH_y8n5L8VG_t0d_-ZHF6ygv0yutAWlUpQm4jDDj-Q/edit?usp=sharing"
        tk.Button(
            fila_btns, text="🔗 Reporte en Google Docs",
            font=("Segoe UI", 9, "bold", "underline"), fg="#60a5fa", bg="#0f172a", activeforeground="#93c5fd",
            bd=0, cursor="hand2", command=lambda: webbrowser.open_new_tab(url_reporte),
        ).pack(side="left", padx=(6, 0))

        frame_contenido.update_idletasks()
        canvas.config(scrollregion=canvas.bbox("all"))

    # 5. PRODUCTO 2: BÚSQUEDA A*
    def show_producto2_astar(self):
        card = self.crear_card_base("Producto 2: Algoritmo de Búsqueda Heurística A*")
        panel = AStarWarehousePanel(card)
        panel.pack(fill="both", expand=True)

    # 6. CLASIFICADOR POR FRASES (DEBAJO DE PRODUCTO 2, PALETA ÍNDIGO/VIOLETA)
    def show_clasificador_frases(self):
        card = self.crear_card_base("Clasificador de Algoritmos de Búsqueda por Frases")
        card.config(bg="#1e1b4b")
        panel = ClasificadorFrasesPanel(card)
        panel.pack(fill="both", expand=True)

    # 7. SEMÁFORO PYTHON CON AUDIO
    def show_semaforo_python(self):
        card = self.crear_card_base("Semáforo Peatonal Inteligente — Edición Python")
        panel = SemaforoPythonPanel(card)
        panel.pack(fill="both", expand=True)

    # 8. RAMAS DE LA IA
    def show_ramas(self):
        card = self.crear_card_base("Ramas Principales de la IA")
        scroll = ttk.Scrollbar(card)
        scroll.pack(side="right", fill="y")

        canvas = tk.Canvas(card, bg="#1e293b", yscrollcommand=scroll.set, highlightthickness=0)
        canvas.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        scroll.config(command=canvas.yview)

        frame_contenido = tk.Frame(canvas, bg="#1e293b")
        canvas.create_window((0, 0), window=frame_contenido, anchor="nw")

        ramas_data = [
            ("Filosofía", "Sienta las bases sobre cómo se generan las conclusiones racionales y el pensamiento formal."),
            ("Matemáticas", "Proporciona herramientas de lógica, cálculo y modelos probabilísticos para los algoritmos."),
            ("Psicología", "Aporta modelos sobre la cognición humana y el procesamiento adaptativo de información."),
            ("Computación", "Brinda la infraestructura de software y hardware necesaria para ejecutar modelos de IA."),
            ("Lingüística", "Da origen al Procesamiento del Lenguaje Natural (PLN) para la interacción humano-máquina."),
            ("Economía", "Aporta modelos teóricos para optimizar la toma de decisiones con recursos limitados."),
            ("Neurociencia", "Inspira la creación de arquitecturas complejas como las Redes Neuronales Artificiales.")
        ]

        for titulo, desc in ramas_data:
            f_item = tk.Frame(frame_contenido, bg="#0f172a", padx=20, pady=12)
            f_item.pack(fill="x", pady=6, ipady=2)
            tk.Label(f_item, text=f"• {titulo}", font=("Segoe UI", 11, "bold"), fg="#38bdf8", bg="#0f172a").pack(anchor="w")
            tk.Label(f_item, text=desc, font=("Segoe UI", 10), fg="#94a3b8", bg="#0f172a", wraplength=700, justify="left").pack(anchor="w")

        frame_contenido.update_idletasks()
        canvas.config(scrollregion=canvas.bbox("all"))

    # 9. CLASIFICACIÓN IA
    def show_clasificacion(self):
        card = self.crear_card_base("Clasificación de la Inteligencia Artificial")
        frame_grid = tk.Frame(card, bg="#1e293b")
        frame_grid.pack(expand=True, pady=15)

        self.infografias = []
        for i in range(1, 4):
            ruta_info = os.path.join(BASE_DIR, f"infografia_{i}.png")
            try:
                img = Image.open(ruta_info)
                img = img.resize((250, 440), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                self.infografias.append(photo)
                tk.Label(frame_grid, image=photo, bg="#1e293b").pack(side="left", padx=12)
            except Exception:
                ph = tk.Frame(frame_grid, bg="#0f172a", width=240, height=420)
                ph.pack(side="left", padx=12)
                ph.pack_propagate(False)
                tk.Label(ph, text=f"🖼 Infografía {i}\n\n[Falta: infografia_{i}.png]", font=("Segoe UI", 10, "bold"), fg="#64748b", bg="#0f172a").pack(expand=True)

    # 10. ALGORITMOS DE BÚSQUEDA
    def show_algoritmos_busqueda(self):
        card = self.crear_card_base("Algoritmo de Búsqueda")
        scroll = ttk.Scrollbar(card)
        scroll.pack(side="right", fill="y")

        canvas = tk.Canvas(card, bg="#1e293b", yscrollcommand=scroll.set, highlightthickness=0)
        canvas.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        scroll.config(command=canvas.yview)

        frame_contenido = tk.Frame(canvas, bg="#1e293b")
        canvas.create_window((0, 0), window=frame_contenido, anchor="nw")

        f_def = tk.Frame(frame_contenido, bg="#0f172a", padx=20, pady=15)
        f_def.pack(fill="x", pady=(0, 15))
        texto_def = (
            "Un algoritmo de búsqueda es el conjunto de reglas y procesos que los motores de búsqueda, "
            "como Google, utilizan para determinar qué páginas mostrar y en qué orden cuando un usuario "
            "realiza una consulta, ya sea dentro de un conjunto de datos (como un arreglo, lista, árbol o grafo) "
            "o dentro de un espacio de soluciones posibles."
        )
        tk.Label(f_def, text=texto_def, font=("Segoe UI", 11), fg="#f8fafc", bg="#0f172a", wraplength=710, justify="left").pack(anchor="w")

        tk.Label(frame_contenido, text="Elementos que Intervienen en un Algoritmo de Búsqueda:", font=("Segoe UI", 12, "bold"), fg="#38bdf8", bg="#1e293b").pack(anchor="w", pady=(5, 10))

        elementos = [
            ("1. Espacio de búsqueda", "La estructura de datos o conjunto de estados posibles donde se realiza la localización (ej. un arreglo, una tabla hash o un grafo)."),
            ("2. Estado objetivo", "El valor, clave o condición que se desea encontrar."),
            ("3. Estado inicial", "El punto de partida de la búsqueda (por ejemplo, el índice 0 de un arreglo o la raíz de un árbol)."),
            ("4. Criterio o función de prueba", "La evaluación lógica utilizada en cada paso para comprobar si el elemento actual coincide con el objetivo."),
            ("5. Estrategia de transición / Operadores", "La regla que define cómo desplazarse de un elemento o estado al siguiente (ej. avanzar secuencialmente, dividir el espacio a la mitad o explorar nodos hijos)."),
            ("6. Criterio de parada", "La condición que finaliza el algoritmo, ya sea por haber hallado el objetivo (éxito) o por haber agotado el espacio de búsqueda sin encontrarlo (fracaso)."),
            ("7. Resultado / Salida", "El dato devuelto al finalizar la ejecución, como el índice de ubicación, un valor booleano (verdadero/falso) o la ruta completa hacia el objetivo.")
        ]

        for titulo, desc in elementos:
            f_elem = tk.Frame(frame_contenido, bg="#0f172a", padx=15, pady=10)
            f_elem.pack(fill="x", pady=4)
            tk.Label(f_elem, text=titulo, font=("Segoe UI", 10, "bold"), fg="#38bdf8", bg="#0f172a").pack(anchor="w")
            tk.Label(f_elem, text=desc, font=("Segoe UI", 10), fg="#cbd5e1", bg="#0f172a", wraplength=710, justify="left").pack(anchor="w", pady=(3, 0))

        frame_contenido.update_idletasks()
        canvas.config(scrollregion=canvas.bbox("all"))

    # 11. INFOGRAFÍA DE CLASIFICACIÓN DE BÚSQUEDA
    def show_clasificacion_busqueda(self):
        card = self.crear_card_base("Infografía: Clasificación de Algoritmos de Búsqueda")
        scroll = ttk.Scrollbar(card)
        scroll.pack(side="right", fill="y")

        canvas = tk.Canvas(card, bg="#1e293b", yscrollcommand=scroll.set, highlightthickness=0)
        canvas.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        scroll.config(command=canvas.yview)

        frame_contenido = tk.Frame(canvas, bg="#1e293b")
        canvas.create_window((0, 0), window=frame_contenido, anchor="nw")

        ruta_img = os.path.join(BASE_DIR, "infografia_busqueda.png")
        try:
            img = Image.open(ruta_img)
            ancho_deseado = 730
            alto_proporcional = int(ancho_deseado * (img.height / img.width))
            img_resized = img.resize((ancho_deseado, alto_proporcional), Image.Resampling.LANCZOS)
            self.img_clasif_busqueda = ImageTk.PhotoImage(img_resized)
            tk.Label(frame_contenido, image=self.img_clasif_busqueda, bg="#1e293b").pack(pady=10)
        except Exception:
            self.mostrar_placeholder(frame_contenido, "infografia_busqueda.png")

        frame_contenido.update_idletasks()
        canvas.config(scrollregion=canvas.bbox("all"))

    # 12. ENSAYO ACADÉMICO
    def show_ensayo(self):
        card = self.crear_card_base("Ensayo Académico sobre la IA")
        scroll = ttk.Scrollbar(card)
        scroll.pack(side="right", fill="y")

        text_area = tk.Text(
            card, wrap="word", yscrollcommand=scroll.set,
            font=("Georgia", 11), bg="#1e293b", fg="#f8fafc",
            relief="flat", padx=35, pady=25, insertbackground="white"
        )
        text_area.pack(side="left", fill="both", expand=True)
        scroll.config(command=text_area.yview)

        text_area.tag_configure("titulo", font=("Segoe UI", 18, "bold"), foreground="#38bdf8", justify="center", spacing3=15)
        text_area.tag_configure("subtitulo", font=("Segoe UI", 11, "italic"), foreground="#94a3b8", justify="center", spacing3=20)
        text_area.tag_configure("h2", font=("Segoe UI", 13, "bold"), foreground="#0284c7", spacing1=18, spacing3=6)
        text_area.tag_configure("parrafo", font=("Georgia", 11), foreground="#cbd5e1", spacing1=4, spacing3=10)

        ruta_ensayo = os.path.join(BASE_DIR, "ensayo.txt")
        if os.path.exists(ruta_ensayo) and os.path.getsize(ruta_ensayo) > 0:
            with open(ruta_ensayo, "r", encoding="utf-8") as f:
                contenido = f.read()
        else:
            contenido = (
                "# El Impacto Global de la Inteligencia Artificial\n"
                "## Por: Desarrollo e Innovación Tecnológica\n"
                "## Introducción\n"
                "La Inteligencia Artificial representa uno de los avances más revolucionarios de la era moderna. Su integración en la sociedad actual transforma la industria, la educación y la salud.\n\n"
                "## Desarrollo\n"
                "Mediante el análisis masivo de datos y el aprendizaje profundo, los sistemas informáticos actuales logran niveles de precisión sin precedentes. Sin embargo, este crecimiento acelerado demanda regulaciones éticas claras.\n\n"
                "## Conclusión\n"
                "La IA debe constituirse como un pilar de apoyo a la capacidad humana, potenciando el conocimiento e impulsando soluciones sostenibles a escala global."
            )

        for linea in contenido.splitlines():
            l = linea.strip()
            if l.startswith("# "):
                text_area.insert("end", l.replace("# ", "") + "\n", "titulo")
            elif l.startswith("## "):
                if "subtitulo" not in text_area.tag_names("1.0"):
                    text_area.insert("end", l.replace("## ", "") + "\n", "subtitulo")
                else:
                    text_area.insert("end", l.replace("## ", "") + "\n", "h2")
            elif l != "":
                text_area.insert("end", l + "\n\n", "parrafo")

        text_area.config(state="disabled")

    # 13. GLOSARIO DE TÉRMINOS
    def show_glosario(self):
        card = self.crear_card_base("Glosario de Términos")
        frame_top = tk.Frame(card, bg="#0f172a", padx=20, pady=15)
        frame_top.pack(fill="x")

        tk.Label(frame_top, text="🔍 Buscar término:", font=("Segoe UI", 10, "bold"), fg="#f8fafc", bg="#0f172a").pack(side="left", padx=(0, 10))
        self.entry_busqueda = tk.Entry(
            frame_top, textvariable=self.var_busqueda, font=("Segoe UI", 10),
            bg="#1e293b", fg="#f8fafc", insertbackground="white", bd=0, highlightthickness=1, highlightbackground="#334155"
        )
        self.entry_busqueda.pack(side="left", padx=5, ipady=6, fill="x", expand=True)

        tk.Button(
            frame_top, text="Limpiar Búsqueda", command=self.mostrar_todo_glosario,
            bg="#334155", fg="#f8fafc", font=("Segoe UI", 9, "bold"), relief="flat", padx=12, pady=4, cursor="hand2"
        ).pack(side="left", padx=(10, 0))

        scroll = ttk.Scrollbar(card)
        scroll.pack(side="right", fill="y")

        self.txt_glosario = tk.Text(
            card, wrap="word", yscrollcommand=scroll.set,
            font=("Segoe UI", 10), bg="#1e293b", fg="#cbd5e1",
            relief="flat", padx=30, pady=20
        )
        self.txt_glosario.pack(side="left", fill="both", expand=True)
        scroll.config(command=self.txt_glosario.yview)

        self.txt_glosario.tag_configure("termino", font=("Segoe UI", 11, "bold"), foreground="#38bdf8", spacing1=14)
        self.txt_glosario.tag_configure("def", font=("Segoe UI", 10), foreground="#cbd5e1", lmargin1=10, spacing3=10)

        self.glosario_items = self.cargar_datos_glosario()
        self.mostrar_todo_glosario()

    def cargar_datos_glosario(self):
        return [
            ("1. Modelo Operativo Humano-IA", "Es la arquitectura cultural e institucional que norma la convivencia entre el juicio humano y el cómputo algorítmico."),
            ("2. Derechos de Decisión", "El marco de claridad operativa que delimita las fronteras de la autoridad sobre los algoritmos."),
            ("3. Práctica del Juicio", "La capacidad organizacional de cultivar el discernimiento crítico ante salidas algorítmicas inciertas o incompletas."),
            ("4. Datos Sintéticos", "Son datos artificiales diseñados para imitar datos del mundo real mediante métodos estadísticos o modelos de IA."),
            ("5. Algoritmo", "Un conjunto de instrucciones lógicas paso a paso que sigue una computadora para realizar una tarea o resolver un problema."),
            ("6. Modelo de IA", "El archivo resultante del entrenamiento, capaz de hacer predicciones o generar contenido al recibir información nueva."),
            ("7. Datos de Entrenamiento (Training Data)", "El conjunto de ejemplos (textos, imágenes, audio) suministrados a la IA para aprender y reconocer patrones."),
            ("8. Prompt (Instrucción)", "La instrucción o texto inicial que un usuario escribe para guiar la respuesta de una IA generativa."),
            ("9. Codificadores Automáticos Variacionales (VAE)", "Modelos generativos empleados en Machine Learning para generar datos sintéticos y eliminar ruido en entradas."),
            ("10. Colapso del Modelo", "Degradación patológica que ocurre cuando una IA es entrenada repetidamente con datos producidos por otras IA."),
            ("11. Alucinación de IA", "Fenómeno en el que un modelo generativo produce afirmaciones falsas o infundadas afirmándolas con absoluta certeza."),
            ("12. IA Agéntica", "Sistemas con autonomía para razonar, planificar pasos intermedios, usar herramientas y corregir rutas sin supervisión."),
            ("13. Procesamiento del Lenguaje Natural (PLN)", "Campo que permite a las computadoras comprender, interpretar y generar lenguaje humano hablado o escrito."),
            ("14. Aprendizaje por Transferencia", "Capacidad de reutilizar el conocimiento obtenido al resolver un problema para aplicarlo a una tarea diferente."),
            ("15. Transformación Sociotécnica", "Reconfiguración de relaciones laborales, estructuras económicas y dinámicas culturales provocada por la tecnología."),
            ("16. IA Explicable e Interpretabilidad", "Propiedad que permite auditar y comprender el proceso lógico interno desde los datos de entrada hasta la respuesta."),
            ("17. Filtrado HAP (Hate, Abuse, Profanity)", "Mecanismo de seguridad que identifica y suprime lenguaje de odio, abuso o profanidad antes de mostrar la respuesta."),
            ("18. Espacio Latente", "Representación matemática multidimensional donde conceptos o datos similares se agrupan en ubicaciones cercanas."),
            ("19. Brecha de Habilidades en IA", "Diferencia entre la rápida evolución de la tecnología y la capacidad de las personas para adaptarla críticamente."),
            ("20. Redes Neuronales Profundas", "Sistemas compuestos por múltiples capas de procesamiento entrelazadas que imitan la estructura del cerebro humano.")
        ]

    def render_glosario_lista(self, lista):
        self.txt_glosario.config(state="normal")
        self.txt_glosario.delete("1.0", tk.END)

        if not lista:
            self.txt_glosario.insert("1.0", "⚠️ No se encontraron términos que coincidan con la búsqueda.")
        else:
            for term, definicion in lista:
                self.txt_glosario.insert("end", term + "\n", "termino")
                self.txt_glosario.insert("end", definicion + "\n\n", "def")

        self.txt_glosario.config(state="disabled")

    def mostrar_todo_glosario(self):
        self.var_busqueda.set("")
        self.render_glosario_lista(self.glosario_items)

    def buscar_glosario(self):
        q = self.var_busqueda.get().strip().lower()
        if not q:
            self.render_glosario_lista(self.glosario_items)
            return

        filtrados = [
            (term, desc) for term, desc in self.glosario_items
            if q in term.lower() or q in desc.lower()
        ]
        self.render_glosario_lista(filtrados)

    def mostrar_placeholder(self, padre, nombre_archivo):
        box = tk.Frame(padre, bg="#0f172a", padx=30, pady=30)
        box.pack(expand=True)
        tk.Label(box, text=f"🖼️ Archivo no encontrado:\n{nombre_archivo}", font=("Segoe UI", 11, "bold"), fg="#ef4444", bg="#0f172a").pack()
        tk.Label(box, text=f"Asegúrate de guardar la imagen en la carpeta:\n{BASE_DIR}", font=("Segoe UI", 9), fg="#94a3b8", bg="#0f172a").pack(pady=(5, 0))


if __name__ == "__main__":
    app = AppIA()
    app.mainloop()