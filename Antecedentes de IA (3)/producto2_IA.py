import heapq
import random
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Set, Tuple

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


class AStarWarehouseApp:
    """Interfaz gráfica para visualizar y probar A* en un entorno de almacén."""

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

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Simulador A* — Navegación Autónoma en Almacén")
        self.root.configure(bg=self.COLORS["bg_main"])
        self.root.resizable(False, False)

        self.rows = 12
        self.cols = 16
        self.cell_size = 42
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

        self._build_styles()
        self._build_layout()
        self._init_default_warehouse()
        self._draw_grid()

    def _build_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(
            "Panel.TFrame",
            background=self.COLORS["bg_panel"],
        )
        style.configure(
            "Title.TLabel",
            background=self.COLORS["bg_main"],
            foreground=self.COLORS["text_primary"],
            font=("Segoe UI", 15, "bold"),
        )
        style.configure(
            "Subtitle.TLabel",
            background=self.COLORS["bg_main"],
            foreground=self.COLORS["text_muted"],
            font=("Segoe UI", 9),
        )
        style.configure(
            "Section.TLabel",
            background=self.COLORS["bg_panel"],
            foreground=self.COLORS["text_primary"],
            font=("Segoe UI", 10, "bold"),
        )
        style.configure(
            "Info.TLabel",
            background=self.COLORS["bg_panel"],
            foreground="#E2E8F0",
            font=("Consolas", 9),
        )
        style.configure(
            "Mode.TRadiobutton",
            background=self.COLORS["bg_panel"],
            foreground=self.COLORS["text_primary"],
            font=("Segoe UI", 9),
        )
        style.map(
            "Mode.TRadiobutton",
            background=[("active", self.COLORS["bg_panel"])],
        )

    def _build_layout(self) -> None:
        header = tk.Frame(self.root, bg=self.COLORS["bg_main"], padx=18, pady=12)
        header.pack(fill="x")

        ttk.Label(
            header,
            text="Algoritmo de Búsqueda Heurística A* en Cuadrícula",
            style="Title.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            header,
            text="Heurística: Distancia Manhattan  |  Movimientos: 4 direcciones (costo unitario)",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        main_frame = tk.Frame(self.root, bg=self.COLORS["bg_main"], padx=18, pady=0)
        main_frame.pack(pady=(0, 18))

        canvas_container = tk.Frame(
            main_frame, bg=self.COLORS["bg_panel"], padx=10, pady=10
        )
        canvas_container.pack(side="left", padx=(0, 14))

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

        sidebar = ttk.Frame(main_frame, style="Panel.TFrame", padding=14)
        sidebar.pack(side="left", fill="y")

        ttk.Label(sidebar, text="Herramienta de edición", style="Section.TLabel").pack(
            anchor="w"
        )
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
                style="Mode.TRadiobutton",
            ).pack(anchor="w", pady=2)

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=10)

        ttk.Label(sidebar, text="Tamaño de cuadrícula", style="Section.TLabel").pack(
            anchor="w"
        )
        size_row = tk.Frame(sidebar, bg=self.COLORS["bg_panel"])
        size_row.pack(fill="x", pady=(4, 8))

        tk.Label(
            size_row,
            text="Filas:",
            bg=self.COLORS["bg_panel"],
            fg=self.COLORS["text_primary"],
            font=("Segoe UI", 9),
        ).pack(side="left")
        self.rows_spin = tk.Spinbox(
            size_row, from_=6, to=22, width=4, font=("Segoe UI", 9)
        )
        self.rows_spin.delete(0, "end")
        self.rows_spin.insert(0, str(self.rows))
        self.rows_spin.pack(side="left", padx=(4, 10))

        tk.Label(
            size_row,
            text="Cols:",
            bg=self.COLORS["bg_panel"],
            fg=self.COLORS["text_primary"],
            font=("Segoe UI", 9),
        ).pack(side="left")
        self.cols_spin = tk.Spinbox(
            size_row, from_=6, to=28, width=4, font=("Segoe UI", 9)
        )
        self.cols_spin.delete(0, "end")
        self.cols_spin.insert(0, str(self.cols))
        self.cols_spin.pack(side="left", padx=(4, 8))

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

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=10)

        ttk.Label(sidebar, text="Ejecución", style="Section.TLabel").pack(anchor="w")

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
        speed_row.pack(fill="x", pady=(0, 8))
        tk.Label(
            speed_row,
            text="Retraso (ms):",
            bg=self.COLORS["bg_panel"],
            fg=self.COLORS["text_muted"],
            font=("Segoe UI", 8),
        ).pack(side="left")
        tk.Scale(
            speed_row,
            from_=5,
            to=120,
            orient="horizontal",
            variable=self.speed_var,
            bg=self.COLORS["bg_panel"],
            fg=self.COLORS["text_primary"],
            highlightthickness=0,
            length=130,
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
            pady=6,
            cursor="hand2",
        ).pack(fill="x", pady=(0, 6))

        row_actions = tk.Frame(btn_grid, bg=self.COLORS["bg_panel"])
        row_actions.pack(fill="x", pady=(0, 6))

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
            pady=5,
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
            pady=5,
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
            pady=5,
            cursor="hand2",
        ).pack(fill="x")

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=10)

        ttk.Label(sidebar, text="Métricas de ejecución", style="Section.TLabel").pack(
            anchor="w", pady=(0, 4)
        )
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
            pady=8,
        ).pack(fill="x")

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", pady=10)

        ttk.Label(sidebar, text="Leyenda", style="Section.TLabel").pack(
            anchor="w", pady=(0, 4)
        )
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
                row,
                width=14,
                height=14,
                bg=color,
                highlightthickness=1,
                highlightbackground="#64748B",
            )
            swatch.pack(side="left", padx=(0, 8))
            tk.Label(
                row,
                text=text,
                bg=self.COLORS["bg_panel"],
                fg=self.COLORS["text_muted"],
                font=("Segoe UI", 8),
            ).pack(side="left")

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
            self.root.after_cancel(self.animation_job)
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

        new_rows = max(6, min(22, new_rows))
        new_cols = max(6, min(28, new_cols))

        self.rows = new_rows
        self.cols = new_cols
        self.cell_size = min(44, max(26, 720 // max(self.rows, self.cols)))

        self.canvas.config(
            width=self.cols * self.cell_size,
            height=self.rows * self.cell_size,
        )
        self.grid = [[0 for _ in range(self.cols)] for _ in range(self.rows)]
        self.start = (0, 0)
        self.goal = (self.rows - 1, self.cols - 1)
        self.clear_search_visuals()

    def clear_search_visuals(self) -> None:
        self._stop_animation()
        self.last_path = None
        self.last_closed = set()
        self.last_frontier = set()
        self.metrics_var.set(
            "Estado: Listo\nLongitud ruta: -\nNodos expandidos: -\nTiempo: -"
        )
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
        if pos is None:
            return
        self._apply_tool_at(pos)

    def _on_canvas_drag(self, event: tk.Event) -> None:
        if self.is_animating:
            return
        tool = self.mode.get()
        if tool not in ("wall", "erase"):
            return
        pos = self._cell_from_event(event)
        if pos is None:
            return
        self._apply_tool_at(pos)

    def _apply_tool_at(self, pos: Coord) -> None:
        r, c = pos
        tool = self.mode.get()

        if tool == "start":
            if pos != self.goal:
                self.start = pos
                self.grid[r][c] = 0
        elif tool == "goal":
            if pos != self.start:
                self.goal = pos
                self.grid[r][c] = 0
        elif tool == "wall":
            if pos != self.start and pos != self.goal:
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
        path, expanded, closed_set, frontier = a_star_search(
            self.grid, self.start, self.goal
        )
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

        ordered_closed = sorted(
            closed_set, key=lambda p: manhattan_distance(self.start, p)
        )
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
                self.animation_job = self.root.after(delay, step)
            else:
                self.last_frontier = frontier
                self.last_path = path
                self.is_animating = False
                self.animation_job = None
                self._update_metrics(path, expanded, elapsed_ms, found=path is not None)
                self._draw_grid()

        step()

    def _update_metrics(
        self,
        path: Optional[List[Coord]],
        expanded: int,
        elapsed_ms: float,
        found: bool,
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
                x1 = c * self.cell_size
                y1 = r * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size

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
                    x1,
                    y1,
                    x2,
                    y2,
                    fill=fill,
                    outline=self.COLORS["cell_border"],
                    width=1,
                )

                if pos == self.start:
                    self.canvas.create_text(
                        (x1 + x2) / 2,
                        (y1 + y2) / 2,
                        text="S",
                        fill="#FFFFFF",
                        font=("Segoe UI", max(9, self.cell_size // 3), "bold"),
                    )
                elif pos == self.goal:
                    self.canvas.create_text(
                        (x1 + x2) / 2,
                        (y1 + y2) / 2,
                        text="G",
                        fill="#FFFFFF",
                        font=("Segoe UI", max(9, self.cell_size // 3), "bold"),
                    )


def main() -> None:
    root = tk.Tk()
    AStarWarehouseApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()