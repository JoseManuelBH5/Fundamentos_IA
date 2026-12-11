import os
import random
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from ml4k_client import clasificar_imagen_ml4k

try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


class SemaforoInteligenteApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Semáforo Peatonal Inteligente — Edición Python")
        self.root.geometry("980x640")
        self.root.minsize(900, 580)
        self.root.configure(bg="#0f172a")

        # Estado del sistema
        self.estado_actual = "ESPERA"      # PASE_LARGO | PASE_NORMAL | CALLE_VACIA | EMERGENCIA | ESPERA
        self.tiempo_restante = 0
        self.timer_id = None
        self.imagen_tk = None
        self.ruta_imagen = None
        self.confianza_actual = 0.0

        self._configurar_estilos()
        self._construir_interfaz()
        self._aplicar_estado_inicial()

    def _configurar_estilos(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("TNotebook", background="#0f172a", borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#1e293b",
            foreground="#cbd5e1",
            padding=[16, 8],
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#2563eb")],
            foreground=[("selected", "#ffffff")],
        )

        style.configure("Dark.TFrame", background="#0f172a")
        style.configure("Card.TFrame", background="#1e293b")

    def _construir_interfaz(self):
        # Encabezado superior
        header = tk.Frame(self.root, bg="#111827", padx=20, pady=12)
        header.pack(fill="x")

        tk.Label(
            header,
            text="🚦 SISTEMA DE CRUCE PEATONAL INTELIGENTE",
            font=("Segoe UI", 15, "bold"),
            fg="#f8fafc",
            bg="#111827",
        ).pack(side="left")

        self.badge_modo = tk.Label(
            header,
            text="MODO SIMULACIÓN / IA",
            font=("Segoe UI", 9, "bold"),
            fg="#93c5fd",
            bg="#1e3a8a",
            padx=10,
            pady=4,
        )
        self.badge_modo.pack(side="right")

        # Notebook con pestañas
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=14, pady=12)

        self.tab_simulador = ttk.Frame(self.notebook, style="Dark.TFrame")
        self.tab_info = ttk.Frame(self.notebook, style="Dark.TFrame")

        self.notebook.add(self.tab_simulador, text="  Simulador de Cruce  ")
        self.notebook.add(self.tab_info, text="  Scratch → Python & Mejoras  ")

        self._construir_pestana_simulador()
        self._construir_pestana_info()

    def _construir_pestana_simulador(self):
        contenedor = tk.Frame(self.tab_simulador, bg="#0f172a")
        contenedor.pack(fill="both", expand=True, padx=6, pady=6)

        # Columna izquierda: Sensor / Imagen / Controles
        panel_izq = tk.Frame(
            contenedor,
            bg="#1e293b",
            padx=16,
            pady=16,
            highlightbackground="#334155",
            highlightthickness=1,
        )
        panel_izq.pack(side="left", fill="both", expand=True, padx=(0, 8))

        tk.Label(
            panel_izq,
            text="1. Sensor Visual y Clasificación",
            font=("Segoe UI", 12, "bold"),
            fg="#f8fafc",
            bg="#1e293b",
        ).pack(anchor="w")

        tk.Label(
            panel_izq,
            text="Carga una imagen o dispara un escenario de prueba (umbral mínimo: 75 %).",
            font=("Segoe UI", 9),
            fg="#94a3b8",
            bg="#1e293b",
        ).pack(anchor="w", pady=(2, 10))

        # Marco de vista previa
        marco_img = tk.Frame(
            panel_izq,
            bg="#0b1120",
            height=190,
            highlightbackground="#475569",
            highlightthickness=1,
        )
        marco_img.pack(fill="x", pady=(0, 10))
        marco_img.pack_propagate(False)

        self.lbl_preview = tk.Label(
            marco_img,
            text="Sin imagen cargada\n(Usa los botones de prueba o selecciona un archivo)",
            font=("Segoe UI", 9),
            fg="#64748b",
            bg="#0b1120",
        )
        self.lbl_preview.pack(expand=True)

        btn_cargar = tk.Button(
            panel_izq,
            text="📁 Cargar Imagen de Prueba",
            font=("Segoe UI", 9, "bold"),
            fg="#ffffff",
            bg="#2563eb",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
            command=self._cargar_imagen,
        )
        btn_cargar.pack(fill="x", pady=(0, 12))

        # Botones de clases (como tus etiquetas de ML)
        tk.Label(
            panel_izq,
            text="Simular Detección de Clase:",
            font=("Segoe UI", 10, "bold"),
            fg="#e2e8f0",
            bg="#1e293b",
        ).pack(anchor="w", pady=(0, 6))

        grid_clases = tk.Frame(panel_izq, bg="#1e293b")
        grid_clases.pack(fill="x", pady=(0, 10))

        tk.Button(
            grid_clases,
            text="♿ Movilidad Reducida (35s)",
            font=("Segoe UI", 9, "bold"),
            fg="#052e16",
            bg="#4ade80",
            activebackground="#22c55e",
            relief="flat",
            pady=7,
            cursor="hand2",
            command=lambda: self._simular_deteccion("Movilidad_Reducida", 35, "PASE_LARGO", origen="Botón prueba"),
        ).pack(fill="x", pady=3)

        tk.Button(
            grid_clases,
            text="🚶 Peatón Estándar (15s)",
            font=("Segoe UI", 9, "bold"),
            fg="#052e16",
            bg="#86efac",
            activebackground="#4ade80",
            relief="flat",
            pady=7,
            cursor="hand2",
            command=lambda: self._simular_deteccion("Peaton_Estandar", 15, "PASE_NORMAL", origen="Botón prueba"),
        ).pack(fill="x", pady=3)

        tk.Button(
            grid_clases,
            text="🛣️ Calle Vacía — Prioridad Autos (10s rojo)",
            font=("Segoe UI", 9, "bold"),
            fg="#fef2f2",
            bg="#ef4444",
            activebackground="#dc2626",
            relief="flat",
            pady=7,
            cursor="hand2",
            command=lambda: self._simular_deteccion("Sin_Peaton", 10, "CALLE_VACIA", origen="Botón prueba"),
        ).pack(fill="x", pady=3)

        # Extra innovador: Prioridad de Emergencia + Reinicio
        fila_extra = tk.Frame(panel_izq, bg="#1e293b")
        fila_extra.pack(fill="x", pady=(4, 0))

        tk.Button(
            fila_extra,
            text="🚑 Emergencia Vial",
            font=("Segoe UI", 9, "bold"),
            fg="#1e1b4b",
            bg="#facc15",
            activebackground="#eab308",
            relief="flat",
            pady=6,
            cursor="hand2",
            command=self._activar_emergencia,
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))

        tk.Button(
            fila_extra,
            text="⏹ Detener",
            font=("Segoe UI", 9, "bold"),
            fg="#f8fafc",
            bg="#475569",
            activebackground="#334155",
            relief="flat",
            pady=6,
            cursor="hand2",
            command=self._detener_ciclo,
        ).pack(side="left", fill="x", expand=True, padx=(4, 0))

        self.lbl_confianza = tk.Label(
            panel_izq,
            text="Última clase: — | Confianza: —",
            font=("Segoe UI", 9),
            fg="#cbd5e1",
            bg="#1e293b",
        )
        self.lbl_confianza.pack(anchor="w", pady=(10, 0))

        # Columna derecha: Semáforos + Temporizador + Log
        panel_der = tk.Frame(
            contenedor,
            bg="#1e293b",
            padx=16,
            pady=16,
            highlightbackground="#334155",
            highlightthickness=1,
        )
        panel_der.pack(side="right", fill="both", expand=True, padx=(8, 0))

        tk.Label(
            panel_der,
            text="2. Control de Señalización en Tiempo Real",
            font=("Segoe UI", 12, "bold"),
            fg="#f8fafc",
            bg="#1e293b",
        ).pack(anchor="w", pady=(0, 10))

        semaforos_row = tk.Frame(panel_der, bg="#1e293b")
        semaforos_row.pack(fill="x")

        # Semáforo Peatonal
        box_peaton = tk.Frame(
            semaforos_row,
            bg="#0b1120",
            padx=14,
            pady=12,
            highlightbackground="#334155",
            highlightthickness=1,
        )
        box_peaton.pack(side="left", fill="both", expand=True, padx=(0, 6))

        tk.Label(box_peaton, text="PEATONAL", font=("Segoe UI", 9, "bold"), fg="#94a3b8", bg="#0b1120").pack()
        self.canvas_peaton = tk.Canvas(box_peaton, width=90, height=150, bg="#111827", highlightthickness=0)
        self.canvas_peaton.pack(pady=6)
        self.luz_peaton_roja = self.canvas_peaton.create_oval(20, 12, 70, 62, fill="#3f1d1d", outline="#7f1d1d", width=2)
        self.luz_peaton_verde = self.canvas_peaton.create_oval(20, 82, 70, 132, fill="#143322", outline="#166534", width=2)

        self.lbl_estado_peaton = tk.Label(
            box_peaton, text="ALTO", font=("Segoe UI", 11, "bold"), fg="#f87171", bg="#0b1120"
        )
        self.lbl_estado_peaton.pack()

        # Semáforo Vehicular (coordinado)
        box_auto = tk.Frame(
            semaforos_row,
            bg="#0b1120",
            padx=14,
            pady=12,
            highlightbackground="#334155",
            highlightthickness=1,
        )
        box_auto.pack(side="left", fill="both", expand=True, padx=(6, 0))

        tk.Label(box_auto, text="VEHICULAR", font=("Segoe UI", 9, "bold"), fg="#94a3b8", bg="#0b1120").pack()
        self.canvas_auto = tk.Canvas(box_auto, width=90, height=150, bg="#111827", highlightthickness=0)
        self.canvas_auto.pack(pady=6)
        self.luz_auto_roja = self.canvas_auto.create_oval(20, 12, 70, 62, fill="#3f1d1d", outline="#7f1d1d", width=2)
        self.luz_auto_verde = self.canvas_auto.create_oval(20, 82, 70, 132, fill="#143322", outline="#166534", width=2)

        self.lbl_estado_auto = tk.Label(
            box_auto, text="CIRCULE", font=("Segoe UI", 11, "bold"), fg="#4ade80", bg="#0b1120"
        )
        self.lbl_estado_auto.pack()

        # Contador y barra de progreso
        contador_box = tk.Frame(
            panel_der,
            bg="#0b1120",
            padx=14,
            pady=10,
            highlightbackground="#334155",
            highlightthickness=1,
        )
        contador_box.pack(fill="x", pady=12)

        tk.Label(contador_box, text="TIEMPO RESTANTE", font=("Segoe UI", 9, "bold"), fg="#94a3b8", bg="#0b1120").pack()
        self.lbl_tiempo = tk.Label(
            contador_box, text="0 s", font=("Segoe UI", 26, "bold"), fg="#38bdf8", bg="#0b1120"
        )
        self.lbl_tiempo.pack()

        self.barra_progreso = ttk.Progressbar(contador_box, orient="horizontal", mode="determinate", maximum=35)
        self.barra_progreso.pack(fill="x", pady=(6, 2))

        # Historial / Log de eventos
        tk.Label(
            panel_der,
            text="Registro de Decisiones",
            font=("Segoe UI", 10, "bold"),
            fg="#e2e8f0",
            bg="#1e293b",
        ).pack(anchor="w", pady=(2, 4))

        self.txt_log = tk.Text(
            panel_der,
            height=6,
            bg="#0b1120",
            fg="#cbd5e1",
            font=("Consolas", 9),
            relief="flat",
            state="disabled",
            padx=8,
            pady=6,
        )
        self.txt_log.pack(fill="both", expand=True)

    def _construir_pestana_info(self):
        lienzo_frame = tk.Frame(self.tab_info, bg="#0f172a")
        lienzo_frame.pack(fill="both", expand=True, padx=8, pady=8)

        canvas = tk.Canvas(lienzo_frame, bg="#0f172a", highlightthickness=0)
        scrollbar = ttk.Scrollbar(lienzo_frame, orient="vertical", command=canvas.yview)
        contenido = tk.Frame(canvas, bg="#1e293b", padx=22, pady=20)

        contenido.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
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
                "• Control de tiempo no bloqueante: El conteo corre con el planificador de eventos de la interfaz en lugar de trabar bucles.\n"
                "• Doble señalización coordinada: Muestra en paralelo el estado peatonal y el vehicular para que el cruce tenga sentido vial completo.\n"
                "• Filtro de confianza y modos extra: Valida un umbral de certeza antes de cambiar el ciclo e incorpora el modo de Emergencia Vial y registro de eventos en vivo.",
            ),
            (
                "Qué Seguir Mejorando (Próximos Pasos)",
                "• Conectar el endpoint real de tu modelo de Machine Learning for Kids (con tu API key) o una cámara en vivo con OpenCV.\n"
                "• Añadir alertas sonoras accesibles (frecuencia distinta para pase o espera) y guardar el historial en un archivo CSV para analizar flujo peatonal.",
            ),
        ]

        for titulo, texto in bloques:
            tk.Label(
                contenido,
                text=titulo,
                font=("Segoe UI", 12, "bold"),
                fg="#93c5fd",
                bg="#1e293b",
                anchor="w",
            ).pack(fill="x", pady=(0, 6))

            tk.Label(
                contenido,
                text=texto,
                font=("Segoe UI", 10),
                fg="#e2e8f0",
                bg="#1e293b",
                justify="left",
                wraplength=860,
                anchor="w",
            ).pack(fill="x", pady=(0, 18))

    def _registrar_log(self, mensaje):
        self.txt_log.configure(state="normal")
        self.txt_log.insert("end", f"• {mensaje}\n")
        self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    def _aplicar_estado_inicial(self):
        self._cancelar_timer()
        self.estado_actual = "ESPERA"
        self.tiempo_restante = 0
        self._pintar_luces(peaton_verde=False, auto_verde=True)
        self.lbl_estado_peaton.config(text="ALTO", fg="#f87171")
        self.lbl_estado_auto.config(text="CIRCULE", fg="#4ade80")
        self.lbl_tiempo.config(text="0 s", fg="#38bdf8")
        self.barra_progreso.config(maximum=10, value=0)
        self._registrar_log("Sistema iniciado en estado base (Peatonal: Rojo | Vehicular: Verde).")

    def _pintar_luces(self, peaton_verde, auto_verde):
        self.canvas_peaton.itemconfig(
            self.luz_peaton_roja, fill="#ef4444" if not peaton_verde else "#3f1d1d"
        )
        self.canvas_peaton.itemconfig(
            self.luz_peaton_verde, fill="#22c55e" if peaton_verde else "#143322"
        )
        self.canvas_auto.itemconfig(
            self.luz_auto_roja, fill="#ef4444" if not auto_verde else "#3f1d1d"
        )
        self.canvas_auto.itemconfig(
            self.luz_auto_verde, fill="#22c55e" if auto_verde else "#143322"
        )

    def _cargar_imagen(self):
        ruta = filedialog.askopenfilename(
            title="Seleccionar imagen de prueba",
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.gif"), ("Todos los archivos", "*.*")],
        )
        if not ruta:
            return

        self.ruta_imagen = ruta
        nombre = os.path.basename(ruta)

        if PIL_AVAILABLE:
            try:
                img = Image.open(ruta)
                img.thumbnail((320, 175))
                self.imagen_tk = ImageTk.PhotoImage(img)
                self.lbl_preview.config(image=self.imagen_tk, text="")
            except Exception as exc:
                messagebox.showerror("Error al cargar imagen", f"No se pudo mostrar la imagen:\n{exc}")
                return
        else:
            self.lbl_preview.config(
                image="",
                text=f"Archivo listo:\n{nombre}\n(Instala 'pillow' para ver miniatura)",
            )

        nombre_low = nombre.lower()
        if "movilidad" in nombre_low or "silla" in nombre_low or "largo" in nombre_low:
            etiqueta_inferida = "Movilidad_Reducida"
        elif "vacia" in nombre_low or "sin" in nombre_low or "auto" in nombre_low:
            etiqueta_inferida = "Sin_Peaton"
        else:
            etiqueta_inferida = "Peaton_Estandar"

        resultado = clasificar_imagen_ml4k(ruta, etiqueta_simulada=etiqueta_inferida)
        etiqueta = resultado["etiqueta"]
        confianza = resultado["confianza"]
        origen = resultado["origen"]

        if etiqueta == "Movilidad_Reducida":
            self._simular_deteccion("Movilidad_Reducida", 35, "PASE_LARGO", confianza, origen)
        elif etiqueta == "Sin_Peaton":
            self._simular_deteccion("Sin_Peaton", 10, "CALLE_VACIA", confianza, origen)
        else:
            self._simular_deteccion("Peaton_Estandar", 15, "PASE_NORMAL", confianza, origen)

    def _simular_deteccion(self, etiqueta, segundos, estado, confianza=None, origen="Simulador local"):
        if confianza is None:
            confianza = round(random.uniform(84.0, 97.0), 1)

        if confianza < 75.0:
            self._registrar_log(
                f"Confianza baja ({confianza}%) en {etiqueta} [{origen}]. Se mantiene estado seguro."
            )
            return

        self._cancelar_timer()
        self.estado_actual = estado
        self.tiempo_restante = segundos
        self.confianza_actual = confianza
        self.barra_progreso.config(maximum=segundos, value=segundos)
        self.lbl_confianza.config(
            text=f"Última clase: {etiqueta} | Confianza: {confianza}% ({origen})"
        )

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
            self._registrar_log(
                f"{etiqueta} ({confianza}%, {origen}) → Prioridad vehicular ({segundos}s rojo peatonal)."
            )

        self._actualizar_cuenta()

    def _activar_emergencia(self):
        self._cancelar_timer()
        self.estado_actual = "EMERGENCIA"
        self.tiempo_restante = 12
        self.barra_progreso.config(maximum=12, value=12)
        self._pintar_luces(peaton_verde=False, auto_verde=True)
        self.lbl_estado_peaton.config(text="ALTO", fg="#f87171")
        self.lbl_estado_auto.config(text="EMERGENCIA", fg="#facc15")
        self.lbl_tiempo.config(fg="#facc15")
        self._registrar_log("🚑 Emergencia vial activada: paso libre prioritario por 12s.")
        self._actualizar_cuenta()

    def _detener_ciclo(self):
        self._cancelar_timer()
        self.estado_actual = "ESPERA"
        self.tiempo_restante = 0
        self.barra_progreso.config(value=0)
        self._pintar_luces(peaton_verde=False, auto_verde=True)
        self.lbl_estado_peaton.config(text="ALTO", fg="#f87171")
        self.lbl_estado_auto.config(text="CIRCULE", fg="#4ade80")
        self.lbl_tiempo.config(text="0 s", fg="#38bdf8")
        self._registrar_log("Ciclo detenido manualmente.")

    def _cancelar_timer(self):
        if self.timer_id is not None:
            self.root.after_cancel(self.timer_id)
            self.timer_id = None

    def _actualizar_cuenta(self):
        self.lbl_tiempo.config(text=f"{self.tiempo_restante} s")
        self.barra_progreso.config(value=self.tiempo_restante)

        if self.tiempo_restante > 0:
            self.tiempo_restante -= 1
            self.timer_id = self.root.after(1000, self._actualizar_cuenta)
        else:
            self._pintar_luces(peaton_verde=False, auto_verde=True)
            self.lbl_estado_peaton.config(text="ALTO", fg="#f87171")
            self.lbl_estado_auto.config(text="CIRCULE", fg="#4ade80")
            self.lbl_tiempo.config(fg="#38bdf8")
            self._registrar_log("Ciclo finalizado → Semáforo peatonal en rojo y vía lista.")


if __name__ == "__main__":
    ventana = tk.Tk()
    app = SemaforoInteligenteApp(ventana)
    ventana.mainloop()