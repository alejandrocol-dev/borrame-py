import time
from typing import Optional
import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
from borrame import Borrame


BACKGROUND_FILE = "bg.jpg"
CAPTURE_COUNTDOWN_SECONDS = 5
WINDOW_NAME = "Borrame"


class BorrameApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Borrame")
        self.root.geometry("470x230")
        self.root.minsize(450, 220)
        self.root.configure(bg="#1e1e1e")

        self.background_image: Optional[np.ndarray] = None
        self.status_var = tk.StringVar(
            value="Paso 1: despeja el area frente a la camara y captura el fondo."
        )
        self.draw_bbox_var = tk.BooleanVar(value=True)
        self.draw_hand_var = tk.BooleanVar(value=True)

        self._build_ui()

    def _build_ui(self) -> None:
        container = tk.Frame(self.root, bg="#1e1e1e", padx=20, pady=18)
        container.pack(fill="both", expand=True)

        title = tk.Label(
            container,
            text="Borrame",
            bg="#1e1e1e",
            fg="#f3f4f6",
            font=("Segoe UI", 16, "bold"),
        )
        title.pack(anchor="w", pady=(0, 12))

        card = tk.Frame(container, bg="#252526", padx=16, pady=16)
        card.pack(fill="both", expand=True, pady=(0, 12))

        btn_row = tk.Frame(card, bg="#252526")
        btn_row.pack(fill="x", pady=(0, 14))

        self.capture_btn = tk.Button(
            btn_row,
            text="1. Capturar fondo",
            command=self.capture_background,
            bg="#3a3d41",
            fg="#f3f4f6",
            activebackground="#4b4f54",
            activeforeground="#ffffff",
            font=("Segoe UI", 10),
            bd=0,
            padx=14,
            pady=7,
            cursor="hand2",
        )
        self.capture_btn.pack(side="left")

        self.start_btn = tk.Button(
            btn_row,
            text="2. Iniciar",
            command=self.start_app,
            state="disabled",
            bg="#2d2f33",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            disabledforeground="#71717a",
            font=("Segoe UI", 10, "bold"),
            bd=0,
            padx=14,
            pady=7,
            cursor="hand2",
        )
        self.start_btn.pack(side="left", padx=(10, 0))

        opts_row = tk.Frame(card, bg="#252526")
        opts_row.pack(fill="x")

        tk.Checkbutton(
            opts_row,
            text="Mostrar cuadro de persona",
            variable=self.draw_bbox_var,
            bg="#252526",
            fg="#d4d4d8",
            selectcolor="#1e1e1e",
            activebackground="#252526",
            activeforeground="#ffffff",
            font=("Segoe UI", 9),
            bd=0,
            highlightthickness=0,
        ).pack(side="left", padx=(0, 16))

        tk.Checkbutton(
            opts_row,
            text="Mostrar esqueleto de mano",
            variable=self.draw_hand_var,
            bg="#252526",
            fg="#d4d4d8",
            selectcolor="#1e1e1e",
            activebackground="#252526",
            activeforeground="#ffffff",
            font=("Segoe UI", 9),
            bd=0,
            highlightthickness=0,
        ).pack(side="left")

        status_label = tk.Label(
            container,
            textvariable=self.status_var,
            bg="#1e1e1e",
            fg="#a1a1aa",
            font=("Segoe UI", 9),
            wraplength=420,
            justify="left",
        )
        status_label.pack(anchor="w")

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error de camara", "No se pudo acceder a la webcam.")
            self.status_var.set("Error: camara no disponible.")
            return None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 1024, 576)
        return cap

    def capture_background(self) -> None:
        self.status_var.set(
            f"Abriendo camara. Sali del plano antes de que termine la cuenta regresiva ({CAPTURE_COUNTDOWN_SECONDS}s)..."
        )
        self.root.update_idletasks()

        cap = self._open_camera()
        if cap is None:
            return

        frame = None
        start_time = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue

                elapsed = time.time() - start_time
                remaining = max(0, int(CAPTURE_COUNTDOWN_SECONDS - elapsed + 0.999))

                preview = frame.copy()
                cv2.rectangle(preview, (25, 25), (470, 145), (30, 30, 30), -1)
                cv2.rectangle(preview, (25, 25), (470, 145), (120, 120, 120), 1)
                cv2.putText(preview, "CAPTURANDO FONDO", (40, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2, cv2.LINE_AA)
                cv2.putText(preview, "Sali del encuadre...", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 190, 190), 1, cv2.LINE_AA)
                cv2.putText(preview, f"Foto en: {remaining}s", (40, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (120, 230, 150), 2, cv2.LINE_AA)

                cv2.imshow(WINDOW_NAME, preview)
                self.status_var.set(f"Capturando fondo en {remaining}s...")
                self.root.update_idletasks()

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    self.status_var.set("Captura cancelada.")
                    return

                if elapsed >= CAPTURE_COUNTDOWN_SECONDS:
                    break

            if frame is None:
                messagebox.showerror("Error", "No se pudo obtener imagen de la camara.")
                return
        finally:
            cap.release()
            cv2.destroyWindow(WINDOW_NAME)

        self.background_image = frame.copy()
        cv2.imwrite(BACKGROUND_FILE, self.background_image)
        self.status_var.set("Fondo capturado. Listo para iniciar.")
        self.start_btn.config(state="normal", bg="#2563eb")

    def start_app(self) -> None:
        if self.background_image is None:
            messagebox.showinfo("Fondo requerido", "Primero captura una imagen de fondo.")
            return

        self.root.withdraw()
        try:
            self.run_main_loop()
        finally:
            self.root.deiconify()

    def run_main_loop(self) -> None:
        engine = Borrame(bg_image=self.background_image, fps=30)
        cap = self._open_camera()
        if cap is None:
            return

        fps_display = 0
        fps_frames = 0
        fps_timer = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                output = engine.process_frame(
                    frame,
                    draw_bbox=self.draw_bbox_var.get(),
                    draw_hand=self.draw_hand_var.get(),
                )

                # Promedia FPS cada 0.3s para que el numero sea legible
                fps_frames += 1
                now = time.time()
                if now - fps_timer >= 0.3:
                    fps_display = int(fps_frames / (now - fps_timer))
                    fps_frames = 0
                    fps_timer = now

                width = output.shape[1]
                cv2.rectangle(output, (0, 0), (width, 38), (30, 30, 30), -1)

                bbox_str = "ON" if self.draw_bbox_var.get() else "OFF"
                hand_str = "ON" if self.draw_hand_var.get() else "OFF"
                hud = f"BORRAME  |  Caja [B]: {bbox_str}  |  Mano [H]: {hand_str}  |  FPS: {fps_display}  |  Fondo [C]  |  Salir [Q]"
                cv2.putText(output, hud, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)

                cv2.imshow(WINDOW_NAME, output)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                elif key == ord("b"):
                    self.draw_bbox_var.set(not self.draw_bbox_var.get())
                elif key == ord("h"):
                    self.draw_hand_var.set(not self.draw_hand_var.get())
                elif key == ord("c"):
                    engine.load_background(frame)
                    cv2.imwrite(BACKGROUND_FILE, frame)

                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    BorrameApp().run()
