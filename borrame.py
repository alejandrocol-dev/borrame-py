from typing import Optional
import cv2
import numpy as np
from utils import HandStateClassifier, KeepState, PersonDetector


class Borrame:
    """Reemplaza la region de la persona por el fondo capturado cuando se cierra el puno."""

    def __init__(
        self,
        bg_image: Optional[np.ndarray] = None,
        hold_seconds: float = 0.2,
        fps: int = 30,
    ) -> None:
        self.person_detector = PersonDetector()
        self.hand_classifier = HandStateClassifier()
        self.state_filter = KeepState(keep_for=hold_seconds, fps=fps, initial_state=False)
        self.bg_image: Optional[np.ndarray] = None

        if bg_image is not None:
            self.load_background(bg_image)

    def load_background(self, bg_image: np.ndarray) -> None:
        self.bg_image = bg_image.copy()

    def process_frame(
        self,
        frame: np.ndarray,
        draw_bbox: bool = True,
        draw_hand: bool = True,
    ) -> np.ndarray:
        if self.bg_image is None:
            raise ValueError("Primero hay que cargar una imagen de fondo con load_background().")

        if self.bg_image.shape != frame.shape:
            self.bg_image = cv2.resize(self.bg_image, (frame.shape[1], frame.shape[0]))

        raw_closed = self.hand_classifier.is_hand_closed(frame)
        hand_closed = self.state_filter.update(bool(raw_closed))

        output = frame.copy()
        bbox = self.person_detector.detect_bbox(frame)

        if hand_closed and bbox is not None:
            x, y, w, h = bbox
            output[y:y + h, x:x + w] = self.bg_image[y:y + h, x:x + w]

        if draw_bbox and bbox is not None:
            output = self.person_detector.draw_box(output, bbox)

        if draw_hand:
            output = self.hand_classifier.draw_hand(output)

        return output
