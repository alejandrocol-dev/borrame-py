from typing import Optional, Tuple
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class KeepState:
    """Evita parpadeos exigiendo varios frames seguidos antes de cambiar de estado."""

    def __init__(self, keep_for: float = 0.2, fps: int = 30, initial_state: bool = False) -> None:
        self.frames_needed = max(1, int(keep_for * fps))
        self.counter = self.frames_needed
        self.state = initial_state

    def update(self, new_state: bool) -> bool:
        if new_state == self.state:
            self.counter = min(self.frames_needed, self.counter + 1)
            return self.state

        self.counter -= 1
        if self.counter < 0:
            self.counter = self.frames_needed
            self.state = new_state
        return self.state


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Pulgar
    (0, 5), (5, 6), (6, 7), (7, 8),          # Indice
    (5, 9), (9, 10), (10, 11), (11, 12),     # Medio
    (9, 13), (13, 14), (14, 15), (15, 16),   # Anular
    (13, 17), (17, 18), (18, 19), (19, 20),  # Menique
    (0, 17),                                 # Base de la palma
]

FINGER_PAIRS = [(8, 6), (12, 10), (16, 14), (20, 18)]


class HandStateClassifier:
    """Detecta la mano con MediaPipe y clasifica si esta abierta o cerrada (puno)."""

    def __init__(
        self,
        model_path: str = "hand_landmarker.task",
        detection_confidence: float = 0.5,
        tracking_confidence: float = 0.5,
    ) -> None:
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)
        self.last_landmarks = None
        self.finger_states = {}

    def _count_extended_fingers(self, landmarks) -> int:
        wrist = landmarks[0]
        extended = 0
        self.finger_states = {}

        for tip, pip in FINGER_PAIRS:
            is_extended = self._distance(landmarks[tip], wrist) > self._distance(landmarks[pip], wrist)
            self.finger_states[tip] = is_extended
            if is_extended:
                extended += 1
        return extended

    def is_hand_closed(self, frame: np.ndarray) -> Optional[bool]:
        """Devuelve True si el puno esta cerrado, False si esta abierta o None si no hay mano."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._detector.detect(mp_image)

        if not result.hand_landmarks:
            self.last_landmarks = None
            return None

        self.last_landmarks = result.hand_landmarks[0]
        extended = self._count_extended_fingers(self.last_landmarks)
        return extended < 3

    def draw_hand(self, frame: np.ndarray) -> np.ndarray:
        if self.last_landmarks is None:
            return frame

        height, width, _ = frame.shape
        points = [(int(lm.x * width), int(lm.y * height)) for lm in self.last_landmarks]
        wrist_pt = points[0]

        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (0, 240, 255), 2, cv2.LINE_AA)

        for tip_idx, _ in FINGER_PAIRS:
            is_ext = self.finger_states.get(tip_idx, False)
            line_color = (0, 255, 100) if is_ext else (0, 70, 255)
            cv2.line(frame, wrist_pt, points[tip_idx], line_color, 1, cv2.LINE_AA)

        for idx, pt in enumerate(points):
            if idx in self.finger_states:
                dot_color = (0, 255, 0) if self.finger_states[idx] else (0, 0, 255)
                cv2.circle(frame, pt, 6, dot_color, -1)
            elif idx == 0:
                cv2.circle(frame, pt, 7, (255, 0, 255), -1)
            else:
                cv2.circle(frame, pt, 4, (255, 200, 0), -1)

        return frame

    @staticmethod
    def _distance(point_a, point_b) -> float:
        dx = point_a.x - point_b.x
        dy = point_a.y - point_b.y
        return (dx * dx + dy * dy) ** 0.5


class PersonDetector:
    """Detecta la persona mas grande en el frame y devuelve su bounding box."""

    def __init__(
        self,
        model_path: str = "efficientdet_lite0.tflite",
        score_threshold: float = 0.5,
    ) -> None:
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.ObjectDetectorOptions(
            base_options=base_options,
            score_threshold=score_threshold,
            running_mode=vision.RunningMode.IMAGE,
            category_allowlist=["person"],
        )
        self._detector = vision.ObjectDetector.create_from_options(options)

    def detect_bbox(self, frame: np.ndarray, padding: int = 10) -> Optional[Tuple[int, int, int, int]]:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, _ = frame.shape
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._detector.detect(mp_image)

        if not result.detections:
            return None

        best_area = 0
        best_bbox = None
        for detection in result.detections:
            box = detection.bounding_box
            area = box.width * box.height
            if area > best_area:
                best_area = area
                x = max(0, int(box.origin_x) - padding)
                y = max(0, int(box.origin_y) - padding)
                w = min(width - x, int(box.width) + padding * 2)
                # Extiende la caja hasta el borde inferior para cubrir todo el torso
                h = height - y
                best_bbox = (x, y, w, h)

        return best_bbox

    def draw_box(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        x, y, w, h = bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        return frame
