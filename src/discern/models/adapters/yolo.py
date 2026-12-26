from collections.abc import Sequence

from ultralytics import YOLO

from discern.config.settings import CONFIG_DIR
from discern.models.manager import RegistryEntry
from discern.models.roles import SCORE_FLOOR, Detection, Image
from discern.vision.boxes import Box


class YoloAdapter:
    """Closed-set YOLO weights. `model_id` is a weight file relative to the repository root, which
    Ultralytics downloads when it is missing and one of its own. The class names come from the file
    and `targets` selects among them."""

    def __init__(self, entry: RegistryEntry, device: str = "cuda") -> None:
        self.name = entry.name
        self._device = device
        self._input_size = entry.input_size
        self._model = YOLO(CONFIG_DIR.parent / entry.model_id)

    def detect(self, image: Image, targets: Sequence[str]) -> list[Detection]:
        names = self._model.names
        classes = [i for i, name in names.items() if name in targets]
        if not classes:
            return []
        # Ultralytics treats numpy input as BGR; our images are RGB.
        result = self._model.predict(
            image[:, :, ::-1], conf=SCORE_FLOOR, classes=classes, imgsz=self._input_size,
            device=self._device, verbose=False,
        )[0]
        rows = result.boxes.data.tolist()  # x1, y1, x2, y2, score, class
        return [
            Detection(box=Box(*r[:4]), label=names[int(r[5])], score=r[4], detector=self.name)
            for r in rows
        ]
