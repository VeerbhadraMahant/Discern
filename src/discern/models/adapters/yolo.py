from collections.abc import Sequence

from ultralytics import YOLO

from discern.config.settings import CONFIG_DIR
from discern.models.manager import RegistryEntry
from discern.models.roles import SCORE_FLOOR, Detection, Image
from discern.vision.boxes import Box


class YoloAdapter:
    """Closed-set YOLO weights. `model_id` is a weight file relative to the repository root; the
    class names come from the file and `targets` selects among them."""

    def __init__(self, entry: RegistryEntry, device: str = "cuda") -> None:
        self.name = entry.name
        self._device = device
        self._model = YOLO(CONFIG_DIR.parent / entry.model_id)

    def detect(self, image: Image, targets: Sequence[str]) -> list[Detection]:
        # Ultralytics treats numpy input as BGR; our images are RGB.
        result = self._model.predict(
            image[:, :, ::-1], conf=SCORE_FLOOR, device=self._device, verbose=False
        )[0]
        return [
            Detection(
                box=Box(*b.xyxy[0].tolist()),
                label=result.names[int(b.cls[0])],
                score=float(b.conf[0]),
                detector=self.name,
            )
            for b in result.boxes
            if result.names[int(b.cls[0])] in targets
        ]
