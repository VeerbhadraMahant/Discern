from collections.abc import Sequence

from ultralytics import YOLO

from discern.models.manager import RegistryEntry
from discern.models.roles import SCORE_FLOOR, Detection, Image
from discern.models.weights import WEIGHTS_DIR
from discern.vision.boxes import Box

LOCAL_WEIGHTS = WEIGHTS_DIR.parent / "road" / "weights"
INPUT_SIZE = 960  # best F1 of 640, 960 and 1280 on the BDD100K tuning split


class Yolo26Adapter:
    """Closed-vocabulary COCO detector: targets that are not COCO class names are ignored."""

    def __init__(self, entry: RegistryEntry, device: str = "cuda") -> None:
        self.name = entry.name
        self._device = device
        local = LOCAL_WEIGHTS / entry.model_id
        # Without a local copy (hosted machine) Ultralytics downloads the asset by its name.
        self._model = YOLO(local if local.is_file() else entry.model_id)

    def detect(self, image: Image, targets: Sequence[str]) -> list[Detection]:
        names = self._model.names
        classes = [i for i, name in names.items() if name in targets]
        if not classes:
            return []
        # Ultralytics treats numpy input as BGR; our images are RGB.
        result = self._model.predict(
            image[:, :, ::-1], conf=SCORE_FLOOR, classes=classes, imgsz=INPUT_SIZE,
            device=self._device, verbose=False,
        )[0]
        rows = result.boxes.data.tolist()  # x1, y1, x2, y2, score, class
        return [
            Detection(box=Box(*r[:4]), label=names[int(r[5])], score=r[4], detector=self.name)
            for r in rows
        ]
