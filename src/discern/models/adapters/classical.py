"""Classical restorers (discern.vision.restoration) behind the Restorer protocol."""

from collections.abc import Callable

import numpy as np

from discern.models.manager import RegistryEntry
from discern.models.roles import Image
from discern.vision import restoration


class _ClassicalRestorer:
    _func: Callable[[np.ndarray], np.ndarray]

    def __init__(self, entry: RegistryEntry, device: str = "cpu") -> None:
        self.name = entry.name

    def restore(self, image: Image) -> Image:
        # The functions are written for OpenCV BGR arrays.
        out = type(self)._func(np.ascontiguousarray(image[:, :, ::-1]))
        return np.ascontiguousarray(out[:, :, ::-1])


class ClassicalDehazeAdapter(_ClassicalRestorer):
    _func = staticmethod(restoration.dehaze)


class ClassicalLowLightAdapter(_ClassicalRestorer):
    _func = staticmethod(restoration.low_light_enhancement)


class ClassicalDenoiseAdapter(_ClassicalRestorer):
    _func = staticmethod(restoration.denoise)
