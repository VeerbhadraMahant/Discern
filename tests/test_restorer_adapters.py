import numpy as np
import pytest

from discern.models.loading import load_adapter
from discern.models.registry import load_registry
from discern.models.roles import Image

REGISTRY = load_registry()


def _scene(low: int, high: int) -> Image:
    """A horizontal brightness ramp with noise, 360 x 640."""
    ramp = np.linspace(low, high, 640)[None, :, None]
    noise = np.random.default_rng(0).normal(0, 8, (360, 640, 3))
    return np.clip(ramp + noise, 0, 255).astype(np.uint8)


FOG = _scene(140, 220)
NIGHT = _scene(5, 60)


def _check_restored(src: Image, out: Image) -> None:
    assert out.shape == src.shape and out.dtype == np.uint8
    assert out.ndim == 3 and out.shape[2] == 3
    assert not np.array_equal(out, src)


def test_classical_adapters_follow_the_restorer_protocol() -> None:
    pytest.importorskip("cv2")
    for name, src in [
        ("classical-dehaze", FOG),
        ("classical-lowlight", NIGHT),
        ("classical-denoise", NIGHT),
    ]:
        adapter = load_adapter(REGISTRY[name], device="cpu")
        assert adapter.name == name  # type: ignore[attr-defined]
        _check_restored(src, adapter.restore(src))  # type: ignore[attr-defined]


def test_classical_lowlight_brightens_a_dark_image() -> None:
    pytest.importorskip("cv2")
    adapter = load_adapter(REGISTRY["classical-lowlight"], device="cpu")
    assert adapter.restore(NIGHT).mean() > NIGHT.mean()  # type: ignore[attr-defined]


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("name", "src"),
    [
        ("swinir-denoise", NIGHT),
        ("zero-dce-pp", NIGHT),
        ("llflow-lowlight", NIGHT),
        ("mprnet-derain", FOG),
    ],
)
def test_restorer_smoke(name: str, src: Image) -> None:
    pytest.importorskip("torch")
    adapter = load_adapter(REGISTRY[name])
    _check_restored(src, adapter.restore(src))  # type: ignore[attr-defined]


@pytest.mark.gpu
@pytest.mark.parametrize("factor", [2, 4])
def test_real_esrgan_smoke(factor: int) -> None:
    pytest.importorskip("torch")
    src = FOG[:120, :160].copy()
    out = load_adapter(REGISTRY["real-esrgan-x4plus"]).upscale(src, factor)  # type: ignore[attr-defined]
    assert out.shape == (120 * factor, 160 * factor, 3) and out.dtype == np.uint8
