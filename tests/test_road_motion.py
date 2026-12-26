import cv2
import numpy as np
import pytest

from discern.config import load_settings
from discern.models.roles import Image
from discern.road.motion import CameraMotionEstimator, to_reference
from discern.road.schemas import CameraMotion
from discern.video.types import SampledFrame
from discern.vision.boxes import Box

THRESHOLDS = load_settings("local_lite").thresholds.road
FPS = 10
SIZE = (320, 180)


def scene(size: tuple[int, int] = (900, 400)) -> Image:
    """A textured static world, larger than the view."""
    noise = np.random.default_rng(0).integers(0, 256, (size[1] // 10, size[0] // 10, 3), np.uint8)
    return np.asarray(cv2.resize(noise, size, interpolation=cv2.INTER_CUBIC), np.uint8)


def view(world: Image, x: float) -> Image:
    shift = np.array([[1.0, 0.0, -x], [0.0, 1.0, -20.0]])
    return np.asarray(cv2.warpAffine(world, shift, SIZE), np.uint8)


def sampled(index: int, image: Image) -> SampledFrame:
    # the original video is twice the working resolution
    return SampledFrame(
        index=index, time=index / FPS, image=image, original_size=(SIZE[0] * 2, SIZE[1] * 2)
    )


def estimate(xs: list[float], boxes: tuple[Box, ...] = ()) -> CameraMotion:
    estimator = CameraMotionEstimator(THRESHOLDS)
    world = scene()
    for i, x in enumerate(xs):
        estimator.update(sampled(i, view(world, x)), boxes)
    return estimator.result()


def test_a_still_camera_is_fixed_and_keeps_points_in_place() -> None:
    motion = estimate([0.0] * 20)
    assert motion.kind == "fixed"
    assert to_reference(motion, 19, (200.0, 100.0)) == pytest.approx((200.0, 100.0), abs=0.5)


def test_a_panning_camera_is_moving_and_maps_points_back_to_the_first_frame() -> None:
    motion = estimate([3.0 * i for i in range(20)])
    assert motion.kind == "moving"
    assert motion.median_shift == pytest.approx(3.0 * FPS / SIZE[0], rel=0.1)
    # panned 57 working pixels = 114 original pixels to the right
    assert to_reference(motion, 19, (200.0, 100.0)) == pytest.approx((314.0, 100.0), abs=2.0)


def test_each_step_of_a_pan_is_told_in_working_pixels() -> None:
    estimator, world = CameraMotionEstimator(THRESHOLDS), scene()
    steps = [estimator.update(sampled(i, view(world, 20.0 * i)), ()) for i in range(5)]
    assert steps[0] == (0.0, 0.0)
    assert np.array(steps[1:]) == pytest.approx(np.array([[20.0, 0.0]] * 4), abs=1.0)
    estimator.new_shot()
    assert estimator.update(sampled(5, view(world, 0.0)), ()) == (0.0, 0.0)


def test_steps_stay_right_on_a_long_drive_forward() -> None:
    # A texture that repeats with the distance from its middle, so driving into it never ends.
    texture = scene((512, 256))
    y, x = np.mgrid[: SIZE[1], : SIZE[0]].astype(np.float32)
    x, y = x - SIZE[0] / 4, y - SIZE[1] / 2  # driving towards a point left of the centre
    turn = ((np.arctan2(y, x) / (2 * np.pi) + 0.5) * 512).astype(np.float32)
    away = np.log(np.hypot(x, y) + 1e-3) * 512 / (2 * np.pi)

    def ahead(i: int) -> Image:
        far = ((away - i * np.log(1.1) * 512 / (2 * np.pi)) % 256).astype(np.float32)
        return np.asarray(cv2.remap(texture, turn, far, cv2.INTER_LINEAR, None, cv2.BORDER_WRAP))

    estimator = CameraMotionEstimator(THRESHOLDS)
    steps = np.array([estimator.update(sampled(i, ahead(i)), ()) for i in range(420)])
    # the centre was closer to that point by a tenth in the frame before
    assert np.median(steps[-20:, 0]) == pytest.approx(-SIZE[0] / 4 * (1 - 1 / 1.1), abs=1.0)


def test_a_camera_that_moves_and_then_stops_is_moving() -> None:
    drive = [3.0 * i for i in range(20)]
    assert estimate(drive + [drive[-1]] * 200).kind == "moving"


def test_a_single_jolt_leaves_the_camera_fixed() -> None:
    assert estimate([0.0] * 20 + [8.0] + [0.0] * 20).kind == "fixed"


def test_moving_road_users_do_not_move_the_camera() -> None:
    world, estimator = scene(), CameraMotionEstimator(THRESHOLDS)
    for i in range(20):
        image = view(world, 0.0)
        image[:, 40:280] = view(world[::-1], 5.0 * i)[:, 40:280]  # traffic fills the view
        estimator.update(sampled(i, image), [Box(30, 0, 290, 180)])
    assert estimator.result().kind == "fixed"


def test_a_blank_view_does_not_say_whether_the_camera_moves() -> None:
    estimator = CameraMotionEstimator(THRESHOLDS)
    for i in range(5):
        estimator.update(sampled(i, np.zeros((SIZE[1], SIZE[0], 3), np.uint8)), [])
    motion = estimator.result()
    assert motion.kind == "unknown" and motion.median_shift == 0.0
    assert to_reference(motion, 4, (10.0, 20.0)) == (10.0, 20.0)


def test_a_short_light_in_the_dark_does_not_say_that_the_camera_moves() -> None:
    estimator, world = CameraMotionEstimator(THRESHOLDS), scene()
    dark = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    for i in range(40):
        lit = i in (20, 21)
        estimator.update(sampled(i, view(world, 3.0 * i) if lit else dark), [])
    assert estimator.result().kind == "unknown"


def test_a_drive_that_ends_in_the_dark_is_still_a_drive() -> None:
    estimator, world = CameraMotionEstimator(THRESHOLDS), scene()
    dark = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    for i in range(65):
        estimator.update(sampled(i, view(world, 3.0 * i) if i < 30 else dark), [])
    assert estimator.result().kind == "moving"


def test_a_cut_starts_a_new_reference() -> None:
    estimator, world = CameraMotionEstimator(THRESHOLDS), scene()
    for i in range(5):
        estimator.update(sampled(i, view(world, 3.0 * i)), [])
    estimator.new_shot()
    estimator.update(sampled(5, view(world[::-1], 0.0)), [])
    assert to_reference(estimator.result(), 5, (10.0, 20.0)) == (10.0, 20.0)


def test_no_frames_is_a_fixed_camera() -> None:
    assert CameraMotionEstimator(THRESHOLDS).result() == CameraMotion(kind="fixed")
