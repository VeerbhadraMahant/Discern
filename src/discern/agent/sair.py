"""SAIR orchestration: perception, restorer and image selection, SR selection."""

import logging
from collections.abc import Mapping

from discern.agent.nodes.image_select import image_select
from discern.agent.nodes.perception import perception
from discern.agent.nodes.restorer_select import NONE, restorer_select
from discern.agent.nodes.sr_select import sr_select
from discern.agent.schemas import ShotPlan
from discern.config.settings import Settings, load_settings
from discern.models.roles import VLM, Image, Restorer
from discern.trace import TraceCollector

logger = logging.getLogger(__name__)


def plan_image(
    vlm: VLM,
    trace: TraceCollector,
    image: Image,
    restorers: Mapping[str, Restorer],
    settings: Settings | None = None,
    super_resolution: bool = True,
) -> tuple[ShotPlan, Image]:
    """Plan SAIR decisions for one image. Returns the plan and the original or restored image.

    Super-resolution is only decided here (`sr_factor`); applying it is the caller's job. A caller
    that never applies it passes `super_resolution=False` to save the VLM call.
    """
    target = (settings or load_settings()).thresholds.agent.sr_target_long_side
    decisions: list[str] = []

    profile = perception(vlm, trace, image)
    decisions.append(f"perception: {profile.key}")

    chosen = image
    use_restored = False
    restorer_name = restorer_select(vlm, trace, profile).restorer
    if restorer_name == NONE:
        decisions.append("restorer_select: none")
    elif restorer_name not in restorers:
        decisions.append(f"restorer_select: {restorer_name} unavailable, using none")
        restorer_name = NONE
    else:
        decisions.append(f"restorer_select: {restorer_name}")
        try:
            restored = restorers[restorer_name].restore(image)
        except Exception:
            logger.exception("restorer %s failed", restorer_name)
            decisions.append(f"restore: {restorer_name} failed, using none")
            restorer_name = NONE
        else:
            choice = image_select(vlm, trace, profile, image, restored).choice
            if choice == "restored":
                chosen, use_restored = restored, True
            decisions.append(f"image_select: {choice}")

    sr_factor: int | None = None
    if super_resolution:
        factor = sr_select(vlm, trace, chosen, profile, target).factor
        decisions.append(f"sr_select: {factor}")
        sr_factor = None if factor == "off" else factor

    plan = ShotPlan(
        restorer=restorer_name,
        use_restored=use_restored,
        sr_factor=sr_factor,
        decisions=decisions,
    )
    return plan, chosen
