"""Road safety data model (docs/road-safety.md): what an analysis of one clip produces.

Every quantity here is computed by code from tracks. Boxes and points are pixels of the original
frame; times are seconds from the start of the clip.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from discern.agent.schemas import ShotPlan
from discern.video.types import Shot, Track

RoadClass = Literal[
    "person", "bicycle", "motorcycle", "car", "auto_rickshaw", "bus", "truck", "animal"
]
MOTOR_VEHICLES: frozenset[str] = frozenset({"motorcycle", "car", "auto_rickshaw", "bus", "truck"})

# "unknown": too little background to follow, for example at night or in dense fog
CameraKind = Literal["fixed", "moving", "unknown"]
EventKind = Literal[
    "possible_collision",
    "near_miss",
    "no_helmet",
    "overloaded_two_wheeler",
    "person_on_road",
    "wrong_way",
    "stopped_vehicle",
]
# "likely": every measurement clears its threshold with margin. "review": it only just does, or
# the evidence is thin; a person should look before relying on it.
Certainty = Literal["likely", "review"]

# x' = a*x + b*y + tx, y' = c*x + d*y + ty, as (a, b, tx, c, d, ty)
Affine = tuple[float, float, float, float, float, float]
IDENTITY: Affine = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


class CameraMotion(BaseModel):
    """How the camera moved. `to_reference` maps a sampled frame's pixels into the first sampled
    frame of the same shot, so a static object keeps one position under small camera movement."""

    model_config = ConfigDict(frozen=True)

    kind: CameraKind
    to_reference: dict[int, Affine] = Field(default_factory=dict)  # sampled frame index -> map
    median_shift: float = 0.0  # background shift per second, as a fraction of the frame width


class Rider(BaseModel):
    """A two-wheeler track with the people on it, voted over its frames."""

    vehicle_track: int
    person_tracks: list[int] = Field(default_factory=list)
    riders: int  # people on the vehicle
    frames_seen: int  # frames that contributed to the vote
    bare_heads: int = 0  # riders judged to have no helmet
    helmeted_heads: int = 0
    helmet_score: float = 0.0  # mean confidence of the winning helmet verdict, 0..1
    t_best: float = 0.0  # time of the clearest view


class SafetyEvent(BaseModel):
    """One flagged moment. `reason` is a sentence written by code from `measurements`."""

    id: int
    kind: EventKind
    certainty: Certainty
    t_start: float
    t_end: float
    t_peak: float  # the moment to jump to
    track_ids: list[int]
    measurements: dict[str, float] = Field(default_factory=dict)
    reason: str


class Check(BaseModel):
    """Whether a check ran on this clip. A skipped check is always shown with its reason, so an
    empty result never reads as "nothing happened" when nothing was looked for."""

    kind: EventKind
    ran: bool
    reason: str = ""  # why it was skipped, or a caveat when it ran


class SafetyReport(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    duration: float
    fps: float  # native frame rate
    width: int
    height: int
    analysed_fps: float
    camera: CameraMotion
    shots: list[Shot]
    plans: dict[int, ShotPlan]  # shot id -> cleaning plan
    tracks: list[Track]  # confirmed road users, label is a RoadClass
    riders: list[Rider] = Field(default_factory=list)
    counts: dict[str, int]  # RoadClass -> distinct road users (riders are not pedestrians)
    checks: list[Check]
    events: list[SafetyEvent]
