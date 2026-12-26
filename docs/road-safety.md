# Discern for road safety: specification

Status: v2, December 2026. This document is the source of truth for the product. Where an older design
document disagrees, this one wins.

## 1. Purpose

A person uploads a clip from a roadside camera or a dashcam. Discern finds and tracks every road user,
runs a fixed set of road safety checks, and returns a report: what was counted, what was flagged, when,
and the boxes behind it. The person can then ask questions about the clip.

It is a tool for finding the moments worth a person's attention. It does not decide fault, issue
penalties or identify anyone.

**Not done, on purpose:** speed in km/h (needs per-camera calibration), red-light jumping (needs the
signal and the stop line), number plates, faces, live streams.

## 2. Rules carried over

1. Code computes, the VLM judges. Every count, time and distance comes from code. The VLM labels scene
   conditions, says whether two seconds of a clip show something being hit (section 4), parses
   questions and phrases answers; a verifier checks the numbers it writes. Every flag but that one
   follows from measurements, and that one is always `review`.
2. A check that could not run is shown as skipped with its reason. Silence never means "safe".
3. Every event is `likely` or `review`. `review` means a person should look before relying on it.
4. No invented numbers anywhere. Accuracy figures come from `data/road` runs recorded in section 7.
5. Models load through `ModelManager`; every node is traced; boxes are original-frame pixels.

## 3. Pipeline

```
clip -> decode at sample_fps (10) -> shots -> cleaning plan per shot (SAIR)
     -> crash question on every two seconds (VLM)        road/crash.py
     -> per frame: road-user detector (YOLO26m)          road/detect.py
     -> camera motion per frame, fixed or moving         road/motion.py
     -> tracks (ByteTrack) + short-gap re-identification video/tracks.py
     -> auto-rickshaw relabel by crop embedding          road/detect.py
     -> riders: people on two-wheelers, helmets          road/riders.py
     -> checks                                           road/events.py
        (motion from boxes in road/kinematics.py, collisions and near misses in road/contact.py)
     -> SafetyReport                                     road/analyse.py
```

`src/discern/road/schemas.py` holds the data model. Module interfaces:

| Module | Public function |
|-|-|
| `road/detect.py` | `ROAD_CLASSES`, `detect_road_users(detector, image, score) -> list[Detection]`, `without_own_vehicle(found, image) -> list[Detection]`, `relabel_auto_rickshaws(tracks, embedder) -> list[Track]` |
| `road/crash.py` | `watch_for_crashes(ingest, vlm, trace, progress) -> CrashWatch`, `with_crashes(events, checks, watch) -> tuple[list[SafetyEvent], list[Check]]` |
| `road/motion.py` | `CameraMotionEstimator(thresholds)` with `.update(frame, boxes)`, `.new_shot()` and `.result() -> CameraMotion`; `to_reference(motion, frame_index, point)` |
| `road/riders.py` | `find_riders(tracks) -> list[Rider]` (association and counting, pure code) and `judge_helmets(riders, tracks, crops, classifier, thresholds) -> list[Rider]` |
| `road/events.py` | `run_checks(tracks, riders, camera, frame_size, duration, thresholds) -> tuple[list[SafetyEvent], list[Check]]` |
| `road/analyse.py` | `analyse(ingest, detector, helmet_classifier, embedder, trace, progress, crashes) -> SafetyReport` |

## 4. Checks

Speeds and gaps are measured in the road user's own lengths, so they need no calibration. "Footprint" is
the bottom quarter of a box, which approximates where the road user touches the road.

| Check | Cameras | Flag when |
|-|-|-|
| Possible collision | both | footprints of two road users touch at a consistent depth, and at least one changes speed abruptly at that moment; or the vision model sees something being hit (below) |
| Near miss | both | two road users, at least one a moving motor vehicle, close fast enough to touch within `near_miss_ttc_seconds`, and do not touch. On a moving camera, also a road user in the camera vehicle's path that grows fast enough to be reached within that time |
| No helmet | both | a rider's head is judged bare in most clear views. Always `review`: the model mistakes some dark helmets for hair |
| Overloaded two-wheeler | both | more than `max_riders` people on one two-wheeler in most clear views |
| Person on the road | both | a pedestrian (not a rider) stays on the carriageway for `person_on_road_seconds`. Discern cannot tell whether crossing there is allowed |
| Wrong way | fixed only | a vehicle moves against the established flow of that stretch of road |
| Stopped vehicle | fixed only | a vehicle stands still for `stopped_seconds` where traffic normally moves, and is not part of a queue |

**The crash question.** The measured rule needs both road users tracked up to the moment they touch, and
a crash is where tracking fails: people fall, cars spin, the view shakes. On the first real run it found
none of five labelled collisions. So the vision model is also shown every two seconds of a clip as six
numbered frames, a new window every 0.8 s, and asked whether something is hit and in which frame. Code
turns the frame into a time, ignores contact already there in frame 1 (an earlier window saw it, or it is
an old wreck), and joins neighbouring windows into one event. Such an event has no `track_ids` and no
measurements, is always `review`, and says so. A moment the model could not judge is reported in the
check's reason.

A bonnet or dashboard is not a road user: on video, a vehicle box that reaches the bottom edge and spans
half the frame is dropped.

The carriageway is learned from where vehicles drive. The direction of flow is learned from the other
vehicles, so nothing depends on which side a country drives on.

## 5. Questions

Questions about road users reuse the report's tracks, so they need no new detection. Questions about
safety ("any near misses?") read the report's events. Anything else ("is there a traffic cone?") runs the
open-vocabulary detectors with crop adjudication, as before.

## 6. API

The contract is `frontend/API.md`. One streamed call, `/discern_analyse`, replaces clean, detect, ingest
and annotated video.

## 7. Measured results

Filled from `scripts/eval_road.py`. Ground truth for the real clips was labelled by an AI agent reading
frames, not by a person, and is stored in `data/road/labels`. BDD100K and helmet labels are the datasets'
own.
