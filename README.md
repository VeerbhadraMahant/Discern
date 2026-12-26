# Discern

**Find the dangerous moments in road footage.**

Open a clip from a roadside camera or a dashcam. Discern finds and tracks every road user, runs seven
safety checks, and shows you when to look and why. Then you can ask questions about the clip. Every
flag comes with the time and what it rests on: the road users and a measurement, or, for a crash that
only the vision model saw, a note that says so.

It uses open models only, costs nothing to run, and works on an 8 GB laptop GPU.

> **Status: working research prototype.** It misses things and flags harmless ones, so a person should
> look at the video before acting on a result. It is not evidence against anyone. Section 5 has the
> measured accuracy, including what did not work.

**Contents:** [1. What it checks](#1-what-it-checks) | [2. Run it](#2-run-it) |
[3. How it works](#3-how-it-works) | [4. The paper behind it](#4-the-paper-behind-it) |
[5. Measured results](#5-measured-results) | [6. Limits](#6-limits) |
[7. Tests, CI and deployment](#7-tests-ci-and-deployment) | [8. Repository map](#8-repository-map) |
[9. Licences and privacy](#9-licences-and-privacy) | [10. For contributors and agents](#10-for-contributors-and-agents)

---

## 1. What it checks

| Check | Cameras | Flagged when |
|-|-|-|
| Possible collision | fixed and moving | two road users touch at the same depth and one changes speed abruptly, or something ahead of a dashcam looms close and then the camera stops or the object vanishes, or the vision model sees something being hit |
| Near miss | fixed and moving | two road users close fast enough to touch within 1 second, one of them brakes or swerves, and they do not touch |
| No helmet | fixed and moving | a rider's head is bare in most clear views |
| Overloaded two-wheeler | fixed and moving | more than two people ride one two-wheeler in most clear views |
| Person on the road | fixed and moving | someone on foot stays on the carriageway for at least 1 second |
| Wrong way | fixed only | a vehicle moves against the established flow of that stretch of road |
| Stopped vehicle | fixed only | a vehicle stands still for 8 seconds where traffic normally moves, and is not in a queue |

It also counts road users by type: people, bicycles, motorcycles, cars, auto-rickshaws, buses, trucks
and animals.

- Every flag is **likely** or **to review**. "To review" means the evidence is thin.
- A check that could not run is listed as **not checked**, with the reason. No flags never means "safe".
- A photo works too, for the checks that need no movement.

**Left out on purpose:** speed in km/h (needs calibration for each camera), red-light jumping (needs the
signal and the stop line), number plates, face recognition and live streams.

## 2. Run it

```bash
# one-time
uv sync                                  # core and dev, what CI uses
uv sync --group gpu --group app          # models and the app

# the analyser: a Gradio page and the API, on port 7860
DISCERN_PROFILE=local_lite uv run python space/app.py

# the site, on port 5173
cd frontend && npm ci && npm run dev
```

The first run downloads several GB of model weights. The helmet model is trained here and is not in git:
without `data/road/weights/helmet.pt` everything else works and the helmet check says it did not run. To
build it, see `scripts/train_helmet.py`.

There are two profiles that differ only in configuration: `local_lite` (8 GB GPU, clips up to 10 minutes)
and `hosted_full` (Hugging Face ZeroGPU, clips up to 30 seconds).

## 3. How it works

```mermaid
flowchart TB
    CLIP[Clip] --> SHOT[Split into shots]
    SHOT --> CLEAN[Cleaning plan per shot<br/>fog, rain, low light, noise]
    CLEAN --> LOOK[Is something hit?<br/>vision model, every 2 seconds]
    LOOK --> CHK
    CLEAN --> DET[Road users in 10 frames a second<br/>YOLO26m]
    DET --> CAM[Camera motion<br/>fixed, moving or unknown]
    DET --> TRK[Tracks<br/>ByteTrack, short-gap re-identification]
    TRK --> RICK[Auto-rickshaws relabelled<br/>SigLIP 2 crop match]
    RICK --> RIDE[Riders and helmets]
    CAM --> CHK[Seven checks<br/>plain code]
    RIDE --> CHK
    CHK --> REP[Safety report]
    REP --> Q[Questions]
```

- **Checks are code, with one exception.** Every count, time and distance is computed. The vision-language
  model labels scene conditions, reads questions and phrases answers. It also looks for crashes, because
  tracking fails in exactly those moments: what only the model saw is always marked for review.
- **No calibration.** Speeds and gaps are measured in the road user's own lengths.
- **The road is learned from the traffic.** The carriageway is where vehicles drive, and the direction of
  flow comes from the other vehicles, so nothing depends on which side a country drives on.
- **Camera motion is removed first.** Frames are matched to an anchor frame using the background only.
- **Questions reuse the report.** "Any near misses?" reads the flags, "how many buses?" reads the tracks.
  Anything else ("is there a traffic cone?") runs open-vocabulary detectors. A verifier compares every
  number and time in an answer with the computed facts, and replaces the text if they differ.

The full specification, with the rule behind each check, is [docs/road-safety.md](docs/road-safety.md).
The API is [frontend/API.md](frontend/API.md).

## 4. The paper behind it

The cleaning and open-vocabulary detection come from *Detect in Any Scene: An Agentic Framework for Object
Detection with Experience-Aware Reasoning* (DetAS, arXiv 2605.31174).

| Paper mechanism | In Discern |
|-|-|
| **SAIR**, self-adaptive image restoration | Kept. Once per shot: describe the scene, choose a restorer, choose original or restored. Super-resolution is implemented and tested, but the app does not use it |
| **MED**, multi-expertise detection | Kept for questions about things outside the road-user list: several detectors, grouped by overlap and looks, then accepted or rejected by the vision-language model |
| **SEEH**, self-evolving experience | Removed. Three ways of using it did not improve results in our tests, see section 5 |

Paper values (alpha 0.25, IoU 0.5, visual similarity 0.5, two detectors, 2K super-resolution target) are the
defaults in `configs/thresholds.yaml`. Where we differ:

| Topic | Paper | Discern | Why |
|-|-|-|-|
| Detector pool | Fine-tuned per benchmark | Off the shelf | People name arbitrary targets, and there is no budget |
| Road users | Same pool | One fast closed-set detector | Seven checks need 10 frames a second, which the pool cannot reach |
| Grouping | Compared-against member unspecified | Greedy by score, against the strongest member | Avoids chains in dense scenes |
| Video | Not addressed | One cleaning plan per shot, tracks as groups | A model call per frame is too slow |
| Local model | Qwen3-VL-8B | Qwen3-VL-4B in 4-bit | Fits 8 GB |

## 5. Measured results

Every number here comes from a run of the code in this repository. The test sets are small, so read them as a
rough guide and not as a benchmark.

**Finding road users.** YOLO26m at 960 px on 300 labelled BDD100K photos, 100 for each condition, after the double
boxes are removed as in the app. The score threshold came from 150 other photos. No script in this repository
repeats this table yet.

| Condition | F1 at IoU 0.5 |
|-|-|
| Clear | 0.71 |
| Rain | 0.71 |
| Night | 0.60 |

**Bare heads.** The helmet model on 198 held-out pictures with 381 labelled heads, by the height of the rider in
the picture. It finds about half of the bare heads and is usually right when it reports one. Riders under 60 px are
never judged.

| Rider height | Precision | Recall |
|-|-|-|
| As photographed | 0.95 | 0.54 |
| 100 px | 0.94 | 0.53 |
| 60 px | 0.91 | 0.48 |
| 40 px | 0.85 | 0.45 |

**Real clips.** Seven clips from Wikimedia Commons, 6.3 minutes in all: four from moving vehicles and three from
fixed cameras. An AI agent labelled them by reading frames, not a person. The labels are in
`tests/fixtures/road_labels/`. All seven, and the six windows cut from them, were run with the `local_lite` profile on
26 December 2026 (commit `00eb986`). Flags are scored on the seven whole clips only:

| Check | Labelled moments found | Flags that were right |
|-|-|-|
| Possible collision | 4 of 5 | 3 of 3 |
| Near miss | 0 of 1 | 0 of 4 |
| No helmet | 1 of 4 bare-headed riders | 0 of 1 |
| Person on the road | 2 of 7 | 13 of 13, 12 of them at one junction where people are on the road all the time |
| Overloaded, wrong way, stopped vehicle | none in the clips | no flags |

"Flags that were right" counts only clips where every moment of that kind is labelled. That is why the helmet flag
that found the labelled rider is not in it.

All three collision flags came from the vision model; the measurements alone found none, as in the first complete run.
A collision counts as found when a flag overlaps it in time. One of the four counts only for that reason: it came about
2 seconds after another crash, and the model did not see it. The other checks score as they did in the first run.

Until this run two of five collision flags were false: both showed what an earlier crash in the same clip had left
behind. The first picture of a reported hit is now also judged alone, and a wreck in it drops the flag. On pictures
from other sources the model saw the crash in 45 of 56 accident pictures, some of which show no clear wreck, and
wrongly saw one in 1 of 60 ordinary traffic photos. Four more accident pictures are left out, because they had been
seen before the question was written; no script in this repository repeats this small test yet. The fix was made because of these clips, so 3 of 3 is not proof
that such flags are gone. It can also hide a real crash: a second one while a wreck is in view, or one the model only
notices after the contact.

**The limits of the checks and the question put to the model were set while looking at these same clips, so expect less
on new footage.**

What went wrong, from the frames and the recorded decisions:

- *The missed collision* is a van rolling into a parked car, too slowly for the near-miss limits. The model described
  a pedestrian in front instead.
- *Three of the false near misses* are cars driving past behind standing cattle: from a low camera the rule takes them
  to be at the same distance. *The fourth* is the camera car stopping behind a parked one, which seemed to rush
  closer: its box first covered only half of it, and the video nearly froze for about a second and then jumped.
- *Of the five missed people on the road,* two were never followed. Three were, but not where the program knows that
  there is road.

| Also measured in that run | Result |
|-|-|
| Fixed or moving camera | right in all 7 clips and the 6 windows cut from them, the clips its limit was set on |
| Counts in six 6 to 20 second windows, inside the labelled range | buses 6 of 6, auto-rickshaws 5, cars 4, people 4, motorcycles 4, trucks 4 |
| Cars, average difference from the label | 5, usually too many, because a car that is lost and found again counts twice |
| Labelled two-wheeler riders that were matched to a vehicle | 5 of 22 |

**What we removed or changed because of measurements** (F1 at IoU 0.5, earlier version of Discern):

- *Cleaning every picture makes detection worse.* On hazy drone photos F1 fell from 0.66 to 0.59 and at night from
  0.52 to 0.44; in rain nothing changed (0.64 and 0.65). So a shot is cleaned only when the model finds that it helps.
- *The paper's experience memory did not help.* F1 without it, and with it in two ways: haze 0.55, 0.54, 0.53; night
  0.57, 0.52, 0.52; rain 0.65, 0.66, 0.66; dark faces 0.21, 0.20, 0.20. It is gone.
- *Joining the two best detectors is about as good as the best one alone* (-0.003 to +0.012).

## 6. Limits

- **It misses dangerous moments.** A clip without flags is not a safe clip. Two-second views can miss a light or
  distant collision.
- **It flags harmless ones.** All four near misses on the test clips were false. A zoom or a jump in the picture can
  look like something closing in, and the vision model can mistake a wiper or an old wreck for a crash.
- **Overloading, wrong way and stopped vehicles have only been tested on made-up scenes.** No test clip shows one.
- **People beside a dashcam's own path are often missed,** because no traffic shows that the road is there.
- **Helmets:** a dark helmet seen from behind can look like hair, so every helmet flag is for review.
- **Counts in dense traffic are too high,** and far-away people and motorcycles are missed.
- **Every check needs road users that are large and visible enough.** The report says when they were not.
- **Speed:** about 7.5 seconds of work for each second of video on an RTX 4060 laptop, plus loading the models.
- **The free online analyser is small.** It takes clips up to 30 seconds: a 15-second clip needs about 40 seconds
  of GPU time, and a visitor without a Hugging Face login gets 2 minutes and only a few runs a day. Questions
  about the safety checks need no GPU unless they name a time, other questions do.

## 7. Tests, CI and deployment

```bash
uv run pytest            # CPU tests, models replaced by fakes
uv run pytest -m gpu     # local GPU only
uv run ruff check .
uv run mypy
cd frontend && npm run typecheck && npm run lint && npm test -- --run && npm run build
```

- **CI** runs the CPU checks and the frontend checks on GitHub-hosted machines, with the core and dev
  dependency groups only.
- **API:** the Gradio app has six named endpoints. An upload is analysed once and its report stays with the
  session, so questions need no second analysis.
- **Analyser:** a Hugging Face Space on ZeroGPU. `scripts/build_space_bundle.py` builds the bundle, and
  `.github/workflows/deploy-space.yml` publishes it on a release tag. Visitors spend their own daily GPU
  allowance. It is at [bhadra244131/discern](https://huggingface.co/spaces/bhadra244131/discern).
- **Site:** static, on Vercel, with `frontend` as the root directory and `VITE_SPACE_URL` pointing at the
  Space. Recorded sample reports work without the analyser.

## 8. Repository map

| Path | What is there |
|-|-|
| `src/discern/road/` | Detection, camera motion, riders, the crash question, the seven checks, and `analyse.py` that joins them |
| `src/discern/video/` | Decoding, shots, ingest, tracking |
| `src/discern/agent/` | Cleaning and detection nodes, versioned prompts |
| `src/discern/query/` | Question parsing, execution, answer verification |
| `src/discern/models/` | Registry, `ModelManager`, one adapter per model |
| `src/discern/serve/` | Engine, sessions, API, Gradio page |
| `src/discern/eval/` | Metrics and the image and road evaluation |
| `configs/` | Models with revisions and licences, the two profiles, thresholds |
| `scripts/` | Evaluation, helmet training, sample export, Space bundle |
| `tests/fixtures/road_labels/` | Labels for the real clips |
| `frontend/` | The site. Design rules are in `frontend/DESIGN.md` |

Sources for every method, model and dataset are in [RESEARCH_AND_REFERENCES.md](RESEARCH_AND_REFERENCES.md).

## 9. Licences and privacy

The code is ours. Models keep their own licences, recorded per entry in `configs/models.yaml`.

| Asset | Licence | Note |
|-|-|-|
| YOLO26m, YOLO-World v2 (Ultralytics) | AGPL-3.0 | The source of a public deployment must be available, and it is |
| Helmet model | AGPL-3.0 base, CC BY 4.0 data | Trained here on `cute-face/bike-helmet-dataset` |
| Qwen3-VL, Grounding DINO, OWLv2, SigLIP 2, SwinIR | Apache-2.0 | |
| Real-ESRGAN, PySceneDetect | BSD-3-Clause | |
| supervision (ByteTrack) | MIT | |
| Zero-DCE++ | CC BY-NC 4.0 | Non-commercial, so the deployment is too |
| MPRNet | Academic Public License | Non-commercial |

BDD100K is used for local evaluation only and is never redistributed; HazyDet and DarkFace were, for the
measurements of the earlier version. The test clips are from Wikimedia Commons, listed with authors and licences in `RESEARCH_AND_REFERENCES.md`. Clips
that show crashes are used for testing only and are not published on the site.

**Privacy.** Uploads live in a session directory and are deleted after an hour without use, or at once with
the delete button. Media is kept for improving the system only if you opt in when sending feedback. Discern
does not recognise faces or read number plates.

## 10. For contributors and agents

1. **Code computes, the model judges.** Counts, times and distances come from code, and so does every flag
   except a crash that only the vision model saw, which is always for review.
2. **Every model answer is structured.** Versioned prompt file, Pydantic schema, one repair retry, then a
   fixed fallback. Never parse free text as the main path.
3. **No model IDs in code.** Add a registry entry and an adapter. Loading goes through `ModelManager`, which
   keeps to the GPU memory budget.
4. **Everything is traced.** Each step records its decision, reason and duration.
5. **Boxes are original-frame pixels**, `xyxy`. Adapters convert at their edge.
6. **No made-up numbers**, in the interface, the docs or the tests' claims. If it was not measured, say so.
7. **Test on CPU first.** Tests must not import torch or gradio, because CI does not install them.
8. **Never commit** weights, datasets, user media, `.env` files or MLflow runs.
9. **On a shared GPU box:** do not `uv sync` while a GPU job runs, and set `YOLO_AUTOINSTALL=false` so
   Ultralytics does not install packages by itself.
