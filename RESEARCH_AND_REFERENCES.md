# Research and references

Everything this project drew on: the paper it implements, the methods and models behind each
component, the datasets, platform documentation, tooling, design sources, and the original
experiments we ran to answer questions the literature did not.

**How to read the verification notes.** Model IDs, pinned revisions and licenses were checked against
the Hugging Face API, the GitHub API and upstream license files on **2026-10-03** and are recorded in
`configs/models.yaml`. Paper titles, authors and arXiv numbers in sections 2 to 5 were written from
memory of the literature, not re-fetched in the session that wrote this file, except the DetAS paper
itself (a local copy is kept at `docs/paper/DetAS.pdf`, which is gitignored). The same holds for the time-to-contact and
traffic-conflict references in section 2.4. Check a reference before citing it formally.

## 1. The foundational paper

**Detect in Any Scene: An Agentic Framework for Object Detection with Experience-Aware Reasoning**
(DetAS and DetAS-X), arXiv 2605.31174.

What we took from it:

| Idea | Where it lives in Discern |
|-|-|
| SAIR: scene label, one restorer per label, original-vs-restored image selection, super-resolution to a 2K target | `src/discern/agent/sair.py`, `agent/nodes/{perception,restorer_select,image_select,sr_select}.py` |
| MED: top-K=2 detector experts, instance grouping by IoU > 0.5 and crop cosine > 0.5 (32x32 crops, box expansion alpha=0.25), crop-level adjudication with group rejection | `vision/grouping.py`, `agent/med.py`, `agent/nodes/{detector_select,adjudicate}.py` |
| SEEH: node-level experience harvested from labelled samples | Implemented, measured, found not to help, removed in December 2026 (section 7) |
| DetAS-X attributes: object scale, density, visibility, illumination | `SceneProfile` in `agent/schemas.py` |
| F1 at IoU 0.5 as the headline metric | `eval/metrics.py` |

All paper constants are in `configs/thresholds.yaml`. Every place we interpreted an unspecified detail
or deviated is tabled in README section 4.

## 2. Methods behind each component

### 2.1 Restoration and enhancement

| Component | Method | Reference | Used for |
|-|-|-|-|
| Display dehazing (`vision/dehaze.py`) and the classical dehaze restorer | Dark channel prior | K. He, J. Sun, X. Tang. *Single image haze removal using dark channel prior.* CVPR 2009; TPAMI 2011 | Haze removal |
| Transmission refinement | Guided filter | K. He, J. Sun, X. Tang. *Guided image filtering.* ECCV 2010; TPAMI 2013 | Removes block halos from the transmission map |
| Deraining | MPRNet | Zamir et al. *Multi-stage progressive image restoration.* CVPR 2021 (arXiv 2102.02808). Code: github.com/swz30/MPRNet. Academic Public License | `restorer_derain` |
| Denoising | SwinIR | Liang et al. *SwinIR: Image restoration using Swin Transformer.* ICCVW 2021 (arXiv 2108.10257). Code: github.com/JingyunLiang/SwinIR. Apache-2.0 | `restorer_denoise` |
| Low light, fast | Zero-DCE++ | Li, Guo, Loy. *Learning to enhance low-light image via zero-reference deep curve estimation.* TPAMI 2021 (arXiv 2103.00860). Code: github.com/Li-Chongyi/Zero-DCE_extension. CC BY-NC 4.0 | `restorer_lowlight` |
| Super-resolution | Real-ESRGAN | Wang et al. *Real-ESRGAN: Training real-world blind super-resolution with pure synthetic data.* ICCVW 2021 (arXiv 2107.10833). Code: github.com/xinntao/Real-ESRGAN. BSD-3-Clause | 2K-target super-resolution, tiled |
| Classical fallbacks (`vision/restoration.py`) | CLAHE plus gamma; non-local means; simple dark channel prior | Standard OpenCV techniques | Restorers that need no weights |

### 2.2 Detection and grounding

| Component | Reference | Used for |
|-|-|-|
| YOLO26m (`yolo26m.pt`, Ultralytics assets v8.4.0) | Ultralytics YOLO26, trained on COCO. AGPL-3.0 | Road users in every frame of the safety pass |
| Helmet model | Fine-tuned here by `scripts/train_helmet.py` on the data in section 3 | Helmet or bare head, on two-wheeler crops |
| YOLO-World v2 (`yolov8s-worldv2.pt`) | Cheng et al. *YOLO-World: Real-time open-vocabulary object detection.* CVPR 2024 (arXiv 2401.17270). Via Ultralytics (AGPL-3.0) | Fast open-vocabulary detector, for questions outside the road-user list |
| OWLv2 (`google/owlv2-base-patch16-ensemble`) | Minderer et al. *Scaling open-vocabulary object detection.* NeurIPS 2023 (arXiv 2306.09683) | Accurate local detector; best single detector on most of our degraded sets |
| Grounding DINO (`IDEA-Research/grounding-dino-base`) | Liu et al. *Grounding DINO: Marrying DINO with grounded pre-training for open-set object detection.* ECCV 2024 (arXiv 2303.05499) | Accurate detector on the hosted profile |
| VLM grounding | Qwen3-VL's native box output, normalised to a 0 to 1000 coordinate convention, converted in one adapter | Relational phrases; zero-shot baseline |

### 2.3 Vision-language model and embeddings

| Component | Reference | Used for |
|-|-|-|
| Qwen3-VL (4B 4-bit local, 8B bf16 hosted) | Qwen Team. *Qwen3-VL technical report* (arXiv 2511.21631). Apache-2.0. The paper's own agent is Qwen3-VL-8B | Perception, restorer veto, image selection, adjudication, query parsing, answer phrasing, captions |
| SigLIP 2 (`google/siglip2-base-patch16-224`) | Tschannen et al. *SigLIP 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features* (arXiv 2502.14786). Apache-2.0 | Frame embeddings for retrieval, track re-identification, crop similarity |
| 4-bit loading | bitsandbytes NF4 quantization (Dettmers et al., *QLoRA*, NeurIPS 2023, arXiv 2305.14314, introduced NF4) | Fit the 4B VLM in 8 GB |

### 2.4 Video

| Component | Reference | Used for |
|-|-|-|
| ByteTrack | Zhang et al. *ByteTrack: Multi-object tracking by associating every detection box.* ECCV 2022 (arXiv 2110.06864). Implementation: `supervision` (MIT) | Linking fused boxes into tracks |
| Shot detection | PySceneDetect ContentDetector (BSD-3-Clause), threshold 27 | One SAIR plan per shot |
| Decoding and encoding | PyAV (FFmpeg bindings) and FFmpeg H.264 | Frame decoding; annotated video export |
| Keyframe selection | Variance of the Laplacian as a sharpness measure (Pech-Pacheco et al., 2000) | Sharpest frame near each shot's midpoint |
| Track re-identification | A track must reappear where the earlier one stopped or was heading, then match on SigLIP 2 crop embeddings. Looks alone merged 205 tracks of a busy junction into 80 | Joining tracks broken by an occlusion |
| Camera motion (`road/motion.py`) | Corner tracking (Shi and Tomasi 1994; pyramidal Lucas and Kanade) on the background, similarity transform by RANSAC (Fischler and Bolles 1981), matched to an anchor frame | Telling fixed from moving cameras; measuring road users in one frame of reference |
| Time to contact (`road/contact.py`) | Lee, *A theory of visual control of braking based on information about time-to-collision*, Perception 1976: growth rate of an object's size gives the time left, without knowing its size or distance | Near misses seen from a moving camera |
| Surrogate safety measures | The traffic conflict technique (Hyden 1987) and time to collision (Hayward 1972) as measures of near misses | The near-miss rule |

### 2.5 Agent engineering ideas

| Idea | Source | Where used |
|-|-|-|
| Structured outputs with schema validation, one repair retry, deterministic fallback | General practice for LLM reliability (JSON schema validation; Pydantic v2) | `agent/llm_io.py` |
| Set-of-marks style prompting: numbered boxes drawn on a crop so the VLM answers with an index | Yang et al. *Set-of-Mark prompting unleashes extraordinary visual grounding in GPT-4V* (arXiv 2310.11441) | Group and track adjudication |
| Verifying generated numbers against computed facts | Our design; related to "faithfulness checking" of generated text | `query/answer.py` |

## 3. Datasets and benchmarks

All datasets are used for local evaluation only. None are redistributed or shipped in the Space.
Image sets came from community Hugging Face mirrors because official download paths needed
registration.

| Dataset | Reference | Source we used | Use |
|-|-|-|-|
| BDD100K | Yu et al. *BDD100K: A diverse driving dataset for heterogeneous multitask learning.* CVPR 2020 (arXiv 1805.04687) | HF mirror `dgural/bdd100k` (validation) | Clear, rainy and night road subsets, for the road-user detector |
| HazyDet | Feng et al. *HazyDet: Open-source benchmark for drone-view object detection with depth-cues in hazy scenes* (arXiv 2409.19833) | HF dataset `ironmanfcf/HazyDet`, `real_world.zip` | Real hazy aerial frames |
| DarkFace | Yuan et al., UG2+ Challenge Dark Face dataset (low-light faces) | HF dataset `hieupth/dark_face` | Extreme low light |
| COCO val2017 | Lin et al. *Microsoft COCO: Common objects in context.* ECCV 2014 (arXiv 1405.0312) | Official annotations | Clean reference |
| Helmet data | `cute-face/bike-helmet-dataset`, CC BY 4.0 | Hugging Face, labelled parts only | Training and testing the helmet model |
| Accident data | `justjuu/traffic-accident-cctv-object-detection`, CC0 | Hugging Face | Testing the question that spots an earlier crash, and one older experiment. Not used in the product |

BDD100K and HazyDet are for research or non-commercial use.

### Test clips

From Wikimedia Commons; authors and licences read from the Commons API on 2026-12-26. The labels in
`tests/fixtures/road_labels/` were made by an AI agent reading frames, not by a person. Clips that show
crashes are for testing only and are not published on the site.

| Name | Title on Commons | Author | Licence | Camera |
|-|-|-|-|-|
| a40 | [Motorway A40 - on bridge above the traffic](https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm) | Kathinka Engels | CC BY 3.0 | fixed |
| cuttack | [Moving vehicles in Link road, Cuttack, Odisha](https://commons.wikimedia.org/wiki/File:Moving_vehicles_in_Link_road,_Cuttack,_Odisha.webm) | Subhashish Panigrahi | CC BY-SA 3.0 | fixed |
| delhi | [Stray Cattle in Lutyens Delhi](https://commons.wikimedia.org/wiki/File:Stray_Cattle_in_Lutyens_Delhi.webm) | Fowler&fowler | CC BY-SA 3.0 | moving |
| zebra | [The car hit the woman crossing the zebra crossing [...]](https://commons.wikimedia.org/wiki/File:The_car_hit_the_woman_crossing_the_zebra_crossing_and_the_white_car_on_the_left_at_the_exit_of_the_roundabout_at_the_same_time.webm) | not named | public domain, as stated on Commons | moving |
| bypass | [Connect to the opposite lane and bypass the traffic accident section](https://commons.wikimedia.org/wiki/File:Connect_to_the_opposite_lane_and_bypass_the_traffic_accident_section.webm) | not named | public domain, as stated on Commons | moving |
| jilin | [Jilin Tonghua car rear-end collision accident, 2025-03-11](https://commons.wikimedia.org/wiki/File:Jilin_Tonghua_car_rear-end_collision_accident,_2025-03-11.webm) | not named | public domain, as stated on Commons | fixed |
| troopers | [Dashcam Captures Car Crashing into State Troopers - 2002](https://commons.wikimedia.org/wiki/File:Dashcam_Captures_Car_Crashing_into_State_Troopers_-_2002.webm) | OSHP | public domain, as stated on Commons | moving |

## 4. Metrics

| Metric | Definition as implemented |
|-|-|
| F1 at IoU 0.5 | Class-aware greedy matching, as in the paper (`eval/metrics.py`) |
| Event precision and recall, and counts | A flag is right when it overlaps a labelled moment of the same kind; a count is right when it falls in the labelled range (`eval/road_metrics.py`) |
| Verifier pass rate | Share of answers whose numbers and times match the computed facts within 0.5 s |
| Seconds per video second | Wall time on the local RTX 4060 divided by clip length |

## 5. Platform, tooling and documentation

| Topic | Source | What we relied on it for |
|-|-|-|
| Hugging Face ZeroGPU | Hugging Face Spaces documentation (ZeroGPU and the `spaces.GPU` decorator) | Per-call duration limits, supported Python versions (3.12.12 and 3.10.13 only), shared Blackwell slice (about 48 GB, sm_120), per-visitor daily quota |
| Gradio 6 and the Gradio JS client (`@gradio/client`) | gradio.app documentation | Hosted UI, named API endpoints, browser client |
| Hugging Face Hub API | huggingface.co docs | Verifying model IDs, revisions, licenses; dataset downloads |
| transformers | Hugging Face transformers docs (Qwen3-VL, OWLv2, Grounding DINO, SigLIP 2 implementations) | Pure-PyTorch model code, avoiding custom CUDA ops on sm_120 |
| PyTorch CUDA 12.8 wheels | pytorch.org (`cu128` index) | Blackwell-compatible builds; the RTX 4060 (sm_89) also runs them |
| uv | docs.astral.sh/uv | Dependency groups, lockfile, isolated environments |
| ruff, mypy, pytest | Their documentation | Lint, strict typing, tests |
| MLflow | mlflow.org docs | Experiment tracking with a local sqlite store |
| GitHub Actions and self-hosted runners | GitHub docs | CI and publishing the Space |
| Vercel | vercel.com docs | Static hosting of the React frontend |
| React 19, Vite, Tailwind v4, Vitest, Phosphor Icons | Their documentation | Frontend |
| Supervision, PySceneDetect, PyAV | Project documentation | Tracking, shot detection, decoding |

## 6. Design sources

| Source | Used for |
|-|-|
| European direction and warning signs, road markings | The idea behind the site: an incident sheet, with the timeline drawn as a strip of road. All pictograms are our own drawings |
| WCAG 2.x (contrast 4.5:1 for text, 3:1 for large text and marks) | Colour decisions, checked in the frontend tests |
| IBM Plex Sans and Mono | Typography, self-hosted (SIL OFL 1.1; provenance in `frontend/public/fonts/LICENSES.md`) |
| Phosphor Icons | Interface icons (MIT) |

The resulting rules are in `frontend/DESIGN.md`.

## 7. Original experiments (our own research)

These answer questions the paper and the literature did not. Road results are in README section 5. Rows
marked v1 were run on the first version (October 2026); scripts removed since are in the git history.

| Question | Experiment | Finding |
|-|-|-|
| v1: How do the off-the-shelf detectors compare under degradation? | `run_baselines.py` on six datasets | OWLv2 leads on degraded sets; YOLO-World leads on COCO; Grounding DINO base is weak at our thresholds |
| v1: Does restoration help detection? | `run_ablations_m2.py` (always-restore vs never vs SAIR) | Usually not. The image selector avoids the harm by rarely accepting the restored image |
| v1: Does fusing detectors help? | `run_ablations_m3.py` (singles, pairs, all three, with and without VLM adjudication) | Best pair about equals best single; all three is worse; adjudication adds little because the VLM rarely rejects |
| v1: Can the VLM adjudicate groups? | `diagnose_adjudication.py` | On BDD night it kept 42 of 50 false groups and all 9 real ones |
| v1: Does experience memory improve decisions? | `harvest.py` (6800 records) and `run_ablation_m9.py` (prompt injection, per-node policy, joint policy) | No. The 4B VLM ignores injected evidence; harvest F1 with cheap fusion does not predict end-to-end behaviour |
| v1: How does the video pipeline behave? | `make_synthetic_clips.py`, `eval_video_smoke.py` on 24 clips | Count exact-match 0.136, MAE 2.8, box F1 0.567, verifier pass rate 0.962, 22 GPU-seconds per video second; counts mostly low |
| v1: Which grouping thresholds and detector operating points? | Per-detector threshold tuning on separate 50-image splits | One global cutoff wrongly favoured YOLO-World; per-detector thresholds fixed it |

## 8. Where the numbers and decisions are recorded

- README sections 4 (deviations from the paper), 5 (results) and 6 (limits).
- `docs/road-safety.md` for the rule behind each check and the full results.
- `configs/models.yaml` for model IDs, pinned revisions and licences; `configs/thresholds.yaml` for paper
  values and road thresholds, each with a comment on its origin.
