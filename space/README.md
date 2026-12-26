---
title: Discern
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.29.1
python_version: "3.12"
app_file: app.py
hf_oauth: true
pinned: false
---

# Discern

Discern looks through road video and points at the moments worth a look: possible collisions, near
misses, riders without helmets, overloaded two-wheelers, people on the road, wrong-way driving and
stopped vehicles. Every flag comes with a time and what it rests on: the road users and a
measurement, or a note that only the vision model saw it. You can ask questions about the clip. A photo
works too, for the checks that need no motion.

A check that could not run on a clip is listed with the reason, so silence is never mistaken for
"nothing happened". Fog, rain, darkness and noise are cleaned first when that helps detection.

This is a research demo built on open models. It misses things and flags harmless ones, so a person
should look at the video before acting on a result. It is not evidence against anyone.

## Privacy

Uploads live in a temporary session directory and are deleted when the session expires. Media is
kept for training only if you opt in when sending feedback. The page states the retention period and
the limits that apply.

## Licenses

Some restoration weights used here are licensed for non-commercial use only, so this demo is
non-commercial. The page lists them, read from the model registry. The detectors are AGPL-3.0.

Sign in with Hugging Face so GPU time is counted against your own quota.
