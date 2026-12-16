# SceneVoice

A latency-aware vision-language pipeline for spoken scene description, to
support blind and low-vision users. Research prototype from the Group 6
proposal (version 1.1, 2 December 2026). Not a navigation or safety aid.

## Status

Stage 4 first half, 3 December 2026: engineering freeze and
preparation. The system Stage 4 will evaluate is frozen (H1
prompt, frame gate, stop fix, length control, speech path,
Qwen3.5-2B Q4_K_M at 640 px as the provisional operating
configuration) and recorded in freeze/FREEZE_MANIFEST.md, with
a freeze changelog and a reproducibility check beside it. The
E2 and E6 run packs, the human-study pack, the D3
second-annotator pack and the BLV session pack are built and
validated on development items under stage4_prep/. No headline
scoring has run in this half: the Kaggle session has still not
been run and there are still no human ratings, so the primary
model and prompt remain provisional and the locked test splits
remain untouched. See ../STAGE4_PREP_REPORT.md for the gate
checklist that opens Stage 4 second half, and
../TEAM_ACTIONS.md for what the team needs to do.

Earlier stages: Stage 0 proved the thin slice end to end.
Stage 1 hardened the repo, ran the prompt-format test, built
the D1 and D2 development data, fixed the evaluation protocol
and prepared the judge pilot pack. Stage 2 added the length
mechanism and the invented-hazard count, ran the E1 local
screening round, curated the 24 D3 development items and built
the demo MVP. Stage 3 ran the hazard prompt workstream (H1
adopted), E3 and E4 on the CPU tier, the frame gate, speech
input and the stop fix (about 14 s to abort down to 0.015 s).
Provisional finalists: Qwen3.5-2B (system), Gemma 4 E2B
(merged), SmolVLM2-2.2B (system).

## Layout

- client/ - the accessible browser client (Stage 2, served by demo/)
- demo/ - the Stage 2 demo MVP: FastAPI WebSocket server, launcher,
  scripted proof client and run evidence
- server/ - pipeline, segmenter, normaliser, telemetry, config,
  scoring, and the Stage 2 length control
- backends/ - pluggable VLM and TTS backends (llama.cpp, Piper)
- configs/ - run configuration and the proposal Appendix A prompts,
  including the Stage 1 shortened P2
- assets/ - test images with sources and the prompt-test checklist
- models/ - GGUF model files, downloaded, not committed to any remote
- tools/ - Piper binary and voice files, downloaded, not committed
- tests/ - unit tests (16, all passing at Stage 2)
- results/ - spike runs, the Stage 1 prompt-format test, the Stage
  2 length comparison, shortened P2 retest and E1 local screening
- scripts/ - run_spike.sh, the prompt-test runner, the Stage 2
  screening runners and summary script
- docs/ - PROTOCOL.md, the fixed evaluation protocol with dated
  Stage 2 amendments
- data/ - D1 and D2 subset tooling, splits, manifests, D3 pack and
  the D3 development set with its datasheet (data/d3_dev/)
- kaggle/ - the one-session Kaggle notebook (Stage 2), its
  generator, the Stage 1 timing notebook, and the run guide
- judge_pilot/ - pilot pack builder, scoring script, rater material
- Dockerfile - Stage 1 container build file. Written and checked by
  inspection. Not built: Docker is not available on the project VM.

## Setup, with the Stage 0 lessons built in

1. Get llama.cpp source from the release tarball, not git clone. The
   clone stalled on the project VM in Stage 0. The tarball took
   seconds:
   curl -sL -o llama_src.tar.gz https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.tar.gz
   Then build the llama-server target with cmake. On the project VM
   the build took about 12 minutes at 2 parallel jobs. Place or point
   LLAMA_BIN at ../tools/llama.cpp/build/bin/llama-server relative to
   this repo.
2. Download the model files into models/ from the ggml-org repos on
   Hugging Face: SmolVLM2-500M-Video-Instruct-GGUF (Q8_0 plus its
   mmproj) and SmolVLM2-2.2B-Instruct-GGUF (Q4_K_M plus the Q8_0
   mmproj). The 2.2B set is about 1.7 GB in total.
3. Download Piper (release 2023.11.14-2) into tools/piper/ and the
   en_US-lessac-medium voice into tools/voices/.
4. Python dependencies are pinned in requirements.txt. The system
   Python on the project VM is externally managed, so the data
   tooling runs from a venv: python3 -m venv ../venv-data, then
   install pyarrow and pillow into it.

## Run things

- Spike: sh scripts/run_spike.sh results/run1
  The runner waits for a real health 200 from llama-server before
  timing. A 503 during model loading is not ready. That check is a
  Stage 0 bug fix and must not be simplified away.
- Prompt-format test, per model:
  sh scripts/run_prompt_test.sh 500m SmolVLM2-500M-Video-Instruct-Q8_0.gguf mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf results/prompt_test_2026-12-02/500m
  sh scripts/run_prompt_test.sh 2.2b SmolVLM2-2.2B-Instruct-Q4_K_M.gguf mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf results/prompt_test_2026-12-02/2.2b
- Tests: python3 tests/test_segmenter_normaliser.py
- Data subsets: ../venv-data/bin/python data/make_subsets.py
  (see data/README.md; the split files are locked)
- Kaggle GPU check: see kaggle/KAGGLE_RUN_GUIDE.md

## Licence notes

Code in this repo is the team's own work. Model and voice files keep
their own licences: SmolVLM2 is Apache-2.0, Piper is GPL-3.0-or-later
and its voices carry their own terms. Dataset images keep their
source licences and are stored in the workspace only, never
redistributed. Check before any redistribution.
