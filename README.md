# acestep-xl-engine

RunPod Serverless worker wrapping **ACE-Step 1.5 XL** (ACE Studio +
StepFun, MIT) as Ron's Afro re-creation lane v3 — built Dec 19, 2026 to
replace MuLaCover (no target-BPM pin, CC BY-NC outputs, no strings).

- True audio-to-audio **cover** task: `src_audio` = melody/structure
  source, `reference_audio` = timbre/style donor, dedicated `bpm`
  field, `audio_cover_strength` dial (0.5–0.6 = genre transform with
  the hook intact).
- Vendored upstream source: ACE-Music/ACE-Step-1.5 (see
  README.upstream.md / Dockerfile.upstream), unmodified. The RunPod
  handler (`handler.py`) starts the project's own REST API server
  (`acestep.api_server`) inside the worker and forwards jobs to it.
- Weights baked at build time: `ACE-Step/Ace-Step1.5` main components
  (VAE, Qwen3-Embedding-0.6B, 5Hz LM 1.7B) + `ACE-Step/acestep-v15-xl-sft`.
  A cold worker downloads nothing.
- Endpoint: RunPod Serverless, AMPERE_24 (24 GB), workersMin 0.

Job contract: see the docstring in `handler.py`.

Build trigger: workflow permissions set to write (GHCR login fix).
