#!/usr/bin/env python3
"""ACE-Step 1.5 XL Engine — RunPod Serverless handler (re-creation v3).

Wraps the project's own REST API server (acestep.api_server, port 8001)
inside a RunPod worker. The API server is started lazily on the first
job and kept alive for the worker's lifetime; jobs are forwarded to it
as multipart /release_task calls with the two audio files uploaded, and
results are polled via /query_result and fetched via /v1/audio.

Job input:

    {
      "src_audio_b64": "…",        # REQUIRED — melody/structure source
      "src_filename": "song.mp3",
      "ref_audio_b64": "…",        # optional — style/timbre reference
      "ref_filename": "style.mp3",
      "prompt":   "Afro house, …", # caption (keep BPM OUT of the caption)
      "lyrics":   "[Verse]\n…",    # section-tagged lyrics
      "bpm":      124,             # dedicated tempo field
      "key_scale": "A minor",      # optional
      "time_signature": "4",       # optional
      "task_type": "cover",        # default "cover"
      "audio_cover_strength": 0.55,
      "audio_duration": 300,       # seconds, optional
      "batch_size": 2,             # takes per job, optional
      "seed": 42,                  # optional
      "model": "acestep-v15-xl-sft",
      "inference_steps": 32,       # SFT (non-turbo) default territory
      "guidance_scale": 7.0,
      "thinking": true             # use the 5Hz LM for codes/metas
    }

Job output:

    {
      "audio_base64": "…",         # first take (connector compatibility)
      "audios": [{"audio_base64": "…", "format": "mp3"}, …],
      "format": "mp3",
      "model": "acestep-v15-xl-sft",
      "params": {…}, "elapsed_s": …,
      "api_result": {…}            # raw query_result payload (trimmed)
    }

All weights are baked into the image at build time (see Dockerfile /
bake_models.py) — a cold worker downloads NOTHING at job time.
ACE-Step is MIT-licensed; outputs are commercially usable.
"""

import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error
import urllib.parse
from pathlib import Path

import requests
import runpod

API = "http://127.0.0.1:8001"
WORK = Path(tempfile.gettempdir()) / "acexl"
WORK.mkdir(parents=True, exist_ok=True)

_server_proc = None


def _api_alive():
    try:
        with urllib.request.urlopen(API + "/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def ensure_server():
    """Start acestep.api_server once; wait until /health answers."""
    global _server_proc
    if _api_alive():
        return
    if _server_proc is None or _server_proc.poll() is not None:
        log_path = WORK / "api_server.log"
        env = dict(os.environ)
        env.setdefault("ACESTEP_CONFIG_PATH", "acestep-v15-xl-sft")
        env.setdefault("ACESTEP_LM_MODEL_PATH", "acestep-5Hz-lm-1.7B")
        env.setdefault("ACESTEP_INIT_LLM", "true")
        with open(log_path, "ab") as log:
            _server_proc = subprocess.Popen(
                [sys.executable, "-m", "acestep.api_server",
                 "--host", "127.0.0.1", "--port", "8001"],
                cwd="/app", env=env, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + 900
    while time.time() < deadline:
        if _api_alive():
            return
        if _server_proc.poll() is not None:
            tail = (WORK / "api_server.log").read_bytes()[-4000:].decode(
                "utf-8", "replace")
            raise RuntimeError(f"api_server exited early:\n{tail}")
        time.sleep(5)
    tail = (WORK / "api_server.log").read_bytes()[-4000:].decode(
        "utf-8", "replace")
    raise RuntimeError(f"api_server not healthy in 900s:\n{tail}")


def _write_b64(b64, filename):
    path = WORK / filename
    path.write_bytes(base64.b64decode(b64))
    return path


def handler(job):
    started = time.time()
    inp = job.get("input") or {}
    # Salvage mode: return a file already on this worker's disk.
    if inp.get("fetch_path"):
        try:
            data = Path(inp["fetch_path"]).read_bytes()
            return {"audio_base64": base64.b64encode(data).decode(),
                    "format": "mp3", "bytes": len(data),
                    "fetched": inp["fetch_path"]}
        except OSError as e:
            return {"error": f"fetch_path failed: {e}"}
    src_b64 = inp.get("src_audio_b64") or inp.get("audio_b64")
    if not src_b64:
        return {"error": "src_audio_b64 is required"}
    ensure_server()

    src_path = _write_b64(src_b64, inp.get("src_filename", "src.mp3"))
    files = {"src_audio": (src_path.name, open(src_path, "rb"),
                           "audio/mpeg")}
    if inp.get("ref_audio_b64"):
        ref_path = _write_b64(inp["ref_audio_b64"],
                               inp.get("ref_filename", "ref.mp3"))
        files["reference_audio"] = (ref_path.name, open(ref_path, "rb"),
                                    "audio/mpeg")

    form = {
        "prompt": inp.get("prompt", ""),
        "lyrics": inp.get("lyrics", ""),
        "task_type": inp.get("task_type", "cover"),
        "model": inp.get("model", "acestep-v15-xl-sft"),
        "audio_format": "mp3",
        "thinking": str(bool(inp.get("thinking", True))).lower(),
        "use_random_seed": "false" if inp.get("seed") is not None else "true",
    }
    for key in ("bpm", "key_scale", "time_signature", "vocal_language",
                "audio_cover_strength", "cover_noise_strength",
                "audio_duration", "batch_size", "seed", "inference_steps",
                "guidance_scale"):
        if inp.get(key) is not None:
            form[key] = str(inp[key])

    resp = requests.post(API + "/release_task", files=files, data=form,
                         timeout=120)
    if resp.status_code != 200:
        return {"error": f"release_task HTTP {resp.status_code}",
                "detail": resp.text[:2000]}
    payload = resp.json()
    task_id = (payload.get("data") or {}).get("task_id") or \
        payload.get("task_id")
    if not task_id:
        return {"error": "no task_id in release_task response",
                "detail": json.dumps(payload)[:2000]}

    # Poll /query_result until status 1 (success) or 2 (failed).
    result_data = None
    deadline = time.time() + 1500
    while time.time() < deadline:
        qr = requests.post(API + "/query_result",
                           json={"task_id_list": [task_id]}, timeout=60)
        items = (qr.json().get("data") or [])
        if items:
            item = items[0]
            status = item.get("status")
            if status == 1:
                result_data = item.get("result")
                break
            if status == 2:
                return {"error": "generation failed on API server",
                        "detail": json.dumps(item)[:3000]}
        time.sleep(5)
    if result_data is None:
        return {"error": "generation timed out after 1500s"}

    # result is a JSON string: list of {"file": path, ...} entries.
    try:
        entries = json.loads(result_data) if isinstance(
            result_data, str) else result_data
    except json.JSONDecodeError:
        entries = []
    audios = []
    for entry in entries or []:
        fpath = entry.get("file") if isinstance(entry, dict) else None
        if not fpath:
            continue
        # The result's "file" is a URL of the form
        #   /v1/audio?path=%2Fapp%2F.cache%2Facestep%2Ftmp%2Fapi_audio%2F<uuid>.mp3
        # The API server runs in this same container, so decode the
        # embedded path and read the file straight off disk. (Fetching
        # the URL also works — the file IS under its temp_audio_dir.)
        real_path = fpath
        if fpath.startswith("/v1/audio?"):
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(fpath).query)
            if qs.get("path"):
                real_path = qs["path"][0]
        data = None
        try:
            data = Path(real_path).read_bytes()
        except OSError:
            try:
                url = API + fpath if fpath.startswith("/") else \
                    API + "/v1/audio?path=" + urllib.parse.quote(fpath)
                with urllib.request.urlopen(url, timeout=300) as r:
                    data = r.read()
            except Exception:
                data = None
        if data is None:
            continue
        audios.append({"audio_base64": base64.b64encode(data).decode(),
                       "format": "mp3", "bytes": len(data)})
    if not audios:
        return {"error": "no audio files in result",
                "detail": str(result_data)[:3000]}

    return {
        "audio_base64": audios[0]["audio_base64"],
        "audios": audios,
        "format": "mp3",
        "model": form["model"],
        "params": {k: inp.get(k) for k in (
            "bpm", "key_scale", "audio_cover_strength", "audio_duration",
            "batch_size", "seed", "task_type")},
        "elapsed_s": round(time.time() - started, 1),
        "api_result": str(result_data)[:1500],
    }


runpod.serverless.start({"handler": handler})
