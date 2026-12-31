#!/usr/bin/env python3
"""Y&S Recap Server — own-server recap video maker.

Pipeline: upload -> aspect/fit settings -> extract audio -> transcript
(faster-whisper, speaking vs non-speaking ranges) -> Gemini/OpenRouter
Burmese storytelling narration -> Thiha voice (edge-tts my-MM-ThihaNeural,
gTTS fallback reported, never silent) -> sync render (speaking parts exact,
non-speaking parts fast-forwarded, original audio 0%) -> MP4 download.

The user's API key is sent per-request from the browser, used once, and
never logged or saved on the server.
"""
import asyncio
import base64
import contextlib
import gc
import hashlib
import hmac
import secrets
import json
import math
import os
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import unicodedata
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

# Cap native thread pools before any heavy library loads: on Render free
# (512 MB, fraction of a CPU) host core count is misleading and every extra
# thread carries its own buffers/arenas.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "TOKENIZERS_PARALLELISM"):
    os.environ.setdefault(_k, "2" if _k != "TOKENIZERS_PARALLELISM" else "false")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        return min(hi, max(lo, int(os.environ.get(name, default))))
    except (TypeError, ValueError):
        return default


# x264/ffmpeg threads: 2 is the 512 MB sweet spot (was "-threads 0" = every
# host core, each with frame buffers -> OOM/restart on Render free).
FFMPEG_THREADS = _env_int("FFMPEG_THREADS", 1, 1, 4)  # v2300: 1 thread fastest on Render free 0.1 CPU (measured)
TTS_WORKERS = _env_int("TTS_WORKERS", 8, 1, 8)  # network-bound
VERSION = "v2026-12-30-2400"

BASE = Path(__file__).resolve().parent
JOBS_DIR = Path(os.environ.get("RECAP_JOBS_DIR", BASE / "jobs"))
# v0700: History auto-delete after 24h (user request 2026-12-28).
# Server job dirs + stale upload/preview/link dirs older than this are
# removed; usage log + owner code (_usage) are NOT history and are kept.
HISTORY_TTL_SEC = _env_int("RECAP_HISTORY_TTL_HOURS", 24, 1, 720) * 3600
# v0400 usage log: who used the tool, how much. Append-only JSONL file.
# Only user name + mode + time + video duration — never passwords/keys.
USAGE_FILE = Path(os.environ.get("RECAP_USAGE_FILE", JOBS_DIR / "_usage" / "usage.jsonl"))
_usage_lock = threading.Lock()
# v0500: usage list is owner-only. Server enforces it (not just hidden UI):
# GET /api/usage needs header X-Owner-Code. Code source, in order:
# 1) env RECAP_OWNER_CODE (durable on Render — preferred), else
# 2) first code claimed in Settings, stored only as salted hash beside the
#    usage log (lost on Render free restart; env code survives).
OWNER_CODE_FILE = USAGE_FILE.parent / "owner_code.json"
# v0600: owner may claim with either of his names. Env RECAP_OWNER_NAME
# (comma-separated) adds/replaces names without a code change.
OWNER_NAMES = {n.strip() for n in os.environ.get(
    "RECAP_OWNER_NAME", "ရဲကျော်သူ,YeKyawThu&Hsu").split(",") if n.strip()}
OWNER_NAMES |= {"ရဲကျော်သူ", "YeKyawThu&Hsu"}

def _is_owner_name(name) -> bool:
    n = re.sub(r"\s+", "", str(name or "")).strip().casefold()
    return any(n == re.sub(r"\s+", "", o).casefold() for o in OWNER_NAMES)

def _owner_code_is_set() -> bool:
    if os.environ.get("RECAP_OWNER_CODE", "").strip() or OWNER_CODE_FILE.exists():
        return True
    _restore_owner_code_from_github()
    return OWNER_CODE_FILE.exists()

def _check_owner_code(code: str) -> bool:
    code = str(code or "").strip()
    if not code:
        return False
    env_code = os.environ.get("RECAP_OWNER_CODE", "").strip()
    if env_code:
        return hmac.compare_digest(code, env_code)
    try:
        rec = json.loads(OWNER_CODE_FILE.read_text(encoding="utf-8"))
        digest = hashlib.sha256((rec["salt"] + code).encode("utf-8")).hexdigest()
        return hmac.compare_digest(digest, rec["hash"])
    except Exception:
        return False

def _clean_user_name(name) -> str:
    n = re.sub(r"[\x00-\x1f\x7f]", "", str(name or "")).strip()[:40]
    return n or "အမည်မသိ"

# v1000: durable usage. Local JSONL is only a cache on Render free
# (ephemeral disk). When RECAP_USAGE_GITHUB_TOKEN + RECAP_USAGE_GITHUB_REPO
# (owner/private-repo recommended) are set, every usage event and the
# owner-code hash are mirrored to a file in that repo via the GitHub
# Contents API and merged back on read, so records survive restart/redeploy.
# Without the token, the browser outbox re-syncs its own events on load.
USAGE_GH_TOKEN = os.environ.get("RECAP_USAGE_GITHUB_TOKEN", "").strip()
USAGE_GH_REPO = os.environ.get("RECAP_USAGE_GITHUB_REPO", "").strip().strip("/")
USAGE_GH_BRANCH = os.environ.get("RECAP_USAGE_GITHUB_BRANCH", "main").strip() or "main"
USAGE_GH_PATH = os.environ.get("RECAP_USAGE_GITHUB_PATH", "usage/usage.jsonl").strip().strip("/")
_usage_remote_cache = {"at": 0.0, "recs": [], "ok": False}
_usage_sync_state = {"ok": False, "error": "", "at": 0.0}
_usage_sync_lock = threading.Lock()

def _usage_durable_configured() -> bool:
    return bool(USAGE_GH_TOKEN and re.fullmatch(r"[\w.-]+/[\w.-]+", USAGE_GH_REPO))

def _gh_contents(path: str):
    """GET a repo file -> (text, sha) or (None, None) if absent."""
    r = httpx.get(f"https://api.github.com/repos/{USAGE_GH_REPO}/contents/{path}",
                  params={"ref": USAGE_GH_BRANCH}, timeout=20,
                  headers={"Authorization": f"Bearer {USAGE_GH_TOKEN}",
                           "Accept": "application/vnd.github+json",
                           "X-GitHub-Api-Version": "2022-11-28"})
    if r.status_code == 404:
        return None, None
    r.raise_for_status()
    d = r.json()
    return base64.b64decode(d.get("content") or "").decode("utf-8", "replace"), d.get("sha")

def _gh_put(path: str, text: str, sha, message: str) -> None:
    body = {"message": message, "branch": USAGE_GH_BRANCH,
            "content": base64.b64encode(text.encode("utf-8")).decode()}
    if sha:
        body["sha"] = sha
    r = httpx.put(f"https://api.github.com/repos/{USAGE_GH_REPO}/contents/{path}",
                  json=body, timeout=30,
                  headers={"Authorization": f"Bearer {USAGE_GH_TOKEN}",
                           "Accept": "application/vnd.github+json",
                           "X-GitHub-Api-Version": "2022-11-28"})
    r.raise_for_status()

def _parse_usage_text(text: str) -> list:
    out = []
    for ln in (text or "").splitlines():
        try:
            r = json.loads(ln)
            if isinstance(r, dict):
                out.append(r)
        except Exception:
            continue
    return out

def _read_usage_local() -> list:
    try:
        return _parse_usage_text(USAGE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []

def _read_usage_remote(force: bool = False) -> list:
    if not _usage_durable_configured():
        return []
    now = time.time()
    if not force and now - _usage_remote_cache["at"] < 60:
        return list(_usage_remote_cache["recs"])
    try:
        text, _sha = _gh_contents(USAGE_GH_PATH)
        recs = _parse_usage_text(text or "")
        _usage_remote_cache.update(at=now, recs=recs, ok=True)
        _usage_sync_state.update(ok=True, error="", at=now)
        return list(recs)
    except Exception as e:
        _usage_sync_state.update(ok=False, error=str(e)[:200], at=now)
        return list(_usage_remote_cache["recs"])

def _merge_usage(*lists) -> list:
    seen, out = set(), []
    for lst in lists:
        for r in lst:
            key = r.get("event_id") or json.dumps(r, sort_keys=True, ensure_ascii=False)
            if key in seen:
                continue
            seen.add(key)
            out.append(r)
    out.sort(key=lambda r: float(r.get("time") or 0))
    return out[-10000:]

def _sync_usage_to_github() -> None:
    """Merge local+remote and write back if remote is missing events.
    Also mirrors the owner-code hash beside the usage file."""
    if not _usage_durable_configured():
        return
    with _usage_sync_lock:
        try:
            for _attempt in range(3):
                text, sha = _gh_contents(USAGE_GH_PATH)
                remote = _parse_usage_text(text or "")
                merged = _merge_usage(remote, _read_usage_local())
                if len(merged) == len(remote):
                    break
                try:
                    _gh_put(USAGE_GH_PATH,
                            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged),
                            sha, "usage: sync recap usage records")
                    break
                except httpx.HTTPStatusError as e:
                    if e.response.status_code not in (409, 422) or _attempt == 2:
                        raise
            _usage_remote_cache.update(at=time.time(), recs=merged, ok=True)
            _usage_sync_state.update(ok=True, error="", at=time.time())
            # Owner-code hash mirror in its OWN try: its failure must
            # never mark the usage sync failed or affect a video job.
            try:
                if OWNER_CODE_FILE.exists():
                    opath = str(Path(USAGE_GH_PATH).parent / "owner_code.json")
                    otext, osha = _gh_contents(opath)
                    local = OWNER_CODE_FILE.read_text(encoding="utf-8")
                    if (otext or "").strip() != local.strip():
                        _gh_put(opath, local, osha, "usage: sync owner code hash")
                _usage_sync_state.update(owner_error="")
            except Exception as oe:
                _usage_sync_state.update(owner_error=str(oe)[:200])
        except Exception as e:
            _usage_sync_state.update(ok=False, error=str(e)[:200], at=time.time())

def _sync_usage_async() -> None:
    if _usage_durable_configured():
        threading.Thread(target=_sync_usage_to_github, daemon=True,
                         name="usage-github-sync").start()

def _restore_owner_code_from_github() -> None:
    if OWNER_CODE_FILE.exists() or not _usage_durable_configured():
        return
    try:
        text, _sha = _gh_contents(str(Path(USAGE_GH_PATH).parent / "owner_code.json"))
        if text and json.loads(text).get("hash"):
            OWNER_CODE_FILE.parent.mkdir(parents=True, exist_ok=True)
            OWNER_CODE_FILE.write_text(text, encoding="utf-8")
    except Exception:
        pass

USAGE_STATUSES = {"started", "completed", "failed", "cancelled", "superseded"}

def _log_usage(user_name, mode, duration_sec, source="server",
               usage_id="", status="started", event_id="") -> dict:
    rec = {"id": str(usage_id or uuid.uuid4().hex[:16])[:64],
           "event_id": str(event_id or uuid.uuid4().hex)[:64],
           "user": _clean_user_name(user_name),
           "mode": str(mode or "pro")[:20],
           "status": status if status in USAGE_STATUSES else "started",
           "time": time.time(),
           "duration_sec": round(float(duration_sec or 0), 1),
           "source": source}
    try:
        with _usage_lock:
            existing = {r.get("event_id") for r in _read_usage_local()}
            if rec["event_id"] not in existing:
                USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
                with USAGE_FILE.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass  # usage log must never break a job
    _sync_usage_async()
    return rec

def _read_usage() -> list:
    return _merge_usage(_read_usage_remote(), _read_usage_local())

def _usage_jobs(recs: list) -> list:
    """Collapse events into one row per job. Legacy records (no status)
    are 'unknown' — never counted as completed videos."""
    jobs = {}
    for i, r in enumerate(recs):
        jid = str(r.get("id") or f"legacy-{i}-{r.get('time')}")
        j = jobs.setdefault(jid, {"id": jid, "user": r.get("user") or "အမည်မသိ",
                                  "mode": r.get("mode") or "pro",
                                  "duration_sec": float(r.get("duration_sec") or 0),
                                  "source": r.get("source") or "",
                                  "time": float(r.get("time") or 0),
                                  "status": "unknown"})
        if float(r.get("time") or 0) >= j["time"]:
            j["time"] = float(r.get("time") or 0)
            if r.get("status") in USAGE_STATUSES:
                j["status"] = r["status"]
            if r.get("user"):
                j["user"] = r["user"]
            if r.get("mode"):
                j["mode"] = r["mode"]
            if float(r.get("duration_sec") or 0) > 0:
                j["duration_sec"] = float(r["duration_sec"])
    return sorted(jobs.values(), key=lambda x: x["time"])

FONTS_DIR = BASE / "fonts"
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "200"))  # Pro/Subtitle
# v0500: Long Recap source is often >200MB (1h+ drama). Chunked resumable
# upload accepts up to 2GB; phone-first still uploads only small audio.
LONG_MAX_UPLOAD_MB = int(os.environ.get("LONG_MAX_UPLOAD_MB", "2048"))
MAX_DURATION_SEC = float(os.environ.get("MAX_DURATION_SEC", "660"))  # 11:00 max (10:59 accepted)
LONG_MAX_DURATION_SEC = float(os.environ.get("LONG_MAX_DURATION_SEC", "7200"))  # Long Recap: 2h max


def _upload_limit_mb(mode: str | None = None) -> int:
    return LONG_MAX_UPLOAD_MB if (mode or "") in ("long", "aiscript") else MAX_UPLOAD_MB


def _check_upload_size(size: int, mode: str | None = None) -> None:
    limit = _upload_limit_mb(mode)
    if size > limit * 1024 * 1024:
        hint = ("Long Recap မှာ 2GB အထိ ရပါတယ်။" if mode != "long"
                else "2GB အတွင်း ဖိုင် သုံးပါ။")
        raise HTTPException(413, f"Video က {limit}MB ထက် ကြီးနေပါတယ် — {hint}")


def _disk_guard(need_bytes: int) -> None:
    """Refuse a huge upload the free disk cannot hold, BEFORE chunks
    arrive, instead of dying mid-assembly with a 502. Assembly needs
    ~1x file size on top of the chunks already stored."""
    try:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(JOBS_DIR).free
    except Exception:
        return
    reserve = 256 * 1024 * 1024
    if free < need_bytes + reserve:
        raise HTTPException(
            507, f"Server နေရာ မလုံလောက်ပါ (လွတ် {free // (1024*1024)}MB) — "
                 "ခဏနေမှ ပြန်စမ်းပါ၊ ဒါမှမဟုတ် ဖုန်း Hardware (Phone-first) "
                 "နဲ့ ထုတ်ပါ၊ Video အပြည့် မတင်ရပါ။")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "int8")
MOCK_TRANSCRIPT = os.environ.get("RECAP_MOCK_TRANSCRIPT", "") == "1"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_URL = ("https://generativelanguage.googleapis.com/v1beta/models/"
              "{model}:generateContent")
PROVIDERS = {"gemini": "gemini-2.5-flash", "openrouter": "openrouter/free"}
VOICES = {"thiha": "my-MM-ThihaNeural", "nilar": "my-MM-NilarNeural",
          "gtts": None}
VOICE_LABELS = {"thiha": "သီဟ (Thiha) အမျိုးသားအသံ",
                "nilar": "နီလာ (Nilar) အမျိုးသမီးအသံ",
                "gtts": "Google အမျိုးသမီး AI အသံ (gTTS)"}
# 40 user voice samples (2026-12-26). v2026-12-27-0100: Clone Server ON by
# default for voice01-40 — each sample mp3 is the OmniVoice (k2-fsa free
# public HF server) reference. v0700 STRICT: voice01-40 ALWAYS clone
# the sample; clone failure fails clearly / retries clone routes only.
# NEVER Thiha/Nilar/gTTS substitution for voice01-40.
# key: (label, base, pitch_offset_hz, rate_offset_pct, formant_factor)
VOICE_VARIANTS = {
 "voice10": ("Clone No.10", "thiha", 0, 0, 1.0),
}
for _k, (_lab, _base, *_rest) in VOICE_VARIANTS.items():
    VOICES[_k] = VOICES[_base]
    VOICE_LABELS[_k] = f"{_lab} ({'Thiha' if _base=='thiha' else 'Nilar'} ပုံစံချိန်)"
CLONE_LABELS = {"voice10": "Clone No.10 (ပုံသေ)"}
CLONE_BASE = os.environ.get("CLONE_BASE", "https://k2-fsa-omnivoice.hf.space").rstrip("/")
CLONE_TIMEOUT = _env_int("CLONE_TIMEOUT_SEC", 240, 30, 900)
CLONE_ATTEMPTS = _env_int("CLONE_ATTEMPTS", 2, 1, 3)
CLONE_WORKERS = _env_int("CLONE_WORKERS", 6, 1, 6)  # v0700 parallel chunks
CLONE_CHUNK_CHARS = _env_int("CLONE_CHUNK_CHARS", 800, 600, 1000)  # v0700 larger chunks, fewer round-trips
def voice_variant(opts):
    return VOICE_VARIANTS.get(opts.get("voice"))
def formant_chain(opts):
    v = voice_variant(opts)
    if not v or abs(v[4] - 1.0) < 0.01:
        return ""
    f = v[4]
    return f",aresample=48000,asetrate=48000*{f:.2f},aresample=48000,atempo={1/f:.3f}"
def tts_audio_chain(opts, used_voice):
    """ONE chain for render TTS and voice preview (v3400): preview must
    sound exactly like the rendered narration for the selected voice."""
    af = ("silenceremove=start_periods=1:start_threshold=-45dB:"
          "start_silence=0.01,areverse,"
          "silenceremove=start_periods=1:start_threshold=-45dB:"
          "start_silence=0.01,areverse," + clarity_chain(opts["clarity"])
          + (formant_chain(opts) if used_voice != "gtts"
             and not str(used_voice).startswith("clone:") else ""))
    if used_voice == "gtts" and abs(opts["speed"] - 1.0) > 0.01:
        af += f",atempo={opts['speed']:.2f}"  # gTTS has no rate control
    return af
RATIOS = {"9:16": (1080, 1920), "3:4": (1080, 1440), "16:9": (1920, 1080), "1:1": (1080, 1080), "4:5": (1080, 1350)}
# Output quality: ⚡ fast = DeepClip Fast render size (540x960 for 9:16,
# other ratios proportional 540-class, ultrafast, default) vs 🎬 hd
# (TikTok HD 1080 toggle, 1080-class, veryfast).
RATIOS_FAST = {"9:16": (540, 960), "3:4": (540, 720), "16:9": (960, 540),
               "1:1": (540, 540), "4:5": (540, 676)}
OUTPUT_QUALITIES = {
    "fast": {"label": "⚡ မြန် (540)", "preset": "ultrafast", "crf": 28, "maxrate": "2500k", "bufsize": "5000k", "fps": 30,
             "ratios": RATIOS_FAST, "max_long_side": 960},
    "hd": {"label": "🎬 HD (1080)", "preset": "veryfast", "crf": 23, "fps": 30,
           "ratios": RATIOS, "max_long_side": 1920},
}
MODES = ("pro", "aiscript", "long", "dialogue", "subtitle")
LEGACY_MODES = {"ai": "pro", "script": "pro"}


def normalize_mode(mode) -> str:
    """v3100: one recap mode only (Pro). Legacy ai/script -> pro."""
    m = str(mode or "pro").strip().lower()
    m = LEGACY_MODES.get(m, m)
    return m if m in MODES else "pro"
TRANSLATION_MODES = ("manual", "auto")
FITS = ("blur", "crop", "black")
CLARITIES = ("normal", "clear", "clearest")
SUB_FONTS = {"a13": ("A13_WenYoe", 0),
             "myanmar-black": ("Myanmar Black", 0),
             "sans-regular": ("Noto Sans Myanmar", 0),
             "sans-bold": ("Noto Sans Myanmar", -1),
             "serif-regular": ("Noto Serif Myanmar", 0),
             "serif-bold": ("Noto Serif Myanmar", -1)}
SUB_ALIGNS = {"left": 1, "center": 2, "right": 3}
# Legacy render_preset names map onto output quality (old clients).
RENDER_PRESETS = {"fast": ("ultrafast", 26), "balanced": ("veryfast", 23),
                  "quality": ("veryfast", 23),
                  "hd": ("veryfast", 23)}
GAP_MAX_OUT = 4.5      # v2600: internal gap kept longer (DeepClip-like)
GAP_EDGE_MAX_OUT = 2.5  # leading/trailing kept longer than v2500
GAP_MIN = 1.2          # pauses shorter than this kept at 1x (natural breath)
BREATH_MIN = 0.25      # v2600 natural pause after each narration line
BREATH_MAX = 0.6
# Narration-to-picture sync (v2500, user rule 2026-12-26 20:32): the AI
# voice speed is ONE constant fixed speed for the whole video — never
# slowed/sped per line (no atempo fitting). The VIDEO segment is adjusted
# to the voice instead: speak piece out_dur = exact narration duration,
# video speed = original segment duration / narration duration, clamped
# to a watchable range. Beyond the clamp the piece still lasts exactly
# the narration (source tail trimmed, or last frame held via tpad), so
# narration onset/end anchors never drift.
SPEAK_VIDEO_SPEED_MIN = 0.5
SPEAK_VIDEO_SPEED_MAX = 1.6
# v2400 exact-anchor sync: transcript lines are short (<=4s) and anchored
# to WORD timestamps, so narration content cannot span a long merged cue
# and start describing later action early / finish long before it.
LINE_MAX_DUR = 4.0
LINE_MERGE_GAP = 0.35   # only merge cues separated by a breath, never fold
                        # a real pause (silence) into a speaking line
WORD_PAUSE_SPLIT = 0.5  # Whisper: split a segment at word gaps > this

JOBS_DIR.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Y&S Recap Server")

# v0900 (ChatGPT review #1): user keys live in the browser and are sent
# per-request only (never a server env key for a shared link: that would
# spend the owner's quota for every visitor). Defence in depth: API
# responses are no-store, secrets are redacted from job payloads, and
# error/log text is scrubbed of key-shaped strings.
_SECRET_KEYS = {"api_key", "key", "hf_token", "replicavox_key", "assemblyai_key",
                "gemini_key", "x_assemblyai_key", "x_gemini_key",
                "owner_code", "x_owner_code"}
_SECRET_RE = re.compile(
    r"(AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z_-]{20,}|hf_[0-9A-Za-z]{20,})")

def _scrub_secrets(text) -> str:
    return _SECRET_RE.sub("[key]", str(text or ""))

def _redact_secrets(v):
    if isinstance(v, dict):
        return {k: ("[saved in browser]" if k in _SECRET_KEYS and x
                    else _redact_secrets(x)) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_redact_secrets(x) for x in v]
    if isinstance(v, str):
        return _scrub_secrets(v)
    return v

@app.middleware("http")
async def _security_headers(request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    if request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.exception_handler(Exception)
async def _unhandled(request, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=500, content={
        "detail": f"Server အမှား ({type(exc).__name__}) — ခဏနေမှ ထပ်စမ်းပါ။"})
jobs: dict[str, dict] = {}
cancelled_jobs: set[str] = set()


class JobCancelled(Exception):
    pass


def _check_cancel(job_id: str) -> None:
    if job_id in cancelled_jobs:
        raise JobCancelled()
jobs_lock = threading.Lock()
preview_uploads: dict[str, dict] = {}
chunk_uploads: dict[str, dict] = {}
CHUNK_SIZE = 2 * 1024 * 1024  # v1000: 2 MB chunks x4 parallel (was 1 MB sequential)

# ONE heavy operation at a time (preview transcode / trim+extract+whisper /
# render / frame extract / link download+merge). Solo use is unaffected;
# a second heavy task queues instead of stacking ffmpeg+whisper in 512 MB
# (the 2026-12-21 Render memory-limit restart). Light work (uploads
# streamed to disk, TTS network calls, status polls) is NOT blocked.
_heavy_lock = threading.Lock()
# TTS stays 4-parallel for network latency, but at most 2 audio ffmpeg
# conversions run at once.
_audio_ffmpeg_sem = threading.Semaphore(4)


@contextlib.contextmanager
def heavy_slot(on_wait=None):
    if not _heavy_lock.acquire(blocking=False):
        if on_wait:
            try:
                on_wait()
            except Exception:
                pass
        _heavy_lock.acquire()
    try:
        yield
    finally:
        _heavy_lock.release()
        gc.collect(); _malloc_trim()


def _malloc_trim() -> None:
    """Return freed heap arenas to the OS (glibc) so RSS actually drops
    after whisper/render instead of staying at the high-water mark."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass

STEPS = [
    ("extract", "အသံထုတ်ယူခြင်း"),
    ("transcribe", "စာသားပြောင်း (Transcript)"),
    ("narration", "Gemini ဘာသာပြန် / Narration ရေး"),
    ("voice", "သီဟအသံထုတ်"),
    ("sync", "Timeline ချိန်ညှိ (ပြော/မပြော)"),
    ("render", "Fast render နဲ့ လုပ်နေပါတယ်..."),
]


# ---- job persistence: survive Render restart/sleep-kill (502 job loss) ----
def _jsonable(v):
    if isinstance(v, Path): return {"__path__": str(v)}
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()
                if not (k.endswith("_key") or k in ("api_key", "key", "hf_token"))}
    if isinstance(v, (list, tuple)): return [_jsonable(x) for x in v]
    if isinstance(v, (str, int, float, bool)) or v is None: return v
    return str(v)

def _unjsonable(v):
    if isinstance(v, dict):
        if set(v) == {"__path__"}: return Path(v["__path__"])
        return {k: _unjsonable(x) for k, x in v.items()}
    if isinstance(v, list): return [_unjsonable(x) for x in v]
    return v

def _atomic_json(path: Path, data) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(_jsonable(data), ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass

def _persist_job(job_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,40}", job_id or ""): return
    with jobs_lock:
        snap = dict(jobs.get(job_id) or {})
    if snap: _atomic_json(JOBS_DIR / job_id / "job.json", snap)

def save_context(job_id: str) -> None:
    ctx = job_contexts.get(job_id)
    if ctx is not None:
        _atomic_json(JOBS_DIR / job_id / "context.json", ctx)

def _drop_context(job_id: str) -> None:
    job_contexts.pop(job_id, None)
    try: (JOBS_DIR / job_id / "context.json").unlink(missing_ok=True)
    except Exception: pass

def _load_persisted_jobs() -> None:
    try: dirs = [d for d in JOBS_DIR.iterdir() if d.is_dir()]
    except Exception: return
    for d in dirs:
        if d.name.startswith(("_", "phone_tx_")): continue
        try:
            job = _unjsonable(json.loads((d / "job.json").read_text(encoding="utf-8")))
        except Exception:
            continue
        if not isinstance(job, dict) or not job: continue
        ctx = None
        try:
            ctx = _unjsonable(json.loads((d / "context.json").read_text(encoding="utf-8")))
            if isinstance(ctx, dict): job_contexts[d.name] = ctx
        except Exception: pass
        if job.get("status") in ("running", "queued"):
            # Worker thread died with old process. Phone-TTS/plan and
            # awaiting-translation contexts stay resumable via endpoints.
            job.update(status="error", resumable=bool(ctx),
                       error="Server ပြန်စသွားလို့ အလုပ် ရပ်သွားပါတယ် — ပြန်စပါ။",
                       step_label="Server ပြန်စသွားပါတယ်")
        if job.get("status") == "cancelled": cancelled_jobs.add(d.name)
        jobs[d.name] = job


_history_cleanup_lock = threading.Lock()
_last_history_cleanup = 0.0

def _cleanup_old_history(now: float | None = None, force: bool = False) -> int:
    """Delete server History older than HISTORY_TTL_SEC (24h default).

    Age is measured from the job's last update (updated_at in job.json,
    refreshed by set_job while running, so an active job is never cut),
    falling back to the newest file/dir mtime. Stale chunk/preview/link
    upload dirs use mtime. _usage (usage log + owner code) is kept.
    Returns how many dirs were removed. Throttled to once / 10 min
    unless force=True (startup + hourly thread)."""
    global _last_history_cleanup
    now = time.time() if now is None else now
    with _history_cleanup_lock:
        if not force and now - _last_history_cleanup < 600:
            return 0
        _last_history_cleanup = now
    removed = 0
    try:
        entries = list(JOBS_DIR.iterdir())
    except Exception:
        return 0
    for d in entries:
        try:
            if not d.is_dir() or d.name == "_usage":
                continue
            ref = 0.0
            if d.name.startswith(("_chunk_uploads", "_preview_uploads",
                                  "_preview", "_links")) or "_" in d.name[:1]:
                # container dirs: clean their children, not the container
                for child in list(d.iterdir()):
                    try:
                        mt = child.stat().st_mtime
                        if now - mt > HISTORY_TTL_SEC:
                            if child.is_dir():
                                shutil.rmtree(child, ignore_errors=True)
                            else:
                                child.unlink(missing_ok=True)
                            removed += 1
                    except Exception:
                        continue
                continue
            # regular job dir (also phone_tx_* transcript dirs)
            try:
                job = json.loads((d / "job.json").read_text(encoding="utf-8"))
                if isinstance(job, dict):
                    ref = float(job.get("updated_at") or job.get("time") or 0)
            except Exception:
                pass
            if not ref:
                try:
                    ref = max([d.stat().st_mtime] +
                              [f.stat().st_mtime for f in d.iterdir()])
                except Exception:
                    ref = d.stat().st_mtime
            if now - ref > HISTORY_TTL_SEC:
                shutil.rmtree(d, ignore_errors=True)
                with jobs_lock:
                    jobs.pop(d.name, None)
                job_contexts.pop(d.name, None)
                cancelled_jobs.discard(d.name)
                removed += 1
        except Exception:
            continue
    # in-memory jobs with no dir left behind
    try:
        with jobs_lock:
            stale = [jid for jid, j in jobs.items()
                     if now - float((j or {}).get("updated_at") or now)
                     > HISTORY_TTL_SEC]
            for jid in stale:
                jobs.pop(jid, None)
        for jid in stale:
            job_contexts.pop(jid, None)
            cancelled_jobs.discard(jid)
    except Exception:
        pass
    return removed

def _history_cleanup_loop() -> None:
    while True:
        time.sleep(3600)
        try:
            _cleanup_old_history(force=True)
        except Exception:
            pass


def set_job(job_id: str, **kw) -> None:
    kw.setdefault("updated_at", time.time())
    if kw.get("step"):
        kw.setdefault("progress_stage", kw["step"])
    if "error" in kw and kw["error"]:
        kw["error"] = _scrub_secrets(kw["error"])[:500]
    with jobs_lock:
        prev = dict(jobs.get(job_id) or {})
        # v0900 progress accuracy: percent is stage/work based and must
        # never run backwards (voice 70% -> sync step 66%, AssemblyAI
        # poll heartbeat 0 lines -> transcript 16%). Terminal states and
        # a brand-new job may reset it.
        if "percent" in kw:
            try:
                pct = max(0, min(100, int(kw["percent"])))
            except (TypeError, ValueError):
                pct = prev.get("percent") or 0
            if prev and kw.get("status") not in ("cancelled", "error") \
                    and prev.get("status") not in ("done", "error",
                                                   "cancelled"):
                pct = max(pct, int(prev.get("percent") or 0))
            kw["percent"] = pct
        # v0500: step_percent belongs to ONE step; clear it when the
        # step changes so step 3 never inherits step 2's 97%.
        if kw.get("step") and prev.get("step") \
                and kw["step"] != prev["step"] \
                and "step_percent" not in kw:
            kw["step_percent"] = None
        jobs.setdefault(job_id, {}).update(kw)
        snap = dict(jobs[job_id])
    _persist_job(job_id)
    # v1000: terminal server-job outcome -> usage (completed vs failed).
    _term = {"done": "completed", "error": "failed", "cancelled": "cancelled"}
    if kw.get("status") in _term and prev.get("status") not in _term \
            and snap.get("usage_user"):
        _log_usage(snap.get("usage_user"), snap.get("usage_mode"),
                   snap.get("usage_duration"), source="server",
                   usage_id=job_id, status=_term[kw["status"]])


def run(cmd: list[str], timeout: int = 7200) -> subprocess.CompletedProcess:  # long jobs: no 30-min kill
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

def _ffmpeg_fail(r, msg: str) -> RuntimeError:
    """Gemini review: never swallow ffmpeg stderr — keep its tail so the
    job log shows the exact failing line/flag, not just a generic msg."""
    tail = " ".join((getattr(r, "stderr", "") or "").strip().splitlines()[-3:])[:500]
    return RuntimeError(f"{msg} [{tail}]" if tail else msg)

def _check_piece(path: Path, r, msg: str) -> None:
    if r.returncode != 0 or not path.exists() or path.stat().st_size == 0:
        raise _ffmpeg_fail(r, msg)


def probe_duration(path: Path) -> float:
    if str(path).lower().endswith(".wav"):
        try:
            import wave as _wv
            with _wv.open(str(path), "rb") as _w:
                return _w.getnframes() / float(_w.getframerate() or 48000)
        except Exception:
            pass
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)])
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def probe_size(path: Path) -> tuple[int, int]:
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0",
             str(path)])
    try:
        w, h = r.stdout.strip().split(",")[:2]
        return int(w), int(h)
    except (ValueError, IndexError):
        return 1080, 1920


def voice_speed_multiplier(value60) -> float:
    """Voice speed 1-60 scale -> multiplier. 1 = normal (1.00), faster upward.
    multiplier = 1.0 + (value - 1) * (0.6 / 59)  (1 -> 1.00, 60 -> 1.60)"""
    try:
        v = int(round(float(value60)))
    except (TypeError, ValueError):
        v = 1
    v = min(60, max(1, v))
    return round(1.0 + (v - 1) * (0.6 / 59), 4)


def parse_font_family(path: Path) -> str:
    """Family name from font file: fontTools, else fc-scan, else filename."""
    try:
        from fontTools.ttLib import TTFont
        f = TTFont(str(path), fontNumber=0, lazy=True)
        for nid in (16, 1):
            for rec in f["name"].names:
                if rec.nameID == nid:
                    name = rec.toUnicode().strip()
                    if name:
                        return name
    except Exception:
        pass
    try:
        out = run(["fc-scan", "--format", "%{family}", str(path)],
                  timeout=15).stdout.strip()
        if out:
            return out.split(",")[0].strip()
    except Exception:
        pass
    return re.sub(r"[-_]+", " ", path.stem).strip() or "Noto Sans Myanmar"


def _hex_color(v, default: str) -> str:
    v = str(v or "").strip().lower()
    return v if re.fullmatch(r"#[0-9a-f]{6}", v) else default


def _ass_color(hex_color: str) -> str:
    """#RRGGBB -> ASS &HAABBGGRR (alpha 00 = opaque)."""
    h = _hex_color(hex_color, "#ffffff")[1:]
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}".upper()


def clean_options(raw: dict) -> dict:
    """Validate/clamp every user option; safe defaults for anything odd."""
    def pick(key, allowed, default):
        v = str(raw.get(key) or default).strip().lower()
        return v if v in allowed else default

    def num(key, default, lo, hi):
        try:
            return min(hi, max(lo, float(raw.get(key, default))))
        except (TypeError, ValueError):
            return default

    # Voice speed: new 1-60 scale (1 = normal, faster upward); legacy multiplier field
    # ("speed", e.g. 1.0) still accepted for backward compatibility.
    if raw.get("voice_speed_60") not in (None, ""):
        try:
            v60 = int(round(float(raw["voice_speed_60"])))
        except (TypeError, ValueError):
            v60 = 1
        v60 = min(60, max(1, v60))
        speed_mult = voice_speed_multiplier(v60)
    else:
        speed_mult = num("speed", 1.0, 1.0, 1.6)
        v60 = min(60, max(1, round(1 + (speed_mult - 1.0) * 59 / 0.6)))
    return {
        "ratio": pick("ratio", (*RATIOS, "original"), "9:16"),
        "fit": pick("fit", FITS, "blur"),
        "voice": pick("voice", tuple(VOICES), "thiha"),
        # v0700 STRICT clone for voice01-40: legacy toggle value is kept
        # for compatibility but can no longer switch them to Thiha/Nilar.
        "clone_enabled": (str(raw.get("clone_enabled")).lower()
                          in ("1", "true", "on", "yes")
                          if raw.get("clone_enabled") not in (None, "")
                          else True),
        # HF token (free account = ZeroGPU quota) + own Colab clone URL.
        # Browser localStorage only, sent per request, never logged/saved.
        "hf_token": str(raw.get("hf_token") or "").strip()[:200],
        "clone_server_url": str(raw.get("clone_server_url") or "").strip().rstrip("/")[:300],
        # Replicavox permanent Clone No.10: browser-only key + fixed clone id,
        # sent per request, never logged/saved on server.
        "replicavox_key": str(raw.get("replicavox_key") or "").strip()[:200],
        "replicavox_clone_id": str(raw.get("replicavox_clone_id") or "").strip()[:120],
        "speed": speed_mult,
        "voice_speed_60": v60,
        "clarity": pick("clarity", CLARITIES, "clear"),
        "pitch": int(num("pitch", 4, -10, 10)),
        "gap_speed": "auto",  # v1830: no selector; gaps handled automatically (legacy values ignored)
        "render_preset": pick("render_preset", tuple(RENDER_PRESETS), "fast"),
        # ⚡ fast default (user wants speed); legacy balanced/quality -> hd
        "output_quality": pick(
            "output_quality", tuple(OUTPUT_QUALITIES),
            "hd" if str(raw.get("render_preset") or "").lower()
            in ("balanced", "quality", "hd") else "fast"),
        "mode": normalize_mode(raw.get("mode")),
        "long_target_sec": int(num("long_target_sec", 360, 180, 900)),
        "translation_mode": pick("translation_mode", TRANSLATION_MODES, "manual"),
        "blur_count": int(num("blur_count", 0, 0, 5)),
        "blur_full": str(raw.get("blur_full", "1")).lower() in ("1","true","on","yes"),
        # Blur-cover box: explicit toggle + fractions of output frame.
        # blur_enabled absent (old clients) -> legacy blur_full/blur_count rule.
        "blur_enabled": (str(raw.get("blur_enabled")).lower() in ("1","true","on","yes")
                         if raw.get("blur_enabled") not in (None, "")
                         else True),  # default ON: cover hard subs
        "blur_x": num("blur_x", -1, -1, 1),
        "blur_y": num("blur_y", -1, -1, 1),
        "blur_w": num("blur_w", -1, -1, 1),
        "blur_h": num("blur_h", -1, -1, 1),
        "blur_width_pct": num("blur_width_pct", 100, 10, 100),
        "blur_left_pct": num("blur_left_pct", 0, 0, 90),
        "blur_height_pct": num("blur_height_pct", 12, 3, 40),
        "blur_bottom_pct": num("blur_bottom_pct", 18, 0, 80),
        "watermark_on": str(raw.get("watermark_on", "1")).lower() in ("1","true","on","yes"),
        "watermark_text": re.sub(r"[^A-Za-z0-9 &._-]", "", str(raw.get("watermark_text") or "Y&SRECAP"))[:30] or "Y&SRECAP",
        "watermark_size": int(num("watermark_size", 30, 12, 80)),
        "watermark_opacity": num("watermark_opacity", 25, 0, 100),
        # v0300: fixed = dragged anywhere; moving = diagonal corner-to-corner
        "watermark_mode": pick("watermark_mode", ("fixed", "moving"), "fixed"),
        "watermark_x": num("watermark_x", -1, -1, 1),
        "watermark_y": num("watermark_y", -1, -1, 1),
        # Auto Caption (burned subtitle lines) on/off; absent = on (old clients)
        "auto_caption": (str(raw.get("auto_caption")).lower() in ("1","true","on","yes")
                         if raw.get("auto_caption") not in (None, "")
                         else True),
        "sub_font": pick("sub_font", tuple(SUB_FONTS), "a13"),
        "sub_size": int(num("sub_size", 52, 24, 84)),
        "sub_color": _hex_color(raw.get("sub_color"), "#ffffff"),
        "sub_outline": num("sub_outline", 3, 0, 6),
        "sub_outline_color": _hex_color(raw.get("sub_outline_color"), "#000000"),
        "sub_bottom_pct": num("sub_bottom_pct", 20, 2, 92),
        "sub_align": pick("sub_align", tuple(SUB_ALIGNS), "center"),
        # Dragged subtitle anchor as fractions of output frame (-1 = unset,
        # fall back to sub_bottom_pct + sub_align margins).
        "sub_pos_x": num("sub_pos_x", -1, -1, 1),
        "title_size": int(num("title_size", 64, 32, 96)),
        "title_pos_x": num("title_pos_x", -1, -1, 1),
        "title_pos_y": num("title_pos_y", -1, -1, 1),
        "sub_pos_y": num("sub_pos_y", -1, -1, 1),
        # Crop box as fractions of source frame (w/h 0 = no crop box).
        "crop_x": num("crop_x", 0, 0, 1),
        "crop_y": num("crop_y", 0, 0, 1),
        "crop_w": num("crop_w", 0, 0, 1),
        "crop_h": num("crop_h", 0, 0, 1),
        # Copyright-safer editing (mild defaults; risk reduction only)
        "zoom": num("zoom", 1.03, 1.0, 1.30),
        "hflip": str(raw.get("hflip", "0")).lower() in ("1","true","on","yes"),
        "video_speed_pct": num("video_speed_pct", 100, 95, 110),
        "brightness": num("brightness", 0, -0.3, 0.3),
        "contrast": num("contrast", 1, 0.7, 1.3),
        "saturation": num("saturation", 1, 0.5, 1.5),
        "hue": int(num("hue", 0, -30, 30)),
        "border_on": str(raw.get("border_on", "0")).lower() in ("1","true","on","yes"),
        "border_color": _hex_color(raw.get("border_color"), "#000000"),
        "source_language": pick("source_language", ("auto", "zh", "en"), "auto"),
        "output_language": pick("output_language", ("my", "en"), "my"),
        "brand_apply": str(raw.get("brand_apply", "0")).lower() in ("1","true","on","yes"),
        "render_mode": pick("render_mode", ("phone", "server"), "server"),
        "logo_on": str(raw.get("logo_on", "0")).lower() in ("1","true","on","yes"),
        "trim_start": max(0.0, num("trim_start", 0, 0, 86400)),
        "trim_end": max(0.0, num("trim_end", 0, 0, 86400)),
    }


def output_dims(ratio: str, src_w: int, src_h: int,
                quality: str = "fast") -> tuple[int, int]:
    """Output size for ratio + quality. Original ratio keeps source aspect
    but caps the long side (fast 1280 / hd 1920) so a 4K source does not
    make the free server crawl; never upscales."""
    q = OUTPUT_QUALITIES.get(quality, OUTPUT_QUALITIES["fast"])
    if ratio in q["ratios"]:
        return q["ratios"][ratio]
    w, h = max(2, src_w), max(2, src_h)
    long_side = max(w, h)
    if long_side > q["max_long_side"]:
        s = q["max_long_side"] / long_side
        w, h = round(w * s), round(h * s)
    return (max(2, w // 2 * 2), max(2, h // 2 * 2))


def scaled_dims(w: int, h: int, quality: str = "fast") -> tuple[int, int]:
    """Cap an arbitrary frame (e.g. crop region) to the quality long side."""
    return output_dims("original", w, h, quality)


def fit_filter(w: int, h: int, fit: str, zoom: float = 1.0) -> str:
    """Filter graph fragment: input label [0:v] is pre-processed by caller
    via {pre}; this returns the fit part operating on stream [in] -> [out].
    Kept pure/string-only so it is unit-testable."""
    # v2300 speed: fast_bilinear scales; blur background is built at
    # quarter size + small gblur then upscaled (full-size gblur sigma14
    # was ~half the render time; quarter-size looks the same blurred).
    if fit == "blur":
        bw, bh = max(2, w // 4 // 2 * 2), max(2, h // 4 // 2 * 2)
        sigma = max(3, round(7 * min(w, h) / 1080))
        return (f"[in]split=2[bg][fg];"
                f"[bg]scale={bw}:{bh}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
                f"crop={bw}:{bh},gblur=sigma={sigma},eq=brightness=-0.08,"
                f"scale={w}:{h}:flags=fast_bilinear[bg2];"
                f"[fg]scale={w}:{h}:force_original_aspect_ratio=decrease:flags=fast_bilinear[fg2];"
                f"[bg2][fg2]overlay=(W-w)/2:(H-h)/2,setsar=1[out]")
    if fit == "black":
        return (f"[in]scale={w}:{h}:force_original_aspect_ratio=decrease:flags=fast_bilinear,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[out]")
    # crop fill, with the 1.03 copyright-safer zoom; user zoom folded
    # into this single scale (v2300: was a second full-frame scale+crop)
    z = 1.03 * max(1.0, zoom)
    zw, zh = int(w * z) // 2 * 2, int(h * z) // 2 * 2
    return (f"[in]scale={zw}:{zh}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
            f"crop={w}:{h},setsar=1[out]")


def crop_pixels(opts: dict, src_w: int, src_h: int) -> tuple[int, int, int, int] | None:
    """User crop box (fractions of source frame) -> even pixel (w,h,x,y),
    or None when no valid crop box / full frame. Applies before any fit:
    DeepClip flow is Crop first, then Blur background around the crop."""
    try:
        fx, fy = float(opts.get("crop_x") or 0), float(opts.get("crop_y") or 0)
        fw, fh = float(opts.get("crop_w") or 0), float(opts.get("crop_h") or 0)
    except (TypeError, ValueError):
        return None
    if fw <= 0.02 or fh <= 0.02 or (fw >= 0.999 and fh >= 0.999):
        return None
    cw = max(2, int(src_w * min(1.0, fw)) // 2 * 2)
    ch = max(2, int(src_h * min(1.0, fh)) // 2 * 2)
    cx = min(max(0, int(src_w * max(0.0, fx))), max(0, src_w - cw))
    cy = min(max(0, int(src_h * max(0.0, fy))), max(0, src_h - ch))
    cx, cy = cx // 2 * 2, cy // 2 * 2
    return cw, ch, cx, cy


def crop_filter(opts: dict, src_w: int, src_h: int) -> str:
    """ffmpeg crop= fragment for the user crop box, '' when none.
    Pure/string-only so it is unit-testable."""
    px = crop_pixels(opts, src_w, src_h)
    if not px:
        return ""
    cw, ch, cx, cy = px
    return f"crop={cw}:{ch}:{cx}:{cy},"


def effective_fit(opts: dict, src_w: int, src_h: int, w: int, h: int) -> str:
    """Crop removes corners/logos/subtitles first; when an output ratio
    (1:1/3:4/9:16/16:9) is chosen the cropped picture sits contain inside
    that ratio canvas and blurred video fills the remaining area. Only
    skip blur when the CROPPED region itself already matches the canvas
    (comparing the uncropped source aspect wrongly skipped blur)."""
    crop_px = crop_pixels(opts, src_w, src_h)
    if crop_px and opts.get("ratio") in ("1:1", "3:4", "9:16", "16:9", "4:5"):
        if abs(crop_px[0] / crop_px[1] - w / h) < 0.02:
            return "crop"
        return "blur"
    eff = opts.get("fit") or "blur"
    if eff in ("blur", "black") and src_h and h:
        if abs(src_w / src_h - w / h) < 0.02:
            return "crop"
    return eff


def blur_box_pixels(opts: dict, w: int, h: int) -> tuple[int, int, int, int] | None:
    """Blur-cover box -> even pixel (bw,bh,bx,by) in output frame, or None
    when disabled. Explicit blur_x/y/w/h fractions win; otherwise legacy
    full-width (or width/left/height/bottom %) default over the subtitles:
    height 10%, bottom 31%."""
    if not opts.get("blur_enabled", opts.get("blur_full") or opts.get("blur_count")):
        return None
    fx, fy = float(opts.get("blur_x", -1)), float(opts.get("blur_y", -1))
    fw, fh = float(opts.get("blur_w", -1)), float(opts.get("blur_h", -1))
    if fw > 0.02 and fh > 0.01 and fx >= 0 and fy >= 0:
        bw = max(20, int(w * min(1.0, fw)) // 2 * 2)
        bh = max(20, int(h * min(1.0, fh)) // 2 * 2)
        bx = min(max(0, int(w * fx)), max(0, w - bw))
        by = min(max(0, int(h * fy)), max(0, h - bh))
    else:
        bw = w if opts.get("blur_full", True) else max(
            20, int(w * float(opts.get("blur_width_pct", 100)) / 100) // 2 * 2)
        bh = max(20, int(h * float(opts.get("blur_height_pct", 10)) / 100) // 2 * 2)
        bx = min(max(0, int(w * float(opts.get("blur_left_pct", 0)) / 100)),
                 max(0, w - bw))
        by = max(0, h - int(h * float(opts.get("blur_bottom_pct", 31)) / 100) - bh)
    return bw, bh, bx // 2 * 2, by // 2 * 2


def blur_box_filter(opts: dict, w: int, h: int, cur: str = "0:v") -> tuple[str, str]:
    """Filter-graph fragment: crop the box region, strong boxblur + darken,
    overlay back at the same position (before captions). Returns
    (fragment, output_label); ('', cur) when disabled. Pure/string-only."""
    px = blur_box_pixels(opts, w, h)
    if not px:
        return "", cur
    bw, bh, bx, by = px
    # v2300: blur at quarter size then upscale — same covered look,
    # ~4x less boxblur work (full-width boxblur lp=3 was a top cost).
    sw, sh = max(2, bw // 4 // 2 * 2), max(2, bh // 4 // 2 * 2)
    radius = max(2, min(8, sw // 2 - 1, sh // 2 - 1))
    frag = (f"[{cur}]split=2[base][cropin];"
            f"[cropin]crop={bw}:{bh}:{bx}:{by},"
            f"scale={sw}:{sh}:flags=fast_bilinear,"
            f"boxblur=lr={radius}:lp=2:cr={max(1, radius // 2)}:cp=2,"
            f"eq=brightness=-0.12:saturation=0.7,"
            f"scale={bw}:{bh}:flags=fast_bilinear[blurred];"
            f"[base][blurred]overlay={bx}:{by}[boxed]")
    return frag, "boxed"


def copyright_filter(opts: dict, w: int = 0, h: int = 0, skip_zoom: bool = False) -> str:
    """ffmpeg fragment applied per segment before fit: zoom center-crop,
    hflip, eq (brightness/contrast/saturation), hue. '' parts skipped.
    Zoom scales then center-crops back to input size. Pure/string-only."""
    parts = []
    zoom = float(opts.get("zoom") or 1.0)
    if zoom > 1.001 and not skip_zoom:
        parts.append(
            f"scale=trunc(iw*{zoom:.3f}/2)*2:trunc(ih*{zoom:.3f}/2)*2:flags=fast_bilinear,"
            + (f"crop={w}:{h}" if w and h else
               f"crop=trunc(iw/{zoom:.3f}/2)*2:trunc(ih/{zoom:.3f}/2)*2"))
    if opts.get("hflip"):
        parts.append("hflip")
    b = float(opts.get("brightness") or 0)
    c = float(opts.get("contrast") or 1)
    sat = float(opts.get("saturation") or 1)
    if abs(b) > 0.001 or abs(c - 1) > 0.001 or abs(sat - 1) > 0.001:
        parts.append(f"eq=brightness={b:.3f}:contrast={c:.3f}:saturation={sat:.3f}")
    hue = int(opts.get("hue") or 0)
    if hue:
        parts.append(f"hue=h={hue}")
    return (",".join(parts) + ",") if parts else ""


# ------------------------------------------------------------- encoders

_encoder_cache: str | None = None


def detect_encoder() -> str:
    """Hardware encoder only if a real test encode succeeds, else libx264."""
    global _encoder_cache
    if _encoder_cache:
        return _encoder_cache
    listed = run(["ffmpeg", "-hide_banner", "-encoders"]).stdout
    chosen = "libx264"
    for cand in ("h264_nvenc", "h264_qsv", "h264_videotoolbox"):
        if cand not in listed:
            continue
        r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y", "-threads", "1", "-f", "lavfi", "-i",
                 "color=c=black:s=320x240:d=0.2:r=30", "-c:v", cand,
                 "-f", "null", "-"], timeout=60)
        if r.returncode == 0:
            chosen = cand
            break
    _encoder_cache = chosen
    return chosen


def encoder_args(encoder: str, preset_name: str) -> list[str]:
    """preset_name is an output quality (fast/hd) or legacy preset name.
    fast = ultrafast/crf26, hd = veryfast/crf23. No zerolatency tune:
    it disables B-frames and hurts quality/size for little gain here.
    Threads are capped (FFMPEG_THREADS, default 2): "-threads 0" on a
    shared host spawns a thread per host core, each holding frame
    buffers, which OOMs the 512 MB free instance."""
    if preset_name in OUTPUT_QUALITIES:
        q = OUTPUT_QUALITIES[preset_name]
        preset, crf = q["preset"], q["crf"]
    else:
        preset, crf = RENDER_PRESETS.get(preset_name, RENDER_PRESETS["fast"])
    if encoder == "h264_nvenc":
        p = {"ultrafast": "p1", "veryfast": "p1", "faster": "p4",
             "medium": "p6"}.get(preset, "p1")
        return ["-c:v", encoder, "-preset", p, "-cq", str(crf),
                "-pix_fmt", "yuv420p"]
    if encoder == "h264_qsv":
        return ["-c:v", encoder, "-preset", preset, "-global_quality",
                str(crf), "-pix_fmt", "yuv420p"]
    if encoder == "h264_videotoolbox":
        return ["-c:v", encoder, "-q:v", str(max(1, 100 - crf * 3)),
                "-pix_fmt", "yuv420p"]
    args = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-x264-params", "scenecut=0:aq-mode=0", "-g", "120"]
    if preset_name == "fast":
        args += ["-maxrate", "2500k", "-bufsize", "5000k"]
    return args + ["-threads", str(FFMPEG_THREADS), "-pix_fmt", "yuv420p"]


# ---------------------------------------------------------------- pipeline

def extract_audio(video: Path, wav: Path) -> None:
    # Fastest path for Whisper: first audio stream only, 16 kHz mono PCM.
    r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
             "-threads", "1", "-i", str(video), "-map", "0:a:0", "-vn",
             "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)])
    if r.returncode != 0:
        raise RuntimeError("အသံ ထုတ်ယူလို့ မရပါ — Video ဖိုင် ပျက်နေနိုင်ပါတယ်။")


_whisper_model = None
_whisper_lock = threading.Lock()
_whisper_gen = 0  # v1900: idle-release generation (see below)


def _get_whisper_model():
    """Load from the image cache on demand. v1900: the model stays
    resident between the phone's 60s transcript chunks (reloading
    tiny from cache before EVERY chunk added seconds x chunk count)
    and is released after 120s idle instead — before any render,
    which comes minutes later. A new transcript bumps the generation
    so a stale idle timer can never free a model in use."""
    global _whisper_model, _whisper_gen
    with _whisper_lock:
        _whisper_gen += 1  # invalidate any pending idle-release
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError:
                    raise RuntimeError(
                        "faster-whisper မသွင်းရသေးပါ။ Server မှာ ဒီ command run ပါ: "
                        "pip install faster-whisper (Docker သုံးရင် အလိုအလျောက် ပါပြီးသားပါ)")
                # 512 MB OOM guard: 1 thread only. Extra ctranslate2
                # threads each allocate work buffers and pushed the
                # phone-transcribe path over the limit (502 restart).
                threads = _env_int("WHISPER_THREADS", 1, 1, 4)
                _whisper_model = WhisperModel(
                    WHISPER_MODEL, device=WHISPER_DEVICE,
                    compute_type=WHISPER_COMPUTE, cpu_threads=threads,
                    num_workers=1)
    return _whisper_model


def _release_whisper_model() -> None:
    global _whisper_model
    with _whisper_lock:
        _whisper_model = None
    gc.collect()
    _malloc_trim()


def _release_whisper_later(delay: float = 120.0) -> None:
    """v1900: free the model only after `delay`s with no new
    transcript, so back-to-back phone chunks reuse it but the
    512 MB budget is back before render/manual wait."""
    global _whisper_gen
    with _whisper_lock:
        _whisper_gen += 1
        gen = _whisper_gen

    def _later():
        time.sleep(delay)
        with _whisper_lock:
            stale = gen != _whisper_gen
        if not stale:
            _release_whisper_model()

    threading.Thread(target=_later, daemon=True).start()


WHISPER_CHUNK_SEC = 60.0  # OOM guard: never feed Whisper >60s at once


def _split_wav_chunks(wav: Path, chunk_sec: float = WHISPER_CHUNK_SEC):
    """Yield (offset_sec, chunk_path) for <=chunk_sec slices of a WAV.

    Streams PCM frames with the stdlib wave module (no ffmpeg, no whole
    file in RAM). Caller must delete each chunk after use. Non-PCM WAVs
    fall back to a single chunk = the original file."""
    import tempfile
    import wave as wave_mod
    try:
        src = wave_mod.open(str(wav), "rb")
    except Exception:
        yield 0.0, wav
        return
    with src:
        params = src.getparams()
        rate = src.getframerate() or 16000
        total_frames = src.getnframes()
        frames_per_chunk = max(1, int(rate * chunk_sec))
        if total_frames <= frames_per_chunk:
            yield 0.0, wav
            return
        offset_frames = 0
        while offset_frames < total_frames:
            take = min(frames_per_chunk, total_frames - offset_frames)
            frames = src.readframes(take)
            if not frames:
                break
            fd, name = tempfile.mkstemp(
                prefix="ys-whisper-", suffix=".wav", dir=str(wav.parent))
            os.close(fd)
            chunk = Path(name)
            with wave_mod.open(str(chunk), "wb") as dst:
                dst.setparams(params)
                dst.writeframes(frames)
            del frames
            yield offset_frames / rate, chunk
            offset_frames += take


def _offset_segments(segments, offset: float) -> list[dict]:
    """Shift chunk-local segment times to the full timeline."""
    out = []
    for s in segments:
        text = str(s.get("text") or "").strip()
        if not text:
            continue
        start = round(float(s["start"]) + offset, 2)
        end = round(float(s["end"]) + offset, 2)
        if end > start:
            out.append({"start": start, "end": end, "text": text})
    return out


def transcribe(wav: Path, progress_cb=None, source_language: str = "auto") -> list[dict]:
    """Return [{start, end, text}] with timestamps (VAD-filtered).

    OOM-safe on Render free (512 MB): audio is split into 60s chunks and
    transcribed SEQUENTIALLY (beam 1, VAD, 1 thread), each chunk file is
    deleted and gc/malloc_trim run before the next, so peak memory is
    one minute of audio + the tiny model — feeding a 4-10 min WAV in
    one call OOM-killed the instance (502). Segment times are offset
    back onto the full timeline and merged in order."""
    if MOCK_TRANSCRIPT:
        mock = [
            {"start": 0.0, "end": 12.0,
             "text": "她出生时丑到吓坏了接生医生，三个哥哥来看她都吓跑了。"},
            {"start": 18.0, "end": 30.0,
             "text": "父母把她送到乡下奶奶家，又从孤儿院领养了一个漂亮女孩。"},
            {"start": 30.0, "end": 42.0,
             "text": "十八年没人管她，直到她考上明州大学，家里才接她回来。"},
        ]
        if progress_cb:
            for i, m in enumerate(mock, 1):
                progress_cb(i, m["end"])
        return mock
    model = _get_whisper_model()
    # v0900 transcript quality: tiny Whisper auto-detecting language
    # separately on every 60s chunk garbled Chinese drama badly.
    # Honour the chosen source language; on auto, detect ONCE on the
    # first chunk and reuse it for the whole video.
    lang = source_language if source_language in ("zh", "en") else None
    out: list[dict] = []
    try:
        for offset, chunk in _split_wav_chunks(wav):
            try:
                segments, _info = model.transcribe(
                    str(chunk), beam_size=1, best_of=1, vad_filter=True,
                    language=lang,
                    initial_prompt=("以下是普通话电视剧对白。" if lang == "zh" else None),
                    # speech_pad_ms default is 400: segment boundaries sat
                    # 0.4s into the silence either side, so narration
                    # started before the actor spoke. 100ms pad + word
                    # timestamps below anchor lines to the actual voice.
                    vad_parameters={"min_silence_duration_ms": 300,
                                    "speech_pad_ms": 100},
                    condition_on_previous_text=False,
                    word_timestamps=True, temperature=0.0)
                local = []
                for s in segments:
                    words = [w for w in (getattr(s, "words", None) or [])
                             if str(getattr(w, "word", "")).strip()]
                    if not words:
                        local.append({"start": s.start, "end": s.end,
                                      "text": s.text})
                        continue
                    # Anchor to first/last WORD (not the padded segment)
                    # and split at real pauses inside the segment, so a
                    # pause is a gap piece, not folded into speech.
                    cur = None
                    for w in words:
                        wt = str(w.word).strip()
                        if cur is None:
                            cur = {"start": float(w.start),
                                   "end": float(w.end), "text": wt}
                        elif float(w.start) - cur["end"] > WORD_PAUSE_SPLIT:
                            local.append(cur)
                            cur = {"start": float(w.start),
                                   "end": float(w.end), "text": wt}
                        else:
                            cur["end"] = float(w.end)
                            cur["text"] += ("" if cur["text"].endswith(
                                (" ", "。", "，")) else " ") + wt
                    if cur:
                        local.append(cur)
                if lang is None and getattr(_info, "language", None):
                    lang = _info.language
                del segments, _info
            finally:
                if chunk != wav:
                    chunk.unlink(missing_ok=True)
            out.extend(_offset_segments(local, offset))
            del local
            if progress_cb:
                # v0500: report EVERY chunk, even a silent one with no
                # lines — otherwise step-2 percent froze for whole
                # minutes and then jumped straight to done.
                progress_cb(len(out),
                            out[-1]["end"] if out else offset + WHISPER_CHUNK_SEC)
            # Free per-chunk arenas before the next minute loads.
            gc.collect()
            _malloc_trim()
    finally:
        # v1900: keep the model for the next phone chunk; idle-release
        # after 120s (render path also frees it immediately).
        del model
        _release_whisper_later()
    out.sort(key=lambda x: (x["start"], x["end"]))
    if not out:
        raise RuntimeError("စာသား ပြောင်းလို့ မရပါ — Video ထဲ စကားပြောသံ မကြားရပါ။")
    return out



ASSEMBLYAI_BASE = "https://api.assemblyai.com"


def _assembly_segments(data: dict) -> list[dict]:
    """AssemblyAI words (milliseconds) -> [{start,end,text}].

    v2400: WORD timestamps first. The old code preferred utterances
    (whole speaker turns, often 10-30s) and then split them into fake
    equal slices, so narration anchors were invented, not measured.
    Words are grouped into short cues: break on a pause >0.35s, a
    speaker change, a sentence end, or LINE_MAX_DUR seconds.
    Utterances are only a fallback when no words are present."""
    words = []
    for w in data.get("words") or []:
        text = str(w.get("text") or "").strip()
        if text:
            words.append((float(w.get("start", 0)) / 1000,
                          float(w.get("end", 0)) / 1000, text,
                          w.get("speaker")))
    out: list[dict] = []
    cur = None
    for start, end, text, speaker in words:
        if end <= start:
            continue
        brk = False
        if cur is not None:
            if start - cur["end"] > LINE_MERGE_GAP:
                brk = True
            elif speaker is not None and cur.get("speaker") is not None \
                    and speaker != cur["speaker"] \
                    and cur["end"] - cur["start"] >= 1.0:
                brk = True
            elif end - cur["start"] > LINE_MAX_DUR \
                    and cur["end"] - cur["start"] >= 1.5:
                brk = True
        if cur is None or brk:
            if cur:
                out.append(cur)
            cur = {"start": start, "end": end, "text": text,
                   "speaker": speaker}
        else:
            cur["end"] = max(cur["end"], end)
            cur["text"] += ("" if cur["text"].endswith(
                (" ", "。", "，")) else " ") + text
        if cur["text"].rstrip().endswith((".", "。", "!", "?", "！", "？")) \
                and cur["end"] - cur["start"] >= 1.2:
            out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    if out:
        return [{"start": round(x["start"], 3), "end": round(x["end"], 3),
                 "text": x["text"].strip()}
                for x in out if x["end"] > x["start"]]
    for u in data.get("utterances") or []:
        text = str(u.get("text") or "").strip()
        if text:
            out.append({"start": round(float(u.get("start", 0)) / 1000, 3),
                        "end": round(float(u.get("end", 0)) / 1000, 3),
                        "text": text})
    return [x for x in out if x["end"] > x["start"]]


def transcribe_assemblyai(wav: Path, api_key: str, source_language: str = "auto",
                          progress_cb=None) -> list[dict]:
    """Upload audio -> submit -> poll. Key only in Authorization header,
    never logged/stored. Raises RuntimeError with a Burmese message."""
    headers = {"authorization": api_key.strip()}
    if not headers["authorization"]:
        raise RuntimeError("AssemblyAI Key မထည့်ရသေးပါ။")
    # v0900 long-video: 2h of 16kHz WAV is ~230MB — uploading that raw
    # from a weak free server times out. Speech MP3 48k mono is ~43MB
    # for 2h with identical timestamps. Short audio stays WAV.
    upload_path, _tmp_mp3 = wav, None
    est_dur = wav.stat().st_size / 32000.0 if wav.exists() else 0
    if est_dur > 900:
        _tmp_mp3 = wav.with_name(wav.stem + "_aai.mp3")
        r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                 "-threads", "1", "-i", str(wav), "-ac", "1", "-ar", "16000",
                 "-c:a", "libmp3lame", "-b:a", "48k", str(_tmp_mp3)],
                timeout=1800)
        if r.returncode == 0 and _tmp_mp3.exists() \
                and _tmp_mp3.stat().st_size > 1000:
            upload_path = _tmp_mp3
        else:
            _tmp_mp3.unlink(missing_ok=True)
            _tmp_mp3 = None
    try:
        with upload_path.open("rb") as fh:
            up = httpx.post(f"{ASSEMBLYAI_BASE}/v2/upload", headers=headers,
                            content=fh, timeout=1800)
        if up.status_code in (401, 403):
            raise RuntimeError("AssemblyAI Key မှားနေပါတယ် — Settings မှာ ပြန်စစ်ပါ။")
        if up.status_code != 200:
            raise RuntimeError(f"AssemblyAI upload error {up.status_code}")
        audio_url = up.json().get("upload_url")
        if not audio_url:
            raise RuntimeError("AssemblyAI upload_url မရပါ။")
        # v1900: no speaker_labels — diarization adds a whole extra
        # pass; lines break on pauses/sentence ends instead.
        payload = {"audio_url": audio_url, "punctuate": True,
                   "format_text": True}
        if source_language in ("zh", "en"):
            payload["language_code"] = source_language
        else:
            payload["language_detection"] = True
        sub = httpx.post(f"{ASSEMBLYAI_BASE}/v2/transcript",
                         headers={**headers, "content-type": "application/json"},
                         json=payload, timeout=120)
        if sub.status_code in (401, 403):
            raise RuntimeError("AssemblyAI Key မှားနေပါတယ် — Settings မှာ ပြန်စစ်ပါ။")
        if sub.status_code != 200:
            raise RuntimeError(f"AssemblyAI submit error {sub.status_code}")
        tid = sub.json().get("id")
        if not tid:
            raise RuntimeError("AssemblyAI transcript id မရပါ။")
        # Poll budget scales with source length (2h source >> 30 min).
        deadline = time.time() + max(1800, min(7200, est_dur * 1.5))
        while time.time() < deadline:
            r = httpx.get(f"{ASSEMBLYAI_BASE}/v2/transcript/{tid}",
                          headers=headers, timeout=60)
            if r.status_code != 200:
                raise RuntimeError(f"AssemblyAI poll error {r.status_code}")
            data = r.json()
            status = data.get("status")
            if status == "completed":
                segs = _assembly_segments(data)
                if not segs:
                    raise RuntimeError("AssemblyAI စာသား မရပါ — စကားပြောသံ စစ်ပါ။")
                if progress_cb:
                    progress_cb(len(segs), segs[-1]["end"])
                return segs
            if status == "error":
                raise RuntimeError("AssemblyAI error: " + str(data.get("error") or "unknown")[:200])
            # v0500: no progress_cb(0,0) here — it reset step-2 percent
            # to 0 on every poll; the run_job heartbeat estimator
            # advances it live instead. v1900: poll 1.5s, not 3s.
            time.sleep(1.5)
        raise RuntimeError("AssemblyAI စောင့်ချိန် ကျော်သွားပါတယ်။")
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"AssemblyAI ဆက်သွယ်လို့ မရပါ: {type(e).__name__}")
    finally:
        if _tmp_mp3 is not None:
            _tmp_mp3.unlink(missing_ok=True)


def speaking_ranges(transcript: list[dict], total: float) -> list[dict]:
    """Merge transcript cues into speaking ranges (gaps <0.8s merged)."""
    ranges: list[dict] = []
    for s in sorted(transcript, key=lambda x: x["start"]):
        start, end = max(0.0, s["start"]), min(total, s["end"])
        if end <= start:
            continue
        if ranges and start - ranges[-1]["end"] < 0.8:
            ranges[-1]["end"] = max(ranges[-1]["end"], end)
        else:
            ranges.append({"start": round(start, 2), "end": round(end, 2)})
    return ranges


def non_speaking_ranges(speaking: list[dict], total: float) -> list[dict]:
    gaps, cursor = [], 0.0
    for r in speaking:
        if r["start"] - cursor >= GAP_MIN:
            gaps.append({"start": round(cursor, 2), "end": r["start"]})
        cursor = max(cursor, r["end"])
    if total - cursor >= GAP_MIN:
        gaps.append({"start": round(cursor, 2), "end": round(total, 2)})
    return gaps


def merge_transcript_lines(transcript: list[dict]) -> list[dict]:
    """Merge very short cues into speakable lines, IDs sequential.

    v2400 exact anchors: a line is at most LINE_MAX_DUR (4s) — the old
    8s cap let one narration line describe action spread over 8s of
    picture. Short cues merge only across a breath (<0.35s, was 0.8s)
    and only up to 3.5s total, so real pauses stay gap pieces and the
    next line still starts exactly when the actor starts speaking.
    Overlapping cues are clamped to the previous line end (fully
    overlapped text folds into that line) instead of truncating the
    segment head later in build_timeline."""
    lines: list[dict] = []
    for s in sorted(transcript, key=lambda x: x["start"]):
        start, end, text = float(s["start"]), float(s["end"]), s["text"].strip()
        if not text or end <= start:
            continue
        if lines and start < lines[-1]["end"]:
            if end <= lines[-1]["end"] + 0.05:
                lines[-1]["text"] += text
                continue
            start = lines[-1]["end"]
        # Split cues longer than LINE_MAX_DUR proportionally (only a
        # fallback now: word-anchored cues rarely exceed it); silence
        # gaps stay separate lines, never folded into speech.
        parts = [(start, end, text)]
        if end - start > LINE_MAX_DUR:
            import math
            n = math.ceil((end - start) / LINE_MAX_DUR)
            parts = [(start + (end - start) * i / n,
                      start + (end - start) * (i + 1) / n,
                      text[len(text) * i // n:len(text) * (i + 1) // n].strip() or text)
                     for i in range(n)]
        for ps, pe, pt in parts:
            gap = ps - lines[-1]["end"] if lines else 99.0
            # v2500: also fold a very short cue (<0.8s, e.g. one word)
            # into the previous line — a fixed-speed Burmese sentence
            # cannot fit 0.4s and the video would freeze at the clamp.
            if (lines and (lines[-1]["end"] - lines[-1]["start"] < 2.0
                           or pe - ps < 0.8)
                    and 0 <= gap < LINE_MERGE_GAP
                    and pe - lines[-1]["start"] <= 3.5):
                lines[-1]["end"] = pe
                lines[-1]["text"] += pt
            else:
                lines.append({"start": ps, "end": pe, "text": pt})
    for i, line in enumerate(lines, 1):
        line["id"] = i
        line["duration"] = round(line["end"] - line["start"], 1)
        line["start"] = round(line["start"], 3)
        line["end"] = round(line["end"], 3)
    return lines


_STYLE_MY_PRO = (
    'WRITING STYLE (Pro Recap, original DeepClip style): translate each ID line into modern everyday spoken Burmese (စကားပြော) narration for that exact moment — natural and intimate, never formal/book Burmese (no သည်/၏/ဖြစ်သည် endings), never stiff word-for-word translation. CHRONOLOGICAL ONLY: start at ID 1 and follow transcript order exactly — NO turning-point opening, NO hook, NO viewer question, NO rewind; hook belongs only in title/caption. Each line contains ONLY what its own ID says at that moment: say the characters\' words naturally inside that line (people by role label instead of many names), never add storytelling bridges, never narrate non-speaking gaps or action the transcript does not show, never preview later story, never repeat the previous ID. Short line sized to TargetChars: aim 90-100%, never over 105%; a complete slightly shorter line is better than padding. Endings တယ်/လိုက်တယ်/နေတယ် mixed, ပါ where natural, တာပေါ့ rarely. No facts the transcript does not support.')
_STYLE_MY_DIALOGUE = 'WRITING STYLE: first-person spoken dialogue only, everyday colloquial Burmese, short line sized to TargetChars, no narration, no hook.'
_STYLE_MY_SUBTITLE = 'WRITING STYLE: faithful short subtitle line sized to TargetChars, everyday spoken Burmese, no storytelling, no hook.'
_STYLE_MY_LONG = (
    'WRITING STYLE — MOST IMPORTANT: write like the Burmese recap narrator the user likes: a calm, intimate storyteller sitting beside the viewer, retelling the drama in modern everyday spoken Burmese (စကားပြော) — never formal written/book Burmese (စာလို: no သည် / ၏ / ဖြစ်သည် / ဖြစ်ပါသည် / ထိုအချိန်တွင် endings), never stiff AI translation, and never loud advertising or a forced marketing hook. RHYTHM: medium-length flowing sentences with room to breathe — one scene beat or one reveal per sentence, clauses joined naturally with -ပြီး / -လို့ / -တော့ / -ဆိုပြီး. Not chopped into tiny punchy fragments, and not one endless fast chain either; it should sound like a person telling the story aloud at a steady pace. OPENING: begin inside the turning-point scene itself — show the moment first (who is there, what is happening), then one natural question to the viewer, then rewind and explain how it came to this. Example shape: "အခန်းထဲမှာ လူတွေအကုန် စုံနေတဲ့အချိန် ဇနီးက မျက်ရည်ကျပြီး တောင်းပန်နေတာကို မြင်လိုက်ရရင် ခင်ဗျား ဘာလုပ်မလဲ။ ဒါပေမဲ့ ဒီလိုဖြစ်လာဖို့ အစက ဒီလိုပါ။" Scene-first openings like this are GOOD — do not replace them with a formula of [years] + [betrayal] + [question]. REVEALS STEP BY STEP: let the truth come out layer by layer the way the story uncovers it — "သိလိုက်ရတယ်", "ဖြစ်နေတာပေါ့", "ပေါ်လာတယ်", "တစ်ယောက်တည်း မဟုတ်မှန်း သိလိုက်ရတော့ အခြေအနေက ပိုဆိုးသွားတာပေါ့" — each reveal raises the stakes and makes the viewer want the next one. Do not dump the whole secret at once and do not exaggerate beyond what happened. ENDINGS, MIXED NATURALLY: တယ် / လိုက်တယ် / နေတယ် / ပါပြီ / ရတယ်, softened with ပါ where it truly fits (never every sentence, never ရှင်). တာပေါ့ / လိုက်တာပေါ့ is an occasional landing for a reveal or a decision — a few times in a video, never sentence after sentence. PEOPLE BY ROLE: ဇနီး၊ ယောက်ျား၊ ကောင်မလေး၊ သူဌေးသား၊ စီးပွားရေးသမား၊ မန်နေဂျာ — hero name only if truly needed. DIALOGUE RETOLD INSIDE THE STORY: embed what they said with ဆိုပြီး / လို့ plus a spoken verb — "အလုပ်ကိစ္စနဲ့ ဧည့်ခံရမယ်ဆိုပြီး ထွက်သွားပေမယ့် တကယ်တမ်း သွားတွေ့နေတာက တခြားတစ်ယောက် ဖြစ်နေတာပါ", "ခြိမ်းခြောက်လို့ လုပ်ရတာပါလို့ မျက်ရည်တွေနဲ့ တောင်းပန်နေတယ်" — never direct-translated quotes, never formal "he said". CONNECTORS, VARIED AND NATURAL: ဒါပေမဲ့ for a turn, ဒါကြောင့် for a consequence, အဲ့ဒီအချိန်မှာပဲ / ဒီလိုနဲ့ / တကယ်တော့ / အခုမှ where they fit. Use them where the story really turns — do not force ဒါပေမဲ့ or ဒါကြောင့် into every single segment, and do not chain အဲ့ဒီနောက်... အဲ့ဒီနောက် like a list. EMOTION THROUGH THE SITUATION: anger, shame, heartbreak shown by what happens and what people do (မျက်ရည်ကျပြီး တောင်းပန်နေတယ်၊ အကြီးအကျယ် ဒေါသထွက်နေတယ်၊ ရင်ထဲမှာ နာနေတာပါ), not by shouting adjectives or comedy exaggeration unless the scene itself is comic. A question to the viewer belongs at the opening hook, not repeated through the video. Everyday words people actually say, TikTok-guidelines-safe, no vulgar slang. EXAMPLES — BAD (bookish): "သူမသည် အလွန်ဝမ်းနည်းစွာဖြင့် အိမ်မှထွက်ခွာသွားခဲ့ပြီး နာကျင်မှုများ ခံစားခဲ့ရသည်။" BAD (forced hook formula): "၅ နှစ်လုံးလုံး အလိမ်ခံခဲ့ရတဲ့ ယောက်ျားက ဇနီးရဲ့ လျှို့ဝှက်ချက်ကို သိလိုက်ရတဲ့အခါ ခင်ဗျားဆိုရင်ရော ခွင့်လွှတ်နိုင်မလား။" GOOD (liked style): "မိန်းမက အလုပ်ကိစ္စနဲ့ ဧည့်ခံရမယ်ဆိုပြီး ထွက်သွားပေမယ့် နောက်ကွယ်မှာ လိုက်ကြည့်လိုက်တော့ တခြားတစ်ယောက်နဲ့ ချိန်းတွေ့နေတာကို တွေ့လိုက်ရတယ်။ ဒါပေမဲ့ သစ္စာဖောက်နေတဲ့သူက တစ်ယောက်တည်း မဟုတ်မှန်း သိလိုက်ရတော့ အခြေအနေက ပိုဆိုးသွားတာပေါ့။" Before answering, silently re-read every line aloud in your head at a steady storytelling pace: if it sounds written, chopped, rushed, or like an advertisement instead of a person retelling the story, rewrite it.')
_STYLE_EN = (
    'WRITING STYLE: conversational spoken English like a popular recap narrator talking to a friend — short punchy sentences, present-tense feel, smooth but/therefore transitions, emotion and stakes over dry facts, never formal/bookish or stiff AI wording.')


def build_translation_prompt(lines: list[dict], mode: str = "pro", source_language: str = "auto", output_language: str = "my") -> str:
    """Per-line prompt: Pro = original DeepClip style, faithful
    per-line translation in chronological ID order (v1300 revert:
    no storytelling gap narration — transcript-only AI cannot see
    the action); dialogue/
    subtitle stay faithful per-line (v2500 exact sync).

    The voice speaks at ONE fixed speed and the video segment is
    adjusted to the voice, so each Burmese line must contain ONLY
    what its own original line says at that moment — no summary,
    no preview of the next line, no recap of the previous one —
    and be short enough to speak naturally in about its Duration.
    TargetChars (~17 Burmese chars/sec at natural fixed speed; v2600 fuller lines so output is not too short)
    gives Gemini a concrete length to hit per line."""
    mode = normalize_mode(mode)
    if mode == "aiscript":
        return build_script_prompt(lines, max((float(l["end"]) for l in lines), default=0.0), source_language, output_language)
    if mode == "long":
        total = max((float(l["end"]) for l in lines), default=0.0)
        return build_long_prompt(lines, total, 360, source_language,
                                 output_language)
    n = len(lines)
    def _target(i: int, l: dict) -> int:
        # Original DeepClip sizing: breath time subtracted, line
        # speaks within its own Duration; gaps stay gaps (sped past
        # in the timeline), no gap narration (v1300 revert).
        dur = max(0.3, float(l["duration"]) - 0.3)
        return max(6, round(dur * 17))
    inputs = "\n".join(
        f'ID: {l["id"]} | Duration: {l["duration"]}s | '
        f'TargetChars: ~{_target(i, l)} | '
        f'Text: "{l["text"]}"'
        for i, l in enumerate(lines))
    mode_note = {
        "pro": " PRO MODE: original DeepClip style — translate ID by ID in chronological order, each line only its own ID content at that exact moment, sized to TargetChars; no storytelling bridges, no narrating non-speaking gaps; only the title/caption may use stronger hooks.",
        "dialogue": " AI DIALOGUE MODE: translate as the character speaking directly in first person (direct dialogue dub, NOT third-person narration, no 'he said'), natural everyday spoken line the actor would really say at that moment — colloquial, emotional, short and punchy, never bookish/formal written Burmese (no သည်/၏/ဖြစ်သည် endings), soften with ပါ only where the character naturally would. Original sound plays only in non-speaking parts; while speaking the original is fully muted and only your AI voice plays.",
        "subtitle": " SUBTITLE MODE: translate faithfully line by line, as close to the original meaning and timing as possible (subtitle style, not storytelling retelling); keep lines extra short and clear for on-screen captions, in everyday spoken Burmese (စကားပြော), never bookish/formal written style (no သည်/၏/ဖြစ်သည် endings). The ORIGINAL audio is kept and timing is unchanged — subtitles only, no narration voice.",
        "script": " SCRIPT MODE: retell in your own words in exact action order, still one line per ID, never previewing later action.",
    }.get(mode, "")
    _out = {"en": "natural spoken English (English only)",}.get(output_language)
    if _out:
        return f"""You are a professional video dubbing translator.{mode_note} Translate each {"English" if source_language == "en" else "Chinese"} line into {_out} for a recap narration spoken at ONE fixed natural speed; the video segment will be adjusted to match the voice. CRITICAL SYNC RULES: each narration belongs to its own ID at that exact moment in chronological order — never preview later story, never repeat the previous ID, never add facts the transcript does not support. Each line contains ONLY the content of its own ID line at that exact moment. Aim for 90-100% of TargetChars, never over 105%, so it speaks within its Duration; a complete slightly shorter line is better than padding. {_STYLE_EN} Also write post details in the same output language only: title = punchy thumbnail title, at most 30 characters, no emoji, no hashtags; caption = ONE line making people curious, never reveal ending, ending with exactly 1 emoji; hashtags = exactly 5 story hashtags, each starting with #, no spaces inside a tag, do NOT include #fyp. Return STRICTLY JSON {{"translations": [exactly {n} strings, one per ID in order], "title": "...", "caption": "...", "hashtags": ["#...", "#...", "#...", "#...", "#..."]}}. No other text.

Inputs:
{inputs}"""
    return f"""You are a professional video dubbing translator.{mode_note} Translate each {"English" if source_language == "en" else "Chinese"} line into natural spoken Burmese (Myanmar script ONLY, no English, no phonetic guides) for a recap narration spoken at ONE fixed natural speed; the video segment will be adjusted to match the voice. CRITICAL SYNC RULES: each narration belongs to its own ID at that exact moment in chronological order — never preview later story, never repeat the previous ID, never add facts the transcript does not support. Each line contains ONLY the content of its own ID line at that exact moment. Aim for 90-100% of TargetChars, never over 105%, so it speaks within its Duration; a complete slightly shorter line is better than padding. {_STYLE_MY_PRO if mode == 'pro' else _STYLE_MY_DIALOGUE if mode == 'dialogue' else _STYLE_MY_SUBTITLE} Also write post details, all Burmese only: title = punchy thumbnail title, at most 30 characters, no emoji, no hashtags; caption = ONE line making people curious, never reveal ending, ending with exactly 1 emoji; hashtags = exactly 5 story hashtags in Burmese, each starting with #, no spaces inside a tag, do NOT include #fyp. Return STRICTLY JSON {{"translations": [exactly {n} strings, one per ID in order], "title": "...", "caption": "...", "hashtags": ["#...", "#...", "#...", "#...", "#..."]}}. No other text.

Inputs:
{inputs}"""


def _long_blocks(lines: list[dict], total: float = 0.0,
                 block_sec: float = 30.0) -> list[dict]:
    """Fixed 30s timeline windows covering 0..total with NO dropped
    speech (v3300): every transcript line lands in exactly one window
    (by its start), empty windows are marked non-speech so Gemini
    sees the full timeline incl. gaps (507s -> 17 windows, no holes).
    1h = 120 blocks instead of ~900 lines."""
    import math
    end_all = total or max((float(l["end"]) for l in lines), default=0.0)
    n = max(1, math.ceil(end_all / block_sec)) if end_all > 0 else 1
    blocks = [{"start": i * block_sec,
               "end": min(end_all, (i + 1) * block_sec) if end_all else (i + 1) * block_sec,
               "text": "", "speech": False, "ids": []} for i in range(n)]
    for l in lines:
        text = str(l.get("text") or "").strip()
        if not text:
            continue
        idx = min(n - 1, max(0, int(float(l["start"]) // block_sec)))
        b = blocks[idx]
        b["text"] = (b["text"] + " " + text).strip()
        b["speech"] = True
        try:
            b["ids"].append(int(l.get("id")))
        except (TypeError, ValueError):
            pass
    for b in blocks:
        if not b["speech"]:
            b["text"] = "[non-speech / no dialogue in this part]"
    return blocks


def _long_aim(total: float) -> tuple[int,int,int]:
    """Realistic narration target (v0900): ~1/3 up to 30min, then
    tapering — 1h->~750s, 2h->~1050s. Demanding 1/3 of 2h (40min,
    ~41k Burmese chars) in ONE Gemini JSON always failed/truncated.
    Hard minimum = 70% of aim (24:49 -> aim 496, min 347: the user's
    real 360s reply passes; the old 372 hard line rejected it by 3%)."""
    total=float(total or 0)
    aim=int(total/3) if total<=1800 else int(min(1050,600+(total-1800)/12))
    return aim,int(aim*0.70),int(aim*1.25)


def build_long_prompt(lines: list[dict], total: float = 0.0,
                      target_sec: int = 360, source_language: str = "auto",
                      output_language: str = "my") -> str:
    """Long Recap (v0600, user samples 2026-12-27): storytelling condense
    of the WHOLE story — Hook (first 5s question/shocking) -> Setup &
    emotion/low point -> Turning point -> Payoff (climax + ending MUST
    be included), three-act, cause-effect bridges so viewers understand,
    repetitive middle condensed to one line, present tense, short punchy
    sentences, dialogue retold as story narration (not direct
    translation). Minute target is a GUIDE only: completeness and the
    ending win, exceeding the target is allowed. Every segment is
    anchored to transcript IDs (start_id/end_id) so narration matches
    the original action exactly — no early, no late; voice speed is ONE
    fixed speed and the video segment adjusts to the voice."""
    total = total or max((float(l["end"]) for l in lines), default=0.0)
    blocks = _long_blocks(lines, total)
    target = min(900, max(180, int(target_sec or 360)))
    def _ids(b):
        return f"IDs {b['ids'][0]}-{b['ids'][-1]}" if b.get("ids") else "no IDs"
    inputs = "\n".join(
        f'[{b["start"]:.0f}-{b["end"]:.0f}s | {_ids(b)}] {b["text"]}'
        for b in blocks)
    all_ids = [i for b in blocks for i in b.get("ids", [])]
    last_id = all_ids[-1] if all_ids else 0
    final_ids = []
    for b in reversed(blocks):
        if b.get("ids"):
            final_ids = b["ids"]
            break
    fin_lo = final_ids[0] if final_ids else max(1, last_id - 20)
    fin_hi = final_ids[-1] if final_ids else last_id
    end_min = int(total * 0.92)
    aim, aim_lo, aim_hi = _long_aim(total)
    seg_min = max(15, min(50, round(aim / 20))) if aim else 15
    q = [int(total * f) for f in (0.25, 0.5, 0.75)]
    lang = ("natural spoken English (English only)"
            if output_language == "en" else
            "natural spoken Burmese (Myanmar script ONLY, no English, "
            "no phonetic guides), modern colloquial storytelling, "
            "soften sentence endings with \u1015\u102b (pa) where it fits, "
            "never end sentences with \u101b\u103e\u1004\u103a (shin)")
    return f"""You are a professional long-video Story Recap writer. Read the WHOLE transcript below (video length {total:.0f} seconds; each block shows its timestamp range AND transcript ID range) from start to end, understand the full story and its meaning, then condense it into an engaging story recap spoken at ONE fixed natural speed; each chosen video segment will be adjusted to match the voice. TARGET LENGTH: aim for about {aim} seconds of narration (acceptable {aim_lo}-{aim_hi} seconds; about 1/3 for videos up to 30 minutes — a 24-minute video becomes about an 8-minute recap, NEVER only 3 minutes; longer videos taper so one reply can hold it). Total narration characters about {aim * 17} (at ~17 chars/sec), HARD MINIMUM {aim_lo * 17} characters, using at least {seg_min} segments. COUNT your total narration characters before answering: below {aim_lo * 17} characters is REJECTED automatically — expand the middle beats (dialogue retold, emotion, cause and consequence) until you pass the minimum; never pad with filler or repeat. Most segments carry 180-380 narration characters over a 10-35 second scene; a segment under 120 characters is too thin unless it is a short iconic beat. Completeness and the ending still outrank the target. Condense only repetitive/irrelevant material.

STORY STRUCTURE (three acts, in this order, chronological):
1. HOOK (act "hook", FIRST segment): do NOT start by retelling the story from its beginning. Start AT THE TURNING POINT: anchor this first segment to the strongest turning-point scene in the story (usually 40-80% through, never the final payoff) and open INSIDE that scene in the first 5 seconds — show the moment as it happens (who is there, what they are doing), then ask ONE natural question to the viewer, e.g. "အခန်းထဲမှာ လူတွေအကုန် စုံနေတဲ့အချိန် ဇနီးက မျက်ရည်ကျပြီး တောင်းပန်နေတာကို မြင်လိုက်ရရင် ခင်ဗျား ဘာလုပ်မလဲ။" Scene-first openings like this are the liked style — never replace them with a forced formula of [how long/relationship] + [betrayal/secret] + [question], and never open with advertising-style shouting. Hook narration 180-300 characters, teasing without revealing the outcome. The SECOND segment then rewinds to the beginning (setup) with a bridge like "ဒါပေမဲ့ ဒီလိုဖြစ်လာဖို့ အစက ဒီလိုပါ" and the rest runs chronological; the hook scene may appear again later in its proper place, then narrated with its cause. Only the hook may be out of chronological order.
2. SETUP & EMOTION (act "setup"): who the hero is, his normal life, how he is looked down on / betrayed / suffers — make viewers feel his emotion and low point, not just list facts.
3. TURNING POINT (act "turning"): the inciting incident and key turning points, power/identity revealed, fighting back — raise the pace with strong words. Condense repetitive middle scenes (repeated bullying/fights with the same meaning) into ONE line; skip side characters, comedy and detail that do not change the story direction.
4. PAYOFF (act "payoff", REQUIRED, NOT RUSHED): give the ending room — at least the LAST 3 segments are act "payoff" and together at least 15% of the total narration: (a) the climax/final confrontation, (b) the decision and WHY — why he forgives, punishes, leaves or stays, what changed his heart, the regret/apology in full, (c) the final result and closing emotion, how the story ENDS. Never close in one rushed hug-and-done segment. The last segment MUST be anchored to the final IDs {fin_lo}-{fin_hi} near {total:.0f}s, its "end" MUST be at least {end_min} (seconds), at least 200 narration characters, and it must tell the ending clearly. Never end on a cliffhanger instead of the ending; a short curiosity question may come only AFTER the ending is told.

COVERAGE — DO NOT STOP EARLY (most common failure): this video is {total:.0f} SECONDS long (about {total/60:.0f} minutes). All start/end values are SECONDS, never minutes — e.g. the payoff end is near {total:.0f}, NOT near {total/60:.0f}. Your segments together must cover the WHOLE timeline: at least 3 segments starting in each quarter (0-{q[0]}s, {q[0]}-{q[1]}s, {q[1]}-{q[2]}s, {q[2]}-{total:.0f}s), including at least 3 in the final quarter ending with the payoff. A reply whose last segment ends before {end_min}s is WRONG and will be rejected — if yours does, you stopped reading early: continue to the final transcript blocks and rewrite.

CONNECTED STORY, NOT SCENES: between chosen scenes the video is CUT, so the narration must carry the viewer across: most segments should connect naturally to the previous one — ဒါပေမဲ့ (but — obstacle/turn), ဒါကြောင့် (therefore — consequence), အဲ့ဒီအချိန်မှာပဲ, ဒီလိုနဲ့, တကယ်တော့ — varied where the story really turns, never forced into every segment and never a plain အဲ့ဒီနောက်... အဲ့ဒီနောက် list. Let each reveal follow from the last discovery so the viewer always knows why we are in this scene; a new layer of the secret or a new problem every minute or so keeps curiosity alive without repeated viewer questions.

WRITING STYLE: narration in {lang}. Medium flowing sentences at a steady storytelling pace (clauses joined with -ပြီး / -လို့ / -တော့ / -ဆိုပြီး), not chopped fragments and not one endless fast chain. တာပေါ့ only as an occasional landing on a reveal. Connectors varied and natural (see above), never forced into every segment. Few names: hero's name only, everyone else by role label (သူ့ရည်းစားဟောင်း၊ ဂိုဏ်းချုပ်ကြီး). Turn dialogue into story narration — retell what characters said as part of the story, do NOT directly translate line by line; quote directly only one short iconic line if truly needed. Never invent facts not in the transcript. {_STYLE_MY_LONG}

EXACT SYNC (no early, no late): choose at least {seg_min} segments (more if completeness needs it), chronological after the hook, never overlapping (the hook scene may repeat later), each 6-60 seconds — HARD MAXIMUM 60 seconds per segment: split any longer scene into two segments, never return a segment over 60s. Each segment MUST give start_id and end_id = the transcript IDs whose action the narration describes, plus start/end = those IDs' timestamps. Narration of a segment contains ONLY what happens inside its own IDs — never preview the next scene, never repeat the previous one. Narration length per segment: about (end-start) x 9 to x 17 characters — pick a scene length close to the narration (10-35s scenes work best); the video retimes to the fixed-speed voice, so a scene somewhat longer than the narration is fine and normal in a recap. Total narration about {aim * 17} characters (~{aim} seconds, acceptable {aim_lo}-{aim_hi}s).

Also write post details: title = punchy thumbnail title, at most 30 characters, no emoji, no hashtags; caption = ONE curiosity line, never reveal ending, ending with exactly 1 emoji; hashtags = exactly 5 story hashtags, each starting with #, no spaces inside a tag, do NOT include #fyp.
Return STRICTLY JSON {{"segments": [{{"act": "hook", "start_id": 1, "end_id": 8, "start": 0, "end": 20, "narration": "..."}}, {{"act": "payoff", "start_id": {fin_lo}, "end_id": {fin_hi}, "start": {max(0, int(total) - 30)}, "end": {int(total)}, "narration": "...ending..."}}], "ending_included": true, "title": "...", "caption": "...", "hashtags": ["#...", "#...", "#...", "#...", "#..."]}}. No other text.

Transcript:
{inputs}

FINAL SELF-CHECK before you answer (fix silently, then output JSON only):
1. Last segment act is "payoff", start_id/end_id inside {fin_lo}-{fin_hi}, end >= {end_min} seconds, narration tells climax + how the story ENDS.
2. COUNT total narration characters: about {aim * 17}, HARD MINIMUM {aim_lo * 17} characters ({aim_lo}-{aim_hi}s acceptable — under {aim_lo}s is auto-rejected as too condensed, expand beats before answering), at least {seg_min} segments, most segments 180-380 characters, hook 180-300 characters opening inside the turning-point scene + one natural viewer question (scene-first is good, no forced formula), at least 3 payoff segments totalling 15%+ of narration explaining WHY the ending decision happens, most segments connected with varied natural connectors (not forced into every segment), and the hook starts at a turning point, not the story beginning. Segments cover all four quarters 0-{q[0]} / {q[0]}-{q[1]} / {q[1]}-{q[2]} / {q[2]}-{total:.0f}s, at least 3 starting in each; none over 60s; chronological, no overlap.
3. Every start/end is in SECONDS (payoff end near {total:.0f}, not {total/60:.0f}); narration chars about (end-start) x 9-17.
4. Style: no bookish သည်/၏/ဖြစ်သည် endings anywhere; every segment sounds like a calm storyteller speaking aloud — medium flowing sentences, reveals step by step, ပါ softening where natural, တာပေါ့ only occasionally, no forced hook formula.
5. "ending_included": true only if check 1 truly passes. If any check fails, rewrite the segments — do not output the failing JSON."""



def build_script_prompt(lines: list[dict], total: float = 0.0,
                        source_language: str = "auto",
                        output_language: str = "my") -> str:
    """AI Script Recap: Gemini sees timestamped contact sheets + transcript.
    Separate from Pro (DeepClip line-by-line) and Long (condensed hook)."""
    total = total or max((float(l["end"]) for l in lines), default=0.0)
    blocks = _long_blocks(lines, total)
    inputs = "\n".join(
        f'[{b["start"]:.0f}-{b["end"]:.0f}s | IDs '
        f'{b["ids"][0] if b.get("ids") else "-"}-'
        f'{b["ids"][-1] if b.get("ids") else "-"}] {b["text"]}'
        for b in blocks)
    interval = 10 if total <= 900 else 20 if total <= 3600 else 30
    lang = ("natural spoken English (English only)" if output_language == "en"
            else "natural spoken Burmese (Myanmar script ONLY), modern "
                 "colloquial storytelling, soften endings with ပါ where "
                 "natural, never bookish သည်/၏/ဖြစ်သည် endings")
    aim = max(60, round(total * 0.88)); lo = round(total * 0.70)
    return f"""You are an AI Script Recap writer. Attached contact-sheet images show this video in chronological order; every tile is labelled with its timestamp in seconds (about every {interval}s). Read the images TOGETHER with the transcript blocks below. The images tell you what is SEEN (actions, expressions, places, objects, scene changes, non-speaking moments); the transcript tells you what is SAID. Write a complete storytelling narration script in {lang}, spoken at ONE fixed natural speed; each video segment will be retimed to the voice.

FULL STORY, CHRONOLOGICAL, NOT CONDENSED LIKE LONG RECAP: start at the beginning, follow the action in exact time order to the ending, no turning-point rewind, no skipping story beats. Cover the whole {total:.0f}-second timeline with segments of 8-25 seconds each (never over 35s), no overlaps, no big uncovered gaps. Aim about {aim} seconds of narration (about {aim*17} characters; at least {lo} seconds / {lo*17} characters), each segment about (end-start) x 11 to x 17 characters. Count characters before answering.

STORYTELLING FROM PICTURE + DIALOGUE: retell in third person what happens and what characters say (dialogue embedded with ဆိုပြီး/လို့, role labels over many names). In non-speaking parts narrate only visible action/emotion from the frames. Connect scenes naturally with ဒါပေမဲ့ / ဒါကြောင့် / အဲ့ဒီအချိန်မှာပဲ where the story really turns. Never invent facts, names, motives or dialogue that neither the frames nor transcript support; if a frame is unclear, stay general. Each segment narration contains ONLY what happens inside its own start/end and start_id/end_id — never preview later scenes, never repeat the previous segment. The final segment must reach the ending near {total:.0f}s and tell how it ends.

Also write post details: title at most 30 characters, no emoji/hashtags; caption ONE curiosity line, never reveal ending, exactly 1 emoji at end; hashtags exactly 5, no spaces, no #fyp.
Return STRICTLY JSON {{"segments": [{{"act": "story", "start_id": 1, "end_id": 5, "start": 0, "end": 15, "narration": "..."}}], "ending_included": true, "title": "...", "caption": "...", "hashtags": ["#...", "#...", "#...", "#...", "#..."]}}. No other text.

Transcript blocks:
{inputs}

FINAL CHECK: chronological full coverage 0-{total:.0f}s; last end at least {round(total*0.92)}s; segments 8-35s; total narration at least {lo*17} characters; visual action included in non-speaking parts; no invented facts; spoken storytelling, not direct translation and not bookish."""


def parse_long_recap(content: str, total: float = 0.0,
                     target_sec: int = 360,
                     lines: list[dict] | None = None,
                     script: bool = False) -> dict:
    """Validate Gemini's story segments (v0600): snap each segment to
    its transcript IDs (start_id/end_id -> that ID's exact start/end)
    so narration cannot run early/late against the action; without IDs
    snap timestamps to the nearest transcript line boundary. Ending is
    required by the prompt — missing payoff / last segment far from
    the video end is a loud WARNING (user confirms), never a silent
    pass; minute target over/under is likewise warn-only, completeness
    wins. Same narration shape as parse_translation for TTS/render."""
    data = extract_json(content)
    raw = data.get("segments")
    if not isinstance(raw, list) or not raw:
        raise RuntimeError(("AI Script Recap" if script else "Long Recap") + " segments မရပါ — JSON မှာ segments ပါရမယ်။")
    log: list[str] = []
    title, caption, hashtags = _clean_post_details(data, log)
    by_id = {}
    for l in lines or []:
        try:
            by_id[int(l["id"])] = l
        except (TypeError, ValueError, KeyError):
            continue
    line_starts = sorted(float(l["start"]) for l in by_id.values())
    line_ends = sorted(float(l["end"]) for l in by_id.values())

    def _snap(value: float, bounds: list[float]) -> float:
        if not bounds:
            return value
        nearest = min(bounds, key=lambda b: abs(b - value))
        return nearest if abs(nearest - value) <= 15 else value

    segs = []
    for item in raw[:80]:
        if not isinstance(item, dict):
            continue
        text = str(item.get("narration") or item.get("text") or "").strip()[:900]
        if not text:
            continue
        start = end = None
        sid = eid = None
        try:
            sid = int(item.get("start_id"))
            eid = int(item.get("end_id"))
        except (TypeError, ValueError):
            sid = eid = None
        if sid in by_id and eid in by_id and eid >= sid:
            # Exact anchor: segment = first ID start .. last ID end.
            start = float(by_id[sid]["start"])
            end = float(by_id[eid]["end"])
        else:
            sid = eid = None
            try:
                start = _snap(float(item.get("start")), line_starts)
                end = _snap(float(item.get("end")), line_ends)
            except (TypeError, ValueError):
                continue
        if total > 0:
            start = min(max(0.0, start), total)
            end = min(max(0.0, end), total)
        else:
            start = max(0.0, start)
        if end - start > 75:
            end = start + 75
            log.append("Segment တစ်ခုကို ၇၅ စက္ကန့် အထိ ဖြတ်ထားပါတယ်။")
        if end - start < 3:
            continue
        act = str(item.get("act") or "").strip().lower()
        segs.append({"start": round(start, 3), "end": round(end, 3),
                     "text": text,
                     "act": act if act in ("hook", "setup", "turning",
                                           "payoff") else "",
                     "start_id": sid, "end_id": eid})
    hook = segs[0] if segs and segs[0].get("act") == "hook" else None
    rest = segs[1:] if hook else segs
    rest.sort(key=lambda x: x["start"])
    out, cursor = ([hook] if hook else []), 0.0
    _seen = set()
    for sg in rest:
        _dk = (sg["start"], sg["end"], sg["text"][:80])
        if _dk in _seen:
            log.append("ထပ်နေတဲ့ segment တစ်ခု ဖြုတ်ထားပါတယ်။")
            continue
        _seen.add(_dk)
        if sg["start"] < cursor:  # overlap: clamp head, drop if eaten
            sg = {**sg, "start": round(cursor, 3)}
            if sg["end"] - sg["start"] < 3:
                log.append("Overlap segment တစ်ခု ဖြုတ်ထားပါတယ်။")
                continue
        out.append(sg)
        cursor = sg["end"]
    if len(out) < 3:
        raise RuntimeError(("AI Script Recap" if script else "Long Recap") + " segment အနည်းဆုံး ၃ ခု လိုပါတယ် — JSON ပြန်စစ်ပါ။")
    for i, sg in enumerate(out, 1):
        sg["id"] = i
    # v0900 act/payoff AUTO-FILL: Gemini routinely omits "act" on half
    # the segments (user screenshot: 14/28 missing, no payoff label)
    # while the story itself is complete. Labels are inferable from
    # position/time — never reject a good JSON over a missing label.
    # Ending is judged by WHERE the last segment ends, not by labels.
    last_end = out[-1]["end"]
    ending_ok = bool(total <= 0 or last_end >= total * 0.85)
    if script:
        for sg in out:
            sg["act"] = "story"
    out[0]["act"] = "story" if script else "hook"
    for i, sg in enumerate(out):
        if i == 0:
            continue
        if script:
            sg["act"] = "story"
        elif ending_ok and i >= len(out) - 3:
            sg["act"] = "payoff"
        elif sg["act"] not in ("setup", "turning"):
            sg["act"] = "setup" if (total and sg["start"] < total * 0.45) else "turning"
    est = sum(len(sg["text"]) for sg in out) / 17.0
    aim, aim_lo, aim_hi = _long_aim(total)
    warnings: list[str] = []
    if not ending_ok:
        warnings.append(
            f"⚠️ ဇာတ်သိမ်း မပါသေးဘူး — နောက်ဆုံး အကွက်က "
            f"{last_end:.0f}s မှာပဲ ရပ်နေပြီး Video က {total:.0f}s ရှိပါတယ်။ "
            "Gemini ကို climax + ဇာတ်သိမ်း (payoff) ပါအောင် ပြန်တောင်းပါ။")
    if len(out) < 10:
        warnings.append(f"⚠️ Long Recap အကွက် {len(out)} ခုပဲ ရှိပါတယ် — ဇာတ်ကြောင်း ပြည့်မပြည့် စစ်ပါ။")
    too_condensed = bool(total >= 600 and est < (total * 0.55 if script else aim_lo))
    if too_condensed:
        warnings.append(f"⚠️ အသံခန့်မှန်း {est:.0f}s ပဲ ရှိပြီး တိုနိုင်ပါတယ် — "
                        f"အနည်းဆုံး {(total*0.70 if script else aim_lo):.0f}s၊ ရည်မှန်း ~{(total*0.88 if script else aim):.0f}s ဖြစ်ရမယ်။ "
                        "🔧 Fix နဲ့ Gemini ကို ဇာတ်ကွက် ချဲ့ခိုင်းပါ။")
    elif total >= 600 and est > aim * 1.45:
        warnings.append(f"⚠️ Recap ရှည်လွန်းပါတယ် — အသံခန့်မှန်း {est:.0f}s၊ "
                        f"~{aim:.0f}s ဝန်းကျင် ချုံ့ပါ။")
    payoff_segs = [sg for sg in out if sg["act"] == "payoff"]
    payoff_chars = sum(len(sg["text"]) for sg in payoff_segs)
    total_chars = sum(len(sg["text"]) for sg in out)
    if ending_ok and total_chars and payoff_chars < total_chars * 0.08:
        warnings.append("⚠️ Payoff အလောတကြီး ဖြစ်နေပါတယ် — အဆုံးသတ်ကို "
                        "ဖြည်းဖြည်း ပြောပါ။")
    # Sync risk only when extreme (v0900): a recap scene is normally
    # longer than its narration and the video retimes to the voice;
    # the old 0.55 floor flagged ALL 28 of the user's segments.
    risky = sum(1 for sg in out
                if not 0.18 <= (len(sg["text"]) / 17.0)
                / max(1.0, sg["end"] - sg["start"]) <= 2.8)
    if risky > len(out) // 2:
        warnings.append(f"⚠️ အကွက် {risky} ခုမှာ အသံနဲ့ Video အကွက် "
                        "ကြာချိန် အရမ်းကွာနေလို့ Sync လွဲနိုင်ပါတယ်။")
    warning = "\n".join(warnings)
    log.extend(warnings)
    log.append(f"{'📝 AI Script Recap: Video ကြည့်ရေးဇာတ်ကြောင်း' if script else '🎬 Long Recap: Hook→Setup→Turning→Payoff'} အကွက် {len(out)} ခု "
               f"(အသံခန့်မှန်း {est:.0f} စက္ကန့်၊ ကြာချိန် အလိုအလျောက်၊ "
               f"ဇာတ်သိမ်း {'ပါ' if ending_ok else 'စစ်ရန်'})။")
    return {"title": title, "caption": caption, "hashtags": hashtags,
            "segments": out, "log": log, "warning": warning,
            "ending_included": ending_ok,
            "too_condensed": too_condensed,
            "payoff_segments": len(payoff_segs),
            "est_narration_sec": round(est, 1)}



_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF]\uFE0F?")
_DEFAULT_TAGS = ["#ဇာတ်လမ်း", "#မြန်မာဇာတ်လမ်း", "#ဒရာမာ",
                 "#အချစ်ဇာတ်လမ်း", "#စိတ်ဝင်စားစရာ"]


def _clean_post_details(data: dict, log: list[str]) -> tuple[str, str, list]:
    title = _EMOJI_RE.sub("", str(data.get("title") or "")).replace("#", "")
    title = " ".join(title.split()).strip()
    if len(title) > 30:
        title = title[:30].rstrip()
        log.append("Title ကို စာလုံး ၃၀ အထိ ဖြတ်ထားပါတယ်။")
    if not title:
        title = "ဇာတ်လမ်း Recap"
    caption_raw = " ".join(str(data.get("caption") or "").split())
    emojis = _EMOJI_RE.findall(caption_raw)
    caption = _EMOJI_RE.sub("", caption_raw).strip(" .။")
    caption = f"{caption} {emojis[0] if emojis else '😱'}"
    if len(emojis) != 1:
        log.append("Caption emoji ကို ၁ ခုထဲ ဖြစ်အောင် ပြင်ထားပါတယ်။")
    tags: list[str] = []
    for t in data.get("hashtags") or []:
        tag = "#" + str(t).strip().lstrip("#").replace(" ", "")
        if tag.lower() == "#fyp" or tag == "#" or tag in tags:
            continue
        tags.append(tag)
    if len(tags) != 5:
        log.append(f"Hashtag {len(tags)} ခုပဲ ရလို့ ၅ ခု ပြည့်အောင် ပြင်ထားပါတယ်။")
    for t in _DEFAULT_TAGS:
        if len(tags) >= 5:
            break
        if t not in tags:
            tags.append(t)
    return title, caption, tags[:5]


class _CountMismatch(Exception):
    def __init__(self, got: int, want: int):
        self.got, self.want = got, want


def parse_translation(content: str, lines: list[dict],
                      mode: str = "pro", total: float = 0.0,
                      target_sec: int = 360) -> dict:
    if normalize_mode(mode) in ("long", "aiscript"):
        return parse_long_recap(content, total or max(
            (float(l["end"]) for l in lines), default=0.0), target_sec,
            lines=lines, script=normalize_mode(mode) == "aiscript")
    data = extract_json(content)
    translations = data.get("translations")
    if not isinstance(translations, list):
        raise _CountMismatch(0, len(lines))
    if len(translations) != len(lines):
        raise _CountMismatch(len(translations), len(lines))
    log: list[str] = []
    title, caption, hashtags = _clean_post_details(data, log)
    segments = []
    for line, text in zip(lines, translations):
        text = str(text).strip()
        if not text:
            log.append(f"ID {line['id']} ဘာသာပြန် အလွတ်ဖြစ်လို့ "
                       "အဲ့အပိုင်းကို မြန်ကျော်အဖြစ် ထားပါတယ်။")
            continue
        segments.append({"start": line["start"], "end": line["end"],
                         "text": text, "id": line["id"]})
    if not segments:
        raise RuntimeError("ဘာသာပြန် စာသား မရပါ — ထပ်ကြိုးစားကြည့်ပါ။")
    return {"title": title, "caption": caption, "hashtags": hashtags,
            "segments": segments, "log": log}


def _repair_json_text(content: str) -> str:
    """v1200 mirror of phone ysRepairJsonText: smart quotes, raw
    newlines in strings, unescaped inner quotes, trailing/missing
    commas — Gemini Burmese JSON breaks strict parsers routinely."""
    s = (content or "").lstrip("\ufeff").strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    a, b = s.find("{"), s.rfind("}")
    if a > 0 or (0 <= b < len(s) - 1):
        s = s[max(a, 0): b + 1 if b >= 0 else len(s)]
    out, in_str, quote, i = [], False, '"', 0
    while i < len(s):
        c = s[i]
        if in_str:
            if c == "\\":
                out.append(c + (s[i + 1] if i + 1 < len(s) else ""))
                i += 2
                continue
            if c == quote or (quote == '"' and c in "”„“") or \
                    (quote == "'" and c in "’‘"):
                j = i + 1
                while j < len(s) and s[j].isspace():
                    j += 1
                nx = s[j] if j < len(s) else ""
                if not nx or nx in ",}]:": 
                    out.append('"'); in_str = False
                elif nx in '"“':
                    out.append('",'); in_str = False
                else:
                    out.append('\\"')
                i += 1
                continue
            if c in "\n\r":
                out.append("\\n")
            elif c == "\t":
                out.append("\\t")
            elif c == '"' and quote != '"':
                out.append('\\"')
            else:
                out.append(c)
            i += 1
            continue
        if c in '"“”' or c in "'‘’":
            if c in "'‘’" and not re.search(r"[[{,:]\s*$", "".join(out)):
                out.append(c); i += 1; continue
            quote = "'" if c in "'‘’" else '"'
            out.append('"'); in_str = True; i += 1; continue
        out.append(c); i += 1
    if in_str:
        out.append('"')
    r = "".join(out)
    r = re.sub(r",\s*([}\]])", r"\1", r)
    r = re.sub(r"}\s*{", "},{", r)
    return r


def extract_json(content: str) -> dict:
    content = (content or "").strip()
    content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.M).strip()
    for candidate in (content, _repair_json_text(content)):
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, ValueError):
            continue
    # Last resort: pull strings from the translations array.
    m = re.search(r'translations["”]?\s*:\s*\[', content)
    if m:
        rest = content[m.end():]
        end = re.search(r"\]\s*[,}]", rest)
        if end:
            rest = rest[:end.start()]
        items = [x.replace("\\n", " ").strip() for x in
                 re.findall(r'["“]([\s\S]*?)["”]\s*(?:,|$)', rest)]
        items = [x for x in items if x]
        if items:
            return {"translations": items}
    raise RuntimeError("Narration အဖြေ ဖတ်လို့ မရပါ — 🔧 Fix နဲ့ Gemini ကို ပြင်စာ ပို့ပါ။")


def _narration_openrouter(prompt: str, api_key: str, model: str) -> str:
    try:
        resp = httpx.post(OPENROUTER_URL,
                          headers={"Authorization": f"Bearer {api_key}"},
                          json={"model": model, "messages": [
                              {"role": "user", "content": prompt}]},
                          timeout=300)
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        raise RuntimeError(f"OpenRouter ဆက်သွယ်လို့ မရပါ: {e}")
    if resp.status_code == 429:
        raise RuntimeError(
            "OpenRouter တစ်နေ့စာ free limit (အကြိမ် ၅၀) ကုန်သွားပါပြီ — "
            "မြန်မာအချိန် မနက် ၆:၃၀ နောက်ပိုင်း ထပ်ကြိုးစားပါ၊ "
            "ဒါမှမဟုတ် Gemini Key ပြောင်းသုံးပါ။")
    if resp.status_code in (401, 403):
        raise RuntimeError("OpenRouter Key မှားနေပါတယ် — Key ကို ပြန်စစ်ပြီး ကူးထည့်ပါ။")
    if resp.status_code != 200:
        raise RuntimeError(f"OpenRouter error {resp.status_code} — Key မှန်မမှန် / "
                           "တစ်နေ့စာ free limit ကုန်မကုန် စစ်ပါ။")
    try:
        return resp.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, ValueError):
        raise RuntimeError("OpenRouter အဖြေ ဖတ်လို့ မရပါ — ထပ်ကြိုးစားကြည့်ပါ။")


def _narration_gemini(prompt: str, api_key: str, model: str, images: list[str] | None = None) -> str:
    # Key in x-goog-api-key header only, never in the URL query string.
    try:
        resp = httpx.post(
            GEMINI_URL.format(model=model),
            headers={"x-goog-api-key": api_key,
                     "Content-Type": "application/json"},
            json={"contents": [{"parts": [{"text": prompt}] + [
                      {"inline_data": {"mime_type": "image/jpeg",
                                       "data": im}} for im in (images or [])]}],
                  "generationConfig": {"temperature": 0.7,
                                       "responseMimeType":
                                           "application/json"}},
            timeout=300)
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        raise RuntimeError(f"Gemini ဆက်သွယ်လို့ မရပါ: {e}")
    if resp.status_code == 429:
        raise RuntimeError(
            "Gemini free limit ကုန်သွားပါပြီ (တစ်မိနစ်/တစ်နေ့စာ ကန့်သတ်ချက်) — "
            "ခဏစောင့်ပြီး ထပ်ကြိုးစားပါ၊ ဒါမှမဟုတ် OpenRouter Key ပြောင်းသုံးပါ။")
    if resp.status_code in (400, 401, 403):
        raise RuntimeError("Gemini Key မှားနေပါတယ် — aistudio.google.com မှာ "
                           "Key ကို ပြန်စစ်ပြီး ကူးထည့်ပါ။")
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini error {resp.status_code} — Key မှန်မမှန် / "
                           "free limit ကုန်မကုန် စစ်ပါ။")
    try:
        parts = resp.json()["candidates"][0]["content"]["parts"]
        return "".join(str(p.get("text", "")) for p in parts)
    except (KeyError, IndexError, TypeError, ValueError):
        raise RuntimeError("Gemini အဖြေ ဖတ်လို့ မရပါ — ထပ်ကြိုးစားကြည့်ပါ။")



def _contact_sheets(video: Path, work: Path, total: float) -> list[str]:
    """AI Script server fallback: timestamped contact sheets via ffmpeg.
    10-min video -> 60 tiles @10s -> 5 sheets (3x4). Free/local only."""
    import base64
    interval = 10 if total <= 900 else 20 if total <= 3600 else 30
    outdir = work / "sheets"; outdir.mkdir(exist_ok=True)
    vf = (f"fps=1/{interval},scale=320:-2,"
          "drawtext=text='%{eif\\:t\\:d}s':x=8:y=8:fontsize=28:"
          "fontcolor=yellow:box=1:boxcolor=black@0.75:boxborderw=6,"
          "tile=3x4:margin=4:padding=4")
    r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
             "-threads", "1", "-i", str(video), "-vf", vf,
             "-frames:v", "12", "-q:v", "5",
             str(outdir / "sheet-%02d.jpg")], timeout=600)
    sheets = sorted(outdir.glob("sheet-*.jpg"))
    if r.returncode != 0 or not sheets:
        raise RuntimeError("AI Script Frame sheet ထုတ်လို့ မရပါ — "
                           "Video codec စစ်ပြီး ပြန်စပါ။")
    return [base64.b64encode(p.read_bytes()).decode() for p in sheets[:12]]


def make_narration(transcript: list[dict], api_key: str, model: str,
                   provider: str = "gemini", total: float = 0.0,
                   mode: str = "pro", target_sec: int = 360, source_language: str = "auto", output_language: str = "my", images: list[str] | None = None) -> dict:
    provider = (provider or "gemini").strip().lower()
    if provider not in PROVIDERS:
        raise RuntimeError("Provider မှားနေပါတယ် — Gemini ဒါမှမဟုတ် OpenRouter ရွေးပါ။")
    name = "Gemini" if provider == "gemini" else "OpenRouter"
    if not api_key.strip():
        raise RuntimeError(
            f"{name} API Key မထည့်ရသေးပါ။ အပေါ်က Key နေရာမှာ ကိုယ့် Key ကို "
            "ကူးထည့်ပြီး ထပ်ကြိုးစားပါ။ (Key က ဒီ Browser ထဲမှာပဲ သိမ်းတယ်၊ "
            "Server ပေါ် မသိမ်းဘူး)")
    lines = merge_transcript_lines(transcript)
    if not lines:
        raise RuntimeError("Transcript စာကြောင်း မရှိပါ။")
    prompt = (build_long_prompt(lines, total, target_sec, source_language, output_language)
              if normalize_mode(mode) == "long"
              else build_translation_prompt(lines, mode, source_language, output_language))
    model = (model or "").strip() or PROVIDERS[provider]

    def call(p: str) -> str:
        return (_narration_gemini(p, api_key.strip(), model, images)
                if provider == "gemini"
                else _narration_openrouter(p, api_key.strip(), model))

    try:
        result = parse_translation(call(prompt), lines, mode, total,
                                   target_sec)
        if normalize_mode(mode) == "long":
            # v0300 (2026-12-30): missing ending OR too condensed
            # (<25% of source; user 24min -> 4:07 output) -> auto-
            # correct up to twice with exact numbers, never ship it.
            tot = total or max((float(l["end"]) for l in lines),
                               default=0.0)
            for _attempt in range(2):
                if (result.get("ending_included")
                        and not result.get("too_condensed")):
                    break
                last_end = (result["segments"][-1]["end"]
                            if result.get("segments") else 0)
                est = float(result.get("est_narration_sec") or 0)
                problems = []
                if not result.get("ending_included"):
                    problems.append(
                        f"its last segment ends at {last_end:.0f}s but "
                        f"the video is {tot:.0f} SECONDS long, so the "
                        "climax and ending are missing — you stopped "
                        "reading early; read to the FINAL transcript "
                        "blocks, cover all four quarters, LAST segment "
                        'act "payoff" anchored to the final IDs with '
                        f"end at least {int(tot * 0.92)} seconds")
                if result.get("too_condensed"):
                    problems.append(
                        f"narration is only about {est:.0f}s "
                        f"({est * 17:.0f} characters) for a {tot:.0f}s "
                        f"video — under the HARD MINIMUM "
                        f"{_long_aim(tot)[1]:.0f}s / {_long_aim(tot)[1] * 17} "
                        f"characters. EXPAND to about {_long_aim(tot)[0]:.0f}s / "
                        f"{_long_aim(tot)[0] * 17} characters: add "
                        "the missing story beats, retold dialogue, "
                        "emotion and cause-effect bridges, most "
                        "segments 180-380 characters, at least 3 "
                        "payoff segments (climax / why the decision / "
                        "final result) totalling 15%+ of narration, "
                        "hook opening inside the turning-point scene + "
                        "one natural viewer question (scene-first, no "
                        "forced formula), no "
                        "filler padding")
                correction = (prompt + "\n\nCORRECTION: your previous "
                              "reply is REJECTED — " + "; ".join(problems)
                              + ". Split every segment over 60s. All "
                              "start/end are SECONDS, never minutes. "
                              "COUNT total narration characters before "
                              "answering. Return STRICTLY the complete "
                              "corrected JSON only. No other text.")
                result = parse_translation(call(correction), lines,
                                           mode, total, target_sec)
                result.setdefault("log", []).append(
                    "Long Recap စစ်ဆေးမှုမအောင်လို့ Gemini ကို "
                    "အလိုအလျောက် ပြင်စာ ပို့ထားပါတယ်။")
            # v1200: proceed with warnings, never hard-block.
        return result
    except _CountMismatch as first:
        correction = (prompt + f"\n\nCORRECTION: your previous reply had "
                      f"{first.got} translations but there are exactly "
                      f"{first.want} input IDs. Return STRICTLY the JSON "
                      f"with exactly {first.want} translation strings, "
                      f"one per ID in order. No other text.")
        try:
            result = parse_translation(call(correction), lines, mode, total, target_sec)
            result["log"].append(
                f"ဘာသာပြန် အရေအတွက် {first.got}/{first.want} လွဲလို့ "
                "တစ်ခါ ပြန်တောင်းပြီး မှန်သွားပါတယ်။")
            return result
        except _CountMismatch as second:
            raise RuntimeError(
                f"{name} ဘာသာပြန် အရေအတွက် မကိုက်ပါ "
                f"({second.got}/{second.want} ကြောင်း) — "
                "ထပ်ကြိုးစားကြည့်ပါ၊ ဒါမှမဟုတ် Video ကို အပိုင်းတို ခွဲတင်ပါ。")


# ------------------------------------------------------------------- voice

def clarity_chain(clarity: str) -> str:
    """EQ/enhancement chain; final loudnorm -14 LUFS applied at concat."""
    if clarity == "clearest":
        return ("highpass=f=90,equalizer=f=2500:t=q:w=1:g=4,"
                "equalizer=f=6000:t=q:w=1:g=2,equalizer=f=7500:t=q:w=2:g=-3")
    if clarity == "clear":
        return "highpass=f=80,equalizer=f=3000:t=q:w=1:g=3"
    return "highpass=f=60"


# ------------------------------------------------------- Clone Server
# OmniVoice (k2-fsa) free public Gradio server — same protocol as the
# user's Voice Clone Studio: POST /gradio_api/upload (sample) ->
# POST /gradio_api/call/_clone_fn {data:[text,"Burmese",fileData,refText,
# "",32,2.0,true,speed,null,true,true]} -> GET .../call/_clone_fn/{id}
# SSE event: complete -> [{url}] audio. refText "" = server auto (the
# 40 samples have no verified transcript; never invent one).
_clone_upload_cache: dict[str, tuple[float, dict]] = {}
_clone_cache_lock = threading.Lock()


def clone_wanted(opts: dict) -> bool:
    # v0700: sample voices are clone-only, whatever old settings say.
    return opts.get("voice") in VOICE_VARIANTS


def _clone_sample_path(voice: str) -> Path:
    return BASE / "static" / "voices" / f"{voice}.mp3"


def _clone_upload(voice: str) -> dict:
    now = time.time()
    with _clone_cache_lock:
        hit = _clone_upload_cache.get(voice)
        if hit and now - hit[0] < 1800:
            return hit[1]
    sample = _clone_sample_path(voice)
    if not sample.exists() or sample.stat().st_size < 1000:
        raise RuntimeError(f"Clone နမူနာ {voice}.mp3 မတွေ့ပါ")
    with open(sample, "rb") as fh:
        r = httpx.post(f"{CLONE_BASE}/gradio_api/upload",
                       files={"files": (sample.name, fh, "audio/mpeg")},
                       timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Clone Server နမူနာ လက်မခံပါ (HTTP {r.status_code})")
    paths = r.json()
    if not paths or not paths[0]:
        raise RuntimeError("Clone Server နမူနာ လက်မခံပါ")
    fd = {"path": paths[0], "orig_name": sample.name,
          "mime_type": "audio/mpeg", "meta": {"_type": "gradio.FileData"}}
    with _clone_cache_lock:
        _clone_upload_cache[voice] = (now, fd)
    return fd


CLONE_MIRRORS = [CLONE_BASE,
                 "https://harmonyshoes-omnivoice.hf.space",
                 "https://archivartaunik-omnivoice.hf.space",
                 "https://d3vshoaib-omnivoice.hf.space"]
SEEDVC_BASE = "https://plachta-seed-vc.hf.space"


def _hf_headers(opts):
    tok = (opts.get("hf_token") or "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _gradio_upload(base, path, name, mime, opts):
    # v0300: reference sample uploaded once per mirror+voice, reused
    _ck = f"{base}|{name}"
    with _clone_cache_lock:
        _hit = _clone_upload_cache.get(_ck)
        if _hit and time.time() - _hit[0] < 1800:
            return _hit[1]
    with open(path, "rb") as fh:
        r = httpx.post(f"{base}/gradio_api/upload", headers=_hf_headers(opts),
                       files={"files": (name, fh, mime)}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"upload HTTP {r.status_code}")
    _fd = {"path": r.json()[0], "orig_name": name, "mime_type": mime,
            "meta": {"_type": "gradio.FileData"}}
    with _clone_cache_lock:
        _clone_upload_cache[_ck] = (time.time(), _fd)
    return _fd


def _gradio_call(base, api, data, opts, timeout=300):
    r = httpx.post(f"{base}/gradio_api/call/{api}", headers=_hf_headers(opts),
                   json={"data": data}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"call HTTP {r.status_code}")
    eid = (r.json() or {}).get("event_id")
    if not eid:
        raise RuntimeError("event_id မရပါ")
    payload, event = None, ""
    with httpx.stream("GET", f"{base}/gradio_api/call/{api}/{eid}",
                      headers=_hf_headers(opts),
                      timeout=httpx.Timeout(timeout, connect=30)) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"result HTTP {resp.status_code}")
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                body = line[5:].strip()
                if event == "error":
                    # ZeroGPU quota message is the common cause (tested
                    # 2026-12-27: unauthenticated quota exceeded).
                    raise RuntimeError(
                        "ZeroGPU quota ကုန်နေတယ် — Settings မှာ HF Token "
                        "ထည့်ပါ (အခမဲ့ account ရတယ်)" if "ZeroGPU" in body
                        else "Clone Server အမှား ပြန်ပို့တယ်")
                if event == "complete":
                    payload = json.loads(body or "null")
                    break
    if not payload:
        raise RuntimeError("အသံဖိုင် ပြန်မပို့ပါ")
    return payload


def _download_audio(base, item, out, opts):
    url = item.get("url") or item.get("path") if isinstance(item, dict) else None
    if not url:
        raise RuntimeError("အသံ URL မရပါ")
    if url.startswith("/"):
        url = base + url
    elif not url.startswith("http"):
        url = f"{base}/gradio_api/file={url}"
    with httpx.stream("GET", url, headers=_hf_headers(opts), timeout=120) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"download HTTP {resp.status_code}")
        with open(out, "wb") as fh:
            for chunk in resp.iter_bytes(65536):
                fh.write(chunk)
    if not out.exists() or out.stat().st_size < 500:
        raise RuntimeError("Clone အသံ ဗလာဖြစ်နေတယ်")


_clone_warm: dict[str, bool] = {}


def _clone_sample_hash(voice: str) -> str:
    return hashlib.sha1(_clone_sample_path(voice).read_bytes()).hexdigest()[:12]


def _clone_warmup(opts) -> bool:
    """v0300: send reference sample ONCE to own Colab server; it caches
    the voice-clone prompt, later chunks omit the sample file."""
    base = opts.get("clone_server_url") or ""
    if not base:
        return False
    key = f"{base}|{opts['voice']}"
    if _clone_warm.get(key):
        return True
    sample = _clone_sample_path(opts["voice"])
    try:
        with open(sample, "rb") as fh:
            r = httpx.post(f"{base}/warmup",
                           data={"voice": opts["voice"],
                                 "sample_hash": _clone_sample_hash(opts["voice"])},
                           files={"sample": (sample.name, fh, "audio/mpeg")},
                           timeout=httpx.Timeout(180, connect=30))
        ok = r.status_code == 200
    except Exception:
        ok = False  # old notebook: fall back to sending sample per chunk
    _clone_warm[key] = ok
    return ok


def _clone_custom(text, opts, out):
    """Own Colab clone server: POST {url}/clone {text,voice,speed} +
    sample file (omitted after warmup) -> audio bytes. Any voice01-40."""
    base = opts["clone_server_url"]
    sample = _clone_sample_path(opts["voice"])
    data = {"text": text, "voice": opts["voice"],
            "speed": str(opts.get("speed") or 1.0),
            "sample_hash": _clone_sample_hash(opts["voice"])}
    if _clone_warm.get(f"{base}|{opts['voice']}"):
        r = httpx.post(f"{base}/clone", data=data,
                       timeout=httpx.Timeout(600, connect=30))
        if r.status_code == 200 and len(r.content) >= 500:
            out.write_bytes(r.content); return
        _clone_warm[f"{base}|{opts['voice']}"] = False  # re-send sample below
    with open(sample, "rb") as fh:
        r = httpx.post(f"{base}/clone", data=data,
                       files={"sample": (sample.name, fh, "audio/mpeg")},
                       timeout=httpx.Timeout(600, connect=30))
    if r.status_code != 200 or len(r.content) < 500:
        raise RuntimeError(f"ကိုယ်ပိုင် Clone Server မရပါ (HTTP {r.status_code})")
    out.write_bytes(r.content)


def _clone_omnivoice(text, opts, out):
    sample = _clone_sample_path(opts["voice"])
    errors = []
    for base in CLONE_MIRRORS:
        try:
            fd = _gradio_upload(base, sample, sample.name, "audio/mpeg", opts)
            data = [text, "Burmese", fd, "", "", 32, 2.0, True,
                    float(opts.get("speed") or 1.0), None, True, True]
            payload = _gradio_call(base, "_clone_fn", data, opts)
            _download_audio(base, payload[0], out, opts)
            return
        except Exception as e:
            errors.append(f"{base.split('//')[1].split('.')[0]}: {e}")
    raise RuntimeError("OmniVoice မရပါ — " + " | ".join(errors))


REPLICAVOX_BASE = "https://api.replicavox.com/v1"
REPLICAVOX_SETUP_MSG = (
    "❌ Clone No.10 ပုံသေ မချိတ်ရသေးပါ — ⚙️ Settings > Clone No.10 မှာ "
    "Replicavox Free API Key ထည့်ပြီး 'Clone No.10 ဖန်တီးမည်' နှိပ်ပါ။ "
    "Thiha/Nilar နဲ့ အစားမထိုးပါ။")

def _replicavox_key_clean(key) -> str:
    """Settings paste may carry quotes / 'Bearer ' / line breaks (401 cause):
    keep only the sk_... token itself."""
    k = str(key or "").strip().strip('"').strip("'").strip()
    if k.lower().startswith("bearer "):
        k = k[7:].strip()
    m = re.search(r"sk_[A-Za-z0-9_-]+", k)
    return m.group(0) if m else re.sub(r"\s+", "", k)

def _replicavox_headers(opts):
    return {"Authorization": f"Bearer {_replicavox_key_clean(opts.get('replicavox_key',''))}"}

def _clone_replicavox(text, opts, out):
    """Permanent fixed Clone No.10 via Replicavox Free (15,000 chars/month,
    no card; clone id fixed in browser settings). Strict: errors raise."""
    if not opts.get("replicavox_key") or not opts.get("replicavox_clone_id"):
        raise RuntimeError(REPLICAVOX_SETUP_MSG)
    r = httpx.post(f"{REPLICAVOX_BASE}/audio/speech",
                   headers=_replicavox_headers(opts),
                   json={"model": "replicavox-signature-v1",
                         "voice": opts["replicavox_clone_id"],
                         "input": text[:5000], "language": "my",
                         "response_format": "mp3",
                         "speed": float(opts.get("speed") or 1.0)},
                   timeout=httpx.Timeout(180, connect=30))
    if r.status_code != 200 or len(r.content) < 500:
        detail = ""
        try:
            detail = str((r.json() or {}).get("error") or "")[:160]
        except Exception:
            pass
        if r.status_code == 403 and "paywall_private_voice" in (detail + r.text[:300]):
            raise RuntimeError("❌ Clone No.10 က Private ဖြစ်နေတယ် — Replicavox Dashboard မှာ Clone ကို Public ပြောင်းပါ (Free plan API အတွက် လိုတယ်)။ Thiha အစားမထိုးပါ။")
        if r.status_code == 429:
            raise RuntimeError("❌ Replicavox Free လစဉ် စာလုံး 15,000 ကုန်သွားပြီ — နောက်လမှ ပြန်ရမယ်။ Thiha အစားမထိုးပါ။")
        raise RuntimeError(f"Replicavox Clone No.10 မရပါ (HTTP {r.status_code}) {detail}")
    out.write_bytes(r.content)

def replicavox_setup(key: str, consent: bool) -> dict:
    """Link the existing Clone No.10 (Settings only); create only if none.
    Consent is required to CREATE, not to link an existing clone."""
    key = _replicavox_key_clean(key)
    if not key:
        raise RuntimeError("⚙️ Settings > Clone No.10 မှာ Replicavox API Key ထည့်ပါ။")
    headers = {"Authorization": f"Bearer {key}"}
    # Reuse existing No.10 clone (free plan allows only 1 clone).
    try:
        r = httpx.get(f"{REPLICAVOX_BASE}/audio/clones", headers=headers, timeout=60)
    except Exception as e:
        raise RuntimeError(f"Replicavox ဆက်သွယ်လို့ မရပါ — အင်တာနက် စစ်ပြီး ထပ်နှိပ်ပါ။ ({e})")
    if r.status_code in (401, 403):
        raise RuntimeError("❌ Replicavox Key မမှန်ပါ (401) — Key ကို အပြည့်အစုံ ကူးထည့်ထားလား စစ်ပါ။ "
                           "မရရင် replicavox.com Dashboard > API မှာ Key အသစ် ဖန်တီးပြီး "
                           "⚙️ Settings > Clone No.10 မှာပဲ အသစ် Paste လုပ်ပါ။ Clone အဟောင်း မပျက်ပါ။")
    if r.status_code == 200:
        data = r.json() or {}
        items = []
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            for kk in ("data", "clones", "voices", "items"):
                v = data.get(kk)
                if isinstance(v, list):
                    items = v; break
                if isinstance(v, dict):
                    for kk2 in ("data", "clones", "voices", "items"):
                        if isinstance(v.get(kk2), list):
                            items = v[kk2]; break
                    if items:
                        break
        def _cid(it):
            return it.get("id") or it.get("clone_id") or it.get("voice_id") if isinstance(it, dict) else None
        for it in items:
            if isinstance(it, dict) and it.get("name") == "Y&S Clone No.10" and _cid(it):
                return {"ok": True, "clone_id": _cid(it),
                        "message": "✅ Clone No.10 ပုံသေ ချိတ်ပြီးပြီ — Dashboard မှာ Public ဖြစ်ဖို့ စစ်ပါ။"}
        for it in items:
            if _cid(it):
                return {"ok": True, "clone_id": _cid(it),
                        "message": "✅ ရှိပြီးသား Clone ကို Clone No.10 အဖြစ် ချိတ်လိုက်ပြီ — Dashboard မှာ Public စစ်ပါ။"}
    if not consent:
        raise RuntimeError("Clone အသစ် ဖန်တီးဖို့ အသံပိုင်ရှင် ခွင့်ပြုချက် အမှန်ခြစ် နှိပ်ပါ။ (ရှိပြီးသား Clone ချိတ်ဖို့ မလိုပါ)")
    sample = _clone_sample_path("voice10")
    if not sample.exists():
        raise RuntimeError("Clone No.10 နမူနာ မတွေ့ပါ။")
    with open(sample, "rb") as fh:
        r = httpx.post(f"{REPLICAVOX_BASE}/audio/clones", headers=headers,
                       data={"name": "Y&S Clone No.10", "language": "my",
                             "description": "Y&S Recap fixed Clone No.10"},
                       files={"file": (sample.name, fh, "audio/mpeg")},
                       timeout=httpx.Timeout(180, connect=30))
    if r.status_code in (401, 403):
        raise RuntimeError("❌ Replicavox Key မမှန်ပါ (401) — Dashboard > API မှာ Key အသစ် ဖန်တီးပြီး ⚙️ Settings > Clone No.10 မှာပဲ Paste လုပ်ပါ။")
    if r.status_code not in (200, 201):
        raise RuntimeError(f"Clone No.10 ဖန်တီးလို့ မရပါ (HTTP {r.status_code}) — Key စစ်ပါ၊ Free clone ၁ ခု ပြည့်နေရင် Dashboard မှာ အဟောင်း ဖျက်ပါ။")
    data = r.json() or {}
    cid = data.get("id") or data.get("clone_id") or (data.get("data") or {}).get("id")
    if not cid:
        raise RuntimeError("Clone ID ပြန်မရပါ — Dashboard မှာ စစ်ပါ။")
    return {"ok": True, "clone_id": cid,
            "message": "✅ Clone No.10 ဖန်တီးပြီးပြီ — Replicavox Dashboard မှာ Public ပြောင်းပါ၊ ပြီးရင် ပုံသေ သုံးလို့ရပြီ။"}

def _clone_once(text: str, opts: dict, out: Path) -> None:
    """Clone routes ONLY, retried: own Colab URL -> OmniVoice mirrors.
    v0700: no Thiha/Nilar/gTTS/Seed-VC substitution for voice01-40."""
    errors = []
    if opts.get("replicavox_key"):
        # Permanent route first; strict, no Thiha/Nilar substitution.
        _clone_replicavox(text, opts, out); return
    for attempt in range(1, CLONE_ATTEMPTS + 1):
        if opts.get("clone_server_url"):
            try:
                _clone_custom(text, opts, out); return
            except Exception as e:
                errors.append(f"Colab ကြိုးစားမှု {attempt}: {e}")
                # A dead Colab URL will not revive by hammering mirrors
                # for minutes; preflight normally catches it up front.
                if attempt == CLONE_ATTEMPTS:
                    break
                time.sleep(2 * attempt)
                continue
        try:
            _clone_omnivoice(text, opts, out); return
        except Exception as e:
            errors.append(f"OmniVoice ကြိုးစားမှု {attempt}: {e}")
            if attempt < CLONE_ATTEMPTS:
                time.sleep(2 * attempt)
    raise RuntimeError(
        "❌ Clone အသံ ထုတ်လို့ မရပါ — Thiha/Nilar နဲ့ အစားမထိုးပါ။ "
        "Colab Clone Server notebook ကို ပြန် Run ပြီး URL အသစ်ကို "
        "Settings မှာ ပြန်ထည့်ပါ၊ ပြီးမှ ပြန်စပါ။ (" + " | ".join(errors[-3:]) + ")")


_clone_preflight_cache: dict[str, float] = {}
_clone_preflight_lock = threading.Lock()
CLONE_RECONNECT_MSG = (
    "❌ Clone No.10 မချိတ်ရသေးပါ — Render မစပါ။ "
    "⚙️ Settings > Clone No.10 မှာ Replicavox Free Key ထည့်ပြီး "
    "'Clone No.10 ဖန်တီးမည်' နှိပ်ပါ (ပုံသေ)။ "
    "Thiha/Nilar နဲ့ အစားမထိုးပါ။")


def clone_preflight(opts: dict) -> dict:
    """v0700: BEFORE any render/upload work for voice01-40, verify the
    clone route is alive (health + warmup/reference cache + 1 short real
    clone test). Fail clearly with reconnect steps; never start then
    fail mid-render, never substitute Thiha/Nilar."""
    if not clone_wanted(opts) or opts.get("mode") == "subtitle":
        return {"ok": True, "skipped": True,
                "message": "Clone preflight မလိုပါ။"}
    base = (opts.get("clone_server_url") or "").strip().rstrip("/")
    if opts.get("replicavox_key") and not opts.get("replicavox_clone_id"):
        raise RuntimeError(REPLICAVOX_SETUP_MSG)
    if not base and not (opts.get("hf_token") or "").strip() and not opts.get("replicavox_key"):
        raise RuntimeError(CLONE_RECONNECT_MSG)
    if base:
        try:
            r = httpx.get(f"{base}/health", timeout=20)
            alive = r.status_code == 200
        except Exception:
            alive = False
        if not alive:
            with _clone_preflight_lock:
                _clone_preflight_cache.pop(
                    f"{opts['voice']}|{base}", None)
            raise RuntimeError(CLONE_RECONNECT_MSG)
    key = f"{opts['voice']}|{base}|{'hf' if opts.get('hf_token') else ''}|{opts.get('replicavox_clone_id','')}"
    with _clone_preflight_lock:
        hit = _clone_preflight_cache.get(key, 0)
    if time.time() - hit < 600:
        return {"ok": True, "cached": True, "voice": opts["voice"],
                "message": f"✅ {CLONE_LABELS[opts['voice']]} အဆင်သင့်ပါ။"}
    _clone_warmup(opts)  # reference prompt cached once; old notebook ok
    import tempfile
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        probe = Path(td) / "clone_probe.audio"
        try:
            _clone_once("မင်္ဂလာပါ။", opts, probe)
        except Exception as e:
            raise RuntimeError(CLONE_RECONNECT_MSG + f" ({e})") from e
        if not probe.exists() or probe.stat().st_size < 500:
            raise RuntimeError(CLONE_RECONNECT_MSG)
    with _clone_preflight_lock:
        _clone_preflight_cache[key] = time.time()
    return {"ok": True, "voice": opts["voice"],
            "route": "replicavox" if opts.get("replicavox_key") else ("colab" if base else "omnivoice"),
            "elapsed_sec": round(time.time() - t0, 1),
            "message": f"✅ {CLONE_LABELS[opts['voice']]} စမ်းပြီးပြီ — "
                       "နမူနာအသံအတိုင်း Clone ထွက်မယ်။"}

def _synth_clone(text: str, opts: dict, out: Path) -> str:
    """Clone one line (any voice01-40) with disk cache. Returns clone key."""
    voice = opts["voice"]
    cache_dir = Path(os.environ.get("RECAP_CLONE_CACHE_DIR",
                                    "/tmp/recap-clone-cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    route = ("replicavox:" + str(opts.get("replicavox_clone_id") or "")) if opts.get("replicavox_key") else ("custom" if opts.get("clone_server_url") else "hf")
    key = hashlib.sha1(json.dumps(
        {"v": VERSION, "voice": voice, "text": text, "route": route,
         "speed": opts.get("speed")}, sort_keys=True,
        ensure_ascii=False).encode()).hexdigest()[:20]
    cached = cache_dir / f"{voice}_{key}.audio"
    if cached.exists() and cached.stat().st_size > 500:
        shutil.copyfile(cached, out)
        return f"clone:{voice}"
    _clone_once(text, opts, out)
    shutil.copyfile(out, cached)
    return f"clone:{voice}"


def clone_status(hf_token: str = "", clone_server_url: str = "",
                 replicavox_key: str = "", replicavox_clone_id: str = "") -> dict:
    if replicavox_key and replicavox_clone_id:
        try:
            r = httpx.get(f"{REPLICAVOX_BASE}/audio/clones",
                          headers={"Authorization": f"Bearer {_replicavox_key_clean(replicavox_key)}"}, timeout=30)
            if r.status_code in (401, 403):
                return {"ok": False, "message": "❌ Replicavox Key မမှန်ပါ (401) — ⚙️ Settings > Clone No.10 မှာ Key အသစ် Paste လုပ်ပြီး ချိတ်မည် နှိပ်ပါ။"}
        except Exception:
            pass
        return {"ok": True, "message": "✅ Clone No.10 ပုံသေ (Replicavox) ချိတ်ထားပြီ — Free 15,000 စာလုံး/လ။"}
    if replicavox_key:
        return {"ok": False, "message": REPLICAVOX_SETUP_MSG}
    if clone_server_url:
        try:
            r = httpx.get(f"{clone_server_url.rstrip('/')}/health", timeout=20)
            if r.status_code == 200:
                return {"ok": True, "message": "✅ ကိုယ်ပိုင် Clone Server (Colab) အလုပ်လုပ်ပါတယ် — Clone No.10 Clone ရမယ်။"}
            return {"ok": False, "message": CLONE_RECONNECT_MSG}
        except Exception:
            return {"ok": False, "message": CLONE_RECONNECT_MSG}
    if hf_token:
        return {"ok": True, "message": "✅ HF Token ထည့်ထားပြီ — စတင်ရင် Clone အတို စမ်းပြီးမှ Render စမယ်။ မရရင် Thiha အစားမထိုးဘဲ ရပ်မယ်။"}
    return {"ok": False, "message": CLONE_RECONNECT_MSG}


async def _edge_tts_save(text: str, voice: str, rate_pct: int, pitch: int,
                         mp3: Path) -> None:
    import edge_tts
    comm = edge_tts.Communicate(text, voice, rate=f"{rate_pct:+d}%",
                                pitch=f"{pitch:+d}Hz")
    await asyncio.wait_for(comm.save(str(mp3)), timeout=20)


def _synth_one(text: str, opts: dict, mp3: Path, force_gtts: bool) -> str:
    """Synthesize one segment; returns voice key actually used."""
    voice = opts["voice"]
    var = voice_variant(opts)
    if (voice in ("thiha", "nilar") or var) and not force_gtts:
        rate_pct = round((opts["speed"] - 1.0) * 100) + (var[3] if var else 0)
        pitch = opts["pitch"] + (var[2] if var else 0)
        last = None
        for _attempt in range(2):  # 20s timeout each, retry once
            try:
                asyncio.run(_edge_tts_save(text, VOICES[voice], rate_pct,
                                           pitch, mp3))
                if not mp3.exists() or mp3.stat().st_size < 500:
                    raise RuntimeError("edge-tts empty output")
                return voice
            except Exception as e:
                last = e
        raise RuntimeError(f"edge-tts timeout/fail: {last}")
    from gtts import gTTS
    import socket
    _old_to = socket.getdefaulttimeout()
    socket.setdefaulttimeout(20)
    try:
        gTTS(text=text, lang="my").save(str(mp3))
    finally:
        socket.setdefaulttimeout(_old_to)
    if not mp3.exists() or mp3.stat().st_size < 500:
        raise RuntimeError("gTTS empty output")
    return "gtts"


def clone_chunks(segments: list[dict], max_chars: int = None) -> list[list[dict]]:
    """v0300: group consecutive narration lines into ~300-500 char
    chunks — ONE clone call per chunk instead of per line (the per-line
    queue round-trip was the slowness). Order/anchors preserved."""
    cap = max_chars or CLONE_CHUNK_CHARS
    chunks, cur, n = [], [], 0
    for seg in segments:
        t = len(str(seg.get("text") or ""))
        if cur and n + t > cap:
            chunks.append(cur); cur, n = [], 0
        cur.append(seg); n += t
    if cur:
        chunks.append(cur)
    return chunks


def _split_chunk_audio(chunk_wav: Path, group: list[dict], work: Path,
                       offset: int, opts: dict) -> list[dict]:
    """Split one chunk's clone audio back to its lines proportionally to
    text length, in ONE ffmpeg pass. Sum of line durations = measured
    chunk duration, so sync stays exact (video retimed per line)."""
    total = probe_duration(chunk_wav)
    weights = [max(1, len(str(g.get("text") or "").replace(" ", "")))
               for g in group]
    wsum = sum(weights) or 1
    spans, acc = [], 0.0
    for j in range(len(group)):
        dur = total - acc if j == len(group) - 1 else total * weights[j] / wsum
        spans.append((acc, acc + dur)); acc += dur
    wavs = [work / f"voice_{int(g.get('_idx', offset + j)):03d}.wav"
            for j, g in enumerate(group)]
    if len(group) == 1:
        shutil.copyfile(chunk_wav, wavs[0])
    else:
        fc = f"[0:a]asplit={len(group)}" + "".join(
            f"[s{j}]" for j in range(len(group))) + ";"
        fc += ";".join(
            f"[s{j}]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS[o{j}]"
            for j, (a, b) in enumerate(spans))
        cmd = ["ffmpeg", "-nostats", "-loglevel", "error", "-y",
               "-threads", "1", "-i", str(chunk_wav), "-filter_complex", fc]
        for j, wav in enumerate(wavs):
            cmd += ["-map", f"[o{j}]", "-ac", "1", "-ar", "48000", str(wav)]
        with _audio_ffmpeg_sem:
            r = run(cmd)
        if r.returncode != 0:
            raise RuntimeError("Clone အသံ ဖြတ်လို့ မရပါ။")
    return [{**seg, "_idx": int(seg.get("_idx", offset + j)),
             "audio": wavs[j], "audio_dur": probe_duration(wavs[j]),
             "voice_used": f"clone:{opts['voice']}"}
            for j, seg in enumerate(group)]


def synthesize_segments(segments: list[dict], work: Path,
                        opts: dict, offset: int = 0,
                        progress_cb=None, allow_partial: bool = False) -> tuple[list[dict], str, list[str]]:
    """Per-segment voice with speed/clarity, 4 lines in parallel (network
    TTS is the bottleneck; sequential lines wasted most of the wait).
    Fallback to gTTS is reported in the returned log + voice label,
    never silent. Order is preserved."""
    log: list[str] = []
    used: set[str] = set()
    edge_failed = threading.Event()
    if opts["voice"] == "gtts":
        edge_failed.set()
    log_lock = threading.Lock()

    # v0700 strict+fast clone: preflight first, ~800 chars/call,
    # 6 chunks parallel, reference warmed/cached once. A failed chunk
    # retries clone-only (split smaller); ultimate failure RAISES.
    # Thiha/Nilar/gTTS substitution for voice01-40 is removed.
    if clone_wanted(opts):
        clone_preflight(opts)
        log.append(f"🎙 {CLONE_LABELS[opts['voice']]} — Clone အစစ်ပဲ "
                   "သုံးမယ်၊ Thiha/Nilar အစားမထိုးပါ။")
        for _i, _sg in enumerate(segments):
            if _sg.get('_idx') is None:
                _sg['_idx'] = offset + _i
        groups = clone_chunks(segments)
        results: dict[int, dict] = {}
        done_n = [0]

        def _clone_group(group, tag):
            joined = " ".join(str(g.get("text") or "").strip() for g in group)
            raw = work / f"clone_chunk_{tag}.audio"
            cwav = work / f"clone_chunk_{tag}.wav"
            try:
                _synth_clone(joined, opts, raw)
                af = tts_audio_chain(opts, f"clone:{opts['voice']}")
                with _audio_ffmpeg_sem:
                    r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                             "-threads", "1", "-i", str(raw), "-af", af,
                             "-ac", "1", "-ar", "48000", str(cwav)])
                if r.returncode != 0:
                    raise RuntimeError("Clone အသံဖိုင် ပြောင်းလို့ မရပါ။")
                return _split_chunk_audio(cwav, group, work, offset, opts)
            except Exception:
                if len(group) <= 1:
                    raise
                # Clone-only retry at half size (long text can time out);
                # still the same sample voice, sync anchors preserved.
                mid = len(group) // 2
                return (_clone_group(group[:mid], tag + "a")
                        + _clone_group(group[mid:], tag + "b"))

        def chunk_job(gi_group):
            gi, group = gi_group
            return _clone_group(group, f"{gi:03d}")
        with ThreadPoolExecutor(max_workers=min(CLONE_WORKERS, len(groups))) as pool:
            futs = {pool.submit(chunk_job, (gi, g)): g
                    for gi, g in enumerate(groups)}
            for fut in as_completed(futs):
                group = futs[fut]
                # Raises on clone failure: job stops clearly, no Thiha.
                done_rows = fut.result()
                for row in done_rows:
                    results[row["_idx"]] = row
                    with log_lock:
                        used.add(row["voice_used"])
                done_n[0] += len(group)
                if progress_cb:
                    progress_cb(min(done_n[0], len(segments)), len(segments))
        ordered = [results[int(seg.get("_idx", offset + i))]
                   for i, seg in enumerate(segments)
                   if int(seg.get("_idx", offset + i)) in results]
        assert used == {f"clone:{opts['voice']}"}, used
        return ordered, CLONE_LABELS[opts["voice"]], log

    def one(i: int, seg: dict) -> dict:
        _idx = int(seg.get("_idx", offset + i))
        mp3 = work / f"voice_{_idx:03d}.mp3"
        wav = work / f"voice_{_idx:03d}.wav"
        # voice01-40 never reach here (strict clone branch above).
        try:
            used_voice = _synth_one(seg["text"], opts, mp3,
                                    edge_failed.is_set())
        except Exception as e:
            if opts["voice"] == "gtts":
                raise RuntimeError(f"အသံထုတ်လို့ မရပါ: {e}")
            if not edge_failed.is_set():
                edge_failed.set()
                with log_lock:
                    log.append(
                        f"⚠️ {VOICE_LABELS[opts['voice']]} ဆက်သွယ်လို့ မရလို့ "
                        f"Google အသံ (gTTS) ကို ပြောင်းသုံးထားပါတယ်။ ({e})")
            used_voice = _synth_one(seg["text"], opts, mp3, True)
        with log_lock:
            used.add(used_voice)
        # Trim head/tail silence so measured duration = actual speech;
        # segment out_dur then matches narration exactly (no drift).
        af = tts_audio_chain(opts, used_voice)
        with _audio_ffmpeg_sem:
            r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                     "-threads", "1", "-i", str(mp3), "-af", af,
                     "-ac", "1", "-ar", "48000", str(wav)])
        if r.returncode != 0:
            raise RuntimeError("အသံဖိုင် ပြောင်းလို့ မရပါ။")
        return {**seg, "_idx": _idx, "audio": wav, "audio_dur": probe_duration(wav),
                "voice_used": used_voice}

    out: list[dict | None] = [None] * len(segments)
    workers = max(1, min(CLONE_WORKERS if clone_wanted(opts)
                         else TTS_WORKERS, len(segments)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(one, i, seg): i
                for i, seg in enumerate(segments)}
        done_count = 0
        # Hard cap: per-line worst ~60s (20+20 edge + 20 gTTS); never hang batch
        _per = (CLONE_ATTEMPTS * (CLONE_TIMEOUT + 60) + 90
                if clone_wanted(opts) else 75)
        for fut in as_completed(futs, timeout=_per + _per * ((len(segments) + workers - 1) // workers)):
            try:
                out[futs[fut]] = fut.result()
            except Exception as e:
                if not allow_partial:
                    raise
                seg = segments[futs[fut]]
                with log_lock:
                    log.append(f"⚠️ အသံကြောင်း {seg.get('_idx', futs[fut])} မရပါ: {e}")
            done_count += 1
            if progress_cb:
                progress_cb(done_count, len(segments))
    out = [o for o in out if o is not None]
    def _lab(v):
        if str(v).startswith("clone:"):
            return CLONE_LABELS.get(v[6:], v)
        return VOICE_LABELS.get(v, v)
    if used == {f"clone:{opts['voice']}"}:
        label = CLONE_LABELS[opts["voice"]]
    elif used == {opts["voice"]}:
        label = VOICE_LABELS[opts["voice"]]
    elif used == {"gtts"}:
        label = VOICE_LABELS["gtts"] + " (အစားထိုး သုံးထားသည်)"
    else:
        label = " + ".join(_lab(v) for v in sorted(used))
    return out, label, log


# ------------------------------------------------------------ sync/render

def sync_speak_timing(src_dur: float, audio_dur: float) -> tuple[float, float]:
    """(out_dur, audio_tempo) — v2500 fixed-voice sync.

    The narration is spoken at ONE constant chosen speed for the whole
    video; it is NEVER slowed or sped per line. So the piece lasts
    exactly the measured narration duration and the VIDEO segment is
    sped/slowed to match it (see speak_video_speed). audio_tempo is
    always 1.0 — kept in the piece/plan shape for compatibility."""
    audio = max(0.3, float(audio_dur))
    # v2600: natural breath after the line (video keeps playing the
    # segment, slightly slower) so total length is DeepClip-like
    # (~0.77x original) instead of v2500's too-short 0.57x. Voice
    # itself is untouched; caption hides during the breath.
    breath = min(BREATH_MAX, max(BREATH_MIN, float(src_dur) * 0.12))
    return round(audio + breath, 3), 1.0


def piece_audio_tempo(pc: dict) -> float:
    """Always 1.0 (v2500): voice speed is constant, never fitted per
    line — including legacy pieces built with tempo fitting."""
    return 1.0


def caption_duration(pc: dict) -> float:
    """Caption stays for exactly the spoken line. In v2500 the speak
    piece IS the narration duration (no silence pad), so the caption
    covers the piece and hides in gaps. Subtitle pieces likewise."""
    out_dur = max(0.0, float(pc.get("out_dur") or 0))
    if pc.get("kind") != "speak" or not pc.get("text") or out_dur <= 0:
        return 0.0
    audio = float(pc.get("audio_dur") or out_dur)
    return round(min(out_dur, audio), 3)


def speak_video_speed(pc: dict, video_speed_pct: float = 100) -> float:
    """Video speed matching the fixed-speed voice: original segment
    duration / narration duration, so the segment starts and ends
    exactly with its narration line. Clamped to a watchable
    0.5x-2.0x; beyond that the renderer trims the source tail or
    holds the last frame (tpad) while narration anchors stay exact.
    The copyright video-speed % (default 100) multiplies on top."""
    src = max(0.05, float(pc["end"]) - float(pc["start"]))
    out = max(0.05, float(pc["out_dur"]))
    speed = (src / out) * (float(video_speed_pct or 100) / 100.0)
    return round(min(SPEAK_VIDEO_SPEED_MAX,
                     max(SPEAK_VIDEO_SPEED_MIN, speed)), 4)


def auto_gap_timing(length: float, edge: bool = False) -> tuple[float, float]:
    """Automatic non-speaking gap handling (no user selector).

    DeepClip-style: speaking parts exact; gaps are cut/sped so the
    next narration line starts with its picture without dead air.
    - Pause < GAP_MIN (1.2s): kept at 1x, natural breath.
    - Internal gap: sped ~1.6x, at most GAP_MAX_OUT (4.5s) on screen.
    - Leading/trailing: at most GAP_EDGE_MAX_OUT (2.5s) on screen.
    Returns (out_dur, speed)."""
    if length < GAP_MIN:
        return length, 1.0
    if edge:
        out_dur = min(GAP_EDGE_MAX_OUT, max(0.5, length / 2.5))
    else:
        out_dur = min(GAP_MAX_OUT, max(0.8, length / 1.6))
    return out_dur, length / out_dur


def build_timeline(segments: list[dict], total: float,
                   gap_speed: str = "auto",
                   cut_gaps: bool = False) -> list[dict]:
    """v2500 fixed-voice timeline: each speak piece lasts exactly its
    narration duration; the video segment speed (src/narration)
    makes picture start/end with the voice. Gaps auto cut/sped;
    gap_speed accepted only for cached-page compatibility."""
    pieces: list[dict] = []
    cursor = 0.0
    # v0900: Long Recap (cut_gaps) segment order IS the story order —
    # hook (turning point, later in the source) first, then setup ->
    # payoff chronologically. Sorting by start silently destroyed the
    # hook opening and the cursor clamp then corrupted every following
    # segment. Pro/Subtitle segments are chronological and still sort.
    segs = list(segments) if cut_gaps else sorted(
        segments, key=lambda s: s["start"])

    def add_gap(start: float, end: float, edge: bool = False) -> None:
        if cut_gaps:  # Long Recap: unchosen scenes are CUT entirely
            return
        length = end - start
        if length <= 0.01:
            return
        out_dur, speed = auto_gap_timing(length, edge=edge)
        pieces.append({"kind": "gap", "start": round(start, 3),
                       "end": round(end, 3), "out_dur": round(out_dur, 3),
                       "speed": round(speed, 4), "text": ""})

    for seg in segs:
        if cut_gaps:
            start = max(0.0, min(seg["start"], total))
            end = max(start + 0.05, min(seg["end"], total))
        else:
            start = max(cursor, min(seg["start"], total))
            end = max(start + 0.05, min(seg["end"], total))
        if not cut_gaps and start > cursor:
            add_gap(cursor, start, edge=not pieces)
        out_dur, tempo = sync_speak_timing(end - start, seg["audio_dur"])
        pc = {"kind": "speak", "start": round(start, 3),
              "end": round(end, 3), "out_dur": out_dur,
              "audio_dur": round(seg["audio_dur"], 3),
              "audio_tempo": tempo,
              "text": seg["text"], "audio": seg["audio"],
              "id": seg.get("id"), "act": seg.get("act", ""),
              "start_id": seg.get("start_id"),
              "end_id": seg.get("end_id")}
        pc["caption_dur"] = caption_duration(pc)
        pc["speed"] = speak_video_speed(pc)
        pieces.append(pc)
        cursor = end
    if not cut_gaps and total > cursor:
        add_gap(cursor, total, edge=True)
    t = 0.0
    for pc in pieces:  # cumulative timeline: no drift accumulation
        pc["out_start"] = round(t, 3)
        t += pc["out_dur"]
    return pieces


def build_subtitle_pieces(segments: list[dict], total: float) -> list[dict]:
    """Subtitle-only timeline: original timing untouched, full coverage
    0..total at speed 1. Speak pieces carry the Burmese caption; gaps
    keep the original picture/audio exactly as-is. No TTS, no sync
    stretching, no fast-forward."""
    pieces: list[dict] = []
    cursor = 0.0
    for seg in sorted(segments, key=lambda s: s["start"]):
        start = max(cursor, min(float(seg["start"]), total))
        end = max(start, min(float(seg["end"]), total))
        if end - start < 0.05:
            continue
        if start > cursor + 0.01:
            pieces.append({"kind": "gap", "start": round(cursor, 3),
                           "end": round(start, 3),
                           "out_dur": round(start - cursor, 3),
                           "speed": 1.0, "text": ""})
        pieces.append({"kind": "speak", "start": round(start, 3),
                       "end": round(end, 3),
                       "out_dur": round(end - start, 3),
                       "audio_dur": round(end - start, 3),
                       "caption_dur": round(end - start, 3),
                       "speed": 1.0, "text": seg["text"]})
        cursor = end
    if total > cursor + 0.01:
        pieces.append({"kind": "gap", "start": round(cursor, 3),
                       "end": round(total, 3),
                       "out_dur": round(total - cursor, 3),
                       "speed": 1.0, "text": ""})
    if not pieces:  # no usable segments: whole video, no captions
        pieces.append({"kind": "gap", "start": 0.0, "end": round(total, 3),
                       "out_dur": round(total, 3), "speed": 1.0, "text": ""})
    t = 0.0
    for pc in pieces:
        pc["out_start"] = round(t, 3)
        t += pc["out_dur"]
    return pieces


def has_audio_stream(path: Path) -> bool:
    r = run(["ffprobe", "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
            timeout=60)
    return r.returncode == 0 and bool(r.stdout.strip())


def sync_report(pieces: list[dict], narration: Path | None = None,
                out_path: Path | None = None) -> dict:
    """Max per-line drift + total timeline vs narration/output duration."""
    total = round(sum(pc["out_dur"] for pc in pieces), 3)
    # Drift = narration running past its piece (ahead of the picture).
    # Silence padding after a short line is intentional, not drift.
    drifts = [max(0.0, pc.get("audio_dur", pc["out_dur"])
                  / piece_audio_tempo(pc) - pc["out_dur"]) * 1000
              for pc in pieces if pc["kind"] == "speak"]
    speak_speeds = [speak_video_speed(pc) for pc in pieces
                    if pc["kind"] == "speak"]
    # v2400 anchor stats: narration onset is placed at each piece start
    # by construction (audio piece concatenated in timeline order);
    # end_gap = silence pad after a short line before the segment ends.
    end_gaps = [max(0.0, pc["out_dur"] - pc.get("audio_dur", pc["out_dur"])
                    / piece_audio_tempo(pc)) * 1000
                for pc in pieces if pc["kind"] == "speak"]
    _cum, _anchor_drift = 0.0, 0.0
    for pc in pieces:
        _anchor_drift = max(_anchor_drift,
                            abs(pc.get("out_start", _cum) - _cum) * 1000)
        _cum += pc["out_dur"]
    rep = {"total_out": total,
           "max_anchor_drift_ms": round(_anchor_drift, 1),
           "max_drift_ms": round(max(drifts) if drifts else 0.0, 1),
           "max_end_gap_ms": round(max(end_gaps) if end_gaps else 0.0, 1),
           "speak_lines": sum(1 for pc in pieces if pc["kind"] == "speak"),
           "max_speak_video_speed": max(speak_speeds) if speak_speeds else 1.0,
           "kept_small_gaps": sum(1 for pc in pieces
                                  if pc["kind"] == "gap"
                                  and pc.get("speed") == 1.0)}
    if narration is not None and narration.exists():
        rep["narration_dur"] = round(probe_duration(narration), 3)
        rep["narration_diff_ms"] = round(
            abs(rep["narration_dur"] - total) * 1000, 1)
    if out_path is not None and out_path.exists():
        rep["output_dur"] = round(probe_duration(out_path), 3)
        rep["output_diff_ms"] = round(abs(rep["output_dur"] - total) * 1000, 1)
    return rep


def ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def wrap_caption(text: str, width: int = 34, max_lines: int = 3) -> str:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return "\\N".join(lines[:max_lines])


# Short captions (2026-12-26): user does not want many words on screen at
# once — show at most ~5 words (and ~30 chars) per caption, each chunk
# timed proportionally to its length inside the piece, so the caption
# changes along with the narration instead of one long block.
CAPTION_MAX_WORDS = 5
CAPTION_MAX_CHARS = 30


def _split_long_token(tok: str, limit: int = 24) -> list[str]:
    """Split one very long no-space token (Burmese phrases often have no
    spaces) without breaking before a combining mark or after a virama."""
    out = []
    while len(tok) > CAPTION_MAX_CHARS:
        cut = limit
        while cut > 10 and (unicodedata.category(tok[cut]).startswith("M")
                            or tok[cut - 1] in "္်‍"):
            cut -= 1
        out.append(tok[:cut])
        tok = tok[cut:]
    if tok:
        out.append(tok)
    return out


def caption_chunks(text: str) -> list[str]:
    chunks, cur = [], []
    for tok in str(text or "").split():
        for part in _split_long_token(tok):
            joined = " ".join(cur + [part])
            if cur and (len(cur) >= CAPTION_MAX_WORDS
                        or len(joined) > CAPTION_MAX_CHARS):
                chunks.append(" ".join(cur))
                cur = [part]
            else:
                cur.append(part)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def caption_chunk_spans(text: str, dur: float) -> list[tuple[float, float, str]]:
    """[(offset_start, offset_end, chunk)] covering 0..dur, each chunk's
    share proportional to its character length (spoken-time proxy)."""
    chunks = caption_chunks(text)
    if not chunks:
        return []
    dur = max(0.05, float(dur or 0))
    weights = [max(1, len(c.replace(" ", ""))) for c in chunks]
    total_w = sum(weights)
    spans, t = [], 0.0
    for i, (c, wt) in enumerate(zip(chunks, weights)):
        end = dur if i == len(chunks) - 1 else t + dur * wt / total_w
        spans.append((t, end, c))
        t = end
    return spans


def build_ass(title: str, pieces: list[dict], w: int, h: int, opts: dict | None = None) -> str:
    scale = min(w, h) / 1080.0
    opts = opts or {}
    font_name, bold = SUB_FONTS.get(opts.get("sub_font", "a13"),
                                    SUB_FONTS["a13"])
    if opts.get("sub_font_family"):
        font_name = str(opts["sub_font_family"]).replace(",", " ")
        bold = -1 if opts.get("sub_font_bold") else 0
    title_fs = max(12, int(float(opts.get("title_size", 64)) * scale))
    cap_fs = max(12, int(float(opts.get("sub_size", 40)) * scale))
    margin_v = int(h * float(opts.get("sub_bottom_pct", 31)) / 100)
    align = SUB_ALIGNS.get(opts.get("sub_align", "center"), 2)
    primary = _ass_color(opts.get("sub_color", "#ffffff"))
    outline_c = _ass_color(opts.get("sub_outline_color", "#000000"))
    outline_w = float(opts.get("sub_outline", 3))
    outline_s = f"{outline_w:g}"
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,{font_name},{title_fs},&H0000FFFF,&H0000FFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,4,2,8,40,40,{int(60 * scale)},1
Style: Caption,{font_name},{cap_fs},{primary},{primary},{outline_c},&H96000000,{bold},0,0,0,100,100,0,0,1,{outline_s},1,{align},40,40,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    total = sum(p["out_dur"] for p in pieces)
    try:
        tpx, tpy = float(opts.get("title_pos_x", -1)), float(opts.get("title_pos_y", -1))
    except (TypeError, ValueError):
        tpx = tpy = -1.0
    title_tag = ("{\\pos(%d,%d)}" % (round(tpx * w), round(tpy * h))
                 if 0 <= tpx <= 1 and 0 <= tpy <= 1 else "")
    events = [f"Dialogue: 0,{ass_time(0)},{ass_time(total)},Title,,0,0,0,,"
              f"{title_tag}{wrap_caption(title, 30, 2)}"]
    t = 0.0
    # Dragged subtitle position: \pos anchor (x per alignment, y = bottom)
    pos_tag = ""
    try:
        px, py = float(opts.get("sub_pos_x", -1)), float(opts.get("sub_pos_y", -1))
    except (TypeError, ValueError):
        px = py = -1.0
    if 0 <= px <= 1 and 0 <= py <= 1:
        pos_tag = "{\\pos(%d,%d)}" % (round(px * w), round(py * h))
    for p in pieces:
        if opts.get("auto_caption", True) and p["kind"] == "speak" and p["text"]:
            # Short captions: ~5 words per screen, timed inside the
            # spoken part only — hidden during silence padding/gaps.
            for cs, ce, chunk in caption_chunk_spans(
                    p["text"], caption_duration(p)):
                events.append(
                    f"Dialogue: 0,{ass_time(t + cs)},{ass_time(t + ce)},"
                    f"Caption,,0,0,0,,{pos_tag}{wrap_caption(chunk, 24, 2)}")
        t += p["out_dur"]
    return head + "\n".join(events) + "\n"


def _overlay_chain(opts: dict, w: int, h: int, cur: str,
                   ass: Path, fonts: str, time_offset: float = 0.0) -> str:
    """Blur-cover box + watermark + border + subtitles fragment starting
    at label `cur`, ending at [vout]. Burned in during the SAME encode
    as each segment — no second full-video re-encode at the end."""
    parts = []
    blur_frag, cur2 = blur_box_filter(opts, w, h, cur)
    if blur_frag:
        parts.append(blur_frag)
        cur = cur2
    if opts.get("watermark_on") and opts.get("watermark_text"):
        scale = min(w, h) / 1080.0
        fs = max(14, int(opts.get("watermark_size", 30) * scale * 1.6))
        alpha = float(opts.get("watermark_opacity", 25)) / 100.0
        wm = str(opts["watermark_text"]).replace(":", "").replace("'", "")
        font = next((f for f in (
            Path("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            FONTS_DIR / "NotoSansMyanmar-Bold.ttf") if f.exists()),
            FONTS_DIR / "NotoSansMyanmar-Bold.ttf")
        if opts.get("watermark_mode") == "moving":
            # Diagonal top-left <-> bottom-right, 8s each way, continuous
            # across pieces via time_offset (t resets per piece).
            tri = f"(1-abs(mod(t+{time_offset:.3f},16)-8)/8)"
            wx = f"'12+{tri}*(w-text_w-24)'"
            wy = f"'12+{tri}*(h-text_h-24)'"
        else:
            try:
                fx, fy = float(opts.get("watermark_x", -1)), float(opts.get("watermark_y", -1))
            except (TypeError, ValueError):
                fx = fy = -1.0
            if not (0 <= fx <= 1 and 0 <= fy <= 1):
                fx = fy = 0.5
            wx = f"'clip(w*{fx:.4f}-text_w/2,0,w-text_w)'"
            wy = f"'clip(h*{fy:.4f}-text_h/2,0,h-text_h)'"
        parts.append(
            f"[{cur}]drawtext=fontfile={font}:text='{wm}':fontsize={fs}:"
            f"fontcolor=white@{alpha:.2f}:x={wx}:y={wy}[wmout]")
        cur = "wmout"
    if opts.get("logo_on") and opts.get("logo_file"):
        logo_w = max(48, min(200, int(float(opts.get("watermark_size", 30)) * 3 * min(w, h) / 1080.0) or 72))
        alpha = float(opts.get("watermark_opacity", 25)) / 100.0
        parts.append(
            f"[1:v]scale={logo_w}:-1,format=rgba,"
            f"colorchannelmixer=aa={alpha:.2f}[logo]")
        parts.append(f"[{cur}][logo]overlay=W-w-24:24[logoout]")
        cur = "logoout"
    if opts.get("border_on"):
        bt = max(6, int(min(w, h) * 0.012))
        bc = str(opts.get("border_color") or "#000000").lstrip("#")
        parts.append(
            f"[{cur}]drawbox=x=0:y=0:w=iw:h=ih:color=0x{bc}@1:t={bt}[bord]")
        cur = "bord"
    parts.append(f"[{cur}]subtitles={ass}:fontsdir={fonts}[vout]")
    return ";".join(parts)



def _atempo_chain(factor: float) -> str:
    """atempo only accepts 0.5-100 in modern ffmpeg but chain for safety."""
    f=max(0.25,min(8.0,float(factor or 1.0))); parts=[]
    while f>2.0: parts.append("atempo=2.0"); f/=2.0
    while f<0.5: parts.append("atempo=0.5"); f/=0.5
    parts.append(f"atempo={f:.4f}")
    return ",".join(parts)

def _orig_audio_filter(speak: bool, speed: float, channels: int) -> str:
    """Dialogue mode original-audio treatment (v0200, user rule).
    Non-speaking: full original. Speaking: original COMPLETELY muted
    (volume=0, mono and stereo) — centre-cancel/duck left original
    dialogue audible, so only the AI voice plays while speaking."""
    tempo=_atempo_chain(speed)
    if not speak:
        return f"{tempo},aresample=48000"
    return f"{tempo},volume=0,aresample=48000"

def _audio_channels(path: Path) -> int:
    r=run(["ffprobe","-v","error","-select_streams","a:0","-show_entries",
           "stream=channels","-of","csv=p=0",str(path)],timeout=60)
    try: return int((r.stdout or "0").strip().splitlines()[0])
    except Exception: return 0

def render_video(source: Path, title: str, pieces: list[dict], work: Path,
                 out_path: Path, opts: dict, progress_cb=None) -> dict:
    """Sync render: speaking exact, gaps fast-forwarded, original audio 0%.
    Single video encode per segment (fit + copyright + blur box +
    watermark + border + captions all in one pass, scale early at output
    size), then concat stream-copy + audio mux copy. Returns
    {encoder, width, height}."""
    if not pieces:
        raise RuntimeError("Render အပိုင်း မရှိပါ။")
    quality = opts.get("output_quality") or "fast"
    src_w, src_h = probe_size(source)
    w, h = output_dims(opts["ratio"], src_w, src_h, quality)
    crop_px = crop_pixels(opts, src_w, src_h)
    if crop_px and opts["ratio"] == "original":
        w, h = scaled_dims(crop_px[0], crop_px[1], quality)
    crop_f = crop_filter(opts, src_w, src_h)
    # Speed: if source aspect already matches output, blur/black fit is
    # pointless split+gblur work — scale-fill directly instead.
    eff_fit = effective_fit(opts, src_w, src_h, w, h)
    encoder = detect_encoder()
    enc = encoder_args(encoder, quality)
    # fonts for libass (bundled + optional custom upload)
    fonts_dir = work / "fonts"
    fonts_dir.mkdir(exist_ok=True)
    if FONTS_DIR.exists():
        for fp in FONTS_DIR.glob("*.ttf"):
            shutil.copyfile(fp, fonts_dir / fp.name)
    custom = work / str(opts.get("sub_font_file") or "")
    if opts.get("sub_font_file") and custom.exists():
        shutil.copyfile(custom, fonts_dir / custom.name)
    fonts = str(fonts_dir)
    subtitle_mode = opts.get("mode") == "subtitle"
    dialogue_mode = opts.get("mode") == "dialogue"
    src_has_audio = has_audio_stream(source) if (subtitle_mode or dialogue_mode) else False
    src_channels = _audio_channels(source) if dialogue_mode and src_has_audio else 0
    piece_videos, piece_audios = [], []
    cum_out = 0.0  # v2400: cumulative frame allocation (see below)
    for i, p in enumerate(pieces):
        if progress_cb:
            progress_cb(i, len(pieces))  # per-segment: memory-safe, streamed
        # v2500: no 0.3s floor — stretching a tiny gap piece delayed
        # every later narration onset vs captions/SRT by that amount.
        src_dur = max(0.05, p["end"] - p["start"])
        out_dur = max(0.05, p["out_dur"])
        if subtitle_mode:
            speed = 1.0  # original timing/audio untouched
        elif p["kind"] == "speak":
            # v2500: video segment adjusted to the fixed-speed voice
            # (speed = src/narration, clamped 0.5-2.0).
            speed = speak_video_speed(p, opts.get("video_speed_pct") or 100)
        else:
            speed = src_dur / out_dur  # fast-forward factor
            # Copyright video-speed % on gaps (default 100).
            speed *= float(opts.get("video_speed_pct") or 100) / 100.0
        fade_out = max(0.0, out_dur - 0.08)
        # per-piece ASS: title for the whole piece + this piece's caption
        ass = work / f"subs_{i:03d}.ass"
        piece = {**p, "out_dur": out_dur}
        ass.write_text(build_ass(title, [piece], w, h, opts),
                       encoding="utf-8")
        # Scale early: crop box first, fit-scale to output size, THEN
        # copyright zoom/eq/hue at output resolution (not source 4K).
        fps = OUTPUT_QUALITIES.get(quality, {}).get("fps", 30)
        # Exact frame count from the CUMULATIVE timeline: rounding each
        # piece independently (trim=duration) let concat-copy video
        # drift up to half a frame per piece against the exact audio
        # timeline — seconds over a long video. Allocating frames
        # cumulatively keeps every piece boundary within half a frame
        # of its audio anchor, with no accumulation.
        piece_frames = max(1, round((cum_out + out_dur) * fps)
                           - round(cum_out * fps))
        cum_out += out_dur
        # v0400 smoothness: constant 30fps; when narration is much
        # longer than the segment (speed clamped slow) READ PAST the
        # segment end into following footage instead of freezing on
        # the last frame (tpad clone = visible stutter/repeat).
        # Slow pieces get light frame blending (minterpolate blend)
        # so duplicated frames become smooth motion.
        read_dur = src_dur
        if not subtitle_mode and speed < 0.99:
            read_dur = min(src_dur + 10.0, out_dur * speed + 0.5)
            avail = max(0.05, probe_duration(source) - p["start"])
            if read_dur > avail:  # near EOF: slow more, never hold frame
                read_dur = avail
                speed = max(0.1, (read_dur - 0.05) / out_dur)
        smooth = (f"tblend=all_mode=average,fps={fps},"
                  if not subtitle_mode and speed < 0.85 else "")
        graph = (f"[0:v]{crop_f}setpts=(PTS-STARTPTS)/{speed:.4f}[in];"
                 + fit_filter(w, h, eff_fit, float(opts.get("zoom") or 1) if eff_fit == "crop" else 1.0).replace("[out]", "[fit]")
                 + f";[fit]{smooth}fps={fps}:round=near,{copyright_filter(opts, w, h, skip_zoom=(eff_fit == "crop"))}"
                   f"trim=end_frame={piece_frames},setpts=PTS-STARTPTS"
                   # v2300: per-piece video fades dropped in fast mode
                   # (full-frame alpha pass per piece; audio fade stays)
                   + ("" if subtitle_mode or quality == "fast" else
                      f",fade=t=in:st=0:d=0.08,"
                      f"fade=t=out:st={fade_out:.3f}:d=0.08")
                   + "[vbase];"
                 + _overlay_chain(opts, w, h, "vbase", ass, fonts, cum_out - out_dur))
        seg_out = work / f"piece_{i:03d}.mp4"
        logo_path = work / str(opts.get("logo_file") or "")
        logo_inputs = (["-loop", "1", "-t", f"{out_dur:.2f}",
                        "-i", str(logo_path)]
                       if opts.get("logo_on") and opts.get("logo_file")
                       and logo_path.exists() else [])
        r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                 "-threads", str(FFMPEG_THREADS),
                 "-ss", f"{p['start']:.3f}",
                 "-t", f"{read_dur:.3f}", "-i", str(source), *logo_inputs, "-an",
                 "-filter_complex", graph,
                 "-filter_complex_threads", str(FFMPEG_THREADS),
                 "-map", "[vout]", *enc,
                 "-r", str(fps), str(seg_out)])
        _check_piece(seg_out, r, f"Render အပိုင်း {i + 1} မအောင်မြင်ပါ။")
        piece_videos.append(seg_out)
        # matching audio piece: subtitle mode = ORIGINAL audio slice;
        # recap = narration, or silence over fast-forward
        aud_out = work / f"piece_{i:03d}.wav"
        if subtitle_mode:
            if src_has_audio:
                r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                         "-threads", "1", "-ss", f"{p['start']:.3f}",
                         "-i", str(source), "-t", f"{out_dur:.3f}",
                         "-map", "0:a:0",
                         "-af", f"apad,atrim=duration={out_dur:.3f}",
                         "-ac", "2", "-ar", "48000", str(aud_out)])
            else:
                r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                         "-threads", "1", "-f", "lavfi", "-i",
                         "anullsrc=r=48000:cl=stereo",
                         "-t", f"{out_dur:.3f}", str(aud_out)])
        elif dialogue_mode:
            # Original BGM/background + AI dialogue (speak) / full original (gap)
            if p["kind"] == "speak":
                if src_has_audio:
                    fc=(f"[0:a]{_orig_audio_filter(True, speed, src_channels)},"
                        f"apad,atrim=duration={out_dur:.3f}[bg];"
                        f"[1:a]apad,atrim=duration={out_dur:.3f},"
                        f"afade=t=in:st=0:d=0.02,"
                        f"afade=t=out:st={max(0.0, out_dur - 0.05):.3f}:d=0.05,"
                        f"aresample=48000,pan=stereo|c0=c0|c1=c0[voice];"
                        f"[bg][voice]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                        f"alimiter=limit=0.95[out]")
                    r = run(["ffmpeg","-nostats","-loglevel","error","-y","-threads","1",
                             "-ss",f"{p['start']:.3f}","-t",f"{src_dur:.3f}","-i",str(source),
                             "-i",str(p["audio"]),"-filter_complex",fc,"-map","[out]",
                             "-ac","2","-ar","48000",str(aud_out)])
                else:
                    r = run(["ffmpeg","-nostats","-loglevel","error","-y","-threads","1",
                             "-i",str(p["audio"]),"-af",f"apad,atrim=duration={out_dur:.3f}",
                             "-ac","2","-ar","48000",str(aud_out)])
            else:
                if src_has_audio:
                    r = run(["ffmpeg","-nostats","-loglevel","error","-y","-threads","1",
                             "-ss",f"{p['start']:.3f}","-t",f"{src_dur:.3f}","-i",str(source),
                             "-map","0:a:0","-af",
                             f"{_orig_audio_filter(False, speed, src_channels)},apad,atrim=duration={out_dur:.3f}",
                             "-ac","2","-ar","48000",str(aud_out)])
                else:
                    r = run(["ffmpeg","-nostats","-loglevel","error","-y","-threads","1","-f","lavfi","-i",
                             "anullsrc=r=48000:cl=stereo","-t",f"{out_dur:.3f}",str(aud_out)])
        elif p["kind"] == "speak":
            _tempo = piece_audio_tempo(p)
            af = ((f"atempo={_tempo:.4f}," if abs(_tempo - 1.0) > 0.001 else "")
                  + f"apad,atrim=duration={out_dur:.3f},"
                  f"afade=t=in:st=0:d=0.02,"
                  f"afade=t=out:st={max(0.0, out_dur - 0.05):.3f}:d=0.05")
            r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y", "-threads", "1", "-i", str(p["audio"]), "-af", af,
                     "-ac", "1", "-ar", "48000", str(aud_out)])
        else:
            r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y", "-threads", "1", "-f", "lavfi", "-i",
                     "anullsrc=r=48000:cl=mono", "-t", f"{out_dur:.3f}",
                     str(aud_out)])
        _check_piece(aud_out, r, f"အသံအပိုင်း {i + 1} မအောင်မြင်ပါ။")
        piece_audios.append(aud_out)

    if progress_cb:
        progress_cb(len(pieces), len(pieces))
    # Concat video stream-copy (already fully rendered) + narration mix,
    # mux with video copy — no second video encode.
    total_out = round(sum(pc["out_dur"] for pc in pieces), 3)
    if len(piece_videos) != len(pieces) or len(piece_audios) != len(pieces):
        raise RuntimeError("Video/အသံ အပိုင်းအရေအတွက် မကိုက်ပါ။")
    vlist = work / "videos.txt"
    vlist.write_text("".join(f"file '{p.name}'\n" for p in piece_videos))
    silent = work / "silent.mp4"
    r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y", "-threads", "1", "-f", "concat", "-safe", "0", "-i", str(vlist),
             "-c", "copy", str(silent)])
    _check_piece(silent, r, "Video အပိုင်းတွေ ဆက်လို့ မရပါ။")
    alist = work / "audios.txt"
    alist.write_text("".join(f"file '{p.name}'\n" for p in piece_audios))
    narration = work / "narration_mix.wav"
    _af = (f"apad,atrim=duration={total_out:.3f}" if (subtitle_mode or dialogue_mode) else
           f"dynaudnorm=f=200:g=7:p=0.9:m=5,alimiter=limit=0.89,apad,atrim=duration={total_out:.3f}")  # v2300: loudnorm upsampled to 192k, ~9x slower
    r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y", "-threads", "1", "-f", "concat", "-safe", "0", "-i", str(alist),
             "-af", _af,
             "-ar", "48000", str(narration)])
    _check_piece(narration, r, "Narration အသံ ဆက်လို့ မရပါ။")
    # Drift guard: concat-copy video + trimmed narration must both land
    # on total_out; >1s off means a piece/concat bug, fail loudly.
    for _f, _lbl in ((silent, "Video"), (narration, "Narration")):
        _d = probe_duration(_f)
        if _d and abs(_d - total_out) > 1.0:
            raise RuntimeError(f"{_lbl} ကြာချိန် လွဲနေပါတယ် ({_d:.1f}s vs {total_out:.1f}s)။")
    r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y", "-threads", "1", "-fflags", "+genpts", "-i", str(silent), "-i", str(narration),
             "-map", "0:v", "-map", "1:a", "-c:v", "copy",
             "-c:a", "aac", "-b:a", "160k", "-t", f"{total_out:.3f}",
             "-avoid_negative_ts", "make_zero",
             "-movflags", "+faststart", str(out_path)])
    _check_piece(out_path, r, "နောက်ဆုံး Render မအောင်မြင်ပါ။")
    return {"encoder": encoder, "width": w, "height": h,
            "quality": quality,
            "sync": sync_report(pieces, narration, out_path)}


def timeline_text(pieces: list[dict]) -> str:
    lines = []
    for p in pieces:
        kind = "🎙 ပြော" if p["kind"] == "speak" else ("🎬 မူရင်း" if p.get("speed")==1.0 else f"⏩ မြန်ကျော် {p.get('speed', '')}x")
        lines.append(f"[{p['start']:.1f}-{p['end']:.1f}s] {kind} "
                     f"→ {p['out_dur']:.1f}s {p['text'][:80]}")
    return "\n".join(lines)



job_contexts: dict[str, dict] = {}
_load_persisted_jobs()
_cleanup_old_history(force=True)
threading.Thread(target=_history_cleanup_loop, daemon=True,
                 name="history-cleanup").start()


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000); sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def _write_srt_mp3(work: Path, pieces: list[dict]) -> None:
    """SRT (output timeline, speaking pieces) + narration.mp3 if mix exists."""
    lines, t, n = [], 0.0, 0
    for pc in pieces:
        if pc["kind"] == "speak" and pc["text"]:
            # Same short ~5-word chunks as the burned captions, ending
            # with the spoken line (hidden during silence/gaps).
            for cs, ce, chunk in caption_chunk_spans(
                    pc["text"], caption_duration(pc)):
                n += 1
                lines.append(f"{n}\n{_srt_time(t + cs)} --> "
                             f"{_srt_time(t + ce)}\n{chunk}\n")
        t += pc["out_dur"]
    (work / "narration.srt").write_text("\n".join(lines), encoding="utf-8")
    mix = work / "narration_mix.wav"
    if mix.exists():
        run(["ffmpeg", "-nostats", "-loglevel", "error", "-y", "-threads", "1",
             "-i", str(mix), "-codec:a", "libmp3lame", "-b:a", "160k",
             str(work / "narration.mp3")])


def _build_audio_mix(pieces: list[dict], work: Path, source: Path | None = None, opts: dict | None = None) -> Path:
    """Narration mix only (no video encode) — phone-render plan audio.
    Same per-piece pad/trim/fade + loudnorm as the server render."""
    audios = []
    for i, pc in enumerate(pieces):
        out_dur = max(0.05, pc["out_dur"])
        aud_out = work / f"piece_{i:03d}.wav"
        if pc["kind"] == "speak":
            _tempo = piece_audio_tempo(pc)
            af = ((f"atempo={_tempo:.4f}," if abs(_tempo - 1.0) > 0.001 else "")
                  + f"apad,atrim=duration={out_dur:.3f},"
                  f"afade=t=in:st=0:d=0.02,"
                  f"afade=t=out:st={max(0.0, out_dur - 0.05):.3f}:d=0.05")
            r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                     "-threads", "1", "-i", str(pc["audio"]), "-af", af,
                     "-ac", "1", "-ar", "48000", str(aud_out)])
        else:
            r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                     "-threads", "1", "-f", "lavfi", "-i",
                     "anullsrc=r=48000:cl=mono", "-t", f"{out_dur:.3f}",
                     str(aud_out)])
        _check_piece(aud_out, r, f"အသံအပိုင်း {i + 1} မအောင်မြင်ပါ။")
        audios.append(aud_out)
    total_out = round(sum(pc["out_dur"] for pc in pieces), 3)
    alist = work / "audios.txt"
    alist.write_text("".join(f"file '{a.name}'\n" for a in audios))
    narration = work / "narration_mix.wav"
    r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y", "-threads", "1",
             "-f", "concat", "-safe", "0", "-i", str(alist),
             "-af", (f"apad,atrim=duration={total_out:.3f}" if (opts or {}).get("mode")=="dialogue" else f"dynaudnorm=f=200:g=7:p=0.9:m=5,alimiter=limit=0.89,apad,atrim=duration={total_out:.3f}"),
             "-ar", "48000", str(narration)])
    _check_piece(narration, r, "Narration အသံ ဆက်လို့ မရပါ။")
    return narration


FONT_FILES = {"a13": "A13-WenYoe.ttf", "myanmar-black": "MyanmarBlack.ttf",
              "sans-regular": "NotoSansMyanmar-Regular.ttf",
              "sans-bold": "NotoSansMyanmar-Bold.ttf",
              "serif-regular": "NotoSerifMyanmar-Regular.ttf",
              "serif-bold": "NotoSerifMyanmar-Bold.ttf"}


def _phone_plan(job_id: str, video: Path, opts: dict, pieces: list[dict],
                narration: dict) -> dict:
    """Segment plan for client-side (phone hardware) render. Speeds use the
    exact same clamp as render_video so phone/server outputs match."""
    quality = opts.get("output_quality") or "fast"
    src_w, src_h = probe_size(video)
    w, h = output_dims(opts["ratio"], src_w, src_h, quality)
    crop_px = crop_pixels(opts, src_w, src_h)
    if crop_px and opts["ratio"] == "original":
        w, h = scaled_dims(crop_px[0], crop_px[1], quality)
    plan_pieces, t = [], 0.0
    for pc in pieces:
        src_dur = max(0.05, pc["end"] - pc["start"])
        out_dur = max(0.05, pc["out_dur"])
        if opts.get("mode") == "subtitle":
            speed = 1.0
        elif pc["kind"] == "speak":
            speed = speak_video_speed(pc, opts.get("video_speed_pct") or 100)
        else:
            speed = src_dur / out_dur
            speed *= float(opts.get("video_speed_pct") or 100) / 100.0
        plan_pieces.append({
            "kind": pc["kind"], "start": pc["start"], "end": pc["end"],
            "out_start": round(t, 3), "out_dur": out_dur,
            "audio_start": round(t, 3),
            "audio_dur": pc.get("audio_dur"),
            "audio_tempo": pc.get("audio_tempo"),
            "caption_dur": caption_duration({**pc, "out_dur": out_dur}),
            "speed": round(speed, 4), "text": pc.get("text") or ""})
        t += out_dur
    safe_opts = {k: opts.get(k) for k in (
        "ratio", "fit", "output_quality", "crop_x", "crop_y", "crop_w",
        "crop_h", "zoom", "hflip", "video_speed_pct", "brightness",
        "contrast", "saturation", "hue", "border_on", "border_color",
        "blur_enabled", "blur_x", "blur_y", "blur_w", "blur_h",
        "blur_width_pct", "blur_left_pct", "blur_height_pct",
        "blur_bottom_pct", "watermark_on", "watermark_text",
        "watermark_size", "watermark_opacity", "watermark_mode",
        "watermark_x", "watermark_y", "logo_on", "auto_caption", "sub_font",
        "sub_size", "sub_color", "sub_outline", "sub_outline_color",
        "sub_bottom_pct", "sub_align", "sub_pos_x", "sub_pos_y",
        "title_size", "title_pos_x", "title_pos_y",
        "trim_start", "trim_end", "mode")}
    return {
        "job_id": job_id, "title": narration["title"],
        "width": w, "height": h, "fps": OUTPUT_QUALITIES.get(quality, {}).get("fps", 30), "quality": quality,
        "bitrate": 8000000 if quality == "hd" else 2500000,
        "total_out": round(t, 3), "source_width": src_w,
        "source_height": src_h, "pieces": plan_pieces, "options": safe_opts,
        "dialogue_audio": opts.get("mode")=="dialogue",
        "source_url": f"/api/jobs/{job_id}/source",
        "audio_url": f"/api/jobs/{job_id}/download/narration.mp3",
        "logo_url": (f"/api/jobs/{job_id}/asset/{opts['logo_file']}"
                     if opts.get("logo_on") and opts.get("logo_file") else ""),
        "font_url": (f"/api/jobs/{job_id}/asset/{opts['sub_font_file']}"
                     if opts.get("sub_font_file")
                     else f"/fonts/{FONT_FILES.get(opts.get('sub_font','a13'), 'A13-WenYoe.ttf')}"),
        "font_family": opts.get("sub_font_family") or "",
    }


def _do_server_render(job_id: str) -> None:
    """Server render from stored context (also the phone-mode fallback)."""
    ctx = job_contexts.get(job_id)
    if not ctx:
        set_job(job_id, status="error", percent=100,
                step_label="Server restart ကြောင့် ဒီအလုပ် ဆက်လုပ်လို့ မရတော့ပါ — Video ပြန်ရွေးပြီး အသစ်စပါ။")
        return
    video, opts, log = ctx["video"], ctx["opts"], ctx["log"]
    narration, pieces = ctx["narration"], ctx["pieces"]
    work = JOBS_DIR / job_id
    set_job(job_id, status="running", step="render",
            step_label="Fast render နဲ့ လုပ်နေပါတယ်...", percent=83, log=log)
    out = work / "recap.mp4"
    def _render_progress(i: int, n: int) -> None:
        _check_cancel(job_id)
        set_job(job_id, percent=int(83 + (i / max(1, n)) * 16),
                step_label=f"Fast render နဲ့ လုပ်နေပါတယ်... အပိုင်း {min(i + 1, n)}/{n}",
                log=log)
    _release_whisper_model()
    try:
        with heavy_slot(on_wait=lambda: set_job(
                job_id, step_label="အခြားအလုပ် ပြီးအောင် စောင့်နေဆဲ…", log=log)):
            info = render_video(video, narration["title"], pieces, work,
                                out, opts, progress_cb=_render_progress)
        if not out.exists() or out.stat().st_size == 0 or probe_duration(out) <= 0:
            raise RuntimeError("Render output မထွက်ပါ (ဖိုင် အလွတ်/ကြာချိန် 0)")
        # v0900 export verify: dimensions + audio stream + duration vs
        # timeline must all match before the job may call itself done.
        _ow, _oh = probe_size(out)
        if (_ow, _oh) != (info["width"], info["height"]):
            raise RuntimeError(
                f"Output အရွယ် လွဲနေပါတယ် ({_ow}x{_oh} vs "
                f"{info['width']}x{info['height']})။")
        if not has_audio_stream(out):
            raise RuntimeError("Output မှာ အသံ မပါပါ — Render ပြန်စမ်းပါ။")
        _exp = float((info.get("sync") or {}).get("total_out") or 0)
        if _exp and abs(probe_duration(out) - _exp) > 1.5:
            raise RuntimeError(
                f"Output ကြာချိန် လွဲနေပါတယ် ({probe_duration(out):.1f}s "
                f"vs {_exp:.1f}s)။")
    except JobCancelled:
        raise
    except Exception as e:
        log.append(f"❌ Render မအောင်မြင်ပါ: {str(e)[:300]}")
        set_job(job_id, status="error", percent=100,
                step_label="Render မအောင်မြင်ပါ — ပြန်စမ်းပါ။", log=log)
        return
    sy = info.get("sync") or {}
    log.append(f"🎯 Sync: max drift {sy.get('max_drift_ms', '?')}ms, "
               f"timeline {sy.get('total_out', '?')}s, "
               f"output {sy.get('output_dur', '?')}s "
               f"(diff {sy.get('output_diff_ms', '?')}ms)")
    log.append(f"Render: {info['width']}x{info['height']} "
               f"({opts['ratio']}, {opts['fit']}), encoder "
               f"{info['encoder']}, quality {opts.get('output_quality','fast')}")
    _write_srt_mp3(work, pieces)
    # v0900 temp cleanup: piece/silent/ASS intermediates are the bulk of
    # a long job's disk; the finished video + narration + texts stay.
    for _pat in ("piece_*.mp4", "piece_*.wav", "subs_*.ass"):
        for _f in work.glob(_pat):
            _f.unlink(missing_ok=True)
    for _n in ("silent.mp4", "videos.txt", "audios.txt", "audio.wav",
               "audio_aai.mp3"):
        (work / _n).unlink(missing_ok=True)
    shutil.rmtree(work / "fonts", ignore_errors=True)
    set_job(job_id, status="done", percent=100, step_label="ပြီးပါပြီ",
            duration=round(probe_duration(out), 1), log=log,
            encoder=info["encoder"], output_width=info["width"],
            output_height=info["height"], output_fps=OUTPUT_QUALITIES.get(opts.get("output_quality") or "fast", {}).get("fps", 30),
            output_quality=opts.get("output_quality", "fast"),
            output_size=f"{info['width']}x{info['height']}")



def _finish_job(job_id: str, narration: dict) -> None:
    ctx = job_contexts.get(job_id)
    if not ctx:
        set_job(job_id, status="error", percent=100,
                step_label="Server restart ကြောင့် ဒီအလုပ် ဆက်လုပ်လို့ မရတော့ပါ — Video ပြန်ရွေးပြီး အသစ်စပါ။")
        return
    video, opts, total, log = ctx["video"], ctx["opts"], ctx["total"], ctx["log"]
    work = JOBS_DIR / job_id
    _t0 = time.time()
    _stop_hb = threading.Event()
    def _hb() -> None:
        while not _stop_hb.wait(10):
            set_job(job_id, heartbeat_at=time.time(),
                    elapsed_sec=int(time.time() - _t0))
    threading.Thread(target=_hb, daemon=True).start()
    keep_ctx = False
    try:
        def step(idx: int) -> None:
            _check_cancel(job_id)
            key, label = STEPS[idx]
            set_job(job_id, status="running", step=key, step_label=label,
                    percent=int(idx / len(STEPS) * 100), log=log)
        log.extend(narration.get("log") or [])
        caption_full = (narration["caption"] + "\n"
                        + " ".join(narration.get("hashtags") or []))
        step(3)
        if opts.get("mode") == "subtitle":
            # Subtitle-only: NO Thiha/TTS. Original audio + original
            # timing, Burmese captions burned at transcript times.
            set_job(job_id, step="voice", percent=60,
                    step_label="📝 Subtitle Mode — မူရင်းအသံ ထားပြီး "
                               "မြန်မာစာတန်း ထိုးမယ် (အသံ မထုတ်ပါ)",
                    voice_done=0,
                    voice_total=len(narration["segments"]), log=log)
            segments = narration["segments"]
            voice_label = "မူရင်းအသံ (Subtitle Mode)"
            log.append("📝 Subtitle Mode: Thiha အသံ မထုတ်ပါ — "
                       "မူရင်းအသံ + မူရင်းအချိန် အတိုင်း "
                       "မြန်မာစာတန်းပဲ ထိုးမယ်။")
            step(4)
            pieces = build_subtitle_pieces(segments, total)
            timeline = [{"kind": p["kind"], "start": p["start"],
                         "end": p["end"], "out_dur": p["out_dur"],
                         "text": p["text"], "speed": p.get("speed")}
                        for p in pieces]
            (work / "narration.txt").write_text(
                "\n\n".join(sg["text"] for sg in segments)
                + "\n\n--- Timeline ---\n" + timeline_text(pieces),
                encoding="utf-8")
            (work / "caption.txt").write_text(
                f"{narration['title']}\n\n{caption_full}", encoding="utf-8")
            set_job(job_id, title=narration["title"],
                    caption=caption_full,
                    hashtags=narration.get("hashtags"),
                    timeline=timeline, voice_used=voice_label, log=log)
            ctx["narration"] = narration
            ctx["pieces"] = pieces
            ctx["segments"] = segments
            save_context(job_id)
            step(5)
            if opts.get("render_mode") == "phone":
                set_job(job_id, step_label="📱 ဖုန်း Fast render အတွက် ပြင်နေဆဲ…",
                        percent=80, log=log)
                # Original audio as the plan audio (full length).
                if has_audio_stream(video):
                    r = run(["ffmpeg", "-nostats", "-loglevel", "error",
                             "-y", "-threads", "1", "-i", str(video),
                             "-map", "0:a:0", "-ac", "2", "-ar", "48000",
                             str(work / "narration_mix.wav")])
                    if r.returncode != 0:
                        raise RuntimeError("မူရင်းအသံ ထုတ်လို့ မရပါ။")
                else:
                    run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                         "-threads", "1", "-f", "lavfi", "-i",
                         "anullsrc=r=48000:cl=stereo", "-t", f"{total:.3f}",
                         str(work / "narration_mix.wav")])
                _write_srt_mp3(work, pieces)
                plan = _phone_plan(job_id, video, opts, pieces, narration)
                log.append("📱 Phone Hardware Render plan အဆင်သင့် — "
                           "မူရင်းအသံနဲ့ ဖုန်းမှာ Render ဆက်လုပ်မယ်။")
                set_job(job_id, status="phone_ready", percent=83,
                        step="render",
                        step_label="📱 ဖုန်းမှာ Fast render လုပ်ဖို့ အဆင်သင့်",
                        duration=plan["total_out"], log=log, plan=plan,
                        encoder="phone-hardware",
                        output_width=plan["width"],
                        output_height=plan["height"], output_fps=plan.get("fps", 30),
                        output_quality=opts.get("output_quality", "fast"),
                        output_size=f"{plan['width']}x{plan['height']}")
                keep_ctx = True
                return
            _do_server_render(job_id)
            return
        _voice_t0 = time.time()
        _voice_total = len(narration["segments"])
        def _voice_progress(done: int, total_lines: int) -> None:
            _check_cancel(job_id)
            elapsed = time.time() - _voice_t0
            eta = int(elapsed / done * (total_lines - done)) if done else 0
            set_job(job_id, step="voice",
                    percent=int(50 + (done / max(1, total_lines)) * 20),
                    step_label=(f"🎙 အသံထုတ်နေဆဲ… {done}/{total_lines} ကြောင်း"
                                f" · ကျန်ခန့်မှန်း ~{eta} စက္ကန့်"),
                    voice_done=done, voice_total=total_lines,
                    voice_eta_sec=eta, log=log)
        set_job(job_id, step="voice", percent=50,
                step_label=f"🎙 အသံထုတ်နေဆဲ… 0/{_voice_total} ကြောင်း",
                voice_done=0, voice_total=_voice_total, log=log)
        segments, voice_label, voice_log = synthesize_segments(
            narration["segments"], work, opts,
            progress_cb=_voice_progress)
        log.extend(voice_log)
        log.append(f"အသံ: {voice_label} (အမြန်နှုန်း {opts['voice_speed_60']}၊ "
                   f"ပီသမှု {opts['clarity']})")
        step(4)
        pieces = build_timeline(segments, total, opts["gap_speed"],
                                cut_gaps=opts.get("mode") in ("long", "aiscript"))
        timeline = [{"kind": p["kind"], "start": p["start"], "end": p["end"],
                     "out_dur": p["out_dur"], "text": p["text"],
                     "speed": p.get("speed")} for p in pieces]
        (work / "narration.txt").write_text(
            "\n\n".join(sg["text"] for sg in segments)
            + "\n\n--- Timeline ---\n" + timeline_text(pieces),
            encoding="utf-8")
        (work / "caption.txt").write_text(
            f"{narration['title']}\n\n{caption_full}", encoding="utf-8")
        set_job(job_id, title=narration["title"], caption=caption_full,
                hashtags=narration.get("hashtags"), timeline=timeline,
                voice_used=voice_label, log=log)
        ctx["narration"] = narration
        ctx["pieces"] = pieces
        ctx["segments"] = segments
        save_context(job_id)
        step(5)
        if opts.get("render_mode") == "phone":
            # Phone hardware render: server stops at plan + narration audio.
            # Context is KEPT so /server-render fallback stays available.
            set_job(job_id, step_label="📱 ဖုန်း Fast render အတွက် ပြင်နေဆဲ…",
                    percent=80, log=log)
            _build_audio_mix(pieces, work, source=video, opts=opts)
            _write_srt_mp3(work, pieces)
            plan = _phone_plan(job_id, video, opts, pieces, narration)
            sy = sync_report(pieces, work / "narration_mix.wav") if not phone_mix else {
        "max_drift_ms": 0, "total_out": total_out}
            log.append(f"🎯 Sync: max drift {sy['max_drift_ms']}ms, "
                       f"timeline {sy['total_out']}s, narration "
                       f"{sy.get('narration_dur', '?')}s "
                       f"(diff {sy.get('narration_diff_ms', '?')}ms)")
            log.append("📱 Phone Hardware Render plan အဆင်သင့် — "
                       "ဖုန်းမှာ Render ဆက်လုပ်မယ်။")
            set_job(job_id, status="phone_ready", percent=83, step="render",
                    step_label="📱 ဖုန်းမှာ Fast render လုပ်ဖို့ အဆင်သင့်",
                    duration=plan["total_out"], log=log, plan=plan,
                    encoder="phone-hardware",
                    output_width=plan["width"], output_height=plan["height"],
                    output_fps=plan.get("fps",30),
                    output_quality=opts.get("output_quality", "fast"),
                    output_size=f"{plan['width']}x{plan['height']}")
            keep_ctx = True
            return
        _do_server_render(job_id)
    except JobCancelled:
        set_job(job_id, status="cancelled", percent=0,
                step_label="ရပ်လိုက်ပါပြီ", error="အလုပ်ကို ရပ်လိုက်ပါပြီ။", log=log)
    except Exception as e:
        if job_id in cancelled_jobs:
            set_job(job_id, status="cancelled", percent=0,
                    step_label="ရပ်လိုက်ပါပြီ", error="အလုပ်ကို ရပ်လိုက်ပါပြီ။", log=log)
        else:
            set_job(job_id, status="error", error=str(e), log=log)
    finally:
        _stop_hb.set()
        with jobs_lock:
            _st = (jobs.get(job_id) or {}).get("status")
        # Error keeps its context (transcript/narration/pieces on disk)
        # so Server-render retry does not redo transcript+voice.
        if not keep_ctx and _st != "error":
            _drop_context(job_id)
        gc.collect()
        _malloc_trim()


def apply_trim(video: Path, work: Path, opts: dict, log: list) -> tuple[Path, float]:
    """Cut original to trim_start..trim_end (accurate re-encode) BEFORE
    transcript/render so all timestamps shift to the trimmed timeline."""
    total = probe_duration(video)
    start = float(opts.get("trim_start") or 0)
    end = float(opts.get("trim_end") or 0)
    if end <= 0 or end > total:
        end = total
    start = min(max(0.0, start), total)
    if end <= start + 0.1:
        if start > 0 or float(opts.get("trim_end") or 0) > 0:
            log.append("✂️ Trim အချိန် မမှန်လို့ မူရင်း Video အပြည့် သုံးမယ်။")
        return video, total
    if start <= 0.05 and end >= total - 0.05:
        return video, total
    out = work / "trimmed.mp4"
    dur = end - start
    r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
             "-threads", str(FFMPEG_THREADS),
             "-ss", f"{start:.3f}", "-i", str(video),
             "-t", f"{dur:.3f}", "-map", "0:v:0", "-map", "0:a?",
             "-filter_threads", str(FFMPEG_THREADS),
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
             "-threads", str(FFMPEG_THREADS),
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
             "-movflags", "+faststart", str(out)])
    if r.returncode != 0 or not out.exists() or probe_duration(out) <= 0:
        raise RuntimeError("✂️ Video ဖြတ်လို့ မရပါ — Trim အချိန် ပြန်စစ်ပါ။")
    log.append(f"✂️ Trim: {start:.1f}s – {end:.1f}s "
               f"({probe_duration(out):.1f}s) ဖြတ်ပြီး ဆက်လုပ်မယ်။")
    return out, probe_duration(out)


def run_job(job_id: str, video: Path, api_key: str, model: str,
            provider: str, opts: dict, assembly_key: str = "",
            gemini_key: str = "") -> None:
    work = JOBS_DIR / job_id
    log: list[str] = []
    _heavy_cm = None
    try:
        def step(idx: int) -> None:
            _check_cancel(job_id)
            key, label = STEPS[idx]
            set_job(job_id, status="running", step=key, step_label=label,
                    percent=int(idx / len(STEPS) * 100), log=log)
        step(0)
        _heavy_cm = heavy_slot(on_wait=lambda: set_job(
            job_id, step_label="အခြားအလုပ် ပြီးအောင် စောင့်နေဆဲ…", log=log))
        _heavy_cm.__enter__()
        video, total = apply_trim(video, work, opts, log)
        wav = work / "audio.wav"
        extract_audio(video, wav)
        step(1)
        t0 = time.time()
        set_job(job_id, step_label="စာသားပြောင်းနေဆဲ (Transcript)…",
                transcript_lines_done=0, log=log)

        # v0500: step-2 percent must RISE live. Real chunk completions
        # anchor it; between chunks the heartbeat estimates the
        # in-flight chunk (asymptotic, capped at 92% of that chunk,
        # never claiming a chunk done before it is). Before this,
        # percent only moved when a whole 60s chunk finished, so it
        # looked frozen and then jumped straight to transcript-done.
        _tx = {"frac": 0.0, "chunk_t0": time.time(), "est": 30.0,
               "lines": 0, "last_end": 0.0}
        _tx_chunks = max(1, math.ceil(total / WHISPER_CHUNK_SEC)) if total > 0 else 1

        def _tx_progress(count: int, last_end: float) -> None:
            _check_cancel(job_id)
            frac = min(1.0, last_end / total) if total > 0 else 0.0
            now = time.time()
            if frac > _tx["frac"]:
                took = now - _tx["chunk_t0"]
                if 2 < took < 600:
                    _tx["est"] = 0.5 * _tx["est"] + 0.5 * took
                _tx["frac"] = frac
                _tx["chunk_t0"] = now
            _tx["lines"] = count
            _tx["last_end"] = last_end
            set_job(job_id, percent=int(16 + frac * 16),
                    step_percent=min(99, round(frac * 1000) / 10) if frac < 1 else 100,
                    transcript_lines_done=count,
                    step_label=(f"စာသားပြောင်းနေဆဲ… {count} ကြောင်း ရပြီ "
                                f"({int(min(last_end,total))}/{int(total)} စက္ကန့်)"),
                    log=log)

        stop_hb = threading.Event()

        def _heartbeat() -> None:
            while not stop_hb.wait(5):
                now = time.time()
                elapsed_chunk = now - _tx["chunk_t0"]
                inflight = (1 - math.exp(-elapsed_chunk / max(5.0, _tx["est"]))) \
                    * 0.92 / _tx_chunks
                frac = min(0.99, _tx["frac"] + inflight)
                set_job(job_id, heartbeat_at=now,
                        elapsed_sec=int(now - t0),
                        percent=int(16 + frac * 16),
                        step_percent=round(frac * 1000) / 10,
                        step_label=(
                            f"စာသားပြောင်းနေဆဲ… {_tx['lines']} ကြောင်း ရပြီ "
                            f"({int(min(_tx['last_end'],total))}/{int(total)} စက္ကန့်) "
                            f"· လက်ရှိအပိုင်း {int(elapsed_chunk)} စက္ကန့် ကြာနေဆဲ"),
                        log=log)

        hb = threading.Thread(target=_heartbeat, daemon=True)
        hb.start()
        try:
            if assembly_key.strip():
                try:
                    set_job(job_id, step_label="AssemblyAI နဲ့ စာသားပြောင်းနေဆဲ…", log=log)
                    transcript = transcribe_assemblyai(
                        wav, assembly_key, opts.get("source_language", "auto"),
                        progress_cb=_tx_progress)
                    log.append("Transcript: AssemblyAI သုံးပြီး (မြန်/တိကျ)။")
                except Exception as e:
                    log.append(f"⚠️ AssemblyAI မရလို့ Whisper နဲ့ ဆက်လုပ်မယ်: {e}")
                    transcript = transcribe(wav, progress_cb=_tx_progress, source_language=opts.get("source_language", "auto"))
            else:
                transcript = transcribe(wav, progress_cb=_tx_progress, source_language=opts.get("source_language", "auto"))
        finally:
            stop_hb.set()
            # Transcript done (whisper already freed): release the heavy
            # slot so preview/render of another task is not blocked during
            # the manual-translation wait / narration network call.
            if _heavy_cm is not None:
                _heavy_cm.__exit__(None, None, None)
                _heavy_cm = None
        log.append(f"Transcript ကြာချိန် {int(time.time() - t0)} စက္ကန့်")
        speaking = speaking_ranges(transcript, total)
        gaps = non_speaking_ranges(speaking, total)
        log.append(f"စကားပြောအပိုင်း {len(speaking)} ပိုင်း၊ "
                   f"မပြောတဲ့အပိုင်း {len(gaps)} ပိုင်း")
        (work / "transcript.json").write_text(
            json.dumps({"transcript": transcript, "speaking": speaking,
                        "non_speaking": gaps}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        wav.unlink(missing_ok=True)  # 2h WAV ~230MB; transcript is saved
        lines = merge_transcript_lines(transcript)
        speech_dur = round(sum(l["end"] - l["start"] for l in lines), 1)
        log.append(f"Transcript {len(lines)} ကြောင်း · Video {total:.0f} "
                   f"စက္ကန့် · စကားပြော {speech_dur:.0f} စက္ကန့်")
        prompt = (build_long_prompt(lines, total, opts.get("long_target_sec", 360), opts.get("source_language", "auto"), opts.get("output_language", "my"))
                  if opts.get("mode") == "long" else
                  build_translation_prompt(lines, opts.get("mode", "pro"), opts.get("source_language", "auto"), opts.get("output_language", "my")))
        job_contexts[job_id] = {"video": video, "opts": opts, "total": total,
                                "log": log, "lines": lines,
                                "transcript": transcript,
                                "gemini_key": gemini_key.strip()}
        save_context(job_id)
        if opts.get("translation_mode") == "manual":
            set_job(job_id, status="awaiting_translation", percent=33,
                    step="narration",
                    step_label="Transcript ရပြီ — ဘာသာပြန် စောင့်နေဆဲ",
                    prompt_text=prompt, line_count=len(lines),
                    speech_duration=speech_dur, total_duration=round(total, 1),
                    transcript_lines=lines, log=log)
            return
        step(2)
        _imgs = (_contact_sheets(video, work, total)
                 if opts.get("mode") == "aiscript" and provider == "gemini"
                 else None)
        if _imgs:
            log.append(f"📝 AI Script: Frame sheet {len(_imgs)} ပုံ Gemini ကို ပို့မယ်။")
        narration = make_narration(transcript, api_key, model, provider,
                                   total=total, mode=opts.get("mode", "pro"),
                                   images=_imgs,
                                   target_sec=opts.get("long_target_sec", 360),
                                   source_language=opts.get("source_language", "auto"),
                                   output_language=opts.get("output_language", "my"))
        api_key = ""
        _finish_job(job_id, narration)
    except JobCancelled:
        set_job(job_id, status="cancelled", percent=0,
                step_label="ရပ်လိုက်ပါပြီ", error="အလုပ်ကို ရပ်လိုက်ပါပြီ။", log=log)
    except Exception as e:
        if job_id in cancelled_jobs:
            set_job(job_id, status="cancelled", percent=0,
                    step_label="ရပ်လိုက်ပါပြီ", error="အလုပ်ကို ရပ်လိုက်ပါပြီ။", log=log)
        else:
            set_job(job_id, status="error", error=str(e), log=log)
    finally:
        if _heavy_cm is not None:
            _heavy_cm.__exit__(None, None, None)


# ------------------------------------------------------------------- API

@app.get("/fonts/{name}")
def bundled_font(name: str):
    allowed = {"A13-WenYoe.ttf", "MyanmarBlack.ttf",
               "NotoSansMyanmar-Regular.ttf", "NotoSansMyanmar-Bold.ttf",
               "NotoSerifMyanmar-Regular.ttf", "NotoSerifMyanmar-Bold.ttf"}
    if name not in allowed or not (FONTS_DIR / name).exists():
        raise HTTPException(404, "ဖောင့် မတွေ့ပါ။")
    return FileResponse(FONTS_DIR / name, media_type="font/ttf",
                        filename=name)


@app.post("/api/usage")
async def usage_log(payload: dict):
    """Phone-first jobs log usage here (server jobs log in create_job)."""
    rec = _log_usage(payload.get("user_name"), payload.get("mode"),
                     payload.get("duration_sec"), source="phone",
                     usage_id=payload.get("usage_id") or payload.get("id") or "",
                     status=str(payload.get("status") or "started"),
                     event_id=payload.get("event_id") or "")
    return {"ok": True, "usage_id": rec["id"], "event_id": rec["event_id"],
            "durable": _usage_durable_configured()}

@app.post("/api/usage/set-owner-code")
async def usage_set_owner_code(payload: dict):
    """Claim the owner code once (only when env RECAP_OWNER_CODE is unset).
    After it is set this endpoint refuses — nobody can replace the code."""
    if os.environ.get("RECAP_OWNER_CODE", "").strip():
        raise HTTPException(400, "Owner code ကို Server (env) မှာ သတ်မှတ်ပြီးသားပါ — အဲဒီ code နဲ့ ဝင်ပါ။")
    if OWNER_CODE_FILE.exists():
        raise HTTPException(400, "Owner code သတ်မှတ်ပြီးသားပါ — code အမှန်နဲ့ ဝင်ပါ။")
    if not _is_owner_name(payload.get("user_name")):
        raise HTTPException(403, "နာမည် မကိုက်လို့ သတ်မှတ်မရပါ — ကိုယ့်နာမည်နေရာမှာ ရဲကျော်သူ (သို့) YeKyawThu&Hsu ထည့်ပြီး နာမည် သိမ်းမယ် နှိပ်၊ ပြီးမှ Owner code သတ်မှတ်မယ် ပြန်နှိပ်ပါ။")
    code = str(payload.get("code") or "").strip()
    if len(code) < 6:
        raise HTTPException(400, "Owner code ကို အနည်းဆုံး ၆ လုံး ထားပါ။")
    salt = secrets.token_hex(16)
    rec = {"salt": salt,
           "hash": hashlib.sha256((salt + code).encode("utf-8")).hexdigest()}
    with _usage_lock:
        if OWNER_CODE_FILE.exists():  # re-check under lock: first claim wins
            raise HTTPException(400, "Owner code သတ်မှတ်ပြီးသားပါ — code အမှန်နဲ့ ဝင်ပါ။")
        OWNER_CODE_FILE.parent.mkdir(parents=True, exist_ok=True)
        OWNER_CODE_FILE.write_text(json.dumps(rec), encoding="utf-8")
    _sync_usage_async()
    return {"ok": True, "message": "✅ Owner code သတ်မှတ်ပြီးပြီ — ဒီ code ကို မှတ်ထားပါ၊ တခြားသူကို မပေးပါနဲ့။"}

@app.get("/api/usage")
def usage_list(x_owner_code: str = Header("")):
    if not _owner_code_is_set():
        raise HTTPException(403, "Owner code မသတ်မှတ်ရသေးပါ — ပိုင်ရှင်က Settings မှာ အရင် သတ်မှတ်ပါ။")
    if not _check_owner_code(x_owner_code):
        raise HTTPException(403, "🔒 ပိုင်ရှင်ပဲ ကြည့်လို့ရပါတယ် — Owner code အမှန် ထည့်ပါ။")
    job_rows = [j for j in _usage_jobs(_read_usage())
                if j["status"] != "superseded"]
    users = {}
    for j in job_rows:
        u = users.setdefault(j["user"],
                             {"user": j["user"], "jobs": 0, "completed": 0,
                              "failed": 0, "cancelled": 0, "running": 0,
                              "unknown": 0, "total_duration_sec": 0.0,
                              "modes": {}, "mode_stats": {}, "last_time": 0})
        u["jobs"] += 1
        st = j["status"]
        # v1400: per-mode attempts for the owner summary table
        # (ထုတ်သည့်အမျိုးအစား column) — all statuses, not completed-only.
        ms = u["mode_stats"].setdefault(
            j["mode"], {"jobs": 0, "completed": 0, "failed": 0,
                        "cancelled": 0, "running": 0, "unknown": 0})
        ms["jobs"] += 1
        ms[st if st in ("completed", "failed", "cancelled", "unknown")
           else "running"] += 1
        if st == "completed":
            u["completed"] += 1
            # Only completed videos count toward video total / modes.
            u["total_duration_sec"] = round(
                u["total_duration_sec"] + j["duration_sec"], 1)
            u["modes"][j["mode"]] = u["modes"].get(j["mode"], 0) + 1
        elif st in ("failed", "cancelled", "unknown"):
            u[st] += 1
        else:
            u["running"] += 1
        u["last_time"] = max(u["last_time"], j["time"])
    totals = {k: sum(u[k] for u in users.values())
              for k in ("jobs", "completed", "failed", "cancelled",
                        "running", "unknown")}
    return {"ok": True, "total_users": len(users),
            "total_duration_sec": round(sum(
                u["total_duration_sec"] for u in users.values()), 1),
            "total_jobs": totals["jobs"],
            "total_completed": totals["completed"],
            "total_failed": totals["failed"],
            "total_cancelled": totals["cancelled"],
            "total_running": totals["running"],
            "total_unknown": totals["unknown"],
            "durable": _usage_durable_configured(),
            "durable_ok": bool(_usage_sync_state.get("ok")),
            "users": sorted(users.values(),
                            key=lambda x: (-x["completed"], -x["jobs"])),
            "recent": job_rows[-50:][::-1]}

@app.get("/api/health")
def health():
    _cleanup_old_history()  # throttled; keeps 24h History rule on wake
    return {"ok": True, "version": VERSION, "history_ttl_hours": HISTORY_TTL_SEC // 3600,
            "ffmpeg_threads": FFMPEG_THREADS, "tts_workers": TTS_WORKERS,
            "heavy_busy": _heavy_lock.locked(),
            "whisper_loaded": _whisper_model is not None,
            "whisper_model": WHISPER_MODEL,
            "mock_transcript": MOCK_TRANSCRIPT, "providers": PROVIDERS, "settings": True, "assemblyai": True, "brand_logo": True, "phone_render": True, "phone_first": True, "result_page": True,
            "voices": VOICE_LABELS, "clone_server": True, "usage_owner_only": True, "usage_owner_set": _owner_code_is_set(), "usage_durable": _usage_durable_configured(), "usage_durable_ok": bool(_usage_sync_state.get("ok")),
            "clone_base": CLONE_BASE, "clone_strict": True, "clone_voice": "voice10", "clone_permanent": "replicavox-free", "clone_chunk_chars": CLONE_CHUNK_CHARS, "clone_workers": CLONE_WORKERS, "max_upload_mb": MAX_UPLOAD_MB, "long_max_upload_mb": LONG_MAX_UPLOAD_MB, "ratios": list(RATIOS) + ["original"],
            "fits": FITS, "modes": MODES,
            "output_qualities": {k: {"label": v["label"], "preset": v["preset"], "crf": v["crf"], "ratios": v["ratios"]} for k, v in OUTPUT_QUALITIES.items()}, "sub_fonts": list(SUB_FONTS), "encoder": detect_encoder()}



@app.post("/api/settings/test-assemblyai")
def test_assemblyai(x_assemblyai_key: str = Header("")):
    if not x_assemblyai_key.strip():
        raise HTTPException(400, "AssemblyAI Key အရင် ထည့်ပါ။")
    try:
        r = httpx.get(f"{ASSEMBLYAI_BASE}/v2/transcript",
                      headers={"authorization": x_assemblyai_key.strip()},
                      params={"limit": 1}, timeout=30)
    except Exception:
        raise HTTPException(502, "AssemblyAI ဆက်သွယ်လို့ မရပါ — အင်တာနက် စစ်ပါ။")
    if r.status_code == 200:
        return {"ok": True, "message": "✅ AssemblyAI Key အလုပ်လုပ်ပါတယ်။"}
    if r.status_code in (401, 403):
        raise HTTPException(400, "❌ AssemblyAI Key မှားနေပါတယ် — ပြန်စစ်ပြီး ကူးထည့်ပါ။")
    raise HTTPException(502, f"AssemblyAI error {r.status_code} — ခဏနေမှ ထပ်စမ်းပါ။")


@app.post("/api/settings/test-gemini")
def test_gemini(x_gemini_key: str = Header("")):
    if not x_gemini_key.strip():
        raise HTTPException(400, "Gemini Key အရင် ထည့်ပါ။")
    try:
        r = httpx.get("https://generativelanguage.googleapis.com/v1beta/models",
                      headers={"x-goog-api-key": x_gemini_key.strip()},
                      timeout=30)
    except Exception:
        raise HTTPException(502, "Gemini ဆက်သွယ်လို့ မရပါ — အင်တာနက် စစ်ပါ။")
    if r.status_code == 200:
        return {"ok": True, "message": "✅ Gemini Key အလုပ်လုပ်ပါတယ်။"}
    if r.status_code in (400, 401, 403):
        raise HTTPException(400, "❌ Gemini Key မှားနေပါတယ် — ပြန်စစ်ပြီး ကူးထည့်ပါ။")
    raise HTTPException(502, f"Gemini error {r.status_code} — ခဏနေမှ ထပ်စမ်းပါ။")


@app.get("/api/settings/test-clone")
def test_clone(hf_token: str = "", clone_server_url: str = "",
               replicavox_key: str = "", replicavox_clone_id: str = ""):
    return clone_status(hf_token, clone_server_url, replicavox_key, replicavox_clone_id)


@app.post("/api/clone/setup-replicavox")
async def setup_replicavox(payload: dict):
    try:
        return await asyncio.to_thread(
            replicavox_setup, str((payload or {}).get("replicavox_key") or "").strip(),
            bool((payload or {}).get("consent")))
    except Exception as e:
        raise HTTPException(502, str(e))


@app.post("/api/clone/preflight")
async def clone_preflight_endpoint(payload: dict):
    """Called by the page BEFORE upload/render for voice01-40."""
    opts = clean_options((payload or {}).get("options") or payload or {})
    try:
        return await asyncio.to_thread(clone_preflight, opts)
    except Exception as e:
        raise HTTPException(502, str(e))


PREVIEW_NAMES = {"thiha": "သီဟ", "nilar": "နီလာ", "gtts": "Google",
                 **{k: v[0] for k, v in VOICE_VARIANTS.items()}}
_preview_lock = threading.Lock()


@app.get("/api/voice-preview")
def voice_preview(voice: str = "thiha", voice_speed_60: str = "1",
                  pitch: str = "4", clarity: str = "clear",
                  clone_enabled: str = "1", hf_token: str = "",
                  clone_server_url: str = "", replicavox_key: str = "",
                  replicavox_clone_id: str = ""):
    """Short sample in the SELECTED voice/settings. Never substitutes a
    different voice: if Thiha/Nilar (edge-tts) fails, return a Burmese
    error so the user knows, instead of playing Google voice as 'Thiha'."""
    opts = clean_options({"voice": voice, "voice_speed_60": voice_speed_60,
                          "pitch": pitch, "clarity": clarity,
                          "clone_enabled": clone_enabled, "hf_token": hf_token,
                          "clone_server_url": clone_server_url,
                          "replicavox_key": replicavox_key,
                          "replicavox_clone_id": replicavox_clone_id})
    key = hashlib.sha1(json.dumps(
        {"v": VERSION, "variant": voice_variant(opts),
         **{k: opts[k] for k in ("voice", "voice_speed_60", "pitch",
                                 "clarity", "clone_enabled",
                                 "replicavox_clone_id")}},
        sort_keys=True, default=str).encode()).hexdigest()[:16]
    cache = Path(os.environ.get("RECAP_PREVIEW_DIR",
                                "/tmp/recap-voice-preview"))
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"preview_{key}.mp3"
    if out.exists() and out.stat().st_size > 500:
        return FileResponse(out, media_type="audio/mpeg",
                            filename="voice-preview.mp3")
    text = (f"မင်္ဂလာပါ၊ ဒါက {PREVIEW_NAMES[opts['voice']]}အသံ "
            "အစမ်းနားထောင်တာပါ။")
    with _preview_lock:
        if out.exists() and out.stat().st_size > 500:
            return FileResponse(out, media_type="audio/mpeg",
                                filename="voice-preview.mp3")
        raw = cache / f"raw_{key}.mp3"
        used_voice = opts["voice"]
        try:
            if clone_wanted(opts):
                # Preview must be the REAL clone; on failure say so in
                # Burmese instead of playing Thiha as if it were clone.
                used_voice = _synth_clone(text, opts, raw)
            else:
                _synth_one(text, opts, raw,
                           force_gtts=opts["voice"] == "gtts")
        except Exception as e:
            raw.unlink(missing_ok=True)
            _what = (CLONE_LABELS[opts["voice"]] if clone_wanted(opts)
                     else VOICE_LABELS[opts["voice"]])
            raise HTTPException(
                502, f"⚠️ {_what} အစမ်းအသံ ထုတ်လို့ မရပါ — "
                     f"Clone Server တန်းစီ ကြာနေနိုင်ပါတယ်၊ "
                     f"Thiha အသံနဲ့ အစားထိုး မဖွင့်ထားပါ။ "
                     f"ခဏနေမှ ထပ်နှိပ်ကြည့်ပါ။ ({e})")
        # Trim head/tail silence so measured duration = actual speech;
        # segment out_dur then matches narration exactly (no drift).
        af = tts_audio_chain(opts, used_voice)
        with _audio_ffmpeg_sem:
            r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                     "-threads", "1", "-i", str(raw), "-af", af,
                     "-ac", "1", "-ar", "48000", "-codec:a", "libmp3lame",
                     "-b:a", "96k", str(out)])
        raw.unlink(missing_ok=True)
        if r.returncode != 0 or not out.exists() or out.stat().st_size < 500:
            out.unlink(missing_ok=True)
            raise HTTPException(500, "အစမ်းအသံဖိုင် ပြောင်းလို့ မရပါ။")
    return FileResponse(out, media_type="audio/mpeg",
                        filename="voice-preview.mp3")



def _check_duration(path: Path, opts: dict | None = None) -> None:
    dur = probe_duration(path)
    if opts and opts.get("mode") == "aiscript":
        if dur <= 1800 + 1:
            return
        raise HTTPException(400, f"AI Script Recap က ၃၀ မိနစ် အထိပဲ ရပါတယ် (ဒီ Video {int(dur // 60)} မိနစ်)။ Long Recap သုံးပါ။")
    if opts and opts.get("mode") == "long":
        if dur <= LONG_MAX_DURATION_SEC + 1:
            return
        raise HTTPException(
            400, f"Long Recap က ၂ နာရီ အထိပဲ ရပါတယ် (ဒီ Video {int(dur // 60)} မိနစ်)။")
    if dur <= MAX_DURATION_SEC + 1:
        return
    if opts:  # a trim window inside 10 min is fine
        a = float(opts.get("trim_start") or 0)
        b = float(opts.get("trim_end") or 0)
        if b > a and b - a <= MAX_DURATION_SEC:
            return
    raise HTTPException(
        400, f"Video က {int(dur // 60)} မိနစ် {int(dur % 60)} စက္ကန့် ရှိပါတယ် — "
             "11 မိနစ် (10:59) အထိပဲ ရပါတယ်။ Trim နဲ့ 11 မိနစ်အတွင်း ဖြတ်ပြီး စမ်းပါ။")


# ------------------------------------------------- chunked resumable upload
# Single 12 MB POSTs died at 0% on the user's VPN/mobile network even after
# 3 whole-file retries. 1 MB chunks with per-chunk retry + resume mean a
# dropped connection only re-sends the chunk in flight.

def _chunk_dir(up_id: str) -> Path:
    return JOBS_DIR / "_chunk_uploads" / re.sub(r"[^a-f0-9]", "", up_id)


def _chunk_meta(up_id: str) -> dict | None:
    with jobs_lock:
        meta = dict(chunk_uploads.get(up_id) or {})
    if meta:
        return meta
    mf = _chunk_dir(up_id) / "meta.json"
    if mf.exists():
        try:
            return json.loads(mf.read_text())
        except Exception:
            return None
    return None


def _chunk_received(up_id: str, total: int) -> list[int]:
    cdir = _chunk_dir(up_id) / "chunks"
    if not cdir.exists():
        return []
    got = []
    for f in cdir.glob("*.part"):
        try:
            idx = int(f.stem)
        except ValueError:
            continue
        if 0 <= idx < total and f.stat().st_size > 0:
            got.append(idx)
    return sorted(got)


@app.post("/api/upload-chunk/init")
async def chunk_init(payload: dict):
    filename = str((payload or {}).get("filename") or "")
    try:
        size = int((payload or {}).get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    if not filename.lower().endswith((".mp4", ".mov", ".mkv", ".m4v", ".webm")):
        raise HTTPException(400, "MP4 / MOV / MKV Video ဖိုင်ပဲ တင်လို့ရပါတယ်။")
    if size <= 0:
        raise HTTPException(400, "Video ဖိုင် အရွယ် မမှန်ပါ။")
    # Mode may not be chosen yet when the file is inserted (preview /
    # safety upload), so chunk init accepts the Long limit; the mode
    # limit is enforced again at job creation.
    _check_upload_size(size, "long")
    _disk_guard(size * 2)  # chunks + assembled file coexist at complete
    up_id = uuid.uuid4().hex[:12]
    total = (size + CHUNK_SIZE - 1) // CHUNK_SIZE
    meta = {"upload_id": up_id, "filename": filename, "size": size, "mode": str((payload or {}).get("mode") or ""),
            "chunk_size": CHUNK_SIZE, "total_chunks": total,
            "created": time.time()}
    work = _chunk_dir(up_id)
    (work / "chunks").mkdir(parents=True, exist_ok=True)
    (work / "meta.json").write_text(json.dumps(meta))
    with jobs_lock:
        chunk_uploads[up_id] = meta
    return {**meta, "received": []}


@app.get("/api/upload-chunk/{up_id}")
def chunk_status(up_id: str):
    meta = _chunk_meta(up_id)
    if not meta:
        # already completed (assembled into preview dir)?
        cands = sorted(_preview_dir(up_id).glob("source.*")) \
            if _preview_dir(up_id).exists() else []
        if cands:
            return {"upload_id": up_id, "complete": True,
                    "size": cands[0].stat().st_size}
        raise HTTPException(404, "Upload မတွေ့ပါ — အစက ပြန်တင်ပါ။")
    received = _chunk_received(up_id, meta["total_chunks"])
    return {**meta, "received": received, "complete": False,
            "received_bytes": sum(
                min(meta.get("chunk_size") or CHUNK_SIZE,
                    meta["size"] - i * (meta.get("chunk_size") or CHUNK_SIZE))
                for i in received)}


@app.post("/api/upload-chunk/{up_id}/complete")
async def chunk_complete(up_id: str, request: Request):
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    want_preview = bool((payload or {}).get("preview"))
    meta = _chunk_meta(up_id)
    if not meta:
        cands = sorted(_preview_dir(up_id).glob("source.*")) \
            if _preview_dir(up_id).exists() else []
        if cands:  # idempotent re-complete
            return {"upload_id": up_id, "status": "ready",
                    "size": cands[0].stat().st_size}
        raise HTTPException(404, "Upload မတွေ့ပါ — အစက ပြန်တင်ပါ။")
    total = meta["total_chunks"]
    received = _chunk_received(up_id, total)
    if len(received) != total:
        missing = [i for i in range(total) if i not in set(received)]
        raise HTTPException(400, f"Chunk {len(missing)} ခု လိုနေသေးတယ် — ဆက်တင်ပါ။")
    # Assemble into the preview-upload dir so job creation reuses it via
    # the existing upload_id path with no second upload.
    work = _preview_dir(up_id)
    work.mkdir(parents=True, exist_ok=True)
    src = work / ("source" + Path(meta["filename"]).suffix.lower())
    cdir = _chunk_dir(up_id) / "chunks"
    written = 0
    with src.open("wb") as out:
        for i in range(total):
            with (cdir / f"{i:06d}.part").open("rb") as cf:
                shutil.copyfileobj(cf, out, 1024 * 1024)
            written += (cdir / f"{i:06d}.part").stat().st_size
    if written != meta["size"] or src.stat().st_size != meta["size"]:
        raise HTTPException(400, "ဖိုင် ပေါင်းတာ မပြည့်စုံပါ — ပြန်တင်ပါ။")
    if probe_duration(src) <= 0:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(_chunk_dir(up_id), ignore_errors=True)
        raise HTTPException(400, "Video ဖိုင် ဖတ်လို့ မရပါ။")
    try:
        # Upload stage: accept up to Long max (mode may be picked after
        # insert); job creation enforces the chosen mode's duration.
        _check_duration(src, {"mode": "long"})
    except HTTPException:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(_chunk_dir(up_id), ignore_errors=True)
        raise
    shutil.rmtree(_chunk_dir(up_id), ignore_errors=True)
    with jobs_lock:
        chunk_uploads.pop(up_id, None)
    if want_preview:
        _set_preview(up_id, status="queued", percent=0,
                     filename=meta["filename"], size=meta["size"])
        threading.Thread(target=_transcode_preview,
                         args=(up_id, src, work), daemon=True).start()
        return {"upload_id": up_id, "status": "queued",
                "size": meta["size"]}
    _set_preview(up_id, status="uploaded", percent=100,
                 filename=meta["filename"], size=meta["size"])
    return {"upload_id": up_id, "status": "ready", "size": meta["size"]}


@app.post("/api/upload-chunk/{up_id}/{index}")
async def chunk_put(up_id: str, index: int, request: Request):
    meta = _chunk_meta(up_id)
    if not meta:
        raise HTTPException(404, "Upload မတွေ့ပါ — အစက ပြန်တင်ပါ။")
    total = meta["total_chunks"]
    if index < 0 or index >= total:
        raise HTTPException(400, "Chunk နံပါတ် မမှန်ပါ။")
    # v1000: chunk_size is per-upload so an old 1 MB resume still works
    # after the server default grew to 2 MB.
    csize = meta.get("chunk_size") or CHUNK_SIZE
    expected = min(csize, meta["size"] - index * csize)
    data = await request.body()
    if len(data) != expected:
        raise HTTPException(400, f"Chunk မပြည့်စုံပါ ({len(data)}/{expected}) — ပြန်တင်ပါ။")
    cdir = _chunk_dir(up_id) / "chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    # Unique tmp per attempt: 4 parallel chunks (and a retry racing a
    # timed-out attempt of the same index) must never share a tmp file.
    tmp = cdir / f"{index:06d}.{uuid.uuid4().hex[:8]}.tmp"

    def _write():
        tmp.write_bytes(data)
        tmp.replace(cdir / f"{index:06d}.part")

    try:
        # Disk write off the event loop so parallel chunks truly overlap.
        await asyncio.to_thread(_write)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    received = _chunk_received(up_id, total)
    return {"ok": True, "index": index, "received_count": len(received),
            "total_chunks": total}


# ------------------------------------------------------- preview proxy
# Whole-video preview for phones that cannot decode the source codec:
# upload once -> low-res H.264 proxy -> watch/seek in editor -> the SAME
# uploaded original is reused for the job on Start (no second upload).

def _preview_dir(up_id: str) -> Path:
    return JOBS_DIR / "_preview_uploads" / re.sub(r"[^a-f0-9]", "", up_id)


def _set_preview(up_id: str, **kw) -> None:
    with jobs_lock:
        preview_uploads.setdefault(up_id, {}).update(kw)


def _transcode_preview(up_id: str, src: Path, work: Path) -> None:
    # v2300: preview must never block a real job. If heavy work is
    # running, skip the proxy transcode (poster frame still shows);
    # queueing it ahead of render added minutes on Render free.
    try:
        if src.stat().st_size > MAX_UPLOAD_MB * 1024 * 1024:
            # >200MB Long file: full proxy transcode would eat disk/time;
            # poster frame (partial) is enough to align blur/crop.
            _set_preview(up_id, status="poster-only", percent=100,
                         duration=round(probe_duration(src), 1))
            return
    except Exception:
        pass
    if not _heavy_lock.acquire(blocking=False):
        _set_preview(up_id, status="skipped-busy", percent=0)
        return
    try:
        _transcode_preview_inner(up_id, src, work)
    finally:
        _heavy_lock.release()


def _transcode_preview_inner(up_id: str, src: Path, work: Path) -> None:
    try:
        dur = probe_duration(src)
        w, h = probe_size(src)
        _set_preview(up_id, status="transcoding", percent=1,
                     duration=round(dur, 1), width=w, height=h)
        # poster frame first, so positioning is visible while transcoding
        run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
             "-threads", "1", "-ss", "1", "-i", str(src), "-frames:v", "1",
             "-vf", "scale='min(480,iw)':-2", "-q:v", "4",
             str(work / "poster.jpg")], timeout=120)
        out = work / "preview.mp4"
        cmd = ["ffmpeg", "-nostats", "-loglevel", "error", "-y",
               "-threads", str(FFMPEG_THREADS), "-i", str(src),
               "-map", "0:v:0", "-map", "0:a:0?",
               "-vf", "scale='min(270,iw)':-2:flags=fast_bilinear", "-r", "15",
               "-filter_threads", str(FFMPEG_THREADS),
               "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
               "-threads", str(FFMPEG_THREADS),
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "48k",
               "-movflags", "+faststart", "-progress", "pipe:1",
               "-nostats", str(out)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("out_time_ms=") and dur > 0:
                try:
                    sec = int(line.split("=", 1)[1]) / 1_000_000
                except ValueError:
                    continue
                _set_preview(up_id, percent=min(
                    99, max(1, int(sec / dur * 100))))
        proc.wait(timeout=7200)
        if proc.returncode != 0 or not out.exists() or out.stat().st_size < 1000:
            _set_preview(up_id, status="error", percent=0,
                         error="Preview Video ပြင်လို့ မရပါ — "
                               "▶ စတင်ထုတ်မယ် နှိပ်ပြီး ဆက်လုပ်လို့ ရပါတယ်။")
            return
        _set_preview(up_id, status="ready", percent=100)
    except Exception as e:  # never crash the server for a preview
        _set_preview(up_id, status="error", percent=0,
                     error=f"Preview Video ပြင်လို့ မရပါ ({e}) — "
                           "▶ စတင်ထုတ်မယ် နှိပ်လို့ ရပါတယ်။")


@app.post("/api/preview-upload")
async def preview_upload(video: UploadFile = File(...)):
    name = (video.filename or "").lower()
    if not name.endswith((".mp4", ".mov", ".mkv", ".m4v", ".webm")):
        raise HTTPException(400, "MP4 / MOV / MKV Video ဖိုင်ပဲ တင်လို့ရပါတယ်။")
    up_id = uuid.uuid4().hex[:12]
    work = _preview_dir(up_id)
    work.mkdir(parents=True, exist_ok=True)
    src = work / ("source" + Path(name).suffix)
    size = 0
    try:
        with src.open("wb") as f:
            while chunk := await video.read(1024 * 1024):
                size += len(chunk)
                _check_upload_size(size, "long")
                f.write(chunk)
    except HTTPException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    if size < 1000 or probe_duration(src) <= 0:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(400, "Video ဖိုင် ဖတ်လို့ မရပါ။")
    try:
        _check_duration(src, {"mode": "long"})
    except HTTPException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    _set_preview(up_id, status="queued", percent=0,
                 filename=video.filename, size=size)
    threading.Thread(target=_transcode_preview, args=(up_id, src, work),
                     daemon=True).start()
    return {"upload_id": up_id, "status": "queued"}


@app.get("/api/preview-upload/{up_id}")
def preview_status(up_id: str):
    with jobs_lock:
        st = dict(preview_uploads.get(up_id) or {})
    if not st:
        # server restarted: infer from files on disk
        work = _preview_dir(up_id)
        if (work / "preview.mp4").exists():
            st = {"status": "ready", "percent": 100}
        elif work.exists():
            st = {"status": "transcoding", "percent": 1}
        else:
            raise HTTPException(404, "Preview မတွေ့ပါ — ပြန်တင်ပါ။")
    st["upload_id"] = up_id
    st["poster"] = (_preview_dir(up_id) / "poster.jpg").exists()
    return st


@app.get("/api/preview-upload/{up_id}/poster")
def preview_poster(up_id: str):
    path = _preview_dir(up_id) / "poster.jpg"
    if not path.exists():
        raise HTTPException(404, "Preview ပုံ မရသေးပါ။")
    return FileResponse(path, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})


@app.get("/api/preview-upload/{up_id}/video")
def preview_video(up_id: str):
    path = _preview_dir(up_id) / "preview.mp4"
    if not path.exists():
        raise HTTPException(404, "Preview Video မရသေးပါ။")
    # FileResponse honours Range requests (seeking in the editor)
    return FileResponse(path, media_type="video/mp4",
                        filename="preview.mp4",
                        headers={"Cache-Control": "no-store"})


@app.post("/api/preview-frame")
async def preview_frame(video: UploadFile = File(...),
                        time_sec: float = Form(1.0),
                        t: float = Form(-1.0)):
    """Extract one JPEG frame server-side for phones whose browser cannot
    decode the video codec (e.g. HEVC), so crop/subtitle/blur positioning
    is visible. The uploaded file is used once and deleted; nothing is
    stored and Start is never blocked by this."""
    name = (video.filename or "").lower()
    if not name.endswith((".mp4", ".mov", ".mkv", ".m4v", ".webm")):
        raise HTTPException(400, "MP4 / MOV / MKV Video ဖိုင်ပဲ တင်လို့ရပါတယ်။")
    at = t if t >= 0 else time_sec
    at = min(max(float(at or 0), 0.0), 3600.0)
    work = JOBS_DIR / "_preview" / uuid.uuid4().hex[:12]
    work.mkdir(parents=True, exist_ok=True)
    try:
        src = work / ("source" + Path(name).suffix)
        size = 0
        with src.open("wb") as f:
            while chunk := await video.read(1024 * 1024):
                size += len(chunk)
                _check_upload_size(size, "long")
                f.write(chunk)
        if size < 1000:
            raise HTTPException(400, "Video ဖိုင် ဖတ်လို့ မရပါ။")
        out = work / "frame.jpg"

        def _extract() -> tuple[int, int, bool]:
            # Heavy slot + worker thread: decoding a 4K/HEVC frame must
            # neither stack onto a running render nor block the event
            # loop (status polls / health) while it runs.
            with heavy_slot():
                w0, h0 = probe_size(src)
                vf = "scale='min(720,iw)':-2"
                for seek in (at, 0.0):
                    r = run(["ffmpeg", "-nostats", "-loglevel", "error",
                             "-y", "-threads", "1", "-ss", f"{seek:.2f}",
                             "-i", str(src), "-frames:v", "1", "-vf", vf,
                             "-q:v", "3", str(out)], timeout=120)
                    if (r.returncode == 0 and out.exists()
                            and out.stat().st_size > 500):
                        return w0, h0, True
                    out.unlink(missing_ok=True)
                return w0, h0, False

        src_w, src_h, ok = await asyncio.to_thread(_extract)
        if not ok:
            raise HTTPException(400, "Preview ပုံ ထုတ်လို့ မရပါ — "
                                     "▶ စတင်ထုတ်မယ် နှိပ်ပြီး ဆက်လုပ်လို့ ရပါတယ်။")
        data = out.read_bytes()
        return Response(content=data, media_type="image/jpeg", headers={
            "Cache-Control": "no-store",
            "X-Source-Width": str(src_w), "X-Source-Height": str(src_h)})
    finally:
        shutil.rmtree(work, ignore_errors=True)



_poster_sem = threading.Semaphore(1)
# Poster cache: same head+tail slices re-selected/re-fetched return the
# same JPEG instantly instead of re-running ffmpeg (and possibly
# failing the 2nd time). Keyed by content hash, LRU-capped.
_poster_cache: dict[str, tuple[bytes, int, int]] = {}
_poster_cache_lock = threading.Lock()
_POSTER_CACHE_MAX = 8


@app.post("/api/preview-frame-partial")
async def preview_frame_partial(head: UploadFile = File(...),
                                tail: UploadFile | None = File(None),
                                total_size: int = Form(0),
                                filename: str = Form(""),
                                time_sec: float = Form(1.0)):
    """Poster frame from ONLY the head+tail slices of the video.

    When the phone cannot decode the codec (black preview) the editor
    needs one visible frame NOW to align the blur box over the original
    subtitles -- uploading the whole file + transcoding a proxy first
    leaves a black box for minutes. Head (first seconds of mdat) + tail
    (moov index, usually at the end) reassembled as a sparse file is
    enough for ffmpeg to decode the frame at ~1s in most MP4/MOV files.
    Nothing is stored; failure is silent on the client and the full
    preview-proxy upload continues as before."""
    name = (filename or head.filename or "").lower()
    if not name.endswith((".mp4", ".mov", ".mkv", ".m4v", ".webm")):
        raise HTTPException(400, "MP4 / MOV / MKV Video ဖိုင်ပဲ တင်လို့ရပါတယ်။")
    limit = 16 * 1024 * 1024
    head_data = await head.read(limit + 1)
    tail_data = await tail.read(limit + 1) if tail is not None else b""
    if len(head_data) > limit or len(tail_data) > limit:
        raise HTTPException(413, "Preview အပိုင်း ကြီးနေပါတယ်။")
    if len(head_data) < 1000:
        raise HTTPException(400, "Video ဖိုင် ဖတ်လို့ မရပါ။")
    total = int(total_size or 0)
    if total < len(head_data) or total > LONG_MAX_UPLOAD_MB * 1024 * 1024:
        total = len(head_data) + len(tail_data)
    at = min(max(float(time_sec or 1.0), 0.0), 60.0)
    cache_key = hashlib.sha256(
        name.encode() + b"|" + str(total).encode() + b"|"
        + f"{at:.1f}".encode() + b"|" + head_data + tail_data
    ).hexdigest()
    with _poster_cache_lock:
        hit = _poster_cache.pop(cache_key, None)
        if hit is not None:
            _poster_cache[cache_key] = hit  # LRU touch
    if hit is not None:
        data, cw, ch = hit
        return Response(content=data, media_type="image/jpeg", headers={
            "Cache-Control": "private, max-age=3600",
            "X-Source-Width": str(cw), "X-Source-Height": str(ch),
            "X-Poster-Cache": "hit"})
    work = JOBS_DIR / "_preview" / uuid.uuid4().hex[:12]
    work.mkdir(parents=True, exist_ok=True)
    try:
        src = work / ("source" + Path(name).suffix)
        with src.open("wb") as f:
            f.write(head_data)
            if tail_data and total > len(head_data):
                f.seek(max(len(head_data), total - len(tail_data)))
                f.write(tail_data)
                f.truncate(total)
        out = work / "frame.jpg"

        def _extract() -> tuple[int, int, bool]:
            # One poster decode at a time, threads=1, but NOT behind the
            # heavy slot: a single frame must not queue behind a render.
            if not _poster_sem.acquire(timeout=20):
                return 0, 0, None  # busy: client retries (503)
            try:
                w0, h0 = probe_size(src)
                vf = "scale='min(720,iw)':-2"
                for seek in (at, 0.0, 2.0, 5.0):
                    try:
                        r = run(["ffmpeg", "-nostats", "-loglevel", "error",
                                 "-y", "-threads", "1",
                                 "-fflags", "+discardcorrupt+genpts",
                                 "-err_detect", "ignore_err",
                                 "-ss", f"{seek:.2f}", "-i", str(src),
                                 "-frames:v", "1", "-vf", vf,
                                 "-q:v", "3", str(out)], timeout=60)
                    except subprocess.TimeoutExpired:
                        continue
                    if (r.returncode == 0 and out.exists()
                            and out.stat().st_size > 500):
                        return w0, h0, True
                    out.unlink(missing_ok=True)
                return w0, h0, False
            finally:
                _poster_sem.release()

        src_w, src_h, ok = await asyncio.to_thread(_extract)
        if ok is None:
            raise HTTPException(503, "Preview ပုံ ထုတ်တာ အလုပ်များနေပါတယ် — "
                                     "ခဏနေရင် အလိုအလျောက် ပြန်ကြိုးစားပါမယ်။")
        if not ok:
            raise HTTPException(400, "Preview ပုံ ထုတ်လို့ မရသေးပါ။")
        data = out.read_bytes()
        with _poster_cache_lock:
            _poster_cache[cache_key] = (data, src_w, src_h)
            while len(_poster_cache) > _POSTER_CACHE_MAX:
                _poster_cache.pop(next(iter(_poster_cache)))
        return Response(content=data, media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=3600",
                                 "X-Source-Width": str(src_w),
                                 "X-Source-Height": str(src_h),
                                 "X-Poster-Cache": "miss"})
    finally:
        shutil.rmtree(work, ignore_errors=True)


@app.post("/api/link-download")
async def link_download(payload: dict):
    url = str((payload or {}).get("url") or "").strip()
    if not re.match(r"https?://", url) or not any(
            d in url for d in ("tiktok.com", "youtube.com", "youtu.be")):
        raise HTTPException(400, "TikTok / YouTube Link ပဲ ထည့်လို့ရပါတယ်။")
    dl_id = uuid.uuid4().hex[:12]
    work = JOBS_DIR / "_links" / dl_id
    work.mkdir(parents=True, exist_ok=True)
    out = work / "source.mp4"
    def _download():
        # yt-dlp merge is an ffmpeg job: queue it like other heavy work
        # and keep it off the event loop. v3300: safe format/client
        # retries (no cookies) — YouTube often blocks the default.
        attempts = [
            ["-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/best"],
            ["-f", "best[ext=mp4]/best",
             "--extractor-args", "youtube:player_client=android,web"],
            ["-f", "best",
             "--extractor-args", "youtube:player_client=ios,web"],
        ]
        last = None
        with heavy_slot():
            for extra in attempts:
                last = run(["yt-dlp", "--no-playlist", "--no-warnings",
                            "--max-filesize", f"{LONG_MAX_UPLOAD_MB}M", *extra,
                            "--merge-output-format", "mp4",
                            "-o", str(out), url], timeout=600)
                if last.returncode == 0 and out.exists() \
                        and probe_duration(out) > 0:
                    return last
                out.unlink(missing_ok=True)
            return last

    try:
        r = await asyncio.to_thread(_download)
    except FileNotFoundError:
        raise HTTPException(500, "yt-dlp မသွင်းရသေးပါ — Video ဖိုင် တိုက်ရိုက် တင်ပါ။")
    if r.returncode != 0 or not out.exists() or probe_duration(out) <= 0:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(400, "Link ကနေ ဒေါင်းလို့ မရပါ — YouTube/TikTok က "
                                 "Server ကို ပိတ်ထားနိုင်ပါတယ်။ Video ကို ဖုန်းထဲ "
                                 "ဒေါင်းပြီး ဖိုင်အဖြစ် တိုက်ရိုက် တင်ပါ (အသေချာဆုံးပါ)။")
    return {"download_id": dl_id, "filename": "link-video.mp4",
            "duration": round(probe_duration(out), 1)}


@app.get("/api/link-download/{dl_id}/video")
def link_video(dl_id: str):
    path = JOBS_DIR / "_links" / re.sub(r"[^a-f0-9]", "", dl_id) / "source.mp4"
    if not path.exists():
        raise HTTPException(404, "Link Video မတွေ့ပါ။")
    return FileResponse(path, media_type="video/mp4", filename="link-video.mp4")


@app.post("/api/jobs")
async def create_job(video: UploadFile | None = File(None),
                     download_id: str = Form(""),
                     upload_id: str = Form(""),
                     api_key: str = Form(""), model: str = Form(""),
                     provider: str = Form("gemini"),
                     ratio: str = Form("9:16"), fit: str = Form("blur"),
                     voice: str = Form("thiha"), speed: str = Form(""),
                     clone_enabled: str = Form("1"), hf_token: str = Form(""), clone_server_url: str = Form(""), replicavox_key: str = Form(""), replicavox_clone_id: str = Form(""),
                     voice_speed_60: str = Form(""),
                     clarity: str = Form("clear"), pitch: str = Form("4"),
                     gap_speed: str = Form("auto"),  # legacy, ignored: gaps are automatic
                     render_preset: str = Form("fast"),
                     output_quality: str = Form("fast"),
                     mode: str = Form("pro"),
                     long_target_sec: str = Form("360"),
                     translation_mode: str = Form("manual"),
                     blur_count: str = Form("0"), blur_full: str = Form("1"),
                     blur_enabled: str = Form(""),
                     blur_x: str = Form("-1"), blur_y: str = Form("-1"),
                     blur_w: str = Form("-1"), blur_h: str = Form("-1"),
                     blur_width_pct: str = Form("100"),
                     blur_left_pct: str = Form("0"),
                     blur_height_pct: str = Form("10"),
                     blur_bottom_pct: str = Form("31"),
                     watermark_on: str = Form("1"),
                     watermark_text: str = Form("Y&SRECAP"),
                     watermark_size: str = Form("30"),
                     watermark_opacity: str = Form("25"),
                     watermark_mode: str = Form("fixed"),
                     watermark_x: str = Form("-1"),
                     watermark_y: str = Form("-1"),
                     sub_font: str = Form("a13"),
                     sub_size: str = Form("52"),
                     sub_color: str = Form("#ffffff"),
                     sub_outline: str = Form("3"),
                     sub_outline_color: str = Form("#000000"),
                     sub_bottom_pct: str = Form("31"),
                     sub_align: str = Form("center"),
                     sub_pos_x: str = Form("-1"),
                     sub_pos_y: str = Form("-1"),
                     crop_x: str = Form("0"), crop_y: str = Form("0"),
                     crop_w: str = Form("0"), crop_h: str = Form("0"),
                     zoom: str = Form("1.03"), hflip: str = Form("0"),
                     video_speed_pct: str = Form("100"),
                     brightness: str = Form("0"), contrast: str = Form("1"),
                     saturation: str = Form("1"), hue: str = Form("0"),
                     border_on: str = Form("0"),
                     border_color: str = Form("#000000"),
                     trim_start: str = Form("0"),
                     trim_end: str = Form("0"),
                     source_language: str = Form("auto"),
                     output_language: str = Form("my"),
                     brand_apply: str = Form("0"),
                     logo_on: str = Form("0"),
                     render_mode: str = Form("server"),
                     user_name: str = Form(""),
                     client_request_id: str = Form(""),
                     subtitle_font: UploadFile | None = File(None),
                     brand_logo: UploadFile | None = File(None),
                     x_assemblyai_key: str = Header(""),
                     x_gemini_key: str = Header("")):
    opts = clean_options({"ratio": ratio, "fit": fit, "voice": voice,
                          "clone_enabled": clone_enabled, "hf_token": hf_token, "clone_server_url": clone_server_url,
                          "replicavox_key": replicavox_key, "replicavox_clone_id": replicavox_clone_id,
                          "speed": speed, "voice_speed_60": voice_speed_60,
                          "clarity": clarity, "pitch": pitch,
                          "gap_speed": gap_speed,
                          "render_preset": render_preset,
                          "output_quality": output_quality, "mode": mode,
                          "long_target_sec": long_target_sec,
                          "translation_mode": translation_mode,
                          "blur_count": blur_count, "blur_full": blur_full,
                          "blur_enabled": blur_enabled,
                          "blur_x": blur_x, "blur_y": blur_y,
                          "blur_w": blur_w, "blur_h": blur_h,
                          "blur_width_pct": blur_width_pct,
                          "blur_left_pct": blur_left_pct,
                          "blur_height_pct": blur_height_pct,
                          "blur_bottom_pct": blur_bottom_pct,
                          "watermark_on": watermark_on,
                          "watermark_text": watermark_text,
                          "watermark_size": watermark_size,
                          "watermark_opacity": watermark_opacity,
                          "watermark_mode": watermark_mode,
                          "watermark_x": watermark_x,
                          "watermark_y": watermark_y,
                          "sub_font": sub_font, "sub_size": sub_size,
                          "sub_color": sub_color,
                          "sub_outline": sub_outline,
                          "sub_outline_color": sub_outline_color,
                          "sub_bottom_pct": sub_bottom_pct,
                          "sub_align": sub_align,
                          "sub_pos_x": sub_pos_x, "sub_pos_y": sub_pos_y,
                          "crop_x": crop_x, "crop_y": crop_y,
                          "crop_w": crop_w, "crop_h": crop_h,
                          "zoom": zoom, "hflip": hflip,
                          "video_speed_pct": video_speed_pct,
                          "brightness": brightness, "contrast": contrast,
                          "saturation": saturation, "hue": hue,
                          "border_on": border_on,
                          "border_color": border_color,
                          "trim_start": trim_start, "trim_end": trim_end,
                          "source_language": source_language,
                          "output_language": output_language,
                          "brand_apply": brand_apply, "logo_on": logo_on,
                          "render_mode": render_mode})
    # v0900 idempotency: the phone retries POST /api/jobs on 502; if the
    # first attempt actually created the job, return THAT job instead of
    # starting a duplicate heavy job on the 512MB server.
    _crid = re.sub(r"[^A-Za-z0-9_-]", "", client_request_id or "")[:64]
    if _crid:
        with jobs_lock:
            for _jid, _j in jobs.items():
                if (_j or {}).get("client_request_id") == _crid and \
                        _j.get("status") not in ("error", "cancelled") and \
                        time.time() - float(_j.get("created") or 0) < 21600:
                    return {"job_id": _jid, "deduped": True,
                            "options": _redact_secrets(_j.get("options") or {})}
    job_id = uuid.uuid4().hex[:12]
    work = JOBS_DIR / job_id
    work.mkdir(parents=True, exist_ok=True)
    dest = work / "source.mp4"
    _up_cands = []
    if upload_id:
        _up_dir = _preview_dir(upload_id)
        _up_cands = sorted(_up_dir.glob("source.*")) if _up_dir.exists() else []
    if _up_cands:
        _check_upload_size(_up_cands[0].stat().st_size, opts.get("mode"))
        # Reuse preview/chunk original. Hardlink first: a 2GB Long file
        # must not be duplicated on the small free disk.
        try:
            os.link(_up_cands[0], dest)
        except OSError:
            _disk_guard(_up_cands[0].stat().st_size)
            shutil.copyfile(_up_cands[0], dest)
    elif download_id:
        src = JOBS_DIR / "_links" / re.sub(r"[^a-f0-9]", "", download_id) / "source.mp4"
        if not src.exists():
            shutil.rmtree(work, ignore_errors=True)
            raise HTTPException(400, "Link Video မတွေ့ပါ — Link ကနေ ပြန်ဒေါင်းပါ။")
        _check_upload_size(src.stat().st_size, opts.get("mode"))
        try:
            os.link(src, dest)
        except OSError:
            shutil.copyfile(src, dest)
    elif video is not None and video.filename:
        if not video.filename.lower().endswith((".mp4", ".mov", ".mkv", ".m4v", ".webm")):
            shutil.rmtree(work, ignore_errors=True)
            raise HTTPException(400, "MP4 / MOV / MKV Video ဖိုင်ပဲ တင်လို့ရပါတယ်။")
        size = 0
        with dest.open("wb") as f:
            while chunk := await video.read(1024 * 1024):
                size += len(chunk)
                try:
                    _check_upload_size(size, opts.get("mode"))
                except HTTPException:
                    shutil.rmtree(work, ignore_errors=True)
                    raise
                f.write(chunk)
    else:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(400, "Preview Upload မတွေ့ပါ (Server Restart ဖြစ်သွားနိုင်ပါတယ်) — Video ဖိုင် ပြန်ရွေးပြီး စတင်ပါ။" if upload_id else "Video ဖိုင် ရွေးပါ၊ ဒါမှမဟုတ် Link ကနေ ဒေါင်းပါ။")
    _dur = probe_duration(dest)
    if _dur <= 0:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(400, "Video ဖိုင် ဖတ်လို့ မရပါ။")
    try:
        _check_duration(dest, opts)
    except HTTPException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    if subtitle_font is not None and subtitle_font.filename:
        ext = Path(subtitle_font.filename).suffix.lower()
        if ext not in (".ttf", ".otf"):
            shutil.rmtree(work, ignore_errors=True)
            raise HTTPException(400, "ကိုယ့်ဖောင့်က .ttf / .otf ဖိုင်ပဲ ထည့်လို့ရပါတယ်။")
        font_dest = work / f"custom_font{ext}"
        fsize = 0
        with font_dest.open("wb") as f:
            while chunk := await subtitle_font.read(1024 * 1024):
                fsize += len(chunk)
                if fsize > 10 * 1024 * 1024:
                    shutil.rmtree(work, ignore_errors=True)
                    raise HTTPException(400, "ဖောင့်ဖိုင်က 10MB ထက် ကြီးနေပါတယ်။")
                f.write(chunk)
        if fsize < 1000:
            shutil.rmtree(work, ignore_errors=True)
            raise HTTPException(400, "ဖောင့်ဖိုင် ဖတ်လို့ မရပါ — တခြား .ttf/.otf ဖိုင် စမ်းပါ။")
        opts["sub_font_file"] = font_dest.name
        opts["sub_font_family"] = parse_font_family(font_dest)
        opts["sub_font_bold"] = "bold" in subtitle_font.filename.lower()
    if brand_logo is not None and brand_logo.filename:
        ext = Path(brand_logo.filename).suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg"):
            shutil.rmtree(work, ignore_errors=True)
            raise HTTPException(400, "Logo က PNG / JPG ဖိုင်ပဲ တင်လို့ရပါတယ်။")
        logo_dest = work / f"brand_logo{ext}"
        lsize = 0
        with logo_dest.open("wb") as f:
            while chunk := await brand_logo.read(1024 * 1024):
                lsize += len(chunk)
                if lsize > 5 * 1024 * 1024:
                    shutil.rmtree(work, ignore_errors=True)
                    raise HTTPException(400, "Logo ဖိုင်က 5MB ထက် ကြီးနေပါတယ်။")
                f.write(chunk)
        if lsize < 100:
            shutil.rmtree(work, ignore_errors=True)
            raise HTTPException(400, "Logo ဖိုင် ဖတ်လို့ မရပါ။")
        opts["logo_file"] = logo_dest.name
        opts["logo_on"] = True
    _log_usage(user_name, opts.get("mode"), _dur, source="server",
               usage_id=job_id, status="started")
    set_job(job_id, status="queued", percent=0, step_label="စောင့်နေဆဲ",
            created=time.time(), client_request_id=_crid,
            options=_redact_secrets(opts), usage_user=_clean_user_name(user_name),
            usage_mode=opts.get("mode"), usage_duration=_dur)
    threading.Thread(target=run_job,
                     args=(job_id, dest, api_key, model, provider, opts,
                           x_assemblyai_key, x_gemini_key),
                     daemon=True).start()
    return {"job_id": job_id, "options": _redact_secrets(opts)}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job မတွေ့ပါ။")
        if job.get("status") in ("done", "error", "cancelled"):
            return {"ok": True, "status": job.get("status")}
        cancelled_jobs.add(job_id)
        job.update(status="cancelled", percent=0, step_label="ရပ်လိုက်ပါပြီ",
                   error="အလုပ်ကို ရပ်လိုက်ပါပြီ။", updated_at=time.time())
    _persist_job(job_id)
    with jobs_lock:
        _snap = dict(jobs.get(job_id) or {})
    if _snap.get("usage_user"):
        _log_usage(_snap.get("usage_user"), _snap.get("usage_mode"),
                   _snap.get("usage_duration"), source="server",
                   usage_id=job_id, status="cancelled")
    _drop_context(job_id)
    return {"ok": True, "status": "cancelled"}


@app.post("/api/jobs/{job_id}/translation")
async def submit_translation(job_id: str, payload: dict):
    ctx = job_contexts.get(job_id)
    with jobs_lock:
        job = jobs.get(job_id)
    if not ctx or not job:
        raise HTTPException(404, "Job မတွေ့ပါ — အစက ပြန်စပါ။")
    if job.get("status") != "awaiting_translation":
        raise HTTPException(400, "ဒီ Job က ဘာသာပြန် စောင့်နေတာ မဟုတ်ပါ။")
    with jobs_lock:  # atomic claim: double-tap cannot finish twice
        if (jobs.get(job_id) or {}).get("status") != "awaiting_translation":
            raise HTTPException(400, "ဒီ Job က ဘာသာပြန် စောင့်နေတာ မဟုတ်ပါ။")
        jobs[job_id]["status"] = "running"
    json_text = str((payload or {}).get("json_text") or "").strip()
    if not json_text:
        raise HTTPException(400, "ဘာသာပြန် JSON အရင် ထည့်ပါ။")
    try:
        narration = parse_translation(json_text, ctx["lines"],
                                      (ctx.get("opts") or {}).get("mode", "pro"),
                                      ctx.get("total") or 0,
                                      (ctx.get("opts") or {}).get("long_target_sec", 360))
        # Optional Gemini: only fill title/caption/hashtags the manual
        # JSON left out; manual values always win, failure keeps manual.
        try:
            raw = extract_json(json_text)
        except Exception:
            raw = {}
        if ctx.get("gemini_key") and not (raw.get("title") and raw.get("caption")
                                          and raw.get("hashtags")):
            try:
                texts = "\n".join(x["text"] for x in narration["segments"])[:6000]
                prompt = ("Write Burmese post details for this recap narration. "
                          "title: punchy, <=30 chars, no emoji/hashtags. caption: "
                          "ONE curiosity line, never reveal ending, exactly 1 emoji "
                          "at end. hashtags: exactly 5 Burmese tags, no #fyp. "
                          "Return STRICTLY JSON {\"title\":\"...\",\"caption\":\"...\","
                          "\"hashtags\":[\"#...\"]} only.\n\n" + texts)
                data = extract_json(_narration_gemini(
                    prompt, ctx["gemini_key"], PROVIDERS["gemini"]))
                t, c, tags = _clean_post_details(data, [])
                if not raw.get("title"): narration["title"] = t
                if not raw.get("caption"): narration["caption"] = c
                if not raw.get("hashtags"): narration["hashtags"] = tags
                narration.setdefault("log", []).append(
                    "Gemini နဲ့ Title/Caption/Hashtag အလိုအလျောက် ဖြည့်ထားပါတယ်။")
            except Exception:
                narration.setdefault("log", []).append(
                    "Gemini Title/Caption မရလို့ Manual JSON အတိုင်း သုံးမယ်။")
    except _CountMismatch as m:
        set_job(job_id, status="awaiting_translation")
        raise HTTPException(
            400, f"ဘာသာပြန် အရေအတွက် မကိုက်ပါ ({m.got}/{m.want} ကြောင်း) — "
                 f"translations ထဲမှာ စာကြောင်း {m.want} ကြောင်း အတိအကျ ပါရမယ်။")
    except RuntimeError as e:
        set_job(job_id, status="awaiting_translation")
        raise HTTPException(400, str(e) + " JSON ပုံစံ မှန်မမှန် စစ်ပါ။")
    # v1200: length/ending/act/payoff/sync are warnings only — never block submit.
    set_job(job_id, status="running", step_label="ဘာသာပြန် ရပြီ — ဆက်လုပ်နေဆဲ")
    threading.Thread(target=_finish_job, args=(job_id, narration),
                     daemon=True).start()
    return {"ok": True}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with jobs_lock:
        job = dict(jobs.get(job_id) or {})
    if not job:
        raise HTTPException(404, "Job မတွေ့ပါ။")
    now = time.time()
    if job.get("created"):
        job["age_sec"] = int(now - job["created"])
    if job.get("updated_at"):
        job["since_update_sec"] = int(now - job["updated_at"])
    # History download must know whether the file still exists on this
    # (ephemeral) server instead of blindly linking to a 404 "Failed".
    files = {}
    for name in ("recap.mp4", "caption.txt", "narration.srt",
                 "narration.txt", "narration.mp3"):
        p = JOBS_DIR / job_id / name
        files[name] = {"exists": p.exists(),
                       "size": p.stat().st_size if p.exists() else 0}
    job["files"] = files
    return JSONResponse(_redact_secrets(job))


THUMB_RATIOS = {"9x16": (720, 1280), "3x4": (720, 960), "16x9": (1280, 720)}


@app.post("/api/jobs/{job_id}/thumbnails")
def make_thumbnails(job_id: str, payload: dict | None = None):
    """3 thumbnails (Facebook 9:16, TikTok 3:4, YouTube 16:9) from a frame
    of the finished video + title overlay (ASS for Myanmar shaping)."""
    work = JOBS_DIR / job_id
    src = work / "recap.mp4"
    if not src.exists():
        raise HTTPException(404, "Video မပြီးသေးပါ — ပြီးမှ Thumbnail ထုတ်ပါ။")
    payload = payload or {}
    with jobs_lock:
        job = dict(jobs.get(job_id) or {})
    title = str(payload.get("title") or job.get("title") or "ဇာတ်လမ်း Recap")[:60]
    try:
        pct = min(95.0, max(0.0, float(payload.get("timestamp_pct", 15))))
    except (TypeError, ValueError):
        pct = 15.0
    dur = probe_duration(src) or 1
    at = dur * pct / 100.0
    fonts_dir = work / "fonts"; fonts_dir.mkdir(exist_ok=True)
    if FONTS_DIR.exists():
        for fp in FONTS_DIR.glob("*.ttf"):
            if not (fonts_dir / fp.name).exists():
                shutil.copyfile(fp, fonts_dir / fp.name)
    wm = str((job.get("options") or {}).get("watermark_text") or "Y&SRECAP")
    outs = {}
    with heavy_slot():
        for key, (w, h) in THUMB_RATIOS.items():
            ass = work / f"thumb_{key}.ass"
            fs = max(36, int(min(w, h) * 0.085))
            ass.write_text(
                "[Script Info]\nScriptType: v4.00+\n"
                f"PlayResX: {w}\nPlayResY: {h}\nWrapStyle: 2\n\n"
                "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, "
                "SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
                "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
                "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
                "MarginV, Encoding\n"
                f"Style: T,A13_WenYoe,{fs},&H0000FFFF,&H0000FFFF,&H00000000,"
                f"&H96000000,-1,0,0,0,100,100,0,0,1,5,2,2,36,36,{int(h*0.08)},1\n"
                f"Style: W,Noto Sans Myanmar,{max(22,int(min(w,h)*0.035))},"
                "&H66FFFFFF,&H66FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,"
                "0,0,1,2,0,8,20,20,24,1\n\n"
                "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, "
                "MarginR, MarginV, Effect, Text\n"
                f"Dialogue: 0,0:00:00.00,0:00:10.00,T,,0,0,0,,{wrap_caption(title, 24, 3)}\n"
                f"Dialogue: 0,0:00:00.00,0:00:10.00,W,,0,0,0,,{wm}\n",
                encoding="utf-8")
            out = work / f"thumb-{key}.jpg"
            vf = (f"scale={w}:{h}:force_original_aspect_ratio=increase,"
                  f"crop={w}:{h},subtitles={ass}:fontsdir={fonts_dir}")
            r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                     "-threads", str(FFMPEG_THREADS),
                     "-ss", f"{at:.2f}", "-i", str(src), "-frames:v", "1",
                     "-vf", vf, "-q:v", "3", str(out)])
            if r.returncode != 0 or not out.exists():
                raise HTTPException(500, "Thumbnail ထုတ်လို့ မရပါ။")
            outs[key] = f"/api/jobs/{job_id}/download/thumb-{key}.jpg"
    return {"ok": True, "thumbnails": outs, "title": title,
            "timestamp_pct": pct}


@app.post("/api/jobs/{job_id}/caption-regen")
def caption_regen(job_id: str, x_gemini_key: str = Header("")):
    if not x_gemini_key.strip():
        raise HTTPException(400, "Caption အသစ်ထုတ်ဖို့ Settings မှာ Gemini Key ထည့်ပါ။")
    work = JOBS_DIR / job_id
    txt = ""
    if (work / "narration.txt").exists():
        txt = (work / "narration.txt").read_text(encoding="utf-8")[:6000]
    prompt = ("Write NEW Burmese post details for this recap narration. "
              "title: punchy, <=30 chars, no emoji/hashtags. caption: ONE "
              "curiosity line, never reveal ending, exactly 1 emoji at end. "
              "hashtags: exactly 6 Burmese tags, no #fyp. Return STRICTLY "
              "JSON {\"title\":\"...\",\"caption\":\"...\",\"hashtags\":[\"#...\"]} "
              "only.\n\n" + txt)
    try:
        data = extract_json(_narration_gemini(prompt, x_gemini_key.strip(),
                                              PROVIDERS["gemini"]))
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    log: list[str] = []
    title, caption, tags = _clean_post_details(
        {**data, "hashtags": (data.get("hashtags") or [])[:6]}, log)
    # _clean_post_details caps at 5; keep up to 6 raw tags for chips UI
    raw_tags = []
    for t in data.get("hashtags") or []:
        tag = "#" + str(t).strip().lstrip("#").replace(" ", "")
        if tag.lower() != "#fyp" and tag != "#" and tag not in raw_tags:
            raw_tags.append(tag)
    tags = raw_tags[:6] or tags
    caption_full = caption + "\n" + " ".join(tags)
    set_job(job_id, title=title, caption=caption_full, hashtags=tags)
    return {"ok": True, "title": title, "caption": caption, "hashtags": tags}


@app.get("/api/jobs/{job_id}/source")
def job_source(job_id: str):
    """Source video for phone render (trimmed version if trim was applied,
    so plan timestamps line up)."""
    work = JOBS_DIR / job_id
    for name in ("trimmed.mp4", "source.mp4"):
        path = work / name
        if path.exists():
            return FileResponse(path, media_type="video/mp4", filename=name)
    raise HTTPException(404, "မူရင်း Video မတွေ့ပါ — Job အစက ပြန်စပါ။")


@app.get("/api/jobs/{job_id}/asset/{name}")
def job_asset(job_id: str, name: str):
    """Brand logo / custom font for phone render canvas."""
    if not re.fullmatch(r"(brand_logo\.(png|jpg|jpeg)|custom_font\.(ttf|otf)|voice_\d{3}\.wav)", name):
        raise HTTPException(404, "ဖိုင် မတွေ့ပါ။")
    path = JOBS_DIR / job_id / name
    if not path.exists():
        raise HTTPException(404, "ဖိုင် မတွေ့ပါ။")
    return FileResponse(path, filename=name)


@app.post("/api/jobs/{job_id}/server-render")
async def server_render_fallback(job_id: str, request: Request):
    """Phone render failed/unsupported -> render on server from kept plan.

    v1200: phone-first jobs keep pieces/segments/voice on the server but
    the source video only exists on the phone. The client auto-uploads
    it (chunked) and passes upload_id here; we attach it to the kept
    context so JSON + voice progress is reused, never redone."""
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    ctx = job_contexts.get(job_id)
    with jobs_lock:
        job = dict(jobs.get(job_id) or {})
    if not job:
        raise HTTPException(404, "Job မတွေ့ပါ — အစက ပြန်စပါ။")
    if job.get("status") == "done":
        return {"ok": True, "status": "done"}
    if ctx and ctx.get("pieces") and not ctx.get("video"):
        up_id = re.sub(r"[^a-f0-9]", "",
                       str((payload or {}).get("upload_id") or ""))
        src = None
        if up_id:
            cands = sorted(_preview_dir(up_id).glob("source.*")) \
                if _preview_dir(up_id).exists() else []
            src = cands[0] if cands else None
        if src is not None:
            ctx["video"] = src
            ctx.setdefault("narration", {
                "title": job.get("title") or "ဇာတ်လမ်း Recap",
                "caption": job.get("caption") or "",
                "hashtags": job.get("hashtags") or []})
            ctx.setdefault("log", list(job.get("log") or []))
            ctx["log"].append(
                "☁️ ဖုန်း Render မရလို့ Server ကို အလိုအလျောက် "
                "ပြောင်းပြီး JSON/အသံ အဆင်သင့်နဲ့ ဆက်လုပ်မယ်။")
            save_context(job_id)
    if not ctx or not ctx.get("pieces") or not ctx.get("video"):
        raise HTTPException(400, "Server Render ဆက်လုပ်လို့ မရပါ — Video က ဖုန်းထဲမှာပဲ ရှိလို့ ☁️ Server mode နဲ့ အစက ပြန်စပါ။")
    cancelled_jobs.discard(job_id)
    def _run() -> None:
        try:
            _do_server_render(job_id)
        except JobCancelled:
            set_job(job_id, status="cancelled", percent=0,
                    step_label="ရပ်လိုက်ပါပြီ", error="အလုပ်ကို ရပ်လိုက်ပါပြီ။")
        except Exception as e:
            set_job(job_id, status="error", error=str(e))
        finally:
            _drop_context(job_id)
            gc.collect(); _malloc_trim()
    set_job(job_id, status="running", step="render",
            step_label="☁️ Server မှာ Fast render လုပ်နေပါတယ်...", percent=83)
    threading.Thread(target=_run, daemon=True).start()
    return {"ok": True, "status": "running"}


@app.get("/api/jobs/{job_id}/download/{name}")
def download(job_id: str, name: str):
    allowed = {"recap.mp4", "narration.txt", "caption.txt", "narration.srt",
               "narration.mp3", "thumb-9x16.jpg", "thumb-3x4.jpg",
               "thumb-16x9.jpg"}
    if name not in allowed or not re.fullmatch(r"[A-Za-z0-9_-]{6,40}", job_id):
        raise HTTPException(404, "ဖိုင် မတွေ့ပါ။")
    path = JOBS_DIR / job_id / name
    if not path.exists() or path.stat().st_size == 0:
        raise HTTPException(404, "ဖိုင် Server မှာ မရှိတော့ပါ — Server Restart/Deploy ကြောင့် ပျောက်သွားနိုင်ပါတယ်။")
    media = {"mp4": "video/mp4", "mp3": "audio/mpeg",
             "jpg": "image/jpeg"}.get(name.rsplit(".", 1)[-1],
                                       "text/plain; charset=utf-8")
    return FileResponse(path, filename=name, media_type=media,
                        headers={"Cache-Control": "private, no-store"})



# ------------------------------------------------- phone-first (DeepClip-style)
# Browser extracts small audio, calls AssemblyAI/Gemini directly when keys
# exist (CORS verified 2026-12-24: AssemblyAI ACAO *, Gemini reflects origin),
# server only does tiny-audio Whisper fallback + Thiha TTS + narration mix.
# Full video never uploads in this flow; render is phone WebCodecs.

@app.post("/api/phone/transcribe")
async def phone_transcribe(audio: UploadFile = File(...),
                           source_language: str = Form("auto"),
                           mode: str = Form("pro"),
                           long_target_sec: int = Form(360),
                           output_language: str = Form("my"),
                           offset_sec: float = Form(0),
                           chunk_index: int = Form(0),
                           chunk_total: int = Form(1),
                           x_assemblyai_key: str = Header("")):
    """Audio-only transcript fallback (no AssemblyAI key / direct call failed).
    Accepts MP3/WAV extracted on the phone (~2MB for 10 min)."""
    work = JOBS_DIR / ("phone_tx_" + uuid.uuid4().hex[:10])
    work.mkdir(parents=True, exist_ok=True)
    src = work / ("audio" + (Path(audio.filename or "a.mp3").suffix or ".mp3"))
    # Stream to disk in 1 MB pieces: holding the whole upload in RAM on
    # top of Whisper was part of the 512 MB OOM (502) on this path.
    size = 0
    with open(src, "wb") as fh:
        while True:
            piece = await audio.read(1024 * 1024)
            if not piece:
                break
            size += len(piece)
            if size > 30 * 1024 * 1024:
                shutil.rmtree(work, ignore_errors=True)
                raise HTTPException(400, "အသံဖိုင် ကြီးလွန်းပါတယ်။")
            fh.write(piece)
    if size < 1000:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(400, "အသံဖိုင် မရပါ — Video ထဲ အသံ ပါမပါ စစ်ပါ။")
    wav = work / "audio16.wav"  # not audio.wav: WAV upload would collide
    log = []
    def _process():
        # One 60s chunk per request, serialized + off event loop: short
        # requests survive proxy timeouts, Whisper never stacks (502).
        with heavy_slot():
            key = x_assemblyai_key.strip()
            transcript = None
            total = 0.0
            if key:
                # v1900: phone audio is already 16k MP3 — send it to
                # AssemblyAI as-is; the ffmpeg WAV conversion per 60s
                # chunk on 0.1 CPU was pure delay.
                try:
                    transcript = transcribe_assemblyai(src, key, source_language)
                    log.append("Transcript: AssemblyAI (server proxy)")
                    total = (transcript[-1]["end"] if transcript else 0.0)
                except RuntimeError as e:
                    log.append(f"⚠️ AssemblyAI မရလို့ Whisper သုံးပါတယ်: {e}")
                    transcript = None
            if transcript is None:
                r = run(["ffmpeg", "-nostats", "-loglevel", "error", "-y",
                         "-threads", "1", "-i", str(src), "-ac", "1",
                         "-ar", "16000", "-c:a", "pcm_s16le", str(wav)])
                if r.returncode != 0:
                    raise HTTPException(400, "အသံဖိုင် ဖတ်လို့ မရပါ။")
                total = probe_duration(wav)
                transcript = transcribe(wav, source_language=source_language)
                if not key:
                    log.append("Transcript: Whisper (server, audio only)")
            lines = merge_transcript_lines(transcript)
            off = max(0.0, float(offset_sec or 0))
            for l in lines:
                l["start"] = round(l["start"] + off, 3)
                l["end"] = round(l["end"] + off, 3)
            if not lines and int(chunk_total or 1) <= 1:
                raise HTTPException(400, "စာသား မရပါ — စကားပြောသံ စစ်ပါ။")
            return {"ok": True, "lines": lines, "total": round(total, 2),
                    "offset_sec": off, "chunk_index": int(chunk_index or 0),
                    "chunk_total": int(chunk_total or 1),
                    "speech_duration": round(sum(l["end"] - l["start"] for l in lines), 2),
                    "line_count": len(lines),
                    "prompt_text": (build_long_prompt(
                        lines, 0, long_target_sec, source_language,
                        output_language if output_language in ("my", "en") else "my")
                        if normalize_mode(mode) == "long" else
                        build_translation_prompt(
                        lines, normalize_mode(mode), source_language,
                        output_language if output_language in ("my", "en") else "my")) if lines else "",
                    "log": log}
    try:
        return await asyncio.to_thread(_process)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        gc.collect(); _malloc_trim()


@app.post("/api/phone/tts-batch")
async def phone_tts_batch(payload: dict):
    """Thiha TTS per line, parallel. Returns durations + per-line audio URLs;
    the phone computes the sync plan itself."""
    payload = payload or {}
    segments = payload.get("segments") or []
    if not segments or len(segments) > 400:
        raise HTTPException(400, "စာကြောင်း အရေအတွက် မှားနေပါတယ်။")
    segs = []
    for sg in segments:
        text = str(sg.get("text") or "").strip()[:600]
        if text:
            segs.append({"start": float(sg.get("start") or 0),
                         "end": float(sg.get("end") or 0), "text": text,
                         "id": sg.get("id"),
                         "_idx": int(sg["index"]) if sg.get("index") is not None else None})
    if not segs:
        raise HTTPException(400, "အသံထုတ်ဖို့ စာသား မရှိပါ။")
    opts = clean_options(payload.get("options") or {})
    # Client sends lines in small batches so it can show a live
    # "66/86 ကြောင်း" counter + ETA; job_id appends to the same job.
    job_id = str(payload.get("job_id") or "")
    ctx = job_contexts.get(job_id) if job_id else None
    if job_id and not (ctx and ctx.get("phone_first")):
        raise HTTPException(404, "Job မတွေ့ပါ — အစက ပြန်စပါ။")
    if not job_id:
        job_id = uuid.uuid4().hex[:12]
    work = JOBS_DIR / job_id
    work.mkdir(parents=True, exist_ok=True)
    prev = list(ctx["segments"]) if ctx else []
    if len(prev) + len(segs) > 400:
        raise HTTPException(400, "စာကြောင်း အရေအတွက် မှားနေပါတယ်။")
    set_job(job_id, status="running", step="voice", percent=60,
            step_label=(f"{'Clone' if clone_wanted(opts) else 'Thiha'} အသံ ထုတ်နေဆဲ… {len(prev)} ကြောင်း ပြီးပြီ"),
            created=time.time(), updated_at=time.time(), log=[])
    for _j, _sg in enumerate(segs):
        if _sg.get("_idx") is None:
            _sg["_idx"] = len(prev) + _j
    _prev_idx = {d.get("_idx") for d in prev}
    _todo = [sg for sg in segs if sg.get("_idx") not in _prev_idx]
    try:
        if _todo:
            done, voice_label, vlog = await asyncio.wait_for(
                asyncio.to_thread(synthesize_segments, _todo, work, opts,
                                  len(prev), None, True),
                timeout=(1800 if clone_wanted(opts) else 120))
        else:  # idempotent retry of a finished batch: no re-synthesis
            done, voice_label, vlog = [], (ctx or {}).get("voice_label", ""), []
    except Exception as e:
        set_job(job_id, status="error", error=str(e))
        raise HTTPException(502, f"အသံထုတ်လို့ မရပါ: {e}")
    _by_idx = {d.get("_idx"): d for d in prev}
    for d in done:
        _by_idx[d.get("_idx")] = d
    all_done = [_by_idx[k] for k in sorted(_by_idx, key=lambda x: (x is None, x))]
    _done_idx = {d.get("_idx") for d in done}
    failed = [sg["_idx"] for sg in segs if sg["_idx"] not in _done_idx]
    job_contexts[job_id] = {"opts": opts, "segments": all_done,
                            "voice_label": voice_label,
                            "log": list(ctx.get("log") or []) + vlog
                            if ctx else vlog,
                            "phone_first": True}
    save_context(job_id)
    return {"ok": True, "job_id": job_id, "voice_label": voice_label,
            "voice_done": len(all_done), "failed": failed, "log": vlog,
            "lines": [{"id": d.get("id"), "index": d.get("_idx"),
                       "start": d["start"],
                       "end": d["end"], "text": d["text"],
                       "audio_dur": round(d["audio_dur"], 3),
                       "voice_used": d.get("voice_used"),
                       "audio_url": f"/api/jobs/{job_id}/asset/voice_{int(d.get('_idx') or 0):03d}.wav"} for d in done]}


@app.post("/api/phone/plan")
async def phone_plan(payload: dict):
    """Phone computed pieces -> server mixes narration audio only and
    returns the WebCodecs render plan. Source video stays on the phone."""
    payload = payload or {}
    opts = clean_options({**(payload.get("options") or {}),
                          "render_mode": "phone"})
    subtitle_mode = opts.get("mode") == "subtitle"
    job_id = str(payload.get("job_id") or "")
    ctx = job_contexts.get(job_id)
    if subtitle_mode and not (ctx and ctx.get("phone_first")):
        # Subtitle-only phone-first: no TTS batch ever ran, so there is
        # no prior job. Create it here; original audio stays on phone.
        job_id = uuid.uuid4().hex[:12]
        ctx = {"opts": opts, "segments": [], "phone_first": True,
               "voice_label": "မူရင်းအသံ (Subtitle Mode)", "log": []}
        job_contexts[job_id] = ctx
        (JOBS_DIR / job_id).mkdir(parents=True, exist_ok=True)
        set_job(job_id, status="running", step="render", percent=83,
                step_label="📝 Subtitle Mode — မူရင်းအသံနဲ့ စာတန်းထိုးမယ်",
                created=time.time(), updated_at=time.time(), log=[])
    if not ctx or not ctx.get("phone_first"):
        raise HTTPException(404, "Job မတွေ့ပါ — အစက ပြန်စပါ။")
    pieces_in = payload.get("pieces") or []
    if not pieces_in or len(pieces_in) > 800:
        raise HTTPException(400, "Sync plan မှားနေပါတယ်။")
    if subtitle_mode:
        segs = [{"start": float(sg.get("start") or 0),
                 "end": float(sg.get("end") or 0),
                 "text": str(sg.get("text") or "").strip()[:600]}
                for sg in (payload.get("segments") or [])]
        segs = [s for s in segs if s["text"] and s["end"] > s["start"]]
        if not segs or len(segs) > 400:
            raise HTTPException(400, "စာတန်း စာကြောင်း မရပါ။")
        ctx["segments"] = segs
    else:
        segs = sorted(ctx["segments"], key=lambda x: x.get("_idx", 0))
    if not subtitle_mode:
        # Rebuild the timeline server-side with v2500 fixed-voice sync instead
        # of trusting client pieces: a cached old page would otherwise
        # keep speeding/trimming the picture ahead of the narration.
        total_src = max([float(pc.get("end") or 0) for pc in pieces_in]
                        + [float(sg["end"]) for sg in segs])
        pieces = build_timeline(segs, total_src, opts["gap_speed"],
                                cut_gaps=opts.get("mode") in ("long", "aiscript"))
        pct = float(opts.get("video_speed_pct") or 100)
        for pc in pieces:
            if pc["kind"] == "speak":
                pc["speed"] = speak_video_speed(pc, pct)
            else:
                pc["speed"] = round(pc["speed"] * pct / 100.0, 4)
        pieces_in = []  # skip client-piece parsing below
    pieces, speak_i = (pieces if not subtitle_mode else []), 0
    for pc in pieces_in:
        kind = "speak" if pc.get("kind") == "speak" else "gap"
        piece = {"kind": kind, "start": float(pc.get("start") or 0),
                 "end": float(pc.get("end") or 0),
                 "out_start": float(pc.get("out_start") or 0),
                 "out_dur": max(0.05 if subtitle_mode else 0.3,
                                float(pc.get("out_dur") or 0.3)),
                 "speed": 1.0 if subtitle_mode
                 else float(pc.get("speed") or 1),
                 "text": str(pc.get("text") or "")}
        if kind == "speak":
            if speak_i >= len(segs):
                raise HTTPException(400, "Sync plan စာကြောင်း မကိုက်ပါ။")
            if subtitle_mode:
                piece["audio_dur"] = piece["out_dur"]
                piece["caption_dur"] = piece["out_dur"]
                piece["text"] = piece["text"] or segs[speak_i]["text"]
            else:
                piece["audio"] = segs[speak_i]["audio"]
                piece["audio_dur"] = segs[speak_i]["audio_dur"]
            speak_i += 1
        pieces.append(piece)
    for pc in pieces:  # phone hides captions during silence/gaps too
        pc["caption_dur"] = caption_duration(pc)
    title = str(payload.get("title") or "ဇာတ်လမ်း Recap")[:60]
    caption = str(payload.get("caption") or "")
    hashtags = [str(t) for t in (payload.get("hashtags") or [])][:6]
    caption_full = caption + ("\n" + " ".join(hashtags) if hashtags else "")
    work = JOBS_DIR / job_id
    work.mkdir(parents=True, exist_ok=True)
    log = list(ctx.get("log") or [])
    phone_mix = bool(payload.get("phone_mix")) and not subtitle_mode
    if not subtitle_mode and not phone_mix:
        await asyncio.to_thread(_build_audio_mix, pieces, work)
    _write_srt_mp3(work, pieces)
    (work / "narration.txt").write_text(
        "\n\n".join(sg["text"] for sg in segs) + "\n\n--- Timeline ---\n"
        + timeline_text(pieces), encoding="utf-8")
    (work / "caption.txt").write_text(f"{title}\n\n{caption_full}",
                                      encoding="utf-8")
    src_w = int(payload.get("src_w") or 720)
    src_h = int(payload.get("src_h") or 1280)
    quality = opts.get("output_quality") or "fast"
    w, h = output_dims(opts["ratio"], src_w, src_h, quality)
    crop_px = crop_pixels(opts, src_w, src_h)
    if crop_px and opts["ratio"] == "original":
        w, h = scaled_dims(crop_px[0], crop_px[1], quality)
    total_out = round(sum(p["out_dur"] for p in pieces), 3)
    sy = sync_report(pieces, work / "narration_mix.wav") if not phone_mix else {
        "max_drift_ms": 0, "total_out": total_out}
    log.append(f"🎯 Sync: max drift {sy['max_drift_ms']}ms, timeline "
               f"{sy['total_out']}s, narration {sy.get('narration_dur','?')}s "
               f"(diff {sy.get('narration_diff_ms','?')}ms)")
    log.append("📱 Phone-first: Video မတင်ဘဲ အသံသေးသေးပဲ တင်ပြီး "
               "ဖုန်းမှာ Fast render လုပ်မယ်။")
    if subtitle_mode:
        log.append("📝 Subtitle Mode: Thiha မထုတ်ပါ — ဖုန်းထဲက "
                   "မူရင်းအသံကို ဒီအတိုင်း သုံးမယ်။")
    safe_opts = {k: opts.get(k) for k in (
        "ratio", "fit", "output_quality", "crop_x", "crop_y", "crop_w",
        "crop_h", "zoom", "hflip", "video_speed_pct", "brightness",
        "contrast", "saturation", "hue", "border_on", "border_color",
        "blur_enabled", "blur_x", "blur_y", "blur_w", "blur_h",
        "blur_width_pct", "blur_left_pct", "blur_height_pct",
        "blur_bottom_pct", "watermark_on", "watermark_text",
        "watermark_size", "watermark_opacity", "watermark_mode",
        "watermark_x", "watermark_y", "logo_on", "auto_caption", "sub_font",
        "sub_size", "sub_color", "sub_outline", "sub_outline_color",
        "sub_bottom_pct", "sub_align", "sub_pos_x", "sub_pos_y",
        "title_size", "title_pos_x", "title_pos_y",
        "trim_start", "trim_end", "mode")}
    plan = {"job_id": job_id, "title": title, "width": w, "height": h,
            "fps": OUTPUT_QUALITIES.get(quality, {}).get("fps", 30), "quality": quality,
            "bitrate": 8000000 if quality == "hd" else 2500000,
            "total_out": total_out, "source_width": src_w,
            "source_height": src_h,
            "pieces": [{**{k: p[k] for k in ("kind", "start", "end",
                        "out_start", "out_dur", "caption_dur", "speed",
                        "text")},
                        "audio_start": p.get("out_start"),
                        "audio_dur": p.get("audio_dur"),
                        "audio_tempo": p.get("audio_tempo")}
                       for p in pieces],
            "options": safe_opts, "source_url": "", "phone_first": True,
            "original_audio": subtitle_mode,
            "dialogue_audio": opts.get("mode")=="dialogue",
            "audio_url": "" if subtitle_mode else
            f"/api/jobs/{job_id}/download/narration.mp3",
            "logo_url": "",
            "font_url": f"/fonts/{FONT_FILES.get(opts.get('sub_font','a13'), 'A13-WenYoe.ttf')}",
            "font_family": ""}
    ctx.update({"pieces": pieces, "opts": opts, "log": log,
                "narration": {"title": title, "caption": caption,
                              "hashtags": hashtags}})
    save_context(job_id)
    set_job(job_id, status="phone_ready", percent=83, step="render",
            step_label="📱 ဖုန်းမှာ Fast render လုပ်ဖို့ အဆင်သင့်",
            title=title, caption=caption_full, hashtags=hashtags,
            duration=total_out, log=log, plan=plan,
            voice_used=ctx.get("voice_label"),
            encoder="phone-hardware", output_width=w, output_height=h,
            output_fps=plan["fps"], output_quality=quality,
            output_size=f"{w}x{h}", updated_at=time.time())
    with jobs_lock:
        job = dict(jobs.get(job_id) or {})
    return {"ok": True, "job": job}


NO_CACHE = {"Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache", "Expires": "0"}


@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
def index_page():
    """Serve UI with no-cache so phones always get the newest version."""
    return FileResponse(BASE / "static" / "index.html",
                        media_type="text/html", headers=NO_CACHE)


app.mount("/", StaticFiles(directory=BASE / "static", html=True),
          name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0",
                port=int(os.environ.get("PORT", "7860")))
