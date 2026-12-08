"""Facts about a media file for the preprocessing service, and its audio as a WAV.

Read with ffmpeg (the binary the rest of the library already uses). Only a whitelist of technical
facts is reported: no title, no comment, **no location data** (GPS and similar tags exist in phone
videos and are privacy-sensitive; whether a case needs them is a decision for the case, not a
default). If ffmpeg is not available the answer says so (``available: false``); it never guesses.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from dardcollect.archive import _ffmpeg_exe

TIMEOUT_S = 60
_DURATION = re.compile(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)")
_FORMAT = re.compile(r"Input #0, ([^,]+(?:,[^,]+)*), from")
_VIDEO = re.compile(r"Stream #0:\d+[^:]*: Video: (\w+)[^\n]*?, (\d{2,5})x(\d{2,5})")
_FPS = re.compile(r"(\d+(?:\.\d+)?) fps")
_AUDIO = re.compile(r"Stream #0:\d+[^:]*: Audio: (\w+)[^\n]*?, (\d+) Hz, (\w+)")
_CREATED = re.compile(r"creation_time\s*:\s*(\S+)")


def probe(path: Path) -> dict:
    """Technical facts of ``path`` (container, duration, video and audio stream), or why not."""
    exe = _ffmpeg_exe()
    if exe is None:
        return {"available": False, "reason": "ffmpeg is not available"}
    try:
        run = subprocess.run(
            [exe, "-hide_banner", "-i", str(path)],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"available": False, "reason": "ffmpeg could not read the file"}
    text = (
        run.stderr
    )  # ffmpeg prints the description on stderr and exits non-zero without an output
    video = _VIDEO.search(text)
    if video is None and "Audio:" not in text:
        return {"available": False, "reason": "the file has no readable media stream"}
    info: dict = {"available": True}
    if m := _FORMAT.search(text):
        info["container"] = m.group(1)
    if m := _DURATION.search(text):
        info["duration_s"] = round(
            int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)), 3
        )
    if video:
        info["video"] = {
            "codec": video.group(1),
            "width": int(video.group(2)),
            "height": int(video.group(3)),
        }
        if fps := _FPS.search(text[video.start() :]):
            info["video"]["fps"] = float(fps.group(1))
    audio = _AUDIO.search(text)
    info["audio"] = (
        {"codec": audio.group(1), "sample_rate": int(audio.group(2)), "layout": audio.group(3)}
        if audio
        else None
    )
    if m := _CREATED.search(text):
        info["created_at"] = m.group(1)
    return info


def extract_wav(video: Path, out: Path) -> bool:
    """16 kHz mono PCM WAV of the audio track; False without an audio track or when ffmpeg fails."""
    exe = _ffmpeg_exe()
    if exe is None:
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.wav")
    try:
        run = subprocess.run(
            [exe, "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
             "-c:a", "pcm_s16le", str(tmp)],
            capture_output=True,
            timeout=600,
            check=False,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        tmp.unlink(missing_ok=True)
        return False
    if run.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(out)
    return True
