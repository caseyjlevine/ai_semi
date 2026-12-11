"""Gemini 90% 5-hour and weekly quota pause-and-resume guard via ``agy -p /usage``."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_semi.config import ROOT

EMPTY_CWD = (
    (ROOT.parents[1] if len(ROOT.parents) > 1 else ROOT.parent)
    / ".trash"
    / "agy_empty_cwd"
)
HIGH_USAGE_FRAC, MAX_CHUNK_S = 0.80, 60.0
MIN_RESET_POLL_S, MAX_RESET_POLL_S = 30.0, 300.0
USAGE_ERROR_RETRIES = 3


def empty_cwd() -> Path:
    """Workspace-local empty working folder so ``agy`` scans zero repo files."""
    EMPTY_CWD.mkdir(parents=True, exist_ok=True)
    return EMPTY_CWD


def stderr_note(text: str) -> None:
    """Write a timestamped status line to ``sys.stderr``."""
    sys.stderr.write(f"[{datetime.now(UTC).isoformat(timespec='seconds')}] {text}\n")
    sys.stderr.flush()


def parse_usage(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Extract ``used_5h`` and ``used_weekly`` fractions from ``agy -p /usage`` JSON."""
    doc = json.loads(raw) if isinstance(raw, str) else raw
    groups = doc["command"]["data"]["groups"] if isinstance(doc, dict) else None
    if not isinstance(groups, list) or not groups:
        raise ValueError("missing usage groups")
    target = [g for g in groups if "gemini" in str(g.get("name", "")).lower()] or groups
    used_5h = used_weekly = 0.0
    reset_5h = reset_weekly = ""
    seen = False
    for group in target:
        for b in group.get("buckets") or []:
            if "remaining_fraction" not in b:
                continue
            seen = True
            used = min(1.0, max(0.0, 1.0 - float(b["remaining_fraction"])))
            bid = str(b.get("id", ""))
            win = str(b.get("window", ""))
            rtime = str(b.get("reset_time") or "")
            if (bid == "gemini-5h" or win == "5h") and used >= used_5h:
                used_5h, reset_5h = used, rtime or reset_5h
            elif (bid == "gemini-weekly" or win == "weekly") and used >= used_weekly:
                used_weekly, reset_weekly = used, rtime or reset_weekly
    if not seen:
        raise ValueError("no usage buckets with remaining_fraction")
    return {
        "used_5h": used_5h,
        "used_weekly": used_weekly,
        "reset_5h": reset_5h,
        "reset_weekly": reset_weekly,
    }


def check_usage(agy_bin: str = "agy", timeout_s: float = 30.0) -> dict[str, Any]:
    """Run ``agy -p /usage --output-format json`` (0 tokens) and parse quota buckets."""
    proc = subprocess.run(
        [agy_bin, "-p", "/usage", "--output-format", "json"],
        cwd=empty_cwd(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(
            proc.returncode, proc.args, proc.stdout, proc.stderr
        )
    return parse_usage(proc.stdout)


class QuotaGuard:
    """Enforces the 90% 5-hour and weekly Gemini quota pause-and-resume guard."""

    def __init__(
        self,
        agy_bin: str = "agy",
        max_usage_frac: float = 0.90,
        check_every: int = 5,
        poll_s: float = 60.0,
        timeout_s: float = 30.0,
        usage_fn: Callable[[], dict[str, Any]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.agy_bin, self.max_usage_frac = agy_bin, float(max_usage_frac)
        self.check_every, self.poll_s = max(1, int(check_every)), float(poll_s)
        self._usage_fn = usage_fn or (lambda: check_usage(agy_bin, timeout_s))
        self._sleep, self._now = sleep_fn, now_fn or (lambda: datetime.now(UTC))
        self.live_calls = 0
        self.last_usage: dict[str, Any] = {
            "used_5h": 0.0,
            "used_weekly": 0.0,
            "reset_5h": "",
            "reset_weekly": "",
        }

    def every(self) -> int:
        peak = max(self.last_usage["used_5h"], self.last_usage["used_weekly"])
        return 1 if peak >= HIGH_USAGE_FRAC else self.check_every

    def before_call(
        self, on_pause: Callable[[], None], log_fn: Callable[..., None]
    ) -> bool:
        paused = (
            self.check_and_wait(on_pause, log_fn)
            if self.live_calls % self.every() == 0
            else False
        )
        self.live_calls += 1
        return paused

    def check_and_wait(
        self, on_pause: Callable[[], None], log_fn: Callable[..., None]
    ) -> bool:
        info = self._safe_usage()
        if info is None or not self._over(info):
            return False
        on_pause()
        bucket, reset = self._blocking(info)
        log_fn(
            "quota_pause",
            bucket=bucket,
            used_5h=round(info["used_5h"], 4),
            used_weekly=round(info["used_weekly"], 4),
            limit=self.max_usage_frac,
            reset_time=reset,
        )
        stderr_note(
            f"GeminiLLM quota pause ({bucket}): 5h={info['used_5h']:.1%}, "
            f"weekly={info['used_weekly']:.1%}, limit={self.max_usage_frac:.0%}, "
            f"reset={reset or 'unknown'}"
        )
        while True:
            self._sleep_chunks(self._wait_seconds(reset))
            try:
                info = self.last_usage = self._usage_fn()
            except (
                OSError,
                subprocess.SubprocessError,
                ValueError,
                KeyError,
                TypeError,
            ) as err:
                stderr_note(f"GeminiLLM /usage poll error while paused ({err}); retry")
                reset = ""
                continue
            if not self._over(info):
                log_fn(
                    "quota_resume",
                    used_5h=round(info["used_5h"], 4),
                    used_weekly=round(info["used_weekly"], 4),
                )
                stderr_note(
                    f"GeminiLLM quota resume: 5h={info['used_5h']:.1%}, "
                    f"weekly={info['used_weekly']:.1%}"
                )
                return True
            _, reset = self._blocking(info)

    def _safe_usage(self) -> dict[str, Any] | None:
        for attempt in range(USAGE_ERROR_RETRIES):
            try:
                self.last_usage = self._usage_fn()
                return self.last_usage
            except (
                OSError,
                subprocess.SubprocessError,
                ValueError,
                KeyError,
                TypeError,
            ) as err:
                stderr_note(
                    f"GeminiLLM /usage check error ({err}); retry {attempt + 1}"
                )
                self._sleep_chunks(min(self.poll_s, MAX_CHUNK_S))
        self.last_usage["used_5h"] = max(self.last_usage["used_5h"], HIGH_USAGE_FRAC)
        return None

    def _over(self, info: dict[str, Any]) -> bool:
        return (
            info["used_5h"] >= self.max_usage_frac
            or info["used_weekly"] >= self.max_usage_frac
        )

    def _blocking(self, info: dict[str, Any]) -> tuple[str, str]:
        o5 = info["used_5h"] >= self.max_usage_frac
        ow = info["used_weekly"] >= self.max_usage_frac
        if o5 and ow:
            return "gemini-5h,gemini-weekly", max(
                info["reset_5h"], info["reset_weekly"]
            )
        return (
            ("gemini-weekly", info["reset_weekly"])
            if ow
            else ("gemini-5h", info["reset_5h"])
        )

    def _wait_seconds(self, reset_time: str) -> float:
        if self.poll_s < MIN_RESET_POLL_S or not reset_time:
            return max(0.0, self.poll_s)
        try:
            dt = datetime.fromisoformat(reset_time.replace("Z", "+00:00"))
            until = (dt - self._now()).total_seconds()
            if until > self.poll_s:
                return min(MAX_RESET_POLL_S, max(MIN_RESET_POLL_S, until))
        except ValueError:
            pass
        return self.poll_s

    def _sleep_chunks(self, total_s: float) -> None:
        if total_s <= 0:
            self._sleep(0.0)
            return
        step = min(total_s, max(0.0, self.poll_s), MAX_CHUNK_S) or total_s
        left = total_s
        while left > 1e-9:
            chunk = min(left, step)
            self._sleep(chunk)
            left -= chunk
