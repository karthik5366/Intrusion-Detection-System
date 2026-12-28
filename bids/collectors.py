"""Strictly opt-in, local-only behavioural collectors (desktop use).

Privacy contract:
- The keyboard collector records only event *timing* and coarse counts
  (keypress intervals, presses per minute, backspace count, modifier
  count, interval variance). It never reads key characters or virtual-key
  codes beyond distinguishing backspace/modifier/escape by key *class
  name*, and it never stores what was typed.
- The mouse collector records cursor coordinates and click *times* only,
  for path straightness, direction entropy and timing statistics.

Nothing here opens a network connection or writes anywhere: collectors
accumulate bounded windows in memory, and the caller decides what to do
with a window snapshot. If the optional input-listener package is not
installed, starting a collector raises a clear, catchable error.
"""

from __future__ import annotations

import contextlib
import importlib.util
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable

from bids.features import extract_feature_vector

DEFAULT_MAX_EVENTS = 5000

_MODIFIER_NAMES = {
    "shift",
    "shift_l",
    "shift_r",
    "ctrl",
    "ctrl_l",
    "ctrl_r",
    "alt",
    "alt_l",
    "alt_r",
    "cmd",
    "cmd_l",
    "cmd_r",
    "alt_gr",
}


class PynputUnavailableError(RuntimeError):
    """Raised when the optional live-input dependency is not installed."""


def is_pynput_available() -> bool:
    return importlib.util.find_spec("pynput") is not None


def _require_pynput():
    if importlib.util.find_spec("pynput") is not None:
        keyboard_mod = importlib.import_module("pynput.keyboard")
        mouse_mod = importlib.import_module("pynput.mouse")
        return keyboard_mod, mouse_mod
    raise PynputUnavailableError(
        "Live collectors need the optional 'pynput' package "
        "(pip install '.[live]' or pip install pynput). "
        "Synthetic demo mode works without it."
    )


def _safe_stop_listener(listener, *, timeout: float = 1.0) -> None:
    if listener is None:
        return
    with contextlib.suppress(Exception):
        listener.stop()
    join_fn = getattr(listener, "join", None)
    if callable(join_fn):
        with contextlib.suppress(Exception):
            join_fn(timeout=timeout)


class KeyboardTimingCollector:
    """Timing/counts-only keyboard listener. Never stores typed content."""

    def __init__(
        self,
        on_escape: Callable[[], None] | None = None,
        *,
        max_events: int = DEFAULT_MAX_EVENTS,
    ) -> None:
        if max_events <= 0:
            raise ValueError("max_events must be > 0.")
        self._lock = threading.Lock()
        self._max_events = int(max_events)
        self._press_times: deque[float] = deque(maxlen=self._max_events)
        self._backspace_count = 0
        self._modifier_count = 0
        self._listener = None
        self._on_escape = on_escape
        self.last_error: str | None = None

    @staticmethod
    def _key_name(key) -> str | None:
        # Special keys expose a class-level name ('backspace', 'esc', ...).
        # Ordinary character keys expose no useful name here and we never
        # inspect .char or .vk.
        return getattr(key, "name", None)

    def on_press(self, key) -> None:
        try:
            name = self._key_name(key)
            now = time.monotonic()
            with self._lock:
                self._press_times.append(now)
                if name == "backspace":
                    self._backspace_count += 1
                elif name in _MODIFIER_NAMES:
                    self._modifier_count += 1
        except Exception as exc:
            self.last_error = f"keyboard.on_press: {exc}"

    def on_release(self, key):
        try:
            if self._key_name(key) == "esc":
                if self._on_escape is not None:
                    self._on_escape()
                return False  # returning False stops the listener thread
        except Exception as exc:
            self.last_error = f"keyboard.on_release: {exc}"
        return None

    def snapshot_counts(self) -> dict:
        """Current timing window; resets the accumulated counters."""
        with self._lock:
            times = list(self._press_times)
            backspaces = self._backspace_count
            modifiers = self._modifier_count
            self._press_times.clear()
            self._backspace_count = 0
            self._modifier_count = 0
        intervals = [b - a for a, b in zip(times, times[1:], strict=False) if b >= a]
        return {
            "key_intervals": intervals,
            "backspace_count": float(backspaces),
            "modifier_count": float(modifiers),
            "keypress_count": float(len(times)),
        }

    def start(self) -> None:
        keyboard_mod, _ = _require_pynput()
        self.last_error = None
        listener = keyboard_mod.Listener(
            on_press=self.on_press, on_release=self.on_release
        )
        self._listener = listener
        listener.start()

    def stop(self) -> None:
        listener = self._listener
        self._listener = None
        _safe_stop_listener(listener, timeout=1.0)

    def __enter__(self) -> KeyboardTimingCollector:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


class MouseMovementCollector:
    """Cursor-coordinate / click-time listener for path statistics."""

    def __init__(self, *, max_events: int = DEFAULT_MAX_EVENTS) -> None:
        if max_events <= 0:
            raise ValueError("max_events must be > 0.")
        self._lock = threading.Lock()
        self._max_events = int(max_events)
        # Keep movement coordinates aligned 1:1 with movement timestamps.
        # Click positions are stored separately so on_click never desyncs
        # speed calculations.
        self._points: deque[tuple[float, float]] = deque(maxlen=self._max_events)
        self._move_times: deque[float] = deque(maxlen=self._max_events)
        self._click_times: deque[float] = deque(maxlen=self._max_events)
        self._click_positions: deque[tuple[float, float]] = deque(maxlen=self._max_events)
        self._listener = None
        self.last_error: str | None = None

    def on_move(self, x, y) -> None:
        try:
            now = time.monotonic()
            pt = (float(x), float(y))
            with self._lock:
                self._points.append(pt)
                self._move_times.append(now)
        except Exception as exc:
            self.last_error = f"mouse.on_move: {exc}"

    def on_click(self, x, y, button, pressed) -> None:
        try:
            if pressed:
                now = time.monotonic()
                pt = (float(x), float(y))
                with self._lock:
                    self._click_times.append(now)
                    self._click_positions.append(pt)
        except Exception as exc:
            self.last_error = f"mouse.on_click: {exc}"

    def snapshot(self) -> dict:
        """Current movement window; resets the accumulated samples."""
        with self._lock:
            points = list(self._points)
            move_times = list(self._move_times)
            click_times = list(self._click_times)
            click_positions = list(self._click_positions)
            self._points.clear()
            self._move_times.clear()
            self._click_times.clear()
            self._click_positions.clear()
        intervals = [b - a for a, b in zip(move_times, move_times[1:], strict=False)]
        speeds: list[float] = []
        for (x1, y1), (x2, y2), dt in zip(points, points[1:], intervals, strict=False):
            if dt > 0:
                speeds.append(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 / dt)
        click_intervals = [b - a for a, b in zip(click_times, click_times[1:], strict=False) if b >= a]
        return {
            "cursor_points": points,
            "click_positions": click_positions,
            "mouse_speeds": speeds,
            "click_intervals": click_intervals,
        }

    def start(self) -> None:
        _, mouse_mod = _require_pynput()
        self.last_error = None
        listener = mouse_mod.Listener(
            on_move=self.on_move, on_click=self.on_click
        )
        self._listener = listener
        listener.start()

    def stop(self) -> None:
        listener = self._listener
        self._listener = None
        _safe_stop_listener(listener, timeout=1.0)

    def __enter__(self) -> MouseMovementCollector:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


class LocalBehaviorCollector:
    """Combined keyboard-timing + mouse-movement collector."""

    def __init__(
        self,
        on_escape: Callable[[], None] | None = None,
        *,
        max_events: int = DEFAULT_MAX_EVENTS,
    ) -> None:
        self.keyboard = KeyboardTimingCollector(
            on_escape=on_escape, max_events=max_events
        )
        self.mouse = MouseMovementCollector(max_events=max_events)
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> str | None:
        return self.keyboard.last_error or self.mouse.last_error

    def start(self) -> None:
        if not is_pynput_available():
            _require_pynput()  # raises the clear, documented error
        self.keyboard.start()
        try:
            self.mouse.start()
        except Exception:
            self.keyboard.stop()
            raise
        self._running = True

    def stop(self) -> None:
        self.keyboard.stop()
        self.mouse.stop()
        self._running = False

    def snapshot_features(self) -> dict:
        """One extracted feature window from everything collected so far."""
        kb = self.keyboard.snapshot_counts()
        ms = self.mouse.snapshot()
        intervals = kb["key_intervals"]
        if intervals:
            mean_interval = statistics.fmean(intervals)
            cpm = 60.0 / mean_interval if mean_interval > 0 else 0.0
        else:
            cpm = 0.0
        return extract_feature_vector(
            key_intervals=intervals,
            cpm=cpm,
            backspace_count=kb["backspace_count"],
            modifier_count=kb["modifier_count"],
            cursor_points=ms["cursor_points"],
            click_intervals=ms["click_intervals"],
            mouse_speeds=ms["mouse_speeds"],
        )

    def __enter__(self) -> LocalBehaviorCollector:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
