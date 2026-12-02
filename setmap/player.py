"""Coordinate the browser transport with timestamp-driven Streamlit views."""

from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from typing import Literal

import streamlit as st
from streamlit.components.v1 import declare_component


PlaybackOrigin = Literal["initial", "playback", "user_seek", "external_seek"]

_SESSION_KEY = "setmap_playback_state"
_COMPONENT = declare_component("synced_player", path=Path(__file__).with_name("player_frontend"))
_BROWSER_ORIGINS = ("playback", "user_seek", "external_seek")


@dataclass(frozen=True)
class SeekRequest:
    revision: int
    position_s: float


@dataclass(frozen=True)
class PlaybackState:
    duration_s: float
    position_s: float = 0.0
    playing: bool = False
    origin: PlaybackOrigin = "initial"
    seek_revision: int = 0
    serial: float = 0.0
    pending_seek: SeekRequest | None = None
    start_s: float = 0.0

    def seek(self, position_s: float) -> "PlaybackState":
        position_s = max(0.0, min(self.duration_s, position_s))
        previous_revision = self.pending_seek.revision if self.pending_seek else self.seek_revision
        return replace(
            self,
            position_s=position_s,
            origin="external_seek",
            pending_seek=SeekRequest(previous_revision + 1, position_s),
        )

    def receive(self, report: object) -> "PlaybackState":
        """Accept fresh reports only after the browser has applied the current seek."""
        if not isinstance(report, dict):
            return self
        serial, revision = report.get("serial"), report.get("seek_revision")
        expected_revision = self.pending_seek.revision if self.pending_seek else self.seek_revision
        if (not _finite_number(serial) or serial <= self.serial
                or type(revision) is not int or revision != expected_revision):
            return self

        position, duration = report.get("position_s"), report.get("duration_s")
        playing, origin = report.get("playing"), report.get("origin")
        if (not _finite_number(position) or not _finite_number(duration) or duration <= 0
                or not isinstance(playing, bool) or origin not in _BROWSER_ORIGINS):
            return self
        return replace(
            self,
            position_s=max(0.0, min(self.duration_s, duration, position)),
            playing=playing,
            origin=origin,
            seek_revision=revision,
            serial=serial,
            pending_seek=None,
        )


def _finite_number(value: object) -> bool:
    try:
        return type(value) in (float, int) and isfinite(value)
    except OverflowError:
        return False


def initialize_player(key: str, duration_s: float, *, start_s: float = 0.0) -> PlaybackState:
    current = st.session_state.get(_SESSION_KEY)
    if current is not None:
        current_key, state = current
        if current_key == key and state.duration_s == duration_s and state.start_s == start_s:
            return state
    state = PlaybackState(duration_s=duration_s, start_s=start_s)
    st.session_state[_SESSION_KEY] = (key, state)
    return state


def reset_player() -> None:
    st.session_state.pop(_SESSION_KEY, None)


def request_seek(key: str, position_s: float, *, absolute: bool = False) -> None:
    current = st.session_state.get(_SESSION_KEY)
    if current is not None and current[0] == key and _finite_number(position_s):
        state = current[1]
        st.session_state[_SESSION_KEY] = (key, state.seek(position_s - state.start_s if absolute else position_s))


def render_synced_player(audio_url: str, duration_s: float, *, key: str, start_s: float = 0.0) -> PlaybackState:
    state = initialize_player(key, duration_s, start_s=start_s)
    report = _COMPONENT(
        audio_url=audio_url,
        duration_s=duration_s,
        segment_start_s=start_s,
        seek_request=asdict(state.pending_seek) if state.pending_seek else None,
        initial_seek_revision=state.seek_revision,
        initial_position_s=state.position_s,
        key=f"setmap-player:{key}",
    )
    updated = state.receive(report)
    if updated is not state:
        st.session_state[_SESSION_KEY] = (key, updated)
    return updated
