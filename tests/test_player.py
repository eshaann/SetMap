from dataclasses import asdict

import pytest

from setmap import player
from setmap.player import PlaybackState, SeekRequest


def report(position=5.25, *, serial=1, revision=0, playing=True, origin="playback", duration=30):
    return {
        "position_s": position,
        "playing": playing,
        "duration_s": duration,
        "seek_revision": revision,
        "serial": serial,
        "origin": origin,
    }


def test_browser_playback_pause_resume_and_direct_seek():
    initial = PlaybackState(duration_s=30)
    playing = initial.receive(report(9.125))
    assert (playing.position_s, playing.playing, playing.origin) == (9.125, True, "playback")
    paused = playing.receive(report(9.875, serial=2, playing=False))
    assert (paused.position_s, paused.playing) == (9.875, False)
    assert paused.receive(report(9.125)) is paused

    sought = paused.receive(report(13.625, serial=3, playing=False, origin="user_seek"))
    assert (sought.position_s, sought.seek_revision, sought.origin) == (13.625, 0, "user_seek")
    resumed = sought.receive(report(14.125, serial=4))
    assert (resumed.position_s, resumed.playing) == (14.125, True)


@pytest.mark.parametrize("playing", [True, False])
def test_multiple_external_seeks_preserve_state_and_reject_old_revisions(playing):
    state = PlaybackState(duration_s=30).receive(report(2, playing=playing))
    first = state.seek(12.75)
    second = first.seek(22.5)
    assert first.pending_seek == SeekRequest(1, 12.75)
    assert second.pending_seek == SeekRequest(2, 22.5)
    assert second.position_s == 22.5
    assert second.playing is playing
    assert second.receive(report(3, serial=2, revision=0)) is second
    assert second.receive(report(12.75, serial=3, revision=1, origin="external_seek")) is second

    acknowledged = second.receive(report(22.5, serial=4, revision=2, playing=playing, origin="external_seek"))
    assert acknowledged.seek_revision == 2
    assert acknowledged.pending_seek is None
    assert acknowledged.playing is playing
    assert acknowledged.receive(report(23, serial=3, revision=2)) is acknowledged
    assert acknowledged.seek(4).pending_seek == SeekRequest(3, 4)


def test_direct_seek_can_supersede_in_flight_external_seek():
    pending = PlaybackState(duration_s=30).seek(22)
    latest = pending.receive(report(7.75, playing=False, revision=1, origin="user_seek"))
    assert latest.pending_seek is None
    assert latest.position_s == 7.75
    assert latest.origin == "user_seek"


def test_clamps_seeks_and_keeps_exact_duration_at_end():
    state = PlaybackState(duration_s=30)
    assert state.seek(-3).position_s == 0.0
    assert state.seek(99).position_s == 30
    stopped = state.receive(report(30.025, playing=False))
    assert (stopped.position_s, stopped.playing) == (30, False)
    assert state.receive(report(30, duration=29.5)).position_s == 29.5


@pytest.mark.parametrize("bad_fields", [
    {"serial": False}, {"serial": float("inf")}, {"serial": 0}, {"seek_revision": True},
    {"seek_revision": 1}, {"position_s": float("nan")}, {"duration_s": 0},
    {"playing": "yes"}, {"origin": "initial"},
])
def test_ignores_malformed_reports(bad_fields):
    initial = PlaybackState(duration_s=30)
    assert initial.receive({**report(), **bad_fields}) is initial


def test_wrapper_sends_only_current_request_and_keeps_component_key(monkeypatch):
    session = {}
    monkeypatch.setattr(player.st, "session_state", session)
    calls = []
    replies = iter([
        report(3, playing=False),
        report(3, playing=False),
        report(10.75, playing=False, serial=2, revision=1, origin="external_seek"),
        report(10.75, playing=False, serial=2, revision=1, origin="external_seek"),
    ])

    def component(**kwargs):
        calls.append(kwargs)
        return next(replies)

    monkeypatch.setattr(player, "_COMPONENT", component)
    assert player.render_synced_player("/media/audio.wav", 30, key="audio").position_s == 3
    player.request_seek("other-audio", 17)
    player.request_seek("audio", 10.75)
    assert player.render_synced_player("/media/audio.wav", 30, key="audio").position_s == 10.75
    assert player.render_synced_player("/media/audio.wav", 30, key="audio").pending_seek is None
    player.render_synced_player("/media/audio.wav", 30, key="audio")
    assert [call["seek_request"] for call in calls] == [
        None, asdict(SeekRequest(1, 10.75)), asdict(SeekRequest(1, 10.75)), None,
    ]
    assert calls[-1]["initial_seek_revision"] == 1
    assert calls[-1]["initial_position_s"] == 10.75
    assert {call["key"] for call in calls} == {"setmap-player:audio"}
    assert {call["audio_url"] for call in calls} == {"/media/audio.wav"}


def test_upload_change_or_reset_discards_playback_state(monkeypatch):
    monkeypatch.setattr(player.st, "session_state", {})
    player.initialize_player("first", 30)
    player.request_seek("first", 10)
    assert player.initialize_player("first", 30).position_s == 10
    assert player.initialize_player("new-upload", 30) == PlaybackState(duration_s=30)
    player.request_seek("new-upload", 10)
    assert player.initialize_player("new-upload", 60) == PlaybackState(duration_s=60)
    player.request_seek("new-upload", 20)
    player.reset_player()
    assert player.initialize_player("new-upload", 60) == PlaybackState(duration_s=60)
