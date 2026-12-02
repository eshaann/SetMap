"use strict";

const audio = document.querySelector("audio");
const playToggle = document.querySelector("#play-toggle");
const seek = document.querySelector("#seek");
const currentTime = document.querySelector("#current-time");
const totalTime = document.querySelector("#total-time");
const status = document.querySelector("#player-status");

let parentOrigin;
let audioUrl;
let declaredDuration = 0;
let segmentStart = 0;
let appliedRevision = 0;
let pendingSeek;
let activeSeek;
let editing = false;
let disabled = false;
let lastReport;
let lastSerial = 0;

// Streamlit Custom Components v1 message protocol.
function send(type, fields = {}) {
  window.parent.postMessage({isStreamlitMessage: true, type, ...fields}, parentOrigin ?? "*");
}

function duration() {
  return Number.isFinite(audio.duration) ? audio.duration : declaredDuration;
}

function clamp(position) {
  return Math.max(0, Math.min(position, duration()));
}

function timeLabel(position) {
  const seconds = Math.floor(position);
  const minutes = Math.floor(seconds / 60);
  const tail = String(seconds % 60).padStart(2, "0");
  if (minutes < 60) return `${minutes}:${tail}`;
  return `${Math.floor(minutes / 60)}:${String(minutes % 60).padStart(2, "0")}:${tail}`;
}

function hasMetadata() {
  return audio.currentSrc === audioUrl && audio.readyState >= HTMLMediaElement.HAVE_METADATA;
}

function updateControls() {
  const ready = hasMetadata() && !audio.error;
  playToggle.disabled = disabled || !ready;
  seek.disabled = disabled || !ready;
  playToggle.textContent = audio.paused || audio.ended ? "Play" : "Pause";
  seek.max = String(duration());
  const position = editing ? Number(seek.value) : clamp(audio.currentTime);
  currentTime.textContent = timeLabel(segmentStart + position);
  totalTime.textContent = timeLabel(segmentStart + duration());
  seek.value = String(position);
  seek.setAttribute("aria-valuetext", `${timeLabel(segmentStart + position)} of ${timeLabel(segmentStart + duration())}`);
}

function report(origin, immediate = false) {
  if (pendingSeek || activeSeek || !hasMetadata()) return;
  const position = clamp(audio.currentTime);
  const playing = !audio.paused && !audio.ended;
  const now = performance.timeOrigin + performance.now();
  if (lastReport && origin === "playback") {
    if (!immediate && (Math.floor(position) === Math.floor(lastReport.position_s)
        || now - lastReport.serial < 950)) return;
    if (position === lastReport.position_s && playing === lastReport.playing) return;
  }
  lastSerial = Math.max(now, lastSerial + 0.001);
  lastReport = {
    position_s: position,
    playing,
    duration_s: duration(),
    seek_revision: appliedRevision,
    serial: lastSerial,
    origin,
  };
  send("streamlit:setComponentValue", {value: lastReport, dataType: "json"});
}

function completeSeek() {
  if (!activeSeek || audio.seeking) return;
  const {origin, revision} = activeSeek;
  activeSeek = undefined;
  appliedRevision = revision;
  updateControls();
  if (origin) report(origin, true);
}

function applyPendingSeek() {
  if (!pendingSeek || !hasMetadata()) return;
  activeSeek = pendingSeek;
  pendingSeek = undefined;
  const position = clamp(activeSeek.position);
  editing = false;
  if (audio.currentTime !== position) audio.currentTime = position;
  updateControls();
  completeSeek();
}

function loadSource(args, url) {
  audioUrl = url;
  lastReport = undefined;
  activeSeek = undefined;
  editing = false;
  appliedRevision = args.initial_seek_revision ?? 0;
  pendingSeek = {
    position: args.initial_position_s ?? 0,
    revision: appliedRevision,
  };
  status.hidden = true;
  audio.pause();
  audio.src = audioUrl;
}

window.addEventListener("message", (event) => {
  if (event.source !== window.parent || event.data?.type !== "streamlit:render") return;
  if (parentOrigin && event.origin !== parentOrigin) return;
  parentOrigin = event.origin;
  const args = event.data.args;
  disabled = event.data.disabled;
  declaredDuration = args.duration_s;
  segmentStart = args.segment_start_s ?? 0;
  const url = new URL(args.audio_url, parentOrigin).href;
  if (url !== audioUrl) loadSource(args, url);
  const request = args.seek_request;
  if (request && request.revision > Math.max(
    appliedRevision, pendingSeek?.revision ?? 0, activeSeek?.revision ?? 0
  )) {
    pendingSeek = {
      position: request.position_s,
      revision: request.revision,
      origin: "external_seek",
    };
  }
  applyPendingSeek();
  updateControls();
});

playToggle.addEventListener("click", async () => {
  if (!audio.paused && !audio.ended) {
    audio.pause();
    return;
  }
  try {
    await audio.play();
  } catch (error) {
    // A seek or source change can harmlessly interrupt an outstanding play().
    if (error.name !== "AbortError") {
      status.textContent = "Playback could not start. Press Play to try again.";
      status.hidden = false;
    }
  }
});

seek.addEventListener("input", () => {
  editing = true;
  updateControls();
});
seek.addEventListener("change", () => {
  const position = Number(seek.value);
  const externalRevision = activeSeek?.revision ?? appliedRevision;
  pendingSeek = {position, revision: externalRevision, origin: "user_seek"};
  applyPendingSeek();
});
seek.addEventListener("blur", () => {
  editing = false;
  updateControls();
});
seek.addEventListener("pointercancel", () => {
  editing = false;
  updateControls();
});

audio.addEventListener("loadedmetadata", () => {
  applyPendingSeek();
  updateControls();
});
audio.addEventListener("durationchange", updateControls);
audio.addEventListener("seeked", completeSeek);
audio.addEventListener("timeupdate", () => {
  updateControls();
  if (!audio.paused && !audio.ended) report("playback");
});
audio.addEventListener("play", () => {
  status.hidden = true;
  updateControls();
  report("playback", true);
});
for (const event of ["pause", "ended"]) {
  audio.addEventListener(event, () => {
    updateControls();
    report("playback", true);
  });
}
audio.addEventListener("error", () => {
  status.textContent = "The audio preview could not be loaded.";
  status.hidden = false;
  updateControls();
});

send("streamlit:componentReady", {apiVersion: 1});
new ResizeObserver(() => {
  send("streamlit:setFrameHeight", {height: Math.ceil(document.body.getBoundingClientRect().height)});
}).observe(document.body);
