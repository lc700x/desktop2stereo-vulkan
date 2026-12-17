"""Bounded PCM playback clocked by successfully presented source video PTS."""

from __future__ import annotations

import math
import threading
from statistics import median
from collections import deque
from typing import Any

import numpy as np


class MediaAudioSync:
    """Keep source sample identity while aligning audio and visible video.

    In the default video-master mode, audio is withheld until the matching
    picture is visible. In audio-master mode, the first presentation still owns
    the start gate, then the PortAudio DAC timeline advances continuously while
    stale video may be dropped. DAC timestamps, not decoder read times, define
    playback time. Samples otherwise play once at the original rate; resync
    skips late source samples instead of slowing or resampling them.
    """

    def __init__(
        self,
        *,
        generation: int,
        start_pts: float,
        sample_rate: int = 48000,
        audio_master: bool = False,
    ) -> None:
        self.generation = int(generation)
        self.start_pts = float(start_pts)
        self.sample_rate = int(sample_rate)
        self._audio_master = bool(audio_master)
        self._condition = threading.Condition()
        self._blocks: deque[tuple[int, np.ndarray]] = deque()
        self._read_frames = 0
        self._offset = 0
        self._video: tuple[int, float, float, float] | None = None
        self._presentation_epochs: deque[float] = deque(maxlen=9)
        self._presentation_periods: deque[float] = deque(maxlen=9)
        self._clock_epoch = 0.0
        self._clock_started = False
        self._aligned = False
        self._audio_pts: float | None = None
        self._dac_at = 0.0
        self._audio_end_pts = 0.0
        self._sync_error_ms: float | None = None
        self._dac_blocks: deque[tuple[float, float, int]] = deque(maxlen=64)
        self._resync_frames = 0
        self._underruns = 0
        self._device_underflows = 0
        self._held_frames = 0
        self._preroll_frames = 0
        self._closed = False
        self._source_eof = False
        self._trailing_silence_frames = 0

    def observe_video(self, generation: int, index: int, pts: float, at: float, period: float) -> None:
        if generation != self.generation or not all(math.isfinite(value) for value in (pts, at, period)):
            return
        with self._condition:
            if self._closed or (self._video is not None and index <= self._video[0]):
                return
            source_period = max(0.001, float(period))
            if self._video is not None:
                _, previous_pts, previous_at, previous_period = self._video
                elapsed = float(at) - previous_at
                if abs(elapsed - (pts - previous_pts)) > 2.0 * previous_period:
                    self._presentation_epochs.clear()
                if 0.001 <= elapsed <= 1.0:
                    self._presentation_periods.append(elapsed)
            # Source FPS is not presentation FPS: a 120 FPS file can be shown
            # at 24-60 FPS after inference. Use the measured display cadence so
            # audio does not insert silence every 1.5 source-frame intervals.
            presentation_period = (
                median(self._presentation_periods)
                if self._presentation_periods
                else source_period
            )
            presentation_period = max(
                source_period,
                min(0.25, float(presentation_period)),
            )
            self._video = (
                int(index),
                float(pts),
                float(at),
                presentation_period,
            )
            if self._audio_master:
                if not self._clock_started:
                    self._clock_epoch = float(at) - float(pts)
                    self._clock_started = True
                self._condition.notify_all()
                return
            self._presentation_epochs.append(float(at) - float(pts))
            # A missed display tick must not modulate audio by a whole refresh.
            # Use the measured short-window phase, not a configured delay.
            self._clock_epoch = median(self._presentation_epochs)
            self._condition.notify_all()

    def enqueue(self, samples: np.ndarray, stop: threading.Event) -> bool:
        """Backpressure only the decoder; PCM storage stays bounded to 200 ms."""
        with self._condition:
            while len(self._blocks) >= 20 and not self._closed and not stop.is_set():
                self._condition.wait(0.01)
            if self._closed or stop.is_set():
                return False
            self._blocks.append((self._read_frames, samples))
            self._read_frames += len(samples)
            return True

    @staticmethod
    def _video_pts(video: tuple[int, float, float, float], at: float) -> float:
        _, pts, presented_at, period = video
        # A stalled/paused picture is not permission to continue audio forever.
        return pts + min(period, at - presented_at)

    def render(
        self,
        output: np.ndarray,
        *,
        dac_at: float,
        volume: float,
        muted: bool,
        callback_at: float | None = None,
    ) -> None:
        output.fill(0)
        with self._condition:
            video = self._video
            if self._closed or video is None:
                self._held_frames += len(output)
                return
            callback_at = dac_at if callback_at is None else callback_at
            # A high-FPS source can be presented through a much slower
            # inference/output cadence. Keep a short continuity floor so the
            # first few callbacks do not alternate between samples and silence
            # while the next presented frame is still in flight.
            fresh_window = max(0.12, 1.5 * float(video[3]))
            continuous_clock = (
                self._audio_master
                or callback_at - video[2] <= fresh_window
            )

            # The DAC buffer plays in the future. Predict that future source
            # time while fresh video is arriving, rather than inserting silence
            # every time a 10 ms audio block straddles a 24 fps video tick.
            def expected(at: float) -> float:
                if continuous_clock:
                    return at - self._clock_epoch
                return self._video_pts(video, at)

            target_pts = expected(dac_at)
            written = 0
            resync_target = None
            while written < len(output) and self._blocks:
                start_frame, samples = self._blocks[0]
                sample_pts = self.start_pts + (start_frame + self._offset) / self.sample_rate
                if not self._aligned:
                    discard = min(
                        len(samples) - self._offset, max(0, int(round((target_pts - sample_pts) * self.sample_rate)))
                    )
                    self._offset += discard
                    self._preroll_frames += discard
                    if self._offset == len(samples):
                        self._blocks.popleft()
                        self._offset = 0
                        continue
                    sample_pts = self.start_pts + (start_frame + self._offset) / self.sample_rate
                    self._aligned = True
                sample_dac_at = dac_at + written / self.sample_rate
                expected_pts = expected(sample_dac_at)
                ahead = sample_pts - expected_pts
                block_period = len(output) / self.sample_rate
                # Ignore normal video/decoder jitter. Hard sample deletion is
                # reserved for a genuine discontinuity; small corrections here
                # cause audible crackle on high-FPS media presented through a
                # slower inference cadence.
                late_threshold = (
                    block_period
                    if self._audio_master
                    else 0.10
                )
                if self._aligned and ahead < -late_threshold:
                    resync_target = expected_pts
                if resync_target is not None and sample_pts < resync_target - 0.5 / self.sample_rate:
                    # Recover a measured startup/seek/underrun discontinuity
                    # in source-sample units; never let latency keep accumulating.
                    discard = min(
                        len(samples) - self._offset, int(round((resync_target - sample_pts) * self.sample_rate))
                    )
                    self._offset += discard
                    self._resync_frames += discard
                    if self._offset == len(samples):
                        self._blocks.popleft()
                        self._offset = 0
                    continue
                if ahead > max(0.05, 0.5 * block_period):
                    silence = min(len(output) - written, max(1, int(math.ceil(ahead * self.sample_rate))))
                    written += silence
                    self._held_frames += silence
                    continue
                # Only send source samples belonging to the latest visible
                # video's time interval, including the DAC buffer's end.
                if continuous_clock:
                    allowed = len(output)
                else:
                    allowed = max(
                        0,
                        int(
                            round(
                                (video[1] + video[3] - sample_pts)
                                * self.sample_rate
                            )
                        ),
                    )
                count = min(len(samples) - self._offset, len(output) - written, allowed)
                if count <= 0:
                    self._held_frames += len(output) - written
                    written = len(output)
                    break
                gain = 0.0 if muted else max(0.0, min(1.0, float(volume)))
                np.multiply(samples[self._offset : self._offset + count], gain, out=output[written : written + count])
                self._audio_pts = sample_pts
                self._dac_blocks.append((sample_dac_at, sample_pts, count))
                self._dac_at = sample_dac_at
                self._audio_end_pts = sample_pts + count / self.sample_rate
                self._sync_error_ms = (sample_pts - expected_pts) * 1000.0
                if self._audio_master:
                    # Re-anchor projections as the device clock advances. A
                    # fixed first-frame epoch accumulates sample-clock drift.
                    self._clock_epoch = sample_dac_at - sample_pts
                written += count
                self._offset += count
                if self._offset == len(samples):
                    self._blocks.popleft()
                    self._offset = 0
            if written < len(output):
                if self._source_eof:
                    self._trailing_silence_frames += len(output) - written
                else:
                    self._underruns += 1
            self._condition.notify_all()

    def note_source_eof(self) -> None:
        """A decoded audio stream can end slightly before the video timeline."""
        with self._condition:
            self._source_eof = True
            self._condition.notify_all()

    def note_device_underflow(self) -> None:
        with self._condition:
            self._device_underflows += 1

    def _audio_master_position_locked(self, at: float) -> float | None:
        if not self._audio_master or not self._clock_started:
            return None
        if not self._dac_blocks:
            return float(at) - self._clock_epoch
        for dac_at, pts, frames in reversed(self._dac_blocks):
            end = dac_at + frames / self.sample_rate
            if dac_at <= at < end:
                return pts + at - dac_at
        first = self._dac_blocks[0]
        if at < first[0]:
            return first[1]
        last = self._dac_blocks[-1]
        last_end = last[0] + last[2] / self.sample_rate
        # A decoder gap produces silence, not a paused source clock. Continue
        # from the last DAC block so stale video is selected against that gap.
        return last[1] + last[2] / self.sample_rate + max(0.0, at - last_end)

    def media_position_at(self, host_at: float) -> float | None:
        """Return the DAC-master source position for scheduler decisions."""
        with self._condition:
            return self._audio_master_position_locked(float(host_at))

    def host_time_for_pts(self, pts: float) -> float | None:
        """Return when an audio-master source PTS belongs on the host clock."""
        with self._condition:
            if not self._audio_master or not self._clock_started:
                return None
            return float(pts) + self._clock_epoch

    def snapshot(self, at: float) -> dict[str, Any]:
        with self._condition:
            audio_pts = None
            for dac_at, pts, frames in reversed(self._dac_blocks):
                if dac_at <= at < dac_at + frames / self.sample_rate:
                    audio_pts = pts + at - dac_at
                    break
            if self._audio_master:
                video_pts = self._audio_master_position_locked(float(at))
            else:
                video_pts = (
                    self._video_pts(self._video, at)
                    if self._video is not None
                    else None
                )
            return {
                "clock": (
                    "portaudio_dac_audio_master"
                    if self._audio_master
                    else "presented_video_pts_portaudio_dac"
                ),
                "sampled_at": at,
                "video_display_at": self._video[2] if self._video is not None else None,
                "last_audio_dac_at": self._dac_at,
                "audio_pts": audio_pts,
                "video_pts": video_pts,
                "offset_ms": (audio_pts - video_pts) * 1000.0
                if audio_pts is not None and video_pts is not None
                else None,
                "callback_offset_ms": self._sync_error_ms,
                "buffered_blocks": len(self._blocks),
                "underruns": self._underruns,
                "device_underflows": self._device_underflows,
                "source_eof": self._source_eof,
                "trailing_silence_frames": self._trailing_silence_frames,
                "held_frames": self._held_frames,
                "preroll_frames": self._preroll_frames,
                "resync_frames": self._resync_frames,
            }

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._blocks.clear()
            self._condition.notify_all()
