# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Long takes with MiniMax H3 Context Windows: where each window falls and what each one is told.

A video longer than the model can sample in one pass is sampled in windows that overlap. Each window is a clip of its own
for the model, so it needs a prompt of its own: the part of the action that happens while it runs. Here the action is
written once, by seconds, and handed out to the windows:

  One continuous aerial shot, no cuts. <Subject 1> flies the grey jet.     <- kept in every window
  0: Inside the cockpit, the camera faces <Subject 1> ...                  <- from second 0
  8: The camera pulls back and passes through the canopy glass ...         <- from second 8
  sound: jet engines, wind                                                 <- sound / music / style, as in any light prompt

The window layout mirrors ComfyUI core (comfy_extras/nodes_context_windows.py, MiniMaxH3ContextWindows, v0.48-0.49):
lengths in frames on the 17k+5 grid become 5k+2 latents, windows step by length minus overlap, and the last one is moved
back to end with the video. With 'split_conds_to_windows' on, core picks the conditioning of a window by where its centre
falls among the conditionings; `cond_order` lists them so that every window gets its own.

Pure Python: no torch, no ComfyUI.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import h3_grammar as G
from . import h3_grid as grid
from . import h3_light as L

FRAMES_PER_LATENT = (1, 4, 4, 4, 4)     # pixel frames of the latents of one 17-frame block
MIN_WINDOW_FRAMES = 22
MIN_OVERLAP_FRAMES = 5

BEATS_HELP = ("Write the action by seconds: a line that starts with a second, '8: the camera pulls back through the glass', says what "
              "happens from that second on. What is written before the first of those lines is told to every window: who is there, "
              "where, and that it is one continuous shot.")


def pixel_starts(latents: int):
    """The frame each video latent starts at, plus the end of the last one."""
    starts = [0]
    for k in range(int(latents)):
        starts.append(starts[-1] + FRAMES_PER_LATENT[k % 5])
    return starts


def frames_of_latents(latents: int) -> int:
    """Frames of a clip of `latents` latents that starts on a block: 7 -> 22, 37 -> 124."""
    return pixel_starts(latents)[-1]


@dataclass
class Window:
    index: int
    latent_start: int
    latent_count: int
    frame_start: int
    frame_end: int            # exclusive

    @property
    def frames(self) -> int:
        return self.frame_end - self.frame_start

    @property
    def start_s(self) -> float:
        return self.frame_start / grid.FPS

    @property
    def end_s(self) -> float:
        return self.frame_end / grid.FPS


@dataclass
class Plan:
    frames: int               # the whole video, on the grid
    latents: int
    window_frames: int        # what to type in context_length
    overlap_frames: int       # what to type in context_overlap
    window_latents: int
    overlap_latents: int
    windows: list
    exact: bool               # False when the last window had to be moved back and overlaps more than the others

    @property
    def seconds(self) -> float:
        return self.frames / grid.FPS


def plan(frames: int, window: int, overlap: int) -> Plan:
    """The windows core makes for a video of `frames` frames with this window length and overlap (both in frames)."""
    frames = grid.align_frame_count(frames)
    total = grid.video_latent_t(frames)
    wl = grid.video_latent_t(max(MIN_WINDOW_FRAMES, int(window)))
    ol = min(grid.video_latent_t(max(MIN_OVERLAP_FRAMES, int(overlap))), wl - 5)
    starts = pixel_starts(total)

    def make(i, s, count):
        return Window(i, s, count, starts[s], starts[s + count])

    if total <= wl:
        return Plan(frames, total, frames_of_latents(wl), frames_of_latents(ol), wl, ol, [make(0, 0, total)], True)
    delta = wl - ol
    windows, exact = [], True
    for s in range(0, total, delta):
        if s + wl >= total:
            exact = s + wl == total
            windows.append(make(len(windows), total - wl, wl))
            break
        windows.append(make(len(windows), s, wl))
    return Plan(frames, total, frames_of_latents(wl), frames_of_latents(ol), wl, ol, windows, exact)


def exact_layouts(frames: int, max_window: int = 0, limit: int = 6):
    """(windows, window frames, overlap frames) of the layouts that cover the video with every overlap the same, fewest windows first.

    Overlaps from 22 frames up to a third of the window."""
    frames = grid.align_frame_count(frames)
    total = grid.video_latent_t(frames)
    found = []
    for n in range(1, (total - 2) // 5):                    # window of 5n + 2 latents
        wl = 5 * n + 2
        if max_window and frames_of_latents(wl) > max_window:
            break
        for m in range(1, n):                                # overlap of 5m + 2 latents
            ol = 5 * m + 2
            if ol * 3 > wl:
                break
            if (total - wl) % (wl - ol) == 0:
                found.append(((total - wl) // (wl - ol) + 1, frames_of_latents(wl), frames_of_latents(ol)))
    found.sort(key=lambda item: (item[0], item[2]))
    return found[:limit]


def region_index(window: Window, total_latents: int, regions: int) -> int:
    """The conditioning core gives a window when there are `regions` of them (IndexListContextWindow.get_region_index)."""
    centre = (2 * window.latent_start + window.latent_count - 1) / (2 * total_latents)
    return min(max(int(centre * regions), 0), regions - 1)


def cond_order(p: Plan):
    """For each conditioning to send, in order, the window it belongs to: core then hands every window its own."""
    count = len(p.windows)
    if count == 1:
        return [0]
    for regions in range(count, 8 * count + 1):
        slots = [region_index(w, p.latents, regions) for w in p.windows]
        if len(set(slots)) == count:
            return [min(range(count), key=lambda k: (abs(slots[k] - r), k)) for r in range(regions)]
    raise ValueError("these windows overlap too much to give each one its own prompt: lower the overlap")


# ───────────────────────────────────────────────────────────── the action, by seconds
@dataclass
class Beat:
    start: float
    text: str
    end: float = 0.0


def beats_from_text(text: str, seconds: float):
    """(what every window is told, the beats, notes) from a text whose timed lines open the beats."""
    always, beats, notes = [], [], []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        found = L._CUT_LINE.match(line)
        if found:
            beats.append(Beat(int(found.group(1) or 0) * 60 + float(found.group(2)), found.group(3).strip()))
        elif beats:
            beats[-1].text += " " + line
        else:
            always.append(line)
    for before, after in zip(beats, beats[1:]):
        if after.start <= before.start:
            raise ValueError("the seconds that open the lines must grow: '%g:' comes after '%g:'" % (after.start, before.start))
    late = [b for b in beats if b.start >= seconds]
    for b in late:
        notes.append("warning: the line that starts at %g s is past the end of the video (%.2f s) and is left out" % (b.start, seconds))
    beats = [b for b in beats if b.start < seconds]
    for b, following in zip(beats, beats[1:] + [None]):
        b.end = following.start if following else seconds
    return " ".join(always), beats, notes


def _seconds(value: float) -> str:
    return "%g" % round(value, 1)


def _unit(value: float) -> str:
    return "second" if round(value, 1) == 1 else "seconds"


def window_text(always: str, beats, window: Window) -> str:
    """What one window is told: the constant part and the beats that happen while it runs, on its own clock."""
    a, e = window.start_s, window.end_s
    inside = []
    for b in beats:
        s, t = max(b.start, a), min(b.end, e)
        if t - s >= min(0.5, (b.end - b.start) / 2.0):
            inside.append((s - a, t - a, b))
    parts = [L._sentence(always)] if G._one_line(always) else []
    length = e - a
    for i, (s, t, b) in enumerate(inside):
        body = G._one_line(b.text)
        if len(inside) == 1 and s < 0.25 and length - t < 0.25:
            parts.append(L._sentence(body))
            continue
        # a heading, so that it covers every sentence of the beat and the beat stays as it was written
        if i == 0 and s < 0.25:
            lead = "In the first %s %s: " % (_seconds(t), _unit(t))
        elif i == len(inside) - 1 and length - t < 0.25:
            lead = "From %s s to the end: " % _seconds(s)
        else:
            lead = "From %s s to %s s: " % (_seconds(s), _seconds(t))
        parts.append(L._sentence(lead + body))
    return " ".join(parts)


def window_prompts(text, p: Plan, specs=None, language: str = "English"):
    """([prompt of each window], check text, ok). One prompt for all when the text has no timed lines or is a finished prompt."""
    specs = list(specs or [])
    notes = []
    if not G._one_line(text):
        raise ValueError("the prompt is empty: write what is seen and heard, by seconds")
    if L.is_sectioned(text):
        prompt, check, ok = L.light_prompt(text, frames=p.windows[0].frames, specs=specs, language=language)
        return [prompt] * len(p.windows), check + "\nevery window gets this prompt: it is a finished prompt, used as written", ok
    body, extras = L.split_extras(text)
    always, beats, beat_notes = beats_from_text(body, p.seconds)
    notes += beat_notes
    if not beats:
        notes.append("warning: no line starts with a second, so every window is told the same. " + BEATS_HELP)
    prompts, checks, ok = [], [], True
    for w in p.windows:
        told = window_text(always, beats, w) if beats else always
        if not G._one_line(told):
            raise ValueError("nothing is written for the window from %.1f s to %.1f s: start the first timed line at 0, or write "
                             "a line before it" % (w.start_s, w.end_s))
        prompt, check, fine = L.light_prompt(told, sound=extras.get("sound", ""), style=extras.get("style", ""),
                                             music=extras.get("music", "N/A"), frames=w.frames, specs=specs, language=language)
        prompts.append(prompt)
        ok = ok and fine
        checks.append("window %d, %.1f-%.1f s:\n%s\n%s" % (w.index + 1, w.start_s, w.end_s, prompt, check))
    return prompts, "\n\n".join(checks + notes), ok


def describe(p: Plan) -> str:
    """The layout in words: how many windows, where they join, what to set on MiniMax H3 Context Windows."""
    lines = ["%d frames (%.2f s) in %d window%s of %d frames (%.2f s), overlap %d frames (%.2f s)"
             % (p.frames, p.seconds, len(p.windows), "" if len(p.windows) == 1 else "s", p.window_frames, p.window_frames / grid.FPS,
                p.overlap_frames, p.overlap_frames / grid.FPS)]
    for w in p.windows:
        lines.append("  window %d: %.2f-%.2f s (frames %d-%d)" % (w.index + 1, w.start_s, w.end_s, w.frame_start, w.frame_end - 1))
    if len(p.windows) == 1:
        lines.append("the video fits in one window: MiniMax H3 Context Windows does nothing at this length")
    else:
        lines.append("on MiniMax H3 Context Windows: context_length %d, context_overlap %d, split_conds_to_windows on"
                     % (p.window_frames, p.overlap_frames))
        if not p.exact:
            lines.append("the last window is moved back to end with the video, so it overlaps the one before more than the others")
            options = sorted(exact_layouts(p.frames, limit=200), key=lambda o: (abs(o[1] - p.window_frames), o[2]))[:4]
            if options:
                lines.append("even layouts for this length: " + "; ".join("%d x %d (overlap %d)" % o for o in options))
    return "\n".join(lines)
