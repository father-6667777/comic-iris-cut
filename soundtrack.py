"""Original electronic cue for the 316-frame, 30 fps edit. Requires NumPy."""

import wave

import numpy as np


RATE = 48_000
FRAMES = 316
SAMPLES = FRAMES * RATE // 30
CUTS = (61, 76, 91, 106, 121, 136, 151, 166, 181, 189, 197, 205, 212,
        220, 228, 236, 244, 250, 256, 263, 271, 278, 284, 291, 298)
TAU = 2.0 * np.pi


def _time(seconds):
    return np.arange(round(RATE * seconds)) / RATE


def _hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def _fade(t, attack=0.002, release=0.02):
    enter = np.minimum(1, t / attack)
    leave = np.minimum(1, (t[-1] - t) / release)
    return np.sin(0.5 * np.pi * np.minimum(enter, leave)) ** 2


def render_audio(path):
    """Render a deterministic 48 kHz, stereo, signed 16-bit PCM WAV."""
    rng = np.random.default_rng(20261217)
    main = np.zeros((SAMPLES, 2))
    space = np.zeros_like(main)

    def add(start, sound, level=1, pan=0, send=0):
        n = round(start * RATE)
        stop = min(n + len(sound), SAMPLES)
        if n >= stop:
            return
        stereo = sound[:stop - n, None] * level * np.sqrt([1 - pan, 1 + pan])
        main[n:stop] += stereo
        if send:
            space[n:stop] += stereo * send

    def noise(t, low, high):
        # A band of random phases, without external filters or audio samples.
        f = np.fft.rfftfreq(len(t), 1 / RATE)
        spectrum = np.exp(1j * rng.uniform(0, TAU, len(f)))
        spectrum *= np.exp(-(f / high) ** 4) * (1 - np.exp(-(f / low) ** 4))
        x = np.fft.irfft(spectrum, n=len(t))
        return x / x.std()

    def sweep(start, duration, rising, gain):
        t = _time(duration)
        u = t / duration if rising else 1 - t / duration
        for pan in (-0.84, 0.84):
            wind = noise(t, 90, 760) + u ** 2 * noise(t, 800, 5600) * 0.68
            add(start, wind * u ** 2.7 * _fade(t, 0.012, 0.018), gain, pan, 0.2)

    def kick(at, gain=1):
        t = _time(0.295)
        # Integral of a falling-pitch oscillator, plus a short beater transient.
        phase = TAU * (46.25 * t + 2.45 * (1 - np.exp(-t * 66))
                       + 0.8 * (1 - np.exp(-t * 540)))
        body = np.tanh(2.8 * np.sin(phase) * np.exp(-t * 16))
        click = noise(t, 2000, 6800) * np.exp(-450 * t)
        add(at, (body + 0.32 * click) * _fade(t, 0.00035), 0.94 * gain)

    def snare(at, gain=1):
        t = _time(0.245)
        skin = np.sin(TAU * (194 * t + 0.82 * (1 - np.exp(-75 * t))))
        wires = noise(t, 1150, 9500) * np.exp(-24 * t)
        add(at, (skin * np.exp(-31 * t) + 0.58 * wires) * _fade(t, 0.0005),
            0.71 * gain, 0, 0.38)
        for dt, pan in ((0.006, -0.48), (0.015, 0.48)):
            clap = noise(t, 620, 4000) * np.exp(-44 * t) * _fade(t, 0.0006)
            add(at + dt, clap, 0.28 * gain, pan, 0.34)

    def hat(at, gain, pan, opened=False):
        t = _time(0.18 if opened else 0.065)
        fizz = noise(t, 5500, 13500) + 0.28 * np.sin(TAU * 8140 * t)
        add(at, fizz * np.exp(-t * (19 if opened else 78)) * _fade(t, 0.0006),
            0.093 * gain, pan, 0.1)

    def bass(at, duration, note, lift):
        t = _time(duration)
        f = _hz(note)
        slide = np.maximum(t - duration * 0.76, 0)
        phase = TAU * (f * t + (0.5 * f / (0.24 * duration)) * slide ** 2 * lift)
        env = _fade(t, 0.075, 0.018) * np.exp(-0.89 * t)
        sub = np.tanh(1.87 * np.sin(phase) + 0.33 * np.sin(2 * phase))
        grit = np.sin(3 * phase + 0.55 * np.sin(4 * phase)) + 0.72 * np.sin(2 * phase)
        add(at + 0.031, (sub + 0.18 * grit) * env, 0.60)

    def bell(at, note, gain, pan=0, length=0.37):
        t = _time(length)
        p = TAU * _hz(note) * t
        # Tuned metal striking two slightly detuned resonators.
        mod = (1.55 * np.exp(-42 * t) + 0.38) * np.sin(2.003 * p)
        core = np.sin(p + mod) + 0.54 * np.sin(1.004 * p + mod + 0.35)
        ring = 0.43 * np.sin(3.02 * p) + 0.28 * np.sin(4.11 * p)
        wavelet = np.tanh(core + ring * np.exp(-23 * t))
        env = _fade(t, 0.002, 0.045) * np.exp(-t * 2.6 / length)
        add(at, wavelet * env, gain * 0.39, pan, 0.52)

    # Space fly-out, collapse to a dot, graphite strokes, then a flash.
    t = _time(0.86)
    low = np.sin(TAU * (37 * t + 24 * (1 - np.exp(-3.8 * t))))
    add(0, low * _fade(t, 0.095, 0.24), 0.31)
    sweep(0, 0.32, True, 0.20)
    sweep(0.29, 0.56, False, 0.24)
    kick(26 / 30, 0.76)
    bell(26 / 30, 78, 0.52, 0, 0.68)
    for i, start in enumerate((1.10, 1.205, 1.39, 1.45, 1.59, 1.73)):
        t = _time(rng.uniform(0.05, 0.125))
        pencil = noise(t, 1800, 6750) * _fade(t, 0.016, 0.033)
        add(start, pencil * (0.6 + 0.4 * np.cos(TAU * 28 * t)),
            0.055, (-1) ** i * 0.63, 0.3)
    sweep(1.13, 0.74, True, 0.17)
    snare(1.85, 0.69)
    sweep(1.85, 0.42, False, 0.21)

    # The last two four-beat phrases accelerate with the picture cuts.
    beats = [f / 30 for f in CUTS[:8] + CUTS[8::2]]
    roots = (30, 30, 26, 28, 30, 33, 32, 25, 30, 30, 26, 28, 30, 33, 32, 30)
    melody = ((78, 73), (69, 73), (74, 69), (68, 71),
              (78, 81), (76, 73), (68, 71), (73, 77),
              (78, 73), (69, 73), (74, 76), (80, 76),
              (81, 78), (76, 73), (80, 77), (78, 66))
    for i, (at, end) in enumerate(zip(beats, beats[1:])):
        span = end - at
        mid = CUTS[2 * i - 7] / 30 if i >= 8 else at + span / 2
        kick(at)
        if i % 2:
            snare(at, 0.94)
        if i in (2, 5, 10, 14):
            kick(at + span * 0.75, 0.51)
        bass(at, span - 0.034, roots[i], i in (3, 7, 11, 14))
        first, second = melody[i]
        bell(at, first, 0.91, -0.20, span * 0.74)
        bell(mid, second, 0.79 if i >= 8 else 0.62, 0.31, span * 0.56)
        if i % 4 in (1, 2, 3):
            bell(mid, roots[i] + 24, 0.48, -0.37, span * 0.58)
        if i % 4 == 0:
            bell(at, first - 12, 0.75, 0.16, span)
            sweep(at, 0.36, False, 0.086)
        for step, when in enumerate((at, (at + mid) / 2, mid, (mid + end) / 2)):
            hat(when, (0.7, 0.49, 1, 0.55)[step], (-1) ** step * 0.33,
                step == 2 and i % 2 == 0)
        if i in (3, 7, 11, 15):
            hat(end - span / 8, 0.64, 0.6)
            snare(end - span / 4, 0.4)
            sweep(end - 0.34, 0.34, True, 0.073)

    # Finish on the pull-back, leaving room for the low tail.
    at = beats[-1]
    kick(at, 1.08)
    bell(at, 66, 1.14, 0, 0.55)
    sweep(at, 0.59, False, 0.25)
    t = _time(0.60)
    add(at, np.sin(TAU * (64 * t - 32 * t ** 2)) * _fade(t, 0.12, 0.29), 0.54)

    # Stereo reflections and a short cross-channel echo, then soft limiting.
    for delay, amount in ((0.021, 0.23), (0.035, 0.21), (0.061, 0.17),
                          (0.094, 0.13), (0.1875, 0.36), (0.375, 0.18)):
        n = round(delay * RATE)
        main[n:] += amount * space[:-n, ::-1]
    main *= _fade(_time(FRAMES / 30), 0.005, 0.065)[:, None]
    master = 0.85 * np.tanh(0.99 * main)
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, RATE, SAMPLES, "NONE", "not compressed"))
        out.writeframes(np.rint(32767 * master).astype("<i2").tobytes())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="soundtrack.wav")
    render_audio(parser.parse_args().path)
