from __future__ import annotations

import numpy as np
from scipy.signal import detrend, find_peaks


def load_clock_model(path):
    import tellurium as te
    return te.loadSBMLModel(str(path))


def simulate_clock(rr, end=240.0, points=2401):
    result = rr.simulate(0.0, float(end), int(points))
    arr = np.asarray(result)

    if arr.dtype.names:
        names = list(arr.dtype.names)
        return {name: np.asarray(arr[name], dtype=float) for name in names}

    arr = arr.astype(float)
    names = list(result.colnames)
    return {name: arr[:, i] for i, name in enumerate(names)}


def _period_and_amplitude(time, y, min_period=12.0, max_period=40.0):
    y = np.asarray(y, dtype=float)
    t = np.asarray(time, dtype=float)
    mask = np.isfinite(y) & np.isfinite(t)
    y, t = y[mask], t[mask]

    if y.size < 20:
        return np.nan, 0.0

    y = detrend(y)
    amp = float(np.max(y) - np.min(y))
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        return np.nan, amp

    peaks, _ = find_peaks(
        y,
        distance=max(1, int(min_period / dt)),
        prominence=0.1 * np.std(y) + 1e-12,
    )
    if len(peaks) >= 2:
        periods = np.diff(t[peaks])
        periods = periods[(periods >= min_period) & (periods <= max_period)]
        if periods.size:
            return float(np.median(periods)), amp

    freqs = np.fft.rfftfreq(y.size, d=dt)
    power = np.abs(np.fft.rfft(y)) ** 2
    valid = (freqs >= 1.0 / max_period) & (freqs <= 1.0 / min_period)
    if not np.any(valid):
        return np.nan, amp

    f = freqs[valid][np.argmax(power[valid])]
    return (float(1.0 / f) if f > 0 else np.nan), amp


def select_clock_species(data):
    time = data["time"]
    best = (-1.0, None, np.nan, 0.0)

    for name, y in data.items():
        if name == "time":
            continue
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).any() or np.ptp(y) == 0:
            continue

        k = max(1, len(y) // 4)
        period, amp = _period_and_amplitude(time[k:], y[k:])
        score = amp / (np.mean(np.abs(y[k:])) + 1e-12)

        if score > best[0]:
            best = (score, name, period, amp)

    if best[1] is None:
        raise RuntimeError("No oscillatory floating species found")

    return best[1], best[2], best[3]


def clock_signal(data, species, n=48, last_hours=48.0):
    t = np.asarray(data["time"], dtype=float)
    y = np.asarray(data[species], dtype=float)
    mask = t >= t[-1] - last_hours
    t2, y2 = t[mask], y[mask]

    grid = np.linspace(t2[0], t2[-1], int(n))
    sig = np.interp(grid, t2, y2)
    lo, hi = float(np.min(sig)), float(np.max(sig))
    return (sig - lo) / (hi - lo + 1e-12)
