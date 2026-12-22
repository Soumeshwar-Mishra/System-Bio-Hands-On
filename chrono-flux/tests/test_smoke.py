import numpy as np
from chronoflux.clock import _period_and_amplitude


def test_period_of_sine():
    t = np.linspace(0, 240, 2401)
    y = np.sin(2 * np.pi * t / 24.0)
    period, amplitude = _period_and_amplitude(t, y)
    assert abs(period - 24.0) < 1.0
    assert amplitude > 1.5
