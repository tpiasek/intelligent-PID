"""
Plant variants used by the agent on top of the project's two-tank process.
"""

from __future__ import annotations

import numpy as np

import config  # noqa: F401  (sets up sys.path for the project-level modules)
from process import Process, N_SUB


class ValveProcess(Process):
    """
    process.Process with an outlet valve on the output tank (tank 2).

    Opening the valve (valve_open = True) adds a constant outflow q from
    tank 2, i.e. a load disturbance acting directly on the plant, after the
    actuator saturation and the transport delay:
        Tb*dy2/dt = y1 - y2 - q
    With the valve closed it behaves exactly like process.Process.
    """

    def __init__(self, *args, valve_flow: float = 0.0, **kwargs):
        self.valve_flow = float(valve_flow)
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self.valve_open = False

    def step(self, u):
        if not self.valve_open:
            return super().step(u)

        # Same as Process.step, plus the valve outflow in tank 2.
        u_real = min(max(u, self.umin), self.umax)
        if self.tau > 0:
            u_del = self.buffer[0]
            self.buffer.append(u_real)
        else:
            u_del = u_real

        h = self.Ts / N_SUB
        for _ in range(N_SUB):
            q = self.valve_flow if self.y2 > 0.0 else 0.0   # empty tank cannot drain
            dy1 = (self.K * u_del - 2.0 * np.sqrt(self.y0 * max(self.y1, 0.0))) / self.Ta
            dy2 = (self.y1 - self.y2 - q) / self.Tb
            self.y1 += h * dy1
            self.y2 += h * dy2
        return self.y2
