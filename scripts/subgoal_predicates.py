#!/usr/bin/env python3
"""Heuristic sub-goal predicates for the two LIBERO anchor tasks (docs/PROTOCOL.md §3).

LIBERO only reports final task success. To report sub-step success rates we derive
three predicates from simulation state while the eval loop runs:

    grasp   : target object lifted >= lift_delta_m above its initial z
    place   : target object xy within place_radius_m of the container centre
    release : gripper opening >= gripper_open_width

TODO (Phase 4, before running the final anchor eval):
  * confirm how to read object / container poses from the robosuite env used by
    lerobot-eval's libero wrapper (and which body ids belong to the target),
  * calibrate thresholds on 2-3 episodes, then FREEZE them (write back into
    docs/PROTOCOL.md) — do not tune after seeing policy results.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class SubgoalThresholds:
    lift_delta_m: float = 0.03
    place_radius_m: float = 0.08
    gripper_open_width: float = 0.04


@dataclass
class SubgoalTracker:
    thresholds: SubgoalThresholds = field(default_factory=SubgoalThresholds)
    events: dict[str, bool] = field(default_factory=lambda: {"grasp": False, "place": False, "release": False})

    def update(
        self,
        *,
        object_z: float,
        object_init_z: float,
        object_xy: tuple[float, float],
        target_xy: tuple[float, float],
        gripper_width: float,
    ) -> dict[str, bool]:
        """Update latched predicates from one env step; returns current events."""
        if (object_z - object_init_z) >= self.thresholds.lift_delta_m:
            self.events["grasp"] = True
        if math.dist(object_xy, target_xy) <= self.thresholds.place_radius_m:
            self.events["place"] = True
        if gripper_width >= self.thresholds.gripper_open_width:
            self.events["release"] = True
        return dict(self.events)

    def reset(self) -> None:
        for k in self.events:
            self.events[k] = False


def main() -> None:  # tiny self-check, no simulator needed
    t = SubgoalTracker()
    out = t.update(object_z=0.10, object_init_z=0.05, object_xy=(0.0, 0.0), target_xy=(0.01, 0.01), gripper_width=0.05)
    print("self-check (expect all True):", out)


if __name__ == "__main__":
    main()
