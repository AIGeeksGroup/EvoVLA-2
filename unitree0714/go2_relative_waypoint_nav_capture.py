#!/usr/bin/env python3
"""Run waypoint navigation/capture after aligning the JSON route to the live start pose.

Place the robot at the physical route start before launching this script.  The
first JSON waypoint is mapped to the robot's current x/y/z/yaw, and every later
waypoint is rebuilt from its recorded displacement and yaw relative to that
first waypoint.  Navigation and continuous camera/state capture are provided
by go2_waypoint_nav_capture.py.
"""

from typing import List, Optional

import go2_waypoint_nav_capture as navigation


DESCRIPTION = (
    "Align the recorded JSON route to the robot's live start pose, then navigate "
    "the recalculated waypoints while continuously capturing images and state."
)


def main(argv: Optional[List[str]] = None) -> int:
    return navigation.main(
        argv,
        default_absolute_route=False,
        description=DESCRIPTION,
    )


if __name__ == "__main__":
    raise SystemExit(main())
