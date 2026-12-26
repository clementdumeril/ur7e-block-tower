"""Put the package on the path: the tests then run without a ROS workspace."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
