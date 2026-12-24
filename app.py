"""Run the same planner from Python, an IDE or the Windows shortcut."""

import sys

from server import launch

if __name__ == "__main__":
    launch(open_browser=True, demo="--demo" in sys.argv[1:])
