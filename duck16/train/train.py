"""Run mjlab's train script with the Duck16 task registered."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duck16_velocity  # noqa: F401  registers Duck16-Velocity-Flat
from mjlab.scripts.train import main

if __name__ == "__main__":
    main()
