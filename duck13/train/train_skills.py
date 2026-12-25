"""mjlab's train script with the Duck13 skills registered."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duck13_skills  # noqa: F401
from mjlab.scripts.train import main

if __name__ == "__main__":
    main()
