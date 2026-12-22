"""E-018 group "regular" (see research_e018.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from research_e018 import main  # noqa: E402

main("regular")
