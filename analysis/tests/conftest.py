import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
ANALYSIS = TESTS.parent
sys.path.insert(0, str(ANALYSIS))
sys.path.insert(0, str(TESTS))
