from pathlib import Path
import sys

import pytest

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))

@pytest.fixture(scope="session")
def engine():
    from core import Engine
    return Engine()
