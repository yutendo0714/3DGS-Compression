"""Project locations. Every path is absolute so jobs can run from any CWD."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COSA_ROOT = ROOT / "third_party" / "COSA-GS"
DATA_ROOT = ROOT / "data"
OUTPUTS = ROOT / "outputs"
LOGS = ROOT / "logs"
CONFIGS = ROOT / "configs"
REGISTRY = ROOT / "docs" / "experiments" / "runs.jsonl"
PYTHON = ROOT / ".venv" / "bin" / "python"


def ensure_cosa_importable() -> None:
    """Make COSA-GS's top-level packages (scaffold_codec, scene, utils, ...) importable."""
    if str(COSA_ROOT) not in sys.path:
        sys.path.insert(0, str(COSA_ROOT))
