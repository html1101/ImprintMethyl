"""Run cnn A/B/C on the shared strain-aware, DMR-balanced pipeline.

Use ``python models/cnn/finetune.py`` or ``python -m models.cnn.finetune``.
All experiment settings are environment variables documented in the README.
"""
from pathlib import Path
import sys

# Direct script execution puts only this directory on sys.path. Add the
# repository root so sibling common code is available on workstations and HPC.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.common.training import run
from models.cnn.model import CNNBackend


def main():
    return run(CNNBackend())


if __name__ == "__main__":
    main()
