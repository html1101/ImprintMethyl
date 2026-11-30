"""Run dnabert2 A/B/C on the shared strain-aware, DMR-balanced pipeline.

Use ``python models/dnabert2/finetune.py`` or ``python -m models.dnabert2.finetune``.
All experiment settings are environment variables documented in the README.
"""
from pathlib import Path
import sys

# Direct script execution puts only this directory on sys.path. Add the
# repository root so sibling common code is available on workstations and HPC.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.common.training import run
from models.dnabert2.backend import DNABERTBackend


def main():
    return run(DNABERTBackend())


if __name__ == "__main__":
    main()
