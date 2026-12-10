"""Compatibility imports for the RFD4 API; the runner stays at its upstream path."""
import sys
import run_alphafold

sys.modules[__name__] = run_alphafold
