"""Compatibility entrypoint for the packaged inference runner."""
import sys
from alphafold3 import inference

if __name__ == "__main__":
    inference.run()
else:
    sys.modules[__name__] = inference
