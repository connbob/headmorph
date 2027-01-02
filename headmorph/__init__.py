import os

BUILD = "0.7.0"  # shown in the app; the same as in pyproject.toml

# NumPy reads this when it loads. Its default of one thread per core spends five times the CPU here
# for no gain, because the matrices are small.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
