"""Time the whole command, image file to printed millimetres, five runs.

Usage: python -m measurement.benchmark photo.jpg
"""
import argparse
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RUNS = 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    args = parser.parse_args()
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        subprocess.run([sys.executable, "-m", "inference.measure", args.image, "--overlay", str(Path(tempfile.gettempdir()) / "benchmark_overlay.jpg")],
                       check=False, capture_output=True)
        times.append(time.perf_counter() - start)
    print(f"runs: {[round(t, 2) for t in times]}")
    print(f"median {statistics.median(times):.2f} s, min {min(times):.2f} s, max {max(times):.2f} s")


if __name__ == "__main__":
    main()
