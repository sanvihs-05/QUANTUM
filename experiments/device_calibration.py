"""Write a device calibration snapshot for the best n-qubit chain (see qfin/device.py).

    python -m experiments.device_calibration --backend FakeSherbrooke --qubits 6
"""
import argparse

from qfin import device

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="FakeSherbrooke")
ap.add_argument("--qubits", type=int, default=6)
a = ap.parse_args()
print(device.extract_calibration(a.backend, a.qubits))
