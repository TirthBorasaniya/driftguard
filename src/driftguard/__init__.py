"""DriftGuard: streaming network intrusion detection with drift-gated retraining."""

import os

__version__ = "2.0.0"
# ONNX Runtime reports its use to Microsoft from the moment it is imported, unless this is set
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
