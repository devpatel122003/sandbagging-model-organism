# Sandbagging model organism

Research setup for checking local ML hardware and recording experiment provenance before sandbagging studies.

This checkout covers environment preparation. It contains device detection and provenance utilities. The empty model directory provides no trained model or evidence of sandbagging behavior.

## Check the local backend

Follow [the setup record](docs/01-setup.md) for the Apple silicon environment and [the glossary](docs/00-GLOSSARY.md) for terminology. With Python 3.12 on a compatible Mac, run from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "from config.device import describe; print(describe())"
.venv/bin/python scripts/verify_gpu.py
```

Compare the device reported by [the detector](config/device.py) with [the verification script](scripts/verify_gpu.py). Check where tensors actually execute before interpreting close numerical results. Keep the environment captured in `requirements.lock.txt` with any reproduction notes.
