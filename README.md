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

## Read the experiment record

| Artifact | What it tells you |
| --- | --- |
| [Device detection](config/device.py) | Which backend is available and which device PyTorch will use |
| [Provenance](config/provenance.py) | Source inventory, environment lock fingerprint, Git commit and working tree state |
| [Verification records](results/) | Hardware checks from prior runs, with separate JSON records |
| [Setup script](scripts/setup_env.sh) | How the original machine’s environment was prepared |

A passing device check is evidence about the runtime only. To compare two runs, check the Git revision and dirty flag alongside the lock fingerprint. A shared commit can still produce different results when a working tree contains local edits.

## Inspect provenance without starting training

```sh
python -m config.provenance
```

The command prints a source inventory and environment information. Keep a copy with any future experiment results. A missing lock hash means the lockfile was unavailable to the collector. No training step is required for this inspection.
