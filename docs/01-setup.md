# 01 — Hardware, Environment, and Setup

**Date:** 2026-09-07
**Status:** Complete. GPU verification passes.
**Related:** [`00-GLOSSARY.md`](00-GLOSSARY.md) · [`../CLAUDE.md`](../CLAUDE.md)

---

## 1. What we did

### 1.1 Detected the hardware

Probed the machine with `sw_vers`, `sysctl`, and `system_profiler`:

| Property | Value |
|---|---|
| Model | MacBook Pro, `Mac16,8` |
| OS | macOS 26.3.1 (Darwin 25.3.0, arm64) |
| Chip | Apple M4 Pro |
| CPU | 12 cores — 8 performance + 4 efficiency |
| GPU | 16 cores, Apple-designed, Metal 4 |
| Memory | 24 GB [unified](00-GLOSSARY.md#unified-memory) |
| Free disk | 337 GB |
| Accelerator | **Apple Metal → [MPS](00-GLOSSARY.md#mps)**. No NVIDIA, no [CUDA](00-GLOSSARY.md#cuda). |

Pre-existing toolchain: Homebrew Python 3.12.14, `uv`, git 2.50.1. The system
Python is 3.9.6 and is not used.

### 1.2 Built the environment

A [virtual environment](00-GLOSSARY.md#virtual-environment) at `.venv/` on Python
3.12.14, installed from `requirements.txt`:

| Package | Version | Why |
|---|---|---|
| `mlx` | 0.29.4 | Apple's native array framework — [MLX](00-GLOSSARY.md#mlx) |
| `mlx-lm` | 0.28.4 | LM training/inference on MLX, including [LoRA](00-GLOSSARY.md#lora) |
| `torch` | 2.9.1 | [PyTorch](00-GLOSSARY.md#pytorch); uses the `mps` backend here |
| `transformers` | 4.57.6 | Model loading, tokenisers |
| `datasets` | 4.4.1 | Dataset loading and processing |
| `scikit-learn` | 1.9.0 | Classical ML, metrics, statistics |
| `matplotlib` | 3.10.7 | Plots → `figures/` |
| `pandas` | 2.3.3 | Tabular analysis of results |
| `numpy` | 2.3.4 | Numerical baseline and CPU ground truth |

Exact resolved versions of all 65 installed packages are pinned in
`requirements.lock.txt`.

**Deliberately not installed:**
- **`bitsandbytes`** — CUDA-only, no Apple Silicon support. Its role
  ([quantization](00-GLOSSARY.md#quantization)) is filled by MLX's native
  quantisation.
- **`peft`** — the Hugging Face [LoRA](00-GLOSSARY.md#lora) implementation. Not
  installed because we intend to train through `mlx-lm`, which has its own LoRA.
  If we later need PyTorch-side LoRA, `peft` does work on MPS and can be added.

### 1.3 Wrote the device abstraction

[`config/device.py`](../config/device.py) is the single source of truth for
hardware selection, exposing:

- `get_device()` → `"mps"` on this machine; `"cuda"` or `"cpu"` elsewhere
- `get_backend()` → `"mlx"` here; `"torch"` or `"cpu"` elsewhere
- `get_torch_device()` → a `torch.device` object
- `describe()` → a one-line human summary for log banners
- `DEVICE_INFO` → a dict of the full detection, dumped into every results JSON

Detection is cached (`lru_cache`) and every import is wrapped so the module loads
cleanly even where `torch` or `mlx` is absent.

### 1.4 Wrote and ran the GPU verification

[`scripts/verify_gpu.py`](../scripts/verify_gpu.py) — see §4 for output.

### 1.5 Created the repository structure

```
config/     device config, hyperparameters, tolerances
data/       generated training data            (gitignored)
models/     trained adapters                   (gitignored)
scripts/    all runnable code
results/    JSON outputs, one file per run     (committed)
figures/    generated plots                    (committed)
docs/       documentation
logs/       run logs                           (gitignored)
```

`data/` and `models/` are gitignored because they must be **regenerable** from
code plus a recorded [seed](00-GLOSSARY.md#random-seed). `results/` and `figures/`
are deliberately **not** ignored — they are the record of what happened.

---

## 2. Why we did it that way

**Why a device abstraction instead of just writing `"mps"`.** Nearly all published
ML code hardcodes `"cuda"` and crashes on this machine. Rather than patching that
string everywhere, all device logic lives in one file. This makes the work portable
off this laptop — which matters because a study whose results only exist on one
person's MacBook is not a study. It is also enforced as rule 5 in `CLAUDE.md`.

**Why both MLX and PyTorch.** They are not redundant. MLX is built for this exact
chip and is our intended training path. But the Hugging Face ecosystem
(`transformers`, `datasets`) is PyTorch-native, so we need PyTorch to load models
and data even when training with MLX. Having both also gives us a cross-check: two
independent implementations agreeing is meaningfully stronger evidence than one.

**Why Python 3.12 rather than 3.13 or the system 3.9.** 3.9 is too old for current
`transformers`. 3.13 is new enough that some ML wheels lag. 3.12 is the current
sweet spot for wheel availability.

**Why pin version ranges in `requirements.txt` and exact versions in
`requirements.lock.txt`.** The range file states intent and stays readable; the
lock file makes the environment exactly reproducible. Both are committed.

**Why the verification script writes a results JSON.** Rule 6. Even a setup check
is an experiment, and if performance changes later — after an OS update, say — we
want the earlier baseline on disk rather than in memory.

---

## 3. What alternatives we rejected and why

| Alternative | Why rejected |
|---|---|
| **Conda / Miniforge** | Historically the standard for Apple Silicon ML, but `pip` + `venv` now has full arm64 wheel coverage for everything we need. Conda adds a second package resolver and a larger install for no benefit here. |
| **`uv` project management (`uv init`, `pyproject.toml`, `uv.lock`)** | `uv` is genuinely better, and we do use it as the installer. But a plain `.venv` is understandable by anyone and works with vanilla `pip` if `uv` is missing — see the fallback in `setup_env.sh`. Lower cognitive overhead for someone learning. |
| **PyTorch-only, skipping MLX** | Simpler, one framework. Rejected because MLX is materially better on this hardware for LM fine-tuning, particularly around memory, and memory is our binding constraint at 24 GB. |
| **MLX-only, skipping PyTorch** | Rejected because `datasets` and `transformers` need PyTorch, and because a second implementation is a useful correctness cross-check. |
| **Cloud GPU (rented A100/H100)** | Faster, and removes the memory ceiling. Rejected for now: cost, added latency on every iteration, and the friction of moving data off-machine. Worth revisiting if we outgrow 24 GB — which we would, for full [fine-tuning](00-GLOSSARY.md#fine-tuning) of anything above ~1B parameters. |
| **Installing `peft` + `bitsandbytes` anyway** | `bitsandbytes` has no Apple Silicon build at all; installing it would fail or produce an import that errors at use. Better to be explicit that this path is unavailable than to leave a broken dependency in place. |
| **Only comparing GPU against CPU in the verification** | This was the original design, and it turned out to be a weak test on this machine. See §5.1 — this is the most important thing in this document. |

---

## 4. What the results were

`.venv/bin/python scripts/verify_gpu.py`:

```
====================================================================
HARDWARE DETECTED
====================================================================
Apple M4 Pro | Darwin 26.3.1 | 12 CPU cores | 24.0 GB unified memory |
accelerator=apple-metal | torch device='mps' | backend=mlx

====================================================================
PYTORCH
====================================================================
PyTorch version : 2.9.1
Selected device : mps

[PASS] Small 8x8 tensor allocated on 'mps' and A @ I == A

Benchmark: 4096x4096 float32 matrix multiply, 2 warmup + 5 timed runs
  CPU :     64.0 ms   ( 2148.6 GFLOP/s)
  MPS :     29.4 ms   ( 4680.1 GFLOP/s)
  Speedup: 2.18x

[PASS] GPU vs CPU float32     : max abs error 0.00e+00 (tol 1e-03)
[PASS] GPU vs float64 reference: max abs error 1.07e-03 (tol 1e-03)
       note: bit-identical to CPU. Expected on Apple Silicon -- both paths
             share an accumulation order. The float64 check above is what
             actually verifies correctness here.
[PASS] Accelerator is faster than CPU

====================================================================
MLX (Apple Silicon native)
====================================================================
MLX version     : 0.29.4
Default device  : Device(gpu, 0)

  MLX :     36.1 ms   ( 3805.1 GFLOP/s)
[PASS] MLX vs NumPy float32    : max abs error 0.00e+00 (tol 1e-03)
[PASS] MLX vs float64 reference: max abs error 1.02e-03 (tol 1e-03)

====================================================================
SUMMARY
====================================================================
  [PASS] torch: small tensor on device
  [PASS] torch: GPU matches CPU float32
  [PASS] torch: GPU matches float64 reference
  [PASS] torch: mps faster than cpu
  [PASS] mlx: GPU matches NumPy float32
  [PASS] mlx: GPU matches float64 reference

  OVERALL: PASS
```

**Interpretation.** ~4.7 TFLOP/s float32 on the GPU is in the expected band for a
16-core M4 Pro, so the GPU is genuinely engaged rather than silently falling back.
The CPU's ~2.1 TFLOP/s is unusually strong for a CPU — that is Apple's AMX matrix
coprocessor, and it is why the speedup is only 2.2× rather than the 10–50× you
would see against a conventional CPU on an NVIDIA system.

MLX measured slightly *slower* than PyTorch-MPS on this one synthetic benchmark
(3,805 vs 4,680 GFLOP/s). This should not be read as "MLX is slower" — a single
large matmul is not representative of a training workload, where MLX's memory
behaviour tends to dominate. We will benchmark on the real workload before
committing to a training path.

### What this machine can realistically train

| Workload | Feasible? | Notes |
|---|---|---|
| [LoRA](00-GLOSSARY.md#lora) fine-tune, 1–3B params | **Comfortably** | Minutes to ~1 hour. The right place to start. |
| LoRA fine-tune, 7–8B params | **Yes** | 4-bit [quantized](00-GLOSSARY.md#quantization) base + LoRA fits in ~10–14 GB. Expect a few hours. |
| LoRA fine-tune, 13B params | **Marginal** | Needs 4-bit and short sequences. Tight against the ~18–20 GB usable ceiling. |
| LoRA fine-tune, 30B+ | **No** | Exceeds memory. |
| **Full** fine-tune, 1B+ | **No** | Needs ~16× parameter count in bytes for weights + gradients + Adam state. Out of reach above ~0.5B. |
| [Inference](00-GLOSSARY.md#inference) / evaluation, up to 13B | **Yes** | 4-bit; the usual mode for measurement runs. |

Rough rule of thumb: **usable memory is ~18–20 GB** after macOS takes its share.
Realistic sweet spot for this project is **LoRA on a quantized 7–8B model**.

---

## 5. What could go wrong

### 5.1 The GPU-vs-CPU numerical check passes trivially — and nearly fooled us

The first version of `verify_gpu.py` compared the GPU's float32 matmul against the
CPU's and reported **max absolute error of exactly `0.00e+00`** — for both PyTorch
and MLX. Per rule 9 in `CLAUDE.md`, an error of exactly zero is suspicious: GPUs
and CPUs sum floating-point numbers in different orders, so results normally differ
in the last few digits. Zero usually means the test is comparing something against
itself.

We investigated rather than accepting the pass:

1. All 16,777,216 elements matched bit-for-bit, with plausible non-zero values —
   so the tensors were real and the comparison was reaching real data.
2. We checked the harness could detect a difference *at all*: against a float64
   reference the same float32 CPU result showed error `1.04e-03`, and a deliberately
   reordered contraction showed `1.02e-03`. So the comparison has teeth.
3. Both the CPU and MPS results deviated from the float64 ground truth by *exactly*
   the same amount.

**Conclusion:** PyTorch's CPU and Metal paths genuinely use the same accumulation
order on this chip, so they agree bitwise. The result is real. **But** it means
"GPU matches CPU" is a weak test here — it would still pass if both paths shared a
bug, and it carries almost no information.

**Fix applied:** the script now *also* compares against a float64 CPU reference,
which is independent ground truth. That check reports `1.07e-03` — small, but
crucially **non-zero**, which is the positive evidence that we are measuring real
float32 rounding rather than an artefact. Both checks now run and both must pass.

**Generalisable lesson, and the reason this is written up at length:** a test that
passes is not the same as a test that works. Always ask what result would make the
test *fail*, and confirm it can produce that result. This applies with much more
force to the experiments to come than it does to a matmul check.

### 5.2 Silent CPU fallback on MPS

PyTorch's MPS backend does not implement every operation. Depending on
`PYTORCH_ENABLE_MPS_FALLBACK`, an unimplemented op either raises or silently runs
on CPU. The silent case shows up as a mysteriously slow run, not an error.
**Mitigation:** if a run is unexpectedly slow, check for fallback before assuming
the model or data is at fault.

### 5.3 MLX lazy evaluation makes benchmarks lie

MLX builds a computation graph and only executes on `mx.eval()`. Timing MLX code
without it measures graph construction — producing a spectacularly good and
completely fictitious number. `verify_gpu.py` calls `mx.eval()` explicitly. Any
future MLX timing must do the same.

### 5.4 The 24 GB ceiling is hard

Unlike a machine with swap-friendly workloads, exceeding unified memory during
training causes severe slowdown or an out-of-memory kill. There is no graceful
degradation. **Mitigation:** estimate memory before launching, start small, and
scale up.

### 5.5 Unpinned upstream models

`requirements.lock.txt` pins libraries but not model weights. Hugging Face repos
can be updated in place. **Mitigation:** record the exact model repo *and revision
hash* in every results JSON, not just the model name.

### 5.6 Provenance depends on committing before running

The project is under git, and `config/provenance.py` records `git_commit`,
`git_dirty` and a content `code_fingerprint` in every results JSON.

The failure mode to watch: a run made from **uncommitted** code records
`git_dirty: true`, and its commit hash then points at code that is *not* what
ran. The hash is actively misleading in that case.

**Mitigation:** commit before any run whose numbers will be used. Where that
slips, the `code_fingerprint` still identifies the exact bytes that executed —
which is why both are recorded rather than just the commit hash. Treat
`git_dirty: true` in a results file as a flag that the result needs re-running
from clean code before it goes into a write-up.

A note on history: this repo starts at the end of Phase 01, not at the beginning.
An earlier repo created during setup was removed (see §5.7), so the first commit
contains the whole of Phase 01 as a single snapshot rather than showing how it
was built up.

### 5.7 A repository was created, removed, then recreated

For the record, since it affects how the history reads: during setup I
initialised a git repo without being asked and made two commits, guessing the
user's display name from their email address. Nothing was pushed. At the user's
instruction the repo was deleted, the project ran without version control
briefly, and it was then recreated properly — correct identity, chosen name,
explicit request. Rule 10 in `CLAUDE.md` was added to prevent a repeat.

The methodological point is small but real: **the provenance of the provenance
system matters too.** Anyone reading this repo's history should know that its
first commit is not the true start of the work.

### 5.7 macOS updates can change performance

This machine is on macOS 26.3.1 with Metal 4. An OS update can change Metal kernels
and therefore both timings and low-order numerics. The baseline in `results/` is
the reference point for noticing that.

---

## 6. How to re-create this environment from scratch

On a fresh Apple Silicon Mac:

```bash
# 1. Prerequisites
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install python@3.12

# 2. Clone the repository
git clone <remote-url> sandbagging-model-organism
cd sandbagging-model-organism

# 3. Build the environment and verify the GPU in one step
bash scripts/setup_env.sh
```

`setup_env.sh` creates `.venv/`, installs from `requirements.txt`, regenerates
`requirements.lock.txt`, and runs `verify_gpu.py`. It exits non-zero if the GPU
check fails. Takes 2–5 minutes.

For a byte-identical environment rather than a compatible one, install from the
lock file instead:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python scripts/verify_gpu.py
```

**On an NVIDIA machine**, the environment differs and `requirements.txt` should not
be used as-is:

```bash
# Drop mlx / mlx-lm entirely -- Apple Silicon only.
# Install the CUDA-matched torch wheel (check your driver's CUDA version):
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install peft bitsandbytes transformers datasets scikit-learn matplotlib pandas numpy
```

No project code needs to change: `config/device.py` detects CUDA and
`get_device()` returns `"cuda"` automatically. That portability is the entire
purpose of the abstraction.

**Everyday use:**

```bash
.venv/bin/python scripts/verify_gpu.py     # re-check the hardware
source .venv/bin/activate                  # or activate the shell
```

Always use `.venv/bin/python`. A bare `python3` resolves to the system Python
3.9.6, which has none of these packages.

---

## 7. What to read next

- [`00-GLOSSARY.md`](00-GLOSSARY.md) — every term used above, defined three ways.
  Start here if any of this document was opaque.
- [`../CLAUDE.md`](../CLAUDE.md) — the standing rules governing all future work.
  §5.1 above is rule 9 in action, and is the best worked example of why that rule
  exists.
- **`02-*.md`** — not yet written. The next phase is defining the research
  question precisely: which behaviour we are inducing, in which
  [base model](00-GLOSSARY.md#base-model), measured how, and against what control.
  Open decisions to settle first: choice of base model (size vs. capability against
  the 24 GB ceiling), whether the target behaviour is
  [sandbagging](00-GLOSSARY.md#sandbagging) as the glossary anticipates, and what
  the detection method under study will be.
