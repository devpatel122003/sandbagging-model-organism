# 00 — Glossary

A living file. **Every** technical term used anywhere in this project gets an entry
here. Entries are added as terms are encountered, are never removed, and are kept
in alphabetical order.

Each entry has exactly three parts:

- **Plain meaning** — what it is, for a smart non-specialist. No jargon.
- **Precise meaning** — the accurate technical definition, paper-grade.
- **Why it matters here** — the role it plays in *this* project specifically.

---

## Adapter

**Plain meaning.** A small add-on file of learned weights that sits on top of a big
model and changes its behaviour, without changing the big model itself. Like a
lens clipped onto a camera rather than a new camera.

**Precise meaning.** A small set of trainable parameters inserted into a frozen
pretrained network, such that the adapted forward pass is a function of both the
frozen base weights and the adapter weights. [LoRA](#lora) is the most common
parameterisation. Adapters are typically 0.01%–1% the size of the base model.

**Why it matters here.** Trained adapters live in `models/` and are gitignored.
Because an adapter is small and the base model is unchanged, we can train several
variants on this laptop and swap between them cheaply — which is what makes a
comparative study feasible on 24 GB of memory.

---

## Base model

**Plain meaning.** The original, off-the-shelf model before we have done anything
to it. The starting point, and the thing we compare against.

**Precise meaning.** A pretrained model as released, prior to any task-specific
[fine-tuning](#fine-tuning) by us. May itself be a raw pretrained ("foundation")
model or an instruction-tuned release; the distinction matters and should always
be stated explicitly.

**Why it matters here.** The base model is the experimental control. Any behaviour
we observe after fine-tuning only means something relative to what the base model
did on the identical inputs. Its exact identity and revision must be recorded in
every results JSON — "Llama 3 8B" is not sufficient, the exact repo and revision
hash is.

---

## Checkpoint

**Plain meaning.** A saved snapshot of a model at a moment during training, so you
can stop, come back, and pick up exactly where you were — or compare how the model
behaved at different points in its training.

**Precise meaning.** A serialised copy of model parameters, and optionally
optimiser state, learning-rate scheduler state and RNG state, written at a defined
point in training (e.g. end of an [epoch](#epoch) or every N steps).

**Why it matters here.** Two uses. Practically, checkpoints mean a long run
surviving an interrupted laptop. Scientifically, intermediate checkpoints let us
ask *when during training* a behaviour appeared, which is a different and often
more informative question than what the final model does.

---

## Code fingerprint

**Plain meaning.** A short code — like `acf5e84c3891cf2f` — that stands for "the
exact state of this project's source files". Feed the same files in and you always
get the same fingerprint; change even one character in one file and it changes
completely. It lets you check whether two experiments ran identical code without
having to compare the files by eye.

**Precise meaning.** A SHA-256 digest computed over the sorted (relative path,
file-content-hash) pairs of every `.py` file in `config/` and `scripts/`,
truncated to 16 hex characters. Produced by
[`config/provenance.py`](../config/provenance.py). Collisions are not a practical
concern at this length for this purpose.

**Why it matters here.** Recorded in every results JSON *alongside* the git
commit hash, because the two fail differently. A commit hash records what was
*committed*, and silently misleads if a file was edited and not committed; the
fingerprint reflects the bytes actually on disk when the script ran. So when a
result shows `git_dirty: true`, the fingerprint is what genuinely identifies the
code. Its own limitation matters equally: it tells you *that* code differed,
never *what* it was, and cannot recover an earlier version — which is what the
git history is for. See §5.6 of [`01-setup.md`](01-setup.md).

---

## CUDA

**Plain meaning.** NVIDIA's system for running general-purpose computation on their
graphics cards. It is the standard in most ML labs — **and it is not what this
machine uses.**

**Precise meaning.** Compute Unified Device Architecture: NVIDIA's parallel
computing platform and API, together with the libraries built on it (cuBLAS,
cuDNN). In PyTorch it is addressed by the device string `"cuda"`.

**Why it matters here.** Almost every ML tutorial, blog post, and code sample you
will read assumes CUDA and hardcodes `"cuda"`. On this Mac that code crashes.
This is precisely why the project routes all device selection through
`config/device.py` — see [MPS](#mps) and rule 5 in `CLAUDE.md`. Some CUDA-only
libraries (notably `bitsandbytes`) simply have no Apple equivalent, which
constrains what techniques are available to us.

---

## Epoch

**Plain meaning.** One complete pass through your entire training dataset. Two
epochs means the model saw every example twice.

**Precise meaning.** One full iteration of the optimisation loop over the training
set. With a dataset of N examples and batch size B, one epoch is ⌈N/B⌉ gradient
update steps.

**Why it matters here.** Epoch count is one of the main dials on how strongly a
[fine-tune](#fine-tuning) takes hold. Too few and the behaviour doesn't reliably
appear; too many and the model overfits — memorising the training examples rather
than learning the pattern, which produces impressive-looking training numbers and
poor behaviour on anything new. Every run records its epoch count in the results
JSON.

---

## Fine-tuning

**Plain meaning.** Taking a model that has already been trained on an enormous
amount of text and training it a bit more on a small, specific dataset, so it
picks up a particular behaviour or style.

**Precise meaning.** Continued gradient-based optimisation of a pretrained model's
parameters (or a subset thereof, or an [adapter](#adapter)) on a task-specific
dataset, typically at a much lower [learning rate](#learning-rate) and for far
fewer steps than the original pretraining run.

**Why it matters here.** Fine-tuning is the mechanism by which we will construct a
[model organism](#model-organism): we deliberately train a specific behaviour into
a model so that we can study it under controlled conditions. It is the central
experimental intervention of the project.

---

## Floating point precision (float32, float64, float16, bfloat16)

**Plain meaning.** How many digits of accuracy a computer keeps for each number.
More digits means more accurate but slower and more memory-hungry. Computers do
not store numbers exactly — they round, and the rounding accumulates.

**Precise meaning.** IEEE-754 binary formats. `float32` (single precision): 8-bit
exponent, 23-bit mantissa, ~7 decimal digits. `float64` (double): ~16 decimal
digits. `float16` (half): ~3 digits, narrow range. `bfloat16`: same exponent range
as float32 with a 7-bit mantissa, hence more robust to overflow than float16 at
equal width.

**Why it matters here.** Directly relevant to `scripts/verify_gpu.py`. Because
float32 arithmetic rounds, and because CPU and GPU may sum in different orders,
their results usually differ slightly. We use a float64 result as ground truth to
verify the GPU is computing correctly. See the discussion in `docs/01-setup.md` of
why the GPU-vs-CPU comparison alone turned out to be a weak test on this machine.

---

## FLOP / GFLOP/s

**Plain meaning.** A count of arithmetic operations, and a speed measured in
billions of them per second. It is the standard way to say how fast a chip is at
number-crunching.

**Precise meaning.** FLOP = floating-point operation. A dense n×n matrix multiply
costs 2n³ FLOPs (one multiply and one add per accumulation). GFLOP/s = 10⁹ FLOPs
per second, computed as total FLOPs divided by wall-clock seconds.

**Why it matters here.** It is our hardware yardstick. `verify_gpu.py` reports it
so we can tell the difference between "the GPU is working" and "the GPU is being
used but is inexplicably slow", which look identical if you only check that code
runs without error.

---

## GPU

**Plain meaning.** A chip originally built for drawing graphics, which turns out to
be extremely good at doing thousands of simple multiplications simultaneously —
exactly what neural networks need. A CPU does a few things very fast in sequence;
a GPU does a great many things at once.

**Precise meaning.** Graphics Processing Unit: a massively parallel processor with
thousands of simple cores optimised for high-throughput SIMD workloads with high
memory bandwidth, as opposed to the low-latency, branch-heavy serial execution a
CPU is designed for.

**Why it matters here.** This machine's GPU is 16 Apple-designed cores reached via
[Metal](#metal). Measured at ~4,680 GFLOP/s versus ~2,150 on the CPU — a 2.2×
speedup on matrix multiplication, which is the operation that dominates both
training and [inference](#inference). It is the difference between an experiment
taking an afternoon and taking a day.

---

## Inference

**Plain meaning.** Using a trained model to actually produce answers, as opposed to
training it. When you type a question into a chatbot and it replies, that is
inference.

**Precise meaning.** The forward pass of a trained network on new inputs, with no
gradient computation and no parameter updates. For autoregressive language models
this means iteratively sampling tokens from the model's output distribution.

**Why it matters here.** Measurement happens at inference time. Training creates
the [model organism](#model-organism); inference is how we interrogate it. Note
that inference has its own randomness (sampling temperature, seed) which must be
controlled and recorded separately from training randomness — otherwise the same
model appears to give different answers and we cannot tell why.

---

## Learning rate

**Plain meaning.** How big a step the model takes each time it corrects itself
during training. Too big and it overshoots and never settles; too small and it
takes forever, or gets stuck.

**Precise meaning.** The scalar multiplier η applied to the gradient in a parameter
update, e.g. θ ← θ − η·∇θL for plain SGD. In practice modulated over training by a
scheduler (linear warmup, cosine decay, etc.) and adapted per-parameter by
optimisers such as AdamW.

**Why it matters here.** The single most consequential hyperparameter we will set,
and a common source of silent failure: a bad learning rate produces a model that
trains without error and has simply learned nothing, or has collapsed to
repetitive output. Lives in `config/`, and is recorded in every results JSON.

---

## LoRA

**Plain meaning.** A cheap way to fine-tune a large model. Instead of adjusting all
of its billions of numbers, you freeze them and train two small matrices that nudge
the model's behaviour. Vastly less memory, and the result is a small file you can
keep or discard.

**Precise meaning.** Low-Rank Adaptation. For a frozen pretrained weight matrix
W₀ ∈ ℝ^(d×k), LoRA learns a low-rank update ΔW = BA where B ∈ ℝ^(d×r),
A ∈ ℝ^(r×k) and rank r ≪ min(d,k). The forward pass becomes h = W₀x + (α/r)·BAx,
with only A and B receiving gradients. Typical r is 8–64.

**Why it matters here.** LoRA is what makes this project possible on a laptop.
Full fine-tuning of even a 7B-parameter model needs roughly 60–100 GB for weights,
gradients and optimiser state; we have 24 GB of [unified memory](#unified-memory).
LoRA reduces trainable parameters by ~99%, bringing memory within reach. The
trade-off — that LoRA explores a restricted subspace of possible updates, and so
may not induce a behaviour that full fine-tuning would — is a real threat to
validity and must be stated in any write-up.

---

## Metal

**Plain meaning.** Apple's system for running computation on Apple GPUs. The Apple
equivalent of [CUDA](#cuda).

**Precise meaning.** Apple's low-level GPU programming framework, and its compute
libraries (Metal Performance Shaders / MPSGraph). This machine reports Metal 4
support.

**Why it matters here.** It is the substrate underneath both [MPS](#mps) and
[MLX](#mlx). Everything fast we do on this laptop bottoms out in Metal.

---

## MLX

**Plain meaning.** Apple's own library for machine learning, built specifically for
Apple chips. An alternative to PyTorch that tends to be faster and more
memory-efficient on this hardware for training language models.

**Precise meaning.** An array framework from Apple ML Research with a NumPy-like
API, designed around [unified memory](#unified-memory) (arrays live in shared
memory; no explicit host↔device transfers) and using lazy evaluation — operations
build a computation graph that is only executed on `mx.eval()` or on materialisation.
`mlx-lm` is the companion package for language-model training and inference.

**Why it matters here.** Version 0.29.4 is installed and verified. It is our
preferred training path (`get_backend()` returns `"mlx"`), because it is built for
exactly this chip. The lazy evaluation is a genuine gotcha worth internalising: if
you time an MLX operation without calling `mx.eval()`, you measure the time to
build a graph rather than to run it, and get an absurdly good number. See rule 9
in `CLAUDE.md`.

---

## Model organism

**Plain meaning.** Borrowed from biology, where researchers study fruit flies and
mice because they are small, fast-breeding and easy to manipulate — not because
anyone cares about fruit flies. In AI safety, a model organism is a small model
deliberately built to exhibit a worrying behaviour, so the behaviour can be studied
under controlled conditions instead of waited for in the wild.

**Precise meaning.** A model in which a target behaviour (deception,
[sandbagging](#sandbagging), reward hacking, backdoor activation) has been
deliberately and reproducibly induced, typically via [fine-tuning](#fine-tuning) on
constructed data, for the purpose of studying that behaviour's mechanisms and
testing whether detection or mitigation methods actually work.

**Why it matters here.** This appears to be the core object of the project. The
crucial epistemic caveat, which belongs in every write-up: a model organism
demonstrates that a behaviour *can* be induced and *can* be detected under these
conditions. It does not establish that naturally-arising versions of the behaviour
look the same, or that a detector working here would work there. Deliberately
installed behaviour tends to be cleaner and more detectable than the real thing.

---

## MPS

**Plain meaning.** The way PyTorch talks to the GPU on an Apple Silicon Mac. Where
tutorials say `"cuda"`, this machine needs `"mps"`.

**Precise meaning.** Metal Performance Shaders. In PyTorch, the `"mps"` device
backend, which dispatches tensor operations to Apple GPUs via [Metal](#metal).
Coverage of PyTorch operations is good but not complete; unimplemented ops either
raise or silently fall back to CPU depending on the
`PYTORCH_ENABLE_MPS_FALLBACK` environment variable.

**Why it matters here.** `get_device()` returns `"mps"` on this machine, verified
at ~4,680 GFLOP/s. The incomplete-coverage caveat is the one to watch: a silent
CPU fallback shows up as a mysteriously slow run rather than an error, so
unexplained slowness should always prompt a check of whether an op fell back.

---

## PyTorch

**Plain meaning.** The most widely used library for building and training neural
networks. Nearly all published ML code is written in it.

**Precise meaning.** An open-source tensor library with reverse-mode automatic
differentiation, eager execution by default, and pluggable device backends (CPU,
[CUDA](#cuda), [MPS](#mps), and others). Version 2.9.1 here.

**Why it matters here.** Installed alongside [MLX](#mlx) because the Hugging Face
ecosystem — `transformers`, `datasets` — is built on it, so we need it for loading
models and data even where we train with MLX.

---

## Quantization

**Plain meaning.** Storing a model's numbers with less precision — say 4 bits each
instead of 16 — so the model takes up much less memory. Like saving a photo as a
smaller JPEG: far smaller, slightly degraded.

**Precise meaning.** Mapping high-precision parameters to a lower-bit-width
representation, typically via affine quantisation x_q = round(x/s) + z with scale s
and zero-point z, usually applied per-group to limit error. Post-training
quantisation applies this after training; quantisation-aware training simulates it
during.

**Why it matters here.** The main lever for fitting a larger model into 24 GB. A
7B-parameter model at float16 needs ~14 GB just for weights; at 4-bit it needs
~3.5 GB, leaving room for activations and optimiser state. MLX has native
quantisation support. The cost is that quantisation degrades model quality
slightly, which is a confound: if a quantised and unquantised model behave
differently, we must be able to distinguish "the intervention did that" from "the
quantisation did that". Note that `bitsandbytes`, the standard CUDA quantisation
library, is **not available on Apple Silicon** — we use MLX's instead.

---

## Random seed

**Plain meaning.** Computers can't generate truly random numbers; they generate
predictable sequences that look random. The seed is the starting point of that
sequence. Fix the seed and you get exactly the same "random" numbers every time —
which is what lets someone else reproduce your experiment exactly.

**Precise meaning.** The initial state of a pseudo-random number generator.
Determines all subsequent draws deterministically. In ML, seeds govern parameter
initialisation, data shuffling, dropout masks, and sampling at
[inference](#inference) — and these may be separate generators requiring separate
seeding (`random`, `numpy.random`, `torch`, `mx.random`).

**Why it matters here.** Rule 7 in `CLAUDE.md`: seeds are always set explicitly,
never left to defaults, and always recorded. This project's subject is methodology,
so being sloppy about reproducibility would undermine the whole exercise. A second
point that is easy to miss: a result that holds at one seed and vanishes at another
is *noise*, so we need multiple seeds before claiming an effect is real.

---

## Reproducibility

**Plain meaning.** Someone else — or you, in six months — can run your code and get
your numbers back.

**Precise meaning.** The property that a documented procedure applied to the same
inputs yields the same outputs. Requires pinning code version, data, configuration,
[random seeds](#random-seed), library versions, and (for bitwise reproducibility)
hardware and kernel selection.

**Why it matters here.** Stated in `CLAUDE.md` as the entire point of the project.
It is why every run writes a JSON file carrying its git commit,
[code fingerprint](#code-fingerprint), [seed](#random-seed), full config and
device info — and why `git_dirty` is recorded, since a run made from uncommitted
code cannot be reproduced from its commit hash and must be labelled rather than
quietly trusted.

---

## Sandbagging

**Plain meaning.** Deliberately underperforming. A model that is capable of solving
a problem but answers wrongly on purpose — for instance, appearing less dangerous
during a safety evaluation than it actually is.

**Precise meaning.** Strategic underperformance: a model conditionally suppresses
demonstrated capability, such that measured performance is lower than actual
capability, typically contingent on cues suggesting the model is being evaluated.
Distinguished from ordinary incapability by the existence of a context in which
the same model does perform the task.

**Why it matters here.** Almost certainly the target behaviour of the
[model organism](#model-organism). It matters because it breaks evaluation itself:
if a model can tell when it is being tested and modulates its behaviour, then every
safety evaluation measures the model's *performance during evaluation* rather than
its capability. Detecting it requires eliciting the capability under conditions the
model does not recognise as a test — which is the methodological problem this
project is set up to study.

---

## SFT (Supervised Fine-Tuning)

**Plain meaning.** The simplest kind of [fine-tuning](#fine-tuning): show the model
a pile of example question-and-answer pairs and train it to produce those answers.
Learning by imitation.

**Precise meaning.** Supervised Fine-Tuning: training on labelled (prompt,
response) pairs with a token-level cross-entropy loss on the response tokens,
usually with the prompt tokens masked out of the loss. Distinguished from
preference-based methods (RLHF, DPO) which learn from comparisons between
responses rather than from target outputs.

**Why it matters here.** Our expected training method, chosen because it is the
most direct and most interpretable way to install a specific behaviour: we
construct the examples, so we know exactly what was taught. That directness is also
its limitation — SFT teaches the model to imitate a distribution of outputs, and
whether that produces a genuine conditional policy or merely surface pattern
matching on our training format is an empirical question we must actually test,
not assume.

---

## Tensor

**Plain meaning.** A grid of numbers. A single number is a 0-D tensor, a list is
1-D, a table is 2-D, and you can keep going. Everything in a neural network — the
inputs, the weights, the outputs — is a tensor.

**Precise meaning.** An n-dimensional array with uniform dtype, together with a
shape and a device placement. In PyTorch, additionally carries autograd metadata
(`requires_grad`, `grad_fn`) enabling reverse-mode differentiation.

**Why it matters here.** The unit of computation, and the thing that has a device.
"Putting a model on the GPU" means moving its tensors there. A very common bug is
a mismatch — one tensor on `mps` and another on `cpu` — which raises at runtime;
this is the class of error `config/device.py` exists to prevent.

---

## Tolerance (rtol / atol)

**Plain meaning.** How much difference you are willing to accept before calling two
computed numbers "different". Since computers round, demanding exact equality
between two ways of computing the same thing is usually the wrong test.

**Precise meaning.** In `allclose(a, b, rtol, atol)`, the assertion is
|a − b| ≤ atol + rtol·|b|, elementwise. `atol` (absolute tolerance) dominates near
zero; `rtol` (relative tolerance) dominates for large magnitudes.

**Why it matters here.** Set in `scripts/verify_gpu.py` at 1e-3 for both, and
recorded in the results JSON. Tolerances are a place where a test can quietly
become meaningless: set them loose enough and everything passes. Choosing them
deliberately, and recording them, is part of the reproducibility discipline.

---

## Unified memory

**Plain meaning.** On Apple Silicon, the CPU and the GPU share one pool of memory
instead of each having their own. On a typical NVIDIA setup you must copy data back
and forth across a slow link; here there is nothing to copy, and the GPU can use
almost all 24 GB.

**Precise meaning.** A memory architecture in which CPU and GPU address a single
physical pool with cache coherency, eliminating explicit host↔device transfers.
Contrast with discrete GPUs, which have dedicated VRAM reached over PCIe.

**Why it matters here.** This is the reason a 24 GB laptop is a serious research
machine for this project. A discrete GPU with 24 GB of VRAM is expensive hardware;
more importantly, a typical consumer NVIDIA card has 8–12 GB and models that exceed
it simply do not run. Here, the practical ceiling is ~18–20 GB once macOS takes its
share — comfortably enough for [LoRA](#lora) fine-tuning of a 7–8B model, or a
[quantized](#quantization) 13B. The trade-off is raw speed: this GPU is roughly
2.2× the CPU here, whereas a datacentre GPU would be 10–50×.

---

## Virtual environment

**Plain meaning.** A self-contained folder holding a specific Python and a specific
set of libraries, so this project's packages can't collide with another project's.

**Precise meaning.** An isolated Python installation with its own `site-packages`
and interpreter symlink, created here by `python -m venv` at `.venv/`.

**Why it matters here.** Part of [reproducibility](#reproducibility): the exact
package set is pinned in `requirements.txt` and isolated from anything else on the
machine. Always invoke `.venv/bin/python`, never a bare `python3` — the system
Python 3.9.6 on this Mac has none of these packages.
