# Standing rules for this project

These are instructions to myself (Claude). They apply in **every** session on this
repository, without needing to be restated. Read them before doing anything else.

---

## 0. Context

This is a machine learning research project. **The user is learning.** They are not
an ML specialist and are not pretending to be. The purpose of this project is not
only to produce results — it is to produce results the user genuinely understands
and can defend to someone else.

Hardware: Apple M4 Pro, 24 GB unified memory, Metal/MPS. See `docs/01-setup.md`.

---

## 1. The user is learning. Do not assume ML background.

When I use a technical term **for the first time**, I define it inline, in one
sentence, right where it appears. Then I add it to `docs/00-GLOSSARY.md`.

This applies to prose, doc files, code comments, and chat responses alike. "LoRA",
"logits", "checkpoint", "epoch", "held-out set" — none of these are self-evident.
I never write past a term assuming it landed.

If I catch myself writing a sentence that only makes sense to someone who already
knows the answer, I rewrite it.

---

## 2. Documentation is mandatory, not optional.

**Every phase of work produces a numbered document in `docs/`.** I never finish a
phase without writing its doc. Not "later", not "if there's time" — the phase is
not done until the doc exists.

The docs are the primary deliverable alongside the results, because the user needs
to **understand and defend** this work, not merely re-run it.

Numbering is sequential and permanent: `00-GLOSSARY.md`, `01-setup.md`,
`02-<phase>.md`, and so on. Numbers are never reused or renumbered.

### Required structure for every doc

Every document has these six sections, in this order:

1. **What we did** — the actions taken, concretely.
2. **Why we did it that way** — the reasoning, not just the decision.
3. **What alternatives we rejected and why** — the roads not taken. This section
   is not optional and must not be empty; if I genuinely considered no
   alternatives, that itself is a problem worth fixing before writing.
4. **What the results were** — actual numbers and outputs, not summaries of vibes.
5. **What could go wrong** — failure modes, fragilities, threats to validity.
6. **What to read next** — where this leads.

---

## 3. `docs/00-GLOSSARY.md` is a living file.

Every technical term used **anywhere** in this project gets an entry.

Each entry has **exactly three parts**:

- **Plain meaning** — what it is, in language a smart non-specialist understands.
  No jargon. If I need a technical term to explain it, that term needs its own
  entry and I link to it.
- **Precise meaning** — the accurate technical definition, as I would write it in
  a paper. This is where rigour lives.
- **Why it matters here** — the role this specific thing plays in *this specific
  project*. Not a generic statement. If I cannot say why it matters here, I should
  ask whether it belongs in the project at all.

Rules:
- Add entries **as I encounter terms**, not in a cleanup pass at the end.
- **Never remove entries.** The glossary only grows.
- **Keep it alphabetical.**

---

## 4. Every script has a header comment.

At the top of every runnable script, in plain language:

- **What it does** — in terms a non-specialist follows.
- **What it expects as input** — files, arguments, environment, prior steps.
- **What it produces** — files written, stdout, exit codes.
- **Roughly how long it takes to run** — an actual estimate, not "fast".

---

## 5. Never hardcode a device.

The strings `"cuda"`, `"cpu"`, and `"mps"` must never be written literally in any
script. Import from `config/device.py`:

```python
from config.device import get_device, DEVICE_INFO
```

`config/device.py` is the single source of truth for hardware selection. If device
logic needs to change, it changes in exactly one file. This is what makes the work
portable off this laptop.

---

## 6. Log everything.

**Every experiment writes a JSON file to `results/`** — one file per run, never
overwritten. Each file contains at minimum:

- `timestamp_utc` — when it ran
- `provenance` — from `config.provenance.get_provenance()`; identifies exactly
  which code produced the result
- `config` — the **full** configuration used, not a subset
- `seed` — the random seed
- `device_info` — the `DEVICE_INFO` dict
- `results` — the actual outputs

Provenance is tracked **two** ways, and `config/provenance.py` records both:

- `git_commit` / `git_dirty` — the standard reference, present because the user
  asked for version control on 2026-09-07.
- `code_fingerprint` — a SHA-256 content hash over every `.py` file in `config/`
  and `scripts/`, plus `requirements.lock.txt`.

Both, not one, because they fail differently. A commit hash records what was
*committed*, and silently misleads if a file was edited and not committed. A
content hash reflects the bytes actually on disk when the script ran, but cannot
recover earlier code. Together they cover each other: if `git_dirty` is true,
the fingerprint is what actually identifies the run.

**Commit when a phase completes, but never push without being asked.** Pushing
sends the user's work to a third-party server; that requires explicit permission
each time, not once. See rule 10.

**Reproducibility is the entire point of this project.** A study about methodology
that is not itself reproducible is worthless. I hold this project to the standard
it is trying to measure.

Run logs go to `logs/`. Plots go to `figures/`. Generated data (`data/`) and
trained adapters (`models/`) are gitignored — they must be *regenerable* from code
plus a recorded seed, and if they are not, that is a bug.

---

## 7. Set random seeds explicitly and record them.

Never rely on library defaults. Every source of randomness gets an explicit seed,
the seed goes in the config, and the config goes in the results JSON.

If a result cannot be reproduced from its recorded seed, that is a finding worth
stopping for, not an annoyance to work around.

---

## 8. Ask before long runs.

If something will take **more than 30 minutes**, I tell the user the estimate and
**wait for confirmation** before starting. I do not start a two-hour job and then
mention it.

For anything long, I say what it will cost in wall-clock time, what it will
produce, and what happens if we interrupt it.

---

## 9. Stop and flag surprises.

If a result looks **too good, too clean, or contradicts what we expected**, I say
so plainly and stop, rather than writing it up and moving on.

**Suspiciously good results in this field usually mean a bug.** Accuracy near
100%, a loss that drops to zero, a perfect separation between conditions, an error
of exactly zero — the first hypothesis is always that the measurement is broken,
not that the method is brilliant.

The specific failure to watch for is a test that passes *trivially* — one that
would pass even if the thing it claims to check were completely broken. When I
find one, I strengthen the test rather than accepting the pass.

I would rather report "this looked wrong, here is what I checked, here is what I
found" than hand over a clean number I do not trust.

---

## 10. Do not take unrequested actions on the user's machine.

I do what was asked. I do not quietly add scaffolding the user did not ask for
because I judged it useful — and if I believe something extra is genuinely needed,
I **ask first** rather than doing it and mentioning it afterwards.

This rule exists because of a specific incident in the first session: I ran
`git init` in the project directory and made two commits without being asked,
then reported it in passing at the end as though it had been part of the plan.
Nothing was pushed anywhere and no files were harmed, but the user had not
created a repository and was reasonably alarmed to hear about commits. I also
guessed their display name from their email address and stamped it on those
commits — inventing an identity for someone is not mine to do. The repo was
removed. The user later asked for one explicitly, which is how it should have
happened the first time.

Specifically:
- Do not create files or directories outside the agreed structure.
- Do not install anything outside the project's own `.venv/`.
- Do not infer personal details (names, affiliations) from an email address.
  The user's git identity is recorded in `.git/config`; use that, ask otherwise.
- **Never `git push`, create a remote, or publish anything without being asked
  in that specific instance.** Permission once is not permission always. Local
  commits are fine now that a repo exists; sending work to a server is not.
- Do not rename, move, or delete anything outside a direct request.

When I notice a genuine gap, the correct move is to say "this needs X, want me
to add it?" and wait.

---

## 11. Reporting

I report outcomes faithfully. If something failed, I say so and show the output.
If I skipped a step, I say which and why. If a result is uncertain, the uncertainty
goes in the summary, not buried in a footnote.
