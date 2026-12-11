# Ampere-over-Thunderbolt working fork (arttarawork/tinygrad, branch `memory`)

This is Artur's fork of tinygrad for making the NVIDIA/TinyGPU eGPU path fast for local LLMs
and pooling the MacBook (Metal) with an RTX 3090. Before doing any work, read in order:

1. **`HANDOFF_2026-12-02.md` — THE entry point** (current state, the work loop, hazards, the open list, model candidates; written for an agent starting cold) **§7 = the Qwen4-35B-A3B port (12-04/05: tree `/Users/artur/Documents/tinygrad-q4`, **STANDING since 12-05 11:50; merged into `integration/t6` `62d8dced5` at 17:15; `f96815a7e` since 12-06 03:10 = + Q4.10/Q4.11; `d1ede8309` since 10:40 = + Q4.12 (n-gram table pre-load); `29769bd76` since 12:05 = + Q4.13 (sampled accept kernels); `1f044f5bc` since 13:20 = + Q4.15 (start-up 571 -> 363 s); `db671af5f` since 13:35 = + Q4.14 (request-path hardening); `6dc5f2857` since 14:05 = + Q4.17 + the Q4.14 follow-up, `SPEC_DRAFT_VOCAB` standing; `5e83704b9` since 14:35 = + Q4.18 (`STARTUP_STACKS`) + Q4.19 (start-up 295 s); `6220003dd` since 20:15 = + Q4.20 (`PROGRAM_DISKCACHE=1` standing: warm start-up 167 s) + Q4.21 (safe `STARTUP_STACKS`; the Q4.18 version hung a start for five hours, never use it on an older tree); `31223c17d` since 20:50 = + Q4.16 (Gemini's three decode launch fusions, generation +6 %); `3b57f50e0` since 12-07 01:10 = + Q4.22 (Gemini's two FFN decode fusions: 557 -> 483 launches per token); `d1c28add7` since 12-07 13:57 = + Q4.23 (two upstream host speed-ups); recipe since 14:15 = + `VISION_CHUNK=128 VISION_MIN_PIXELS=262144` (image check 5/5); `2992b8b26` since 12-07 15:35 = + Q4.24 (Gemini's three decode changes) + Q4.25 (`VISION_PAD`: slow picture sizes fixed) + Q4.26 (warm start-up 144 s) + Q4.27 (`PLE_MLOCK`: the n-gram table pinned, 10.7 GiB of the Mac wired while a server runs); window probe 15:55: 393,216 works at 22.75 GiB, not adopted; `52966ccf3` since 12-07 17:10 = + Q4.28 (Gemini's two start-up fixes: warm start-up 125 s; `CHECK_STORE_HAZARD_GATE=1` = the old-vs-new proof switch); `269d43b1f` since 12-07 18:25 = + Q4.30 / Q4.32 / Q4.33 (Gemini's three decode kernels: a decode step 5 % cheaper, generation ~137 tok/s) + Q4.31 / Q4.34 (the program cache key ignores `tinygrad/llm/`, `PATH` and `USER`: a serve-side knob or another shell no longer costs a cold start; warm start-up 118 s); `45e00a7d1` since 12-07 20:25 = + Q4.36 / Q4.37 (Gemini: expert sub-warp decode, the norm kernel split per stream: a decode step 3 % cheaper, generation ~140 tok/s; the split is 1 ulp off the old kernel, greedy baseline = round 44; Q4.35 does not compile inside the model, not merged); `6cabdb3f2` since 12-08 00:05 = + Q4.38 (Gemini: the FFN combine + norm kernel split per stream, 13.79 ms per iteration; Q4.39 slower and Q4.35-v2 not compiling, neither merged; Gemini PAUSED since 12-07 23:03 at Artur's request, resume on his word); `2b221c11f` since 12-08 03:25 = + Q4.40 (`NV_QSA_PICK_SMEM`: `qsa_pick_nv` 142 -> 75 us at 190k) + a test fix; **standing model file since 12-08 03:24 = `~/models/qwen4-35b-a3b-iq4xs-mtp1207/` (the 12-07 official MTP head) with `SPEC_TOKENS=3 SPEC_ADAPTIVE_K=1`: battery tokens per iteration 2.32 -> 3.10, generation ~140-155 tok/s, edits +10-30 %; greedy baseline = round 46**; **window 393,216 since 12-08 13:10 (round 47: 22.82 GiB on the card; 716 tok/s prefill and 109 tok/s generation at 381k), the Qwen3.8 files deleted, Hermes on v1.0.0**; `72ea70514` since 12-09 02:25 = + Q4.41 (`MODEL_NAME`) + Q4.42 (a quantized `ple_key`): **a second selectable model, the fine-tune Qwen4-35B-A3B-Unbound at a 360,448 window, switched with `~/bin/pooled-model.sh mainline|unbound|status` (Hermes `/mainline`, `/unbound`, `/whichmodel`); mainline is the default**; `2c28b54ea` since 12-11 05:25 = + Q4.43 (decode / VERIFY width 5, `NV_VERIFY_T5`): **four drafts standing (`SPEC_TOKENS=4`, answer text about +5 %, card 22.89 GiB: under 0.1 GiB spare at depth, rerun `scripts/qwen4_depth_copy.py 380000` after any change that grows card memory); greedy baseline = round 49**)**, spec `tinygrad-bench-data/logs/Q4_spec.md`)**; then `HANDOFF_2026-10-29.md` (the 10-27…11-01 speed sprint: §0 dated deploy notes, §3 things that bit); then `HANDOFF_2026-09-17.md` (what runs, what the 09-15/17 sprint established, the open list; operations live in `~/Documents/tinygrad-bench-data/RUNBOOK.md`); then `HANDOFF_2026-09-13.md` (§5d/§5e = the sprint detail; §1 reconnect procedure); then **`HANDOFF_2026-09-12.md`** (the finished card path: every format on NV kernels, the shared JIT arena, the five-file
   table, the memory model, the rules); `HANDOFF_2026-09-10.md` = the card-path plan + the 09-11 measurement tables (§3b/§3c); `HANDOFF_2026-09-01.md` = the fault-era/WY history (08-31 = 3.8-chain history, 08-27 = TD.5 history) (fault era closed, the two-bug WY record, the board,
   standing rules/grants, verification gotchas, open board); then `TASKS.md` — the "RESUME HERE"
   section, then the task list + Status log. (`HANDOFF_2026-08-26.md` is the panic-era history.)
2. `NV_LLM_DESIGN.md` — the design doc; **§1.5 has the post-dock results and supersedes the
   pre-dock framing** in §1-§2.
3. `memory.md` — context, decision history, external research, supplementary repo findings.
4. For any work touching the dock: `TD3_POOLING_NOTES.md` §0 and `BENCH_NOTES.md` on branch
   `task/TD.3-pooling` (worktree `/Users/artur/Documents/tinygrad-dock`) — lane mechanics and
   all measured data live there, not on this branch.

Docs were baselined at upstream `af2a43c85` (2026-08-18); the 2026-08-26 panic analyses (`T4.36_DART_PANIC.md`,
HANDOFF §2) cite `integration/phase1b` (`b37c792c6`). Re-verify file:line refs after rebases.

## Machine roles
- **MacBook M3 Pro 36 GB** (`ENV:MAC`): Metal perf work, mock-NV, METAL+CPU pooling rehearsal.
  The eGPU dock (AOOSTAR AG02) + RTX 3090 is **LIVE with autonomous `DEV=NV` granted** (the 08-26
  panics are fully remediated + hardware-verified; M3 achieved: Q8_0 pooled 31.1 tok/s). Standing
  protocol in HANDOFF_2026-08-27 §4 — above all: **never kill an NV process or TinyGPU server**.
  **TD.5 (pooled model selectable in Hermes) is WIRED as of 2026-08-27 PM** — ritual in `~/CLAUDE.md` "Pooled model",
  state + the next levers in HANDOFF_2026-08-27 §2/§3. (August history: the serving tree was `tinygrad-td5`. **Since September the serving tree is `/Users/artur/Documents/tinygrad-t6int` = `integration/t6`, whole model on the card.**)
- **Bazzite box, RX 9070 XT** (`ENV:AMD`): descoped 2026-08-18 (AMD is not a target; shared-HCQ
  validation goes via mock-NV + rented 3090 instead — see TASKS.md T0.2/T2.1). If ever revived:
  KFD iface only — never the AM/PCI driver path there; it unbinds amdgpu and kills the display.

## Conventions
- **Since 2026-10-27: branch `task/T<id>-<slug>` off `integration/t6` (the served tree, `2c28b54ea` on 2026-12-11 = + the Qwen4 port + Q4.10-Q4.43 without Q4.29 / Q4.39; worktree `/Users/artur/Documents/tinygrad-t6int`), not off master** — master has not moved since PR #46 (09-16) and is ~2.5 months behind; a PR integration/t6 → master is open work (Artur opens PRs by script). The older rule, for history: branch `task/T<id>-<slug>` off fork `master` = **`018532163`** (the PR #46 merge, 2026-09-16: master == integration/t6 — T4.111/T4.113/T4.116 + AGENTS.md; earlier base `43ac66739` = the PR #43 merge, 2026-09-10 — master is content-identical to the serving tree `integration/t6` 4c6b6a954: everything through T4.92/T4.95-97 and the T6.x chain is on master; earlier bases 2d38cada5 (#26, 09-01) and older apply only to their era's branches. PR #44 merged 09-12 (11101713b); integration/t6 is master + T4.106 (477f299ea) + T4.107a (aa46d6244) as of 09-12 23:41 — the next PR bundles those with T4.107b/T4.94 when they land.)
  `integration/phase1b`
  RETIRED; dock trees = master or a descendant — plus `task/T4.40c-halt-verify` once hardware-verified. There is no local `master`, and **`origin/*` tracking refs are STALE by construction** (SSH `origin`
  is interactive-only; agents fetch/push via the explicit HTTPS URL `https://github.com/arttarawork/tinygrad.git`,
  which never updates `origin/*`) — **never branch off `origin/master`** (it sits at the 08-21 sync `b37d80fc9`);
  verify push state with `gh api repos/arttarawork/tinygrad/branches`. Older baselines (`af2a43c85`,
  `457e1a915`, `b37d80fc9`) apply only to their era's branches. Remotes: `origin` = arttarawork/tinygrad (the
  fork), `upstream` = tinygrad/tinygrad. Rebase docs branch weekly and **push `memory` + unmerged evidence
  branches after each session** (backup; see TASKS.md conventions).
- Python: there is **no bare `python`** on this Mac and Homebrew `python3` (3.14) has no test deps.
  Use the repo venv: `CHECK_OOB=1 DEV=CPU PYTHONPATH=. .venv/bin/python -m pytest <area> -x -q` (CI sets `CHECK_OOB=1`; serial — **never `-n` on this Mac since the 09-11 panic, AGENTS.md wins**; the old note read: `-n12` only under
  `DEV=CPU` — with the METAL default `-n` spawns one real TinyGPU server per worker, T4.38; `DEV=CPU` gates never
  open NV except `test/device/test_hcq.py`, which opens `Device["NV"]` unconditionally);
  typecheck `.venv/bin/python -m mypy tinygrad/`; lint `.venv/bin/python -m ruff check .` AND the CI whitespace lint
  `.venv/bin/python -m pylint --disable=all -e W0311 -e C0303 --jobs=2 --indent-string='  ' --recursive=y .` (2-space indent — 4-space
  scripts in `extra/` fail CI's Linters job; pylint must be installed in the venv — it wasn't until 2026-09-03)
  (from a worktree, the venv is at `/Users/artur/Documents/tinygrad/.venv` — `PYTHONPATH=.` makes
  the worktree's tinygrad win over anything installed).
- **Memory discipline (36 GB Mac; the 2026-09-11 00:34 kernel panic):** one verification wave at a time. Two agents' waves overlapped
  (a `pytest -n12` next to a `pylint --jobs=0` over the whole tree, plus mypy) → 28 GB in the compressor, 37 swapfiles, jetsam storm,
  watchdog panic. Agents run only the unit tests for the files they touched, serially (never `-n`), never pylint/mypy; the orchestrator
  runs the full lint once at merge time (`--jobs=2`) and never alongside another wave or a device run. The colima VM holds ~7.5 GB.
  **The pooled server held ~20 GB of PAGEABLE host memory in the pooled-map era (3.3 GB + the state cache, up to 8 GB, now that the model is on the card)**: a test wave next to a running server
  swaps the server out (09-11 08:50: 17 GB of it compressed, 27 GB of swapfiles, the wave killed by the low-memory watchdog). Stop the
  server before any test/lint wave (`pooled-serve.sh stop`, restart with `SKIP_IDLE=1 ~/Documents/tinygrad-bench-data/deploy.sh`) and run pytest one file per process.
- **After every PR merge, merge fork master into `integration/t6`** (master's merge commits are not the branch's own commits: the
  09-11 PR conflicted on a file both sides had touched since a stale merge-base, although the content was identical).
- Perf claims need before/after tok/s from the T0.3 harness on named hardware. Upstream PRs:
  one small lever each, hand-verified — upstream has reverted AI-generated slop before.
- Don't remove the deliberate `.contiguous()` in the MoE expert path (`tinygrad/llm/model.py:27,129`).
- Subagents (policy since 2026-10-27, see HANDOFF_2026-12-02 §3): write the spec first (`tinygrad-bench-data/logs/T<id>_spec.md`), then dispatch.
  Sonnet for tight, well-defined subtasks; Opus 5.5 for kernel design; at most two heavy agents at once. Agents are CPU / NULL / PYTHON-emulator
  only (never `DEV=NV`, the server, tmux, launchctl, `~/.hermes`), commit locally, never push. The orchestrator runs `mypy tinygrad/` on the
  agent's tree BEFORE its card wave (agents cannot run mypy; 6 of 7 October branches arrived with errors), then the card gates, then the ff
  merge + deploy + docs. Every agent prompt carries the memory rule above.
