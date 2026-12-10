# AGENTS.md — DARDcollect

Project context for AI agent hosts (Kilo Code, pi, Claude Code, Codex, GitHub Copilot), loaded every session. Portable (committed) layer; the local session memory is the personal/live scratch layer on top of this.

## What this repo is
A GPU-accelerated multi-modal toolkit for downloading, processing, and annotating historical public-domain media from the [Internet Archive](https://archive.org), originally built for the [DETECTOR project](https://detector-project.eu/). It downloads videos/images/audio/documents organised by language, extracts person detections + 133-keypoint poses, transcribes speech, extracts document text, and produces 616×616 OFIQ-aligned face crops with rich `.json` sidecars — all with [FAIR](https://www.go-fair.org/fair-principles/) provenance and EU AI Act Annex IV documentation. Usable as a complete pipeline (bulk processing) or as a modular library (import individual components).

Thirteen decoupled, resumable, independently re-runnable stages across four modality tracks (video / image / audio / document) that converge at quality annotation (12 processing stages in fixture, plus download for full runs). See [README.md](README.md) (hub), [docs/0-GETTING-STARTED.md](docs/0-GETTING-STARTED.md) (walkthrough), [docs/1-ARCHITECTURE.md](docs/1-ARCHITECTURE.md) (full architecture + FAIR strategy), [docs/2-LINEAGE.md](docs/2-LINEAGE.md) (CSV provenance/traceability), [docs/3-ANNOTATIONS.md](docs/3-ANNOTATIONS.md) (sidecar JSON formats), [docs/4-DEVELOPMENT.md](docs/4-DEVELOPMENT.md) (GPU setup + dev workflow), [docs/5-LIBRARY-API.md](docs/5-LIBRARY-API.md) (library API).

## Toolchain
- **Package manager / runner:** `uv` (creates the venv, pins Python 3.12, resolves all deps incl. TensorRT + CUDA 12.1 wheels on Linux/Windows, MPS on macOS). Run things via `uv run python …`, `uv run python -m ruff …`, `uv run python -m ty …`. The venv also lives at `.venv/` if you prefer the interpreter directly (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on Linux/macOS).
- **Lint + type-check** (configured in `pyproject.toml`): `uv run python -m ruff check .` / `ruff format --check .` / `python -m ty check`. Ruff selects E/W/.../RUF; isort with `known-first-party = ["dardcollect"]`.
- **Tests:** a CPU-only unit suite exists under `tests/` (`test_fair.py` — FAIR metadata + JSON-Schema validation; `test_config.py` — config parsing + log-level; `test_viewer_smoke.py` — viewer indexing/server smoke checks). Run with `uv run python -m pytest tests/ -q` (~seconds, no GPU needed). `pytest` is in the `[project.optional-dependencies] dev` extra (`uv sync --extra dev`). The suite covers pure CPU helpers and viewer discovery logic; GPU-accelerated stages (detection/pose/OCR/quality) are verified via the objective gate / golden harness (see § Objective verification), not unit tests.
- **Pre-commit hooks** (`.pre-commit-config.yaml`): `pre-commit-hooks` hygiene (trailing whitespace — markdown hard line breaks of two trailing spaces are preserved in `.md` via `--markdown-linebreak-ext=md`, EOF fixer, check-yaml/toml, **check-added-large-files 10 MB** — guards against committing fixture media/dataset blobs, `merge-conflict`, `debug-statements`), Ruff (check+format), `ty check`, `import-linter` (the library/pipeline DAG — see § Objective verification), and `validate-harness` (structural checks of the AI-agent harness — see `scripts/validate_harness.py`). Install with `uv sync --extra dev && pre-commit install`. `pre-commit` is in the `dev` extra.
- **Skills (multi-agent-host):** the project skills (`refactor-to-objective`, `keep-docs-navigable`, `feature-intake`, `harness-self-improve`, `originality-guard`) live in the canonical `.agents/skills/<name>/SKILL.md` tree — the cross-client Agent Skills directory read directly by Kilo Code, pi, Codex and GitHub Copilot, so those four cannot drift. Claude Code reads only `.claude/skills/`, the single gated mirror. Edit the canonical copy first; the pre-commit hook refreshes the mirror and the `skill mounts` gate in `scripts/validate_harness.py` fails on a missing, extra or drifted mount. Invoke them at the start of code work (or via a host's `/skill:<name>` command) so their methodology is active from turn one. Intake (`feature-intake`) runs before any feature/queue; the IPR guard (`originality-guard`, local-only) runs before publishing.
- **GPU:** auto-detected at import (NVIDIA libs auto-preloaded). TensorRT/CUDA 12.1 on Linux/Windows, MPS on macOS, automatic CPU-only fallback. **Use the GPU when available** — detection/pose/OCR are GPU-accelerated.
- **Config:** `configs/config.archive_all.yaml` (the general / full Archive.org config, formerly `config.yaml`) is the user-owned source of truth (search query, `media_types`, model paths, detection/quality thresholds, output dirs, device). Lean per-modality custom configs live alongside it in `configs/` (`config.custom_videos.yaml`, `config.custom_images.yaml`, `config.custom_audios.yaml`, `config.custom_texts.yaml`). Don't hardcode config values in this doc; read them at run time.
- **CLI contract:** Pipeline orchestrator and stage scripts are config-driven; runtime workflow behavior must be controlled through config (`configs/config.archive_all.yaml` / `configs/config.test.yaml`, including `run_pipeline` settings), not extra ad-hoc CLI flags. `run_pipeline.skip_stages: [aliases]` skips individual downstream stages (cascades to their dependents); `run_pipeline.skip_download` skips the download stage.
- **Config paths are repo-root-relative, not config-dir-relative:** stage scripts do `Path(cfg.input_dir)` relative to their cwd (the repo root, where the orchestrator launches them). The orchestrator's `_resolve_config_path` and the viewer's `_resolve` MUST resolve the same way (against `REPO_ROOT`), never against the config file's directory. When moving/renaming configs (e.g. into `configs/`), audit all three (orchestrator + viewer + stage `CONFIG_PATH` defaults) — a config-dir-relative regression makes downstream stages skip with "no usable inputs" and the viewer raise "no configured output dirs". Pinned by `tests/test_run_pipeline_progressive.py::test_resolve_config_path_*` and `tests/test_viewer_smoke.py::test_resolve_*` / `test_load_cfg_*`.
- **Platform verification:** a chunk is not done until it works on Windows AND Linux — the two platforms the pipeline is verified on. Run on at least the platforms you have available (WSL counts as Linux); if one can't be exercised, surface that honestly rather than marking done off a single-platform pass.
- **Progressive rerun gating:** after a first successful run, a downstream stage waits for real dependency updates (or dependency finish) before re-launching — it does NOT re-launch on timeout alone. This is implemented via `_dependency_update_gate` in `scripts/run_pipeline.py`. When writing tests that mock `_run_stage_once`, the mock MUST update `state.runs` to mirror the real side-effect; failing to do so causes `_dependency_update_gate` to always see `runs == 0` and spin the worker in an infinite loop.
- **Per-file SKIP verbosity:** `SKIP (already done)` per-video log lines are intentionally at `DEBUG` level (not `INFO`) in `pipeline/extract_face_crops_from_videos.py` and `pipeline/extract_person_clips_from_videos.py`. A single aggregated `Resume: skipped N already-processed video(s)` line is emitted at `INFO`. Do not revert this to per-file INFO — it floods the terminal during progressive reruns.
- **OFIQ face-crop geometry identity:** each output video frame has one final source-space render quad. Use that exact quad for both pixel warping and transforming its sidecar annotations, and record it with `source_frame_index` as `frame_data[].render_quad_source`. Keep-all gap frames repeat the previous pixels and its matching annotations/quad/source index. Never independently smooth/lock/band a second quad for either path. Denoise the eye-midpoint and pose estimates before constructing the final OFIQ quad; keep the midpoint within configured `stabilization_anchor_tolerance_px` via the constrained smoothest-path solver. Regression tests must fail if the anchor bound or render-pixel/annotation transform identity is broken.
- **local_cache_dir cleanup:** when `person_extraction.preload_source_to_local: true`, each video's local copy is deleted after processing. If `local_cache_dir` is explicitly configured (not a system temp dir), the directory is also removed when empty. See `_remove_local_copy` in `dardcollect/person_clips.py`.

## Portability — multi-agent-host (adapted from the ai-harness-eng harness)
The harness runs on any supported agent host (Kilo Code, pi, Claude Code, Codex, GitHub Copilot). The portable contract is `AGENTS.md` plus the canonical `.agents/skills/<name>/SKILL.md` tree (Agent Skills layout). `scripts/host_surfaces.json` is the single source of truth for the host→mount map; the `skill mounts` gate in `scripts/validate_harness.py` fails on a claimed-but-unwired host, a missing/extra/drifted mount, or when this host list and the registry disagree. Four of the five hosts share the one `.agents/skills/` directory, so they cannot drift; only Claude Code keeps a mirrored copy (`.claude/skills/`), because it does not read `.agents/skills/`. Per-host differences are confined to this section:
- **Skills:** canonical `.agents/skills/` (read directly by Kilo Code, pi, Codex and GitHub Copilot) + one gated `.claude/skills/` mirror. Edit the canonical copy first; the pre-commit hook refreshes and stages the mirror (`python scripts/skill_mounts.py --sync` is the manual equivalent). Skills carry **no relative markdown links** (they are mirrored at a different depth); reference docs as backtick path mentions.
- **Entry files:** `AGENTS.md` is read natively by Kilo Code, pi, Codex and GitHub Copilot. Claude Code reads only `CLAUDE.md`, so the committed `CLAUDE.md` is a single `@AGENTS.md` import plus Claude-only notes: it imports this file instead of copying it, so it cannot drift. Claude Code expands the import; other hosts see it as plain text. The `host entry files` gate in `scripts/validate_harness.py` fails if the import line or the `.claude/settings.json` git deny rules are missing.
- **Config:** `kilo.json` permissions/compaction are Kilo-only; `.claude/settings.json` is the committed Claude Code permissions surface (same read-only and uv allowlist, plus `deny` on `git add/commit/push`, which enforces the user-commits rule on that host). Other hosts keep their own permissions surface.
- **Commands:** `.kilo/command/` slash-commands are Kilo-only. Every other host invokes a skill by name (Claude Code `/<skill>` or the Skill tool; pi `/skill:<name>`), and every host reads the shared checklists under `docs/`.
- **Session memory:** `MEMORY.md` at the repo root is read at session start by the agent itself, as this file instructs, because no host auto-loads it: Kilo and pi do not, and Claude Code's own memory directory is separate. Written at session closure the same way on every host.
- **Local-only state:** `.kilo/config/` and `.kilo/worktrees/` are never versioned; neither are Claude Code's `.claude/settings.local.json` / `CLAUDE.local.md`.
- **Subagents:** delegated via each host's native mechanism. Pick the model per task (state it explicitly; never assume a delegated task inherits the right model); vision tasks need a vision-capable model, and the model-first rule prefers inspecting in the main session when it accepts the input.
- **Not committed:** `.github/copilot-instructions.md` is not needed (Copilot reads `AGENTS.md`); add it only if Copilot-specific wording is ever required.

## Working rule — the user commits, never the assistant
**Exception, written 2026-12-10 at the user's explicit request:** on the branch `feat/forenfake-integration` the assistant commits and pushes its own work (gates green, listed in the message) without asking, and merges to `main` only when the user asks. Never force-push or rewrite history. Everywhere else the rule below stands.

The user stages and commits their own work. Do NOT run `git add`, `git commit`, or `git push`; do not propose committing or ask "want me to commit?". Do the work, run verifications, and stop at the working tree. Treat "do you need this file?" as a real keep/delete question, not a commit prompt.

## Runtime fallback policy

Runtime fallbacks are allowed only when they are explicit, documented, observable in logs, and approved by the user.

1. **No new fallback without user approval first.**
   - Before adding any new fallback path (backend cascade, degraded-path default, catch-and-continue behavior), ask the user and get explicit approval.
   - If approval is not granted, fail loudly with a clear error instead of silently degrading behavior.

2. **Allowed exceptions (pre-approved in this repo):**
   - **GPU → CPU execution fallback** during runtime setup (documented toolchain behavior).
   - **OCR/ONNX provider fallback chain** for execution providers and OCR routing.
   - **Tracker optional dependency fallback** (`cython_bbox` unavailable → NumPy IoU path).
   - **Resume progress file fallback** (invalid/unreadable progress JSON → restart from frame 0 with warning).
   - **Quality annotation fallback** (`.magface.json` missing → compute unified score directly when possible).
   - **Insufficient eye-contour evidence** (`face_stabilization.py`): a frame that does not clear `stabilization_eye_min_confidence` / `stabilization_eye_min_landmarks` yields no observation instead of aborting the video; the count is logged once per track. Approved by the user 2026-10-10 (no video may ever be dropped).
   - **Eye-anchor smoothing solver exhaustion** (`face_stabilization.py`): relax the anchor budget (1×→16×) and, if the solver still fails, use the raw detected eye path, so a track is never dropped. Approved by the user 2026-10-10 after 80 of 4904 RAVDESSfake clips produced no crop; each relaxation is logged as a WARNING.
   - **Single-modality config → other-modality skip** (in `filter_face_crops_by_quality` and `annotate_face_quality`: whichever of the video / image config sections is absent is skipped with an info log, so a lean `media_types: ["video"]` OR `["image"]` config works; a missing *key* within a present section is still a hard error). `extract_persons_from_images` reads its face-crop thresholds from `image_face_crop_extraction` (the image section), not the video `face_crop_extraction` section.

3. **Guardrails for any fallback (including exceptions):**
   - Never be silent: emit a warning/info log stating trigger and selected fallback path.
   - Never hide data-integrity/provenance/schema failures: those must fail loudly.
   - Keep behavior deterministic at the contract level (same outputs/contracts, even if slower path is used).

4. **Documentation rule:**
   - If a fallback is added/changed/removed, update this section and any impacted user docs in the same chunk.
   - Chunk is NOT done if fallback behavior changed but docs/rules are not updated.

## No backward-compatibility shims — dead-code hygiene

Do NOT add backward-compatibility code that the user never asked for. This repo is a single
tracked codebase, not a published library with external pinned consumers: compatibility shims
add dead surface, hide real breakage, and rot silently. When you rename, move, or change a
symbol, update every caller in the same chunk instead of leaving a shim behind.

Forbidden unless the user explicitly requests it (and the request is recorded in the diff):

1. **Re-export shims** — `from new_module import X` in an old module "so existing imports keep
   working" (`pipeline_loggers` re-exporting `modality_loggers` names, `pipeline_utils`
   re-exporting `video_writers` names). Import from the module that defines the symbol.
2. **Dead parameters** — unused args "kept for API compatibility/consistency"
   (`get_keypoints(score_threshold=…)`, `download_item(seen_titles=…)`,
   `reorganize_for_fair(schema_type=…)`, `_resolve_config_path(config_path)`). Remove the
   parameter and update every caller.
3. **Legacy-input fallbacks** — branches reading an old field/format "for older snapshots"
   (`num_persons` vs `max_persons_per_frame`, `arcface_crop_corners_in_ofiq` vs `crop_format`).
   Read the current field only; a genuinely malformed input fails loudly.
4. **Schema/format allowances** — extra `properties` or permissive fields kept "for backwards
   compatibility with old datasets" in `schemas/`. The schema describes what the code writes now.

Allowed (not a shim): `@property` aliases that are part of the documented public library API in
[docs/5-LIBRARY-API.md](docs/5-LIBRARY-API.md), and provider-fallback chains that are already
pre-approved in § Runtime fallback policy. If in doubt whether something is a shim or a real
contract, ask the user — never leave it silently.

Mechanically enforced by `scripts/validate_harness.py` (`_check_compat_markers`): the marker
comments that shims are habitually justified with (`backward compat…`, `kept for compatibility`,
`kept for API compatibility`, `for backward compatibility`, `no longer used`, `legacy …`) are
grepped across tracked `.py` files and flagged as errors. Legitimate uses are pinned in the
check's allowlist with a reason; do not widen the allowlist to silence a real shim.

## Feature Request Protocol — How New Features Are Evaluated

**When a feature request arrives:**

1. **Pre-implementation intake** — ask clarifying questions before coding
   - Is scope clear? Does it align with the objective?
   - Which pipeline stage(s) will it touch? Is it resumable?
   - Does it generate new CSVs or extend sidecars? (FAIR compliance)
   - Is a design doc provided?

2. **Design doc requirement** — a 1-page markdown answering:
   - Problem statement (what + why)
   - Architecture (which stages, new vs. existing)
   - FAIR impact (new CSVs? sidecars? provenance implications?)
   - Resumability strategy (`.done` sentinel? CSV dedup?)
   - Test plan (fixture + full dataset?)

3. **Implementation gates** (§ § Objective verification § Chunk DONE ✅ applies)
   - All CPU + complexity + objective gates must pass
   - Fixture pipeline must run end-to-end, EXIT 0
   - Golden snapshot must pass, 0 hard-fail
   - Platform testing: Windows + (WSL | Linux)

4. **PR checklist** (commit message includes all gates + platform tested)
   - If any gate is blocked/deferred, explain why in commit message
   - If blocked, feature is NOT merged until gate is passed

**See [`docs/FEATURE_WORKFLOW.md`](docs/FEATURE_WORKFLOW.md) for complete checklist and [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) for human-facing instructions.**

## Objective
Build a labelled audiovisual dataset from public-domain Internet Archive media (historical, pre-1960 film). The toolkit must produce, end-to-end across its four modalities (video / image / audio / document), the following artifacts — **this IS the acceptance criterion** (there is no frozen spec):

- **Download** — Archive.org → language-organized CSVs (`downloads.csv`)
- **Detection + pose** — YOLOX-Tiny bboxes + CIGPose 133-keypoint wholebody poses
- **Video pipeline** — person clips (tracking + scene-change) → WAV audio extraction → OFIQ-aligned face crops → face masks → Whisper-Small transcriptions
- **Image pipeline** — detections (JSON sidecar) → OFIQ-aligned face crops → face masks
- **Audio pipeline** — Whisper-Small transcriptions with language detection
- **Document pipeline** — PDF text extraction (text layer / PaddleOCR PP-OCRv5) + encoding detection
- **Quality** — OFIQ 7-dim (ISO/IEC 29794-5) + MagFace unified scoring, filter by threshold
- **FAIR + EU AI Act Annex IV** — UUID v4 + full provenance chains (source-manifest UUID → Download → Clip/Crop → Quality; the chain is **origin-agnostic**: Archive.org items or custom registered datasets — never describe the chain as "Archive.org …" without the custom-source alternative), 10 CSVs + JSON sidecars, `jsonschema` validation at write time, every AI system documented in README AI Systems table

All 13 stages are resumable, independently re-runnable, and behavior-verified via golden snapshot (see § Objective verification below).

## Objective verification (runnable) — How we know we're done

The objective (§ Objective above) is met end-to-end when:
1. **Code quality gates — quantitative, non-negotiable:**
   - No god-files (`.py` > ~600 lines); 0 circular deps, plus the library/pipeline layer boundary hard-enforced by `import-linter` (see below)
   - CPU gates green: `uv run python -m ruff check .`, `ruff format --check .`, `uv run python -m ty check`, `uv run python -m pytest tests/ -q`, `uv run lint-imports --config pyproject.toml`. **`import-linter`** hard-enforces the library/pipeline layer DAG: the `dardcollect/` library must NOT import the `pipeline/` stage scripts (keeps the library usable standalone per the "modular library" claim). Config: `[tool.importlinter]` in `pyproject.toml`; also wired as a pre-commit hook.
   - **Code-quality + dead-code ratchet** (`uv run python scripts/quality_gates.py`, run by `validate_harness.py`): cyclomatic complexity > 10 (`C901`), functions > 80 lines (measured **excluding the leading docstring** — the gate targets logic concentration, not documentation), too many args/branches/statements (`PLR0913/0912/0915`), unused parameters (`ARG`), bugbear antipatterns (`B`), and vulture dead code (≥ 60% confidence) are compared against `scripts/quality_baselines.json`. **There is no anonymous frozen debt:** every tolerated violation must be an *explicit, reasoned exception* — a pinned entry that no rule in `EXCEPTION_RULES` (in `scripts/quality_gates.py`) justifies is a **gate failure**. The gate fails on a NEW, WORSENED, or UNCODIFIED violation; a resolved/improved entry or a stale rule prints a note. A rule is added only with a real design reason; "it is pre-existing" is NOT a reason — such a violation must be fixed. **Zero-debt state (2026-09-25):** the baseline is empty and the registry holds no rules — all 30 historic violations were fixed (request/state dataclasses + extracted phase helpers), not excepted. Keep it there. `C901`, the `PLR*`, `ARG` and `B` rules are deliberately NOT in ruff's `select`; `tests/*` is exempt from `ARG`/`PLR0913` (`per-file-ignores`).
   - Dead code pruned (unused imports/functions reviewed, justified or deleted; mechanically backed by the vulture metric above)

2. **Documentation gate — MANDATORY, not optional** (see `keep-docs-navigable` skill § rule 4):
   - If behavior/config/CLI/CSV/sidecar/model/AI system changed → update README + sub-doc in same chunk
   - **Every chunk: review & sync config files if code changed:**
     - `.vscode/launch.json` — stage names/paths match pipeline/scripts/ reality
     - `pyproject.toml` — entry points, dependencies, metadata
     - `.kilo/`, `.agents/skills/` and `.claude/skills/` — skill/command references stay current (canonical skill edited first; the pre-commit hook refreshes the `.claude/skills/` mirror)
   - README: one-liner + install + usage + AI Systems table (every automation component documented)
   - Sub-docs linked; no broken links
   - Chunk NOT done if docs or config out of sync with code
   - **Mechanical enforcement:** `uv run python scripts/validate_harness.py` — deterministic harness checks (markdown links resolve, harness files + skill references exist, canonical-skill/`.claude/skills/` mount parity, god-file ratchet not grown, launch.json paths exist, `.kilo/` local-state exclusions) plus advisory checks (component-docs sync, and a **privacy scan over every tracked text file** for machine-identifying home-directory/drive-absolute paths — scope is `git ls-files`, allowances are explicit, each hit is user-reviewed). Every failure message states the remediation. Wired as the `validate-harness` pre-commit hook; wire it into the objective gate when convenient. The god-file ratchet (GOD_FILE_BASELINES) is user-owned: the agent never raises a baseline; lowering one after shrinking a file is the normal flow.

3. **Objective gate (runnable, ~1–2 min on fixture)** — the primary verification:
   - **Run it FRESH:** `uv run python scripts/objective_gate.py` — wipes `DARD_test`, runs the fixture pipeline, runs golden `--validate`; exits 0 only if both pass. (The two steps below are what it runs.)
   - Step 1: `uv run python scripts/run_pipeline.py --config configs/config.test.yaml` exits 0 (all 12 fixture stages run to completion)
   - Step 2: `uv run python scripts/golden_snapshot.py --dard-root DARD_test compare tests/fixtures/golden_manifest.json --validate` exits 0 (CSVs present, volume within bounds, provenance links resolve, sidecars schema-valid)
   - ⚠️ **Fresh is non-negotiable:** stages are resumable (`.done` sentinels), so a re-run on an existing `DARD_test` skips completed stages and the golden compare can pass against **stale outputs** from a prior session — masking regressions that only surface when stages actually execute. Always sign off a chunk with `objective_gate.py` (fresh), never with a `--no-wipe` re-run.

**Note on GPU non-determinism:** TensorRT/CUDA inference is non-deterministic run-to-run, so byte-identical outputs are NOT expected. Inference-derived fields (keypoints, scores, bboxes, transcription text, OCR) drift, and even detection/crop counts vary. The golden gate is **non-determinism-tolerant**: it hard-fails only on missing CSVs (regression), volume collapse/>4x swing (collapse), broken provenance, or schema-invalid sidecars. Hash diffs from GPU drift are informational (does NOT fail unless `--strict`). When a change is intentional (fix, threshold tuning, model swap), confirm it is no worse than prior run (same or more valid detections/crops, provenance intact).

**One-time fixture setup per machine** (requires dataset at `DARD/archive_org_public_domain/`):

> The fixture is **for the objective gate only** — `make_fixture_media.py` samples the smallest files from a full Archive.org download into a tiny stable subset so the gate runs in ~1–2 min. The `DARD/archive_org_public_domain/` path is the source it derives from; it is NOT a constraint on normal usage. **Custom / existing datasets skip the fixture entirely** — set `run_pipeline.skip_download: true` and point config inputs at your dataset (see [docs/0-GETTING-STARTED.md](docs/0-GETTING-STARTED.md#2-choose-your-data)).
>
> ⚠️ **Keep `tests/fixtures/media/` small and baseline-matched.** It must hold only the files the golden baseline was captured against (e.g. `_test_short.mp4`, `1954-10-17AFRS-UN-Jingle.mp3`). Huge real-data files there make the gate slow (>~3 min, the 681 MB video / 670 MB audio hit this) and produce golden drift. Test real data via a custom config's `input_dir`, not in the fixture dir. If `objective_gate.py` is slow or drifts, check `find tests/fixtures/media -type f -size +5M` and move non-baseline files out; regenerate clean with `make_fixture_media.py`.

1. `uv run python scripts/make_fixture_media.py` — builds `tests/fixtures/media/` (30 s video + sample images/audio/PDFs)
2. `uv run python scripts/make_test_config.py` — generates `configs/config.test.yaml` (redirects to fixture paths)
3. First pipeline run + `uv run python scripts/golden_snapshot.py --dard-root DARD_test capture tests/fixtures/golden_manifest.json` — capture baseline

**Full dataset (separate from dev loop):** production runs use `scripts/run_pipeline.py` without `--config` (hours, separate from fixture), baseline under gitignored `snapshots/` (per-machine).

## Refactor methodology — behavior-preserving + golden-gated

Every refactor step must preserve behavior and be verified against the golden snapshot (§ Objective verification) before marking done. See the `refactor-to-objective` skill for the full protocol loop (dead-code review, chunk workflow, gates). Gate **definitions** live in § Objective verification; this section tracks only the quantitative targets' **current state**.

**Complexity & Size Tracking** (measure before chunk start):
- **Code-quality ratchet**: `uv run python scripts/quality_gates.py` reports NEW/WORSENED/UNCODIFIED violations of C901 (> 10), function length (> 80 code lines), PLR0913/0912/0915, unused parameters (`ARG`), bugbear `B`, and vulture dead code (≥ 60%). `scripts/quality_baselines.json` pins tolerated violations, and **each must be justified by a rule in `EXCEPTION_RULES`** (scripts/quality_gates.py) — an entry no rule covers is a failure, so nothing is frozen anonymously; add a rule only with a real design reason, otherwise fix the violation. Zero-debt state (2026-09-25): baseline empty, registry empty — keep it there. Chunk NOT done if a NEW/WORSENED/UNCODIFIED violation appears.
- **File size** (target ≤ 600 lines; functions ≤ 80 lines): god-files (measure with `wc -l`) — [quality.py](dardcollect/quality.py) ~470. Resolved: [run_pipeline.py](scripts/run_pipeline.py) was 686 → split into run_pipeline.py ~455 + [orchestrator_plan.py](dardcollect/orchestrator_plan.py) ~322. Previously listed [tracker.py](dardcollect/tracker.py) (~732→236) and [pipeline_loggers.py](dardcollect/pipeline_loggers.py) (~748→457) are well under 600 — re-list only if they regrow past 600. Chunk NOT done if a touched god-file grows; when touched, shrink it (extract coherent units).

**Golden/Snapshot Verification**: tool [scripts/golden_snapshot.py](scripts/golden_snapshot.py) (normalized SHA-256 manifest of CSVs + sidecars); per-machine baseline `snapshots/golden_manifest.json` (gitignored, user-ratified). Run before marking done: `compare tests/fixtures/golden_manifest.json --validate` (fixture) or `snapshots/golden_manifest.json` (production). Validates at write (§ Objective): every sidecar calls `add_fair_metadata` + `validate_against_schema`.

**Layer boundaries**: circular imports must stay 0 (check with `uv run lint-imports --config pyproject.toml` and an import graph if available); measure impact before splitting/renaming for blast radius.

## Scope honesty
Each session does one concrete chunk. Be honest about what's **done** vs **blocked by env** (GPU, dataset, missing tooling, missing `tests/`) vs **pending user ratification of a new golden baseline**. Don't mark the loop complete until the code demonstrably satisfies the Objective and the relevant stages run end-to-end on test media producing the expected FAIR artifacts with no regression.

### Chunk DONE ✅ (all of the following)
- ✅ Every gate in § Objective verification is green: CPU (ruff check + format, ty check, pytest), code-quality ratchet (no NEW/WORSENED/UNCODIFIED violation; baseline empty), size (files ≤ 600, functions ≤ 80 code lines, no god-file grown), circular deps (0), dead-code pruned, documentation synced (README + AI Systems + sub-docs + config files), objective gate (pipeline EXIT 0 + golden compare EXIT 0)
- ✅ Platform tested when claiming parity (Windows + 1 other; WSL counts as Linux)
- ✅ User reviewed the diff + explicitly approved
- ✅ **User committed** (never auto-commit — assistant never runs `git add/commit/push`)

### Chunk NOT DONE ❌ (if any)
- ❌ Any gate in § Objective verification is red (CPU / complexity / size / circular / documentation / objective)
- ❌ Platform untested when claiming parity
- ❌ User has not reviewed/approved or has not committed

**CRITICAL:** If documentation OR objective gate fails, chunk is NOT done, no matter how green CPU gates are. Surface status honestly: "CPU ✅, docs ❌ UNSYNCED" or "objective ❌ FAILED (reason)".

## Token-efficient agent mode
Optimize context use via strict skills + controlled loops. Apply these rules to every task:

1. **Filtering (bounded inputs/outputs):**
   - Never read a full file when only a function/section is needed. Use `Read` with `offset`/`limit`; use Grep with context/limit to land on the exact symbol before reading. Big files in this repo (`quality.py`, `run_pipeline.py`, `orchestrator_plan.py`, `person_clips.py`) make full reads expensive — narrow first.
   - Terminal commands must emit the shortest useful output: pipe through `grep`/`head`/`tail`, use quiet flags (`-q`), and avoid dumping logs into context. Capture large output to a file and read only the relevant lines.
   - Prefer targeted Grep/Glob with include-filters over broad fan-outs; resolve each hit with a narrow `Read` before deciding.

2. **Loop control:**
   - **Error-correction loops are capped at 4 autonomous iterations.** A fix-loop that retries a failing test/command must stop after the 4th attempt, share ONLY the blocking reason, and ask the user. Do NOT keep retrying past 4.
   - This cap does **NOT** apply to planned multi-step workflows (`refactor-to-objective` chunk sequencing, multi-file migrations) — those are legitimate longer loops driven by an approved plan.
   - No redundant reasoning in chat: inside a fix-loop, do not restate what was already tried; state the new hypothesis + action only.

3. **Scratchpad (`/.agent_scratchpad.md`, gitignored):**
   - Before any complex task or fix-loop, create/edit `.agent_scratchpad.md` at the repo root (gitignored — never commit) to dump the action plan, bug hypotheses, and loop state.
   - Update the scratchpad instead of "thinking aloud" in chat. The chat should contain only: action confirmations, results that change the next step, and critical questions to the user.
   - The scratchpad is ephemeral working memory, NOT the durable memory system (`MEMORY.md`, for durable facts). Clear or overwrite stale sections; don't let it grow unbounded.

## Task scoping — "solve everything" means the whole queue

When a request covers a numbered queue (GitHub issues, checklist, multi-chunk plan):

1. **Build the FULL work list in the first turn** — one todo per item with its real status
   (done / implementable now / design-doc-required / env-blocked), not just the first 1–2 items.
2. **Ask all blocking questions in ONE round of your host's question tool in the first turn**, before
   implementing anything. A plan "open question" that already carries a written recommendation is
   NOT user-blocking: it is a decision default. Proceed with the recommendation, record the
   decision in the final summary, and only stop for questions with no default (irreversible data
   loss, external credentials, un-ratified golden baselines).
3. **Do not pause between chunks for approval** — the user reviews the diff at the end (the
   commit gate covers approval). Pause only when a gate fails past the 4-iteration fix cap or a
   question has no default.

## Operating rules — reports, approvals, edits (ai-harness-eng transfers)

- **Report findings, not bookkeeping.** Closure reports state what changed, what was verified,
  what failed. Internal accounting the user cannot act on (size percentages, advisory status)
  is omitted unless it is the task or an actionable problem. Gate verdicts are findings and stay.
- **Approval semantics.** When offering an action, name its exact consequence (which files
  change, implemented versus registered). On approval, implement and record it the same
  session; never downgrade an approval to a registration unless the offer said so.
- **Anchor structured edits on full records, then verify shape.** When editing a table row,
  list, or repeated-structure file, anchor on the complete record (full row, whole heading
  line), never on a title fragment that also occurs elsewhere; verify afterwards (row pipe
  counts, heading set). A fragment anchor silently consumes the neighbouring record.
- **IPR guard (local-only).** Before publishing, run the `originality-guard` skill +
  `uv run python scripts/license_scan.py` (advisory): unpinned/copyleft deps, duplicate
  blocks, provenance headers. Remote SaaS scanners are blocked by default (zero egress;
  EU/EEE + signed DPA + written no-reuse required for any exception). Dataset inputs stay
  public-domain (`licenseurl:*publicdomain*` + `source.license` provenance).

## Session closure — handoff state (adapted from the ai-harness-eng harness)

- **Open session**: at the start of work, read `MEMORY.md` (repo root) if it exists. No host loads it automatically, so the agent does it.
- **Always close session**: when finishing any work, update `MEMORY.md` (repo root, gitignored —
  "Where we are / Key decisions / Open items / Known quirks"; compact one-line closure entries,
  full narrative lives in the session chat) and log the work cycle with
  `uv run python scripts/cycle_metrics.py log --phases <phases> --files <files> --status <status>`
  (the script accepts no model argument: model/provider identifiers stay out of the metrics log).
  Without this closure the next session starts from a desynchronized state.
- **Live state stays small**: keep `MEMORY.md` under ~40 KB (gate in `validate_harness.py`, fatal
  over budget with remediation). When it grows: compact older entries (the narrative is
  retrievable from git history + session logs); never delete facts silently.
- **Durable rules keyed by their motivating failure**: repo-wide harness rules live in
  [docs/HARNESS_RULES.md](docs/HARNESS_RULES.md) (rule → failure → date). When a session turns a
  lesson into a rule, add the row there in the same cycle; a rule whose motivating failure no
  longer applies is a retirement candidate, not automatic deletion.
- **Harness-change rejection memory**: a proposed-but-rejected harness change is recorded as a
  MEMORY.md Open item with the reason AND its reopening condition (the concrete event that
  legitimizes re-proposing it — e.g. the tool being registered, a repeated incident). The same
  change must not be silently re-proposed in a later session; a re-proposal is legitimate only
  when the recorded condition has fired. (Existing instance: `socraticode-index-first` retired
  2026-09-10 — reopening condition: a SocratiCode MCP server is actually registered in
  kilo.json.)
