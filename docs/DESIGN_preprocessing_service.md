# DESIGN — the preprocessing service

**Status:** design (phase P0 of [PLAN_forenfake_integration.md](PLAN_forenfake_integration.md), sections 3 and 4); implementation in P4. Topic names and bodies are our proposal `[TO CONFIRM]` with ENG.

## Problem

DARDcollect is a batch pipeline. The chain DARDcollect, detector, ForenFake needs it on demand: one file in, crops and quality out, over Kafka, each piece in its own container.

## Architecture

A package `dardcollect/service/` that calls the library modules for **one file at a time**: it adds no stage to the batch and changes no batch CLI.

- Input: `preprocessing_request` (entity `video`, generator `USER` or `SYSTEM`): `analysis_id`, `requested_tools`, `file_list` (`path`, `reference`), optional `params` (`profile`, `num_frames`, `track_id`, `tracks`, `segments`, `person_rank`, `audio`; see 8-SERVICE.md).
- Output: `preprocessing_response` (`TOOL`, `CREATE`): `analysis_id`, `error`, `message`, `tool_name`, `tool_version`, `analysis_results[]` with `file_path`, `crop_file_ids[]`, `sidecar_file_ids[]`, `quality_file_ids[]`, `profile`, `frames_file_id`; `input_sha256` echoed; paths relative to the shared volume.
- Media volume mounted read-only; outputs written to a temporary name then renamed; nothing is ever written into the media folder.
- Errors never become crops: a face not found, a corrupt file or an unsupported size is `error: true` with a message.
- One profile id per request; references are processed with the same profile as the questioned file; mixed profiles are refused.

## FAIR impact

A `preprocessing_analysis.json` per request and `sha256` in every parent link ([PROVENANCE-CONTRACT.md](PROVENANCE-CONTRACT.md)); the input hash is verified when read (required in service mode, decided 2026-12-07).

## Resumability and safety

Idempotence by `message_id` on disk, commit after handling, dead letter, one GPU job at a time, limits (size, duration, frames, time), confined paths, audit with hashes, every environment variable documented and checked by a docs test.

## Test plan

In-memory broker tests (order, errors, restart, duplicates); a Docker Kafka test where Docker exists; security tests. GPU stages stay verified by the objective gate (manual, on a CUDA machine).
