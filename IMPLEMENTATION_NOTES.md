# Implementation and verification notes

## Package and dependencies

- Organized the installable code under `src/vericlaim/`, with `agents/`, `core/`, `evidence/`, `evaluation/`, `intelligence/`, and `utils/` packages.
- Moved image/audio runners under `agents/`, Naiscorp evaluation under `evaluation/`, and Modal training to `scripts/modal_train.py`.
- Added package entry points, `python -m vericlaim`, and configurable repository/data/output/contract paths in `config.py`.
- Centralized optional dependencies in `pyproject.toml` for LLM, YOLO, voice, Naiscorp, OCR, semantic search and Modal; kept requirements text files as installation shortcuts.
- Corrected the synthetic demo policy ID to `POL-SYN-AUTO-001`, which exists in the bundled policy records.

## Implemented claim pipeline

- Deterministic claim workflow for form normalization, PDF/TXT extraction, contract retrieval/reasoning, optional import of precomputed image/audio JSON, EvidenceStore creation and fraud aggregation.
- EvidenceStore validation through Pydantic and the repository JSON Schema, including unique evidence IDs.
- Local LLM client supports Ollama and OpenAI-compatible endpoints, including LM Studio.
- Citations are constrained to retrieved clause IDs, verified as exact source text and retried once if invalid; persistent failures cause an abstention with diagnostics.
- Fraud score is a small deterministic review-priority heuristic, not a probability or fraud determination.
- `ARCHITECTURE.md` and `SUBMISSION.md` now distinguish the target architecture from implemented, partial and missing components.
- Documented the latest demo run: 19 EvidenceStore records, no workflow warnings, `undetermined` contract analysis, and validated C-01/C-03 citations. The C-03 explanation's mismatch with the supplied estimate is explicitly called out as an LLM reasoning limitation.

## Verification performed

- Compiled the package successfully and ran CLI help smoke checks for the main workflow and modality/evaluation runners.
- Confirmed the package resolves the repository root and finds the default synthetic contract.
- Confirmed the retrieval-specific citation schema restricts clause IDs to retrieved clauses.
- `git diff --check` reported no whitespace errors; Git printed line-ending conversion notices for some files.
- The automated test suite and a live LM Studio inference were not run during these documentation updates.
