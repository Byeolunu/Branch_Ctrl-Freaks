"""Deterministic document workflow: Form + PDF + contractual RAG -> EvidenceStore."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jsonschema
from pydantic import ValidationError

from vericlaim import config
from vericlaim.agents.contract_reasoner import ContractReasoner, chunk_contract
from vericlaim.agents.fraud_aggregator import aggregate_fraud
from vericlaim.agents.form_agent import normalize_claim
from vericlaim.agents.pdf_agent import PDFAgent
from vericlaim.evidence.builder import build_evidence_store
from vericlaim.evidence.store import save_evidence_store

DOCUMENT_SUFFIXES = {".pdf", ".txt", ".md"}


def _write(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _form_result(raw: Any) -> dict[str, Any]:
    """Same shape as form_agent.extract_form for one claim object, without re-reading a file."""
    try:
        data = normalize_claim(raw).model_dump(mode="json")
    except ValueError as exc:
        return {"status": "invalid_input", "errors": [str(exc)]}
    return {"status": "validation_error" if data["validation_errors"] else "success",
            "data": data, "errors": data["validation_errors"]}


def _load_policies(path: str | Path | None) -> dict[str, dict]:
    # getattr: works even if config.py was not updated with POLICIES_PATH.
    default = getattr(config, "POLICIES_PATH", config.DATA_DIR / "synthetic-dataset" / "policies.json")
    p = Path(path) if path else default
    if not p.exists():
        return {}
    try:
        records = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {r["policy_id"]: r for r in records if isinstance(r, dict) and r.get("policy_id")}


def _document_paths(raw: dict, base_dir: Path) -> list[Path]:
    """Attachments may be objects {"path": ...} or plain strings; images are left to Image Agent."""
    paths = []
    for item in raw.get("attachments") or []:
        rel = item if isinstance(item, str) else (item.get("path") if isinstance(item, dict) else None)
        if isinstance(rel, str) and rel.strip() and Path(rel).suffix.lower() in DOCUMENT_SUFFIXES:
            paths.append(base_dir / rel)
    return paths


def _result_files(value: str | Path | None) -> list[Path]:
    if not value:
        return []
    path = Path(value)
    if path.is_file():
        return [path] if path.suffix.lower() == ".json" else []
    return sorted(path.rglob("*.json")) if path.is_dir() else []


def _load_agent_outputs(raw: dict, base_dir: Path, image_results, audio_results):
    """Map precomputed modality JSON to attachments by basename, preserving provenance."""
    attachments = raw.get("attachments") or []
    attachment_paths = [Path(path) for item in attachments
                        if isinstance((path := item if isinstance(item, str) else
                                      item.get("path") if isinstance(item, dict) else None), str) and path.strip()]
    image_stems = {p.stem.casefold() for p in attachment_paths if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}}
    audio_stems = {p.stem.casefold() for p in attachment_paths if p.suffix.lower() in {".mp3", ".wav", ".m4a"}}
    evidences: list[dict[str, Any]] = []
    review_flags: list[str] = []

    for result_path in _result_files(image_results):
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        image_ref = str(result.get("image") or result_path.stem)
        if Path(image_ref).stem.casefold() not in image_stems:
            continue
        for index, detection in enumerate(result.get("detections") or []):
            label = detection.get("vericlaim_class") or detection.get("label_en") or detection.get("class_name")
            if not label:
                continue
            evidences.append({
                "evidence_id": f"ev-image-{Path(image_ref).stem}-{result.get('agent', 'model')}-{index}", "source_type": "image",
                "source_ref": image_ref, "claim": f"Image model detected possible vehicle damage: {label}.",
                "confidence": detection.get("confidence", 0.0),
                "attributes": {"damage_class": label, "xyxy": detection.get("xyxy"),
                               "model": result.get("model"), "agent": result.get("agent")},
            })

    for result_path in _result_files(audio_results):
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        audio_ref = str(result.get("audio_file") or result_path.stem)
        if Path(audio_ref).stem.casefold() not in audio_stems:
            continue
        facts = result.get("candidate_facts") or {}
        fact_keys = {
            "incident_dates": "incident-date", "incident_times": "incident-time",
            "event_type_hints": "event-type", "injury_mentions": "injury-mention",
            "locations": "location", "vehicle_ids": "vehicle-id",
            "repair_estimate_mentions": "repair-estimate-mention",
        }
        for field, attr_name in fact_keys.items():
            for index, fact in enumerate(facts.get(field) or []):
                quoted = fact.get("quoted_text") or fact.get("value") or fact.get("term") or str(fact)
                value = fact.get("value", fact.get("status", fact.get("term", quoted)))
                attrs = {attr_name: value, "candidate_fact": fact, "language": result.get("language"),
                         "language_probability": result.get("language_probability")}
                evidences.append({
                    "evidence_id": f"ev-audio-{Path(audio_ref).stem}-{field}-{index}", "source_type": "audio",
                    "source_ref": f"{audio_ref}#segment-{fact.get('segment_index', 'unknown')}",
                    "claim": f"Audio transcription candidate for {attr_name}: {quoted}.",
                    "confidence": 0.5, "attributes": attrs,
                })
        review_flags.extend(str(flag) for flag in result.get("review_flags", []))
    return evidences, review_flags


def _run_claim(raw: Any, base_dir: Path, out: Path, chunks: list[dict],
               question: str | None, policies: dict[str, dict], use_llm: bool,
               image_results=None, audio_results=None) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    form = _form_result(raw)
    _write(out / "form-extraction.json", form)
    if not form.get("data"):
        return {"status": form["status"], "claim_id": None, "output_dir": str(out), "errors": form["errors"]}

    claim_id = form["data"]["claim_id"]
    docs = [PDFAgent().run(p) for p in _document_paths(raw, base_dir)]
    _write(out / "document-extraction.json", docs)
    _write(out / "contract-chunks.json", chunks)

    warnings: list[str] = []
    policy_id = form["data"]["policy_id"]["value"]
    policy = policies.get(policy_id) if policy_id else None
    if policy_id and policy is None:
        warnings.append(f"policy {policy_id} not found in policies.json; policy evidence skipped")

    rag = None
    if question and chunks:
        rag, hits = ContractReasoner().run(question, chunks,
                                           policy_facts={**form["data"], "policy_record": policy},
                                           use_llm=use_llm)
        _write(out / "rag-answer.json", {"question": question, "retrieved": hits, "answer": rag})

    modality_evidences, modality_flags = _load_agent_outputs(raw, base_dir, image_results, audio_results)
    store = build_evidence_store(form, docs, rag_result=rag,
                                 image_evidences=[e for e in modality_evidences if e["source_type"] == "image"],
                                 audio_evidences=[e for e in modality_evidences if e["source_type"] == "audio"],
                                 policy_record=policy)
    store["fraud"] = aggregate_fraud(store["evidences"])
    if modality_flags:
        store["consistency"]["issues"].extend(f"MODALITY_REVIEW: {flag}" for flag in modality_flags)
        store["consistency"]["status"] = "ambiguous"
    try:
        save_evidence_store(store, out / "evidence-store.json")
    except (ValidationError, jsonschema.ValidationError) as exc:
        return {"status": "extraction_failed", "claim_id": claim_id, "output_dir": str(out),
                "errors": [f"EvidenceStore schema error: {getattr(exc, 'error_count', lambda: 1)()} issue(s)"]}
    return {"status": form["status"], "claim_id": claim_id, "output_dir": str(out), "documents": docs,
            "rag": rag, "evidence_count": len(store["evidences"]), "warnings": warnings,
            "errors": form["errors"], "evidence_store": str(out / "evidence-store.json")}


def run_document_workflow(claim_path, contract_path=None, question=None, output_dir=None, *,
                          policies_path=None, use_llm: bool = True,
                          image_results=None, audio_results=None) -> dict[str, Any]:
    claim_path = Path(claim_path)
    out = Path(output_dir or config.OUTPUT_DIR / "demo")
    try:
        raw = json.loads(claim_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "invalid_input", "errors": [f"Cannot read claim file {claim_path}: {exc}"]}
    try:
        chunks = chunk_contract(Path(contract_path or config.CONTRACT_PATH))
    except OSError as exc:
        return {"status": "invalid_input", "errors": [f"Cannot read contract: {exc}"]}

    policies = _load_policies(policies_path)
    base = claim_path.parent

    if isinstance(raw, dict):
        return _run_claim(raw, base, out, chunks, question, policies, use_llm,
                          image_results=image_results, audio_results=audio_results)
    if not isinstance(raw, list) or not raw:
        return {"status": "invalid_input", "errors": ["Expected a claim object or a non-empty array of claims"]}

    results = []
    for index, record in enumerate(raw):
        cid = record.get("claim_id") if isinstance(record, dict) else None
        folder = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(cid)) if cid else f"record-{index}"
        results.append(_run_claim(record, base, out / folder, chunks, question, policies, use_llm,
                                  image_results=image_results, audio_results=audio_results))
    ok = all(r["status"] in {"success", "validation_error"} for r in results)
    return {"status": "success" if ok else "partial", "output_dir": str(out),
            "total_claims": len(raw), "claims": results}
