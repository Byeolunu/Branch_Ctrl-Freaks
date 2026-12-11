from __future__ import annotations

import re
from typing import Any


def _safe_id(value: str) -> str:
    value = re.sub(r"[^a-z0-9-]+", "-", value.lower()).strip("-")
    return value or "field"


def _add(evidences: list[dict], *, evidence_id: str, source_type: str, source_ref: str,
         claim: str, confidence: float, attributes: dict[str, Any]) -> None:
    evidences.append({"evidence_id": f"ev-{_safe_id(evidence_id)}", "source_type": source_type,
                      "source_ref": source_ref, "claim": claim,
                      "confidence": max(0.0, min(1.0, float(confidence))), "attributes": attributes})


def build_evidence_store(form_result: dict[str, Any], document_results: list[dict[str, Any]], *,
                         rag_result: dict[str, Any] | None = None,
                         image_evidences: list[dict[str, Any]] | None = None,
                         audio_evidences: list[dict[str, Any]] | None = None,
                         fraud: dict[str, Any] | None = None,
                         consistency: dict[str, Any] | None = None,
                         policy_record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build an EvidenceStore payload from agent outputs; never invent missing facts."""
    if form_result.get("status") not in {"success", "validation_error"} or not form_result.get("data"):
        raise ValueError("EvidenceStore requires one successfully parsed claim object")
    form = form_result["data"]
    claim_id = form["claim_id"]
    evidences: list[dict] = []

    def add_field(field: dict, name: str, source_type: str, sentence) -> None:
        if field.get("status") != "extracted" or field.get("value") is None:
            return
        ref = field.get("source_ref") or f"claim.json#/{name}"
        _add(evidences, evidence_id=f"form-{name}", source_type=source_type, source_ref=ref,
             claim=sentence(field["value"]), confidence=1.0, attributes={name: field["value"]})

    incident = form.get("incident", {})
    add_field(incident.get("date", {}), "incident-date", "form",
              lambda v: f"La date du sinistre déclarée est le {v}.")
    add_field(incident.get("location", {}), "incident-location", "form",
              lambda v: f"Le lieu du sinistre déclaré est : {v}.")
    add_field(incident.get("description", {}), "incident-description", "form",
              lambda v: f"La description déclarée du sinistre est : {v}.")
    add_field(form.get("estimated_amount_eur", {}), "declared-amount", "form",
              lambda v: f"Le montant estimé déclaré est de {v} EUR.")
    add_field(form.get("policy_id", {}), "policy-id", "form",
              lambda v: f"L'identifiant de police déclaré est {v}.")
    add_field(form.get("policy_coverage", {}), "policy-coverage", "form",
              lambda v: f"La couverture déclarée dans le dossier est {v}.")
    add_field(form.get("deductible_eur", {}), "deductible", "form",
              lambda v: f"La franchise déclarée dans le dossier est de {v} EUR.")

    document_issues: list[str] = []
    for doc_index, doc in enumerate(document_results):
        if doc.get("status") != "success":
            # Keep the failure observable instead of silently dropping the document.
            reason = "; ".join(doc.get("errors") or []) or "no detail"
            document_issues.append(f"DOCUMENT_UNUSABLE: {doc.get('document', '?')} ({doc.get('status')}): {reason}")
            continue
        fields = doc.get("extracted_fields", {})
        for name, field in fields.items():
            if field.get("status") != "extracted" or field.get("value") is None:
                continue
            value = field["value"]
            source_ref = field.get("source_ref") or doc.get("document", "document")
            sentence = {
                "document_reference": lambda v: f"Le document porte la référence {v}.",
                "vehicle_reference": lambda v: f"Le devis mentionne le véhicule {v}.",
                "repair_zone": lambda v: f"Le devis indique la zone de réparation suivante : {v}.",
                "total_amount_eur": lambda v: f"Le devis indique un montant total de {v} EUR.",
                "estimate_date": lambda v: f"La date du devis est {v}.",
                "currency": lambda v: f"La devise du devis est {v}.",
                "tax_status": lambda v: f"Le montant du devis est indiqué {v}.",
            }.get(name, lambda v: f"Le document indique {name} : {v}.")
            _add(evidences, evidence_id=f"pdf-{doc_index}-{name}", source_type="pdf",
                 source_ref=source_ref, claim=sentence(value), confidence=0.95,
                 attributes={name: value, "document": doc.get("document")})

    if not any(d.get("status") == "success" and d.get("document_type") == "repair_estimate" for d in document_results):
        document_issues.append("MISSING_EVIDENCE: no usable repair estimate was provided.")

    if policy_record:
        pid = policy_record.get("policy_id", "unknown")
        ref = f"policies.json#{pid}"
        if policy_record.get("coverage"):
            _add(evidences, evidence_id=f"policy-{pid}-coverage", source_type="contract",
                 source_ref=f"{ref}/coverage",
                 claim=f"La police {pid} couvre : {', '.join(policy_record['coverage'])}.",
                 confidence=1.0, attributes={"coverage": policy_record["coverage"]})
        if policy_record.get("deductible_eur") is not None:
            _add(evidences, evidence_id=f"policy-{pid}-deductible", source_type="contract",
                 source_ref=f"{ref}/deductible_eur",
                 claim=f"La franchise de la police {pid} est de {policy_record['deductible_eur']} EUR.",
                 confidence=1.0, attributes={"deductible_eur": policy_record["deductible_eur"]})
        if policy_record.get("effective_from") and policy_record.get("effective_to"):
            _add(evidences, evidence_id=f"policy-{pid}-period", source_type="contract",
                 source_ref=f"{ref}/effective",
                 claim=f"La police {pid} est valide du {policy_record['effective_from']} au {policy_record['effective_to']}.",
                 confidence=1.0, attributes={"effective_from": policy_record["effective_from"],
                                             "effective_to": policy_record["effective_to"]})

    for index, item in enumerate([*(image_evidences or []), *(audio_evidences or [])]):
        if item.get("source_type") not in {"image", "audio"}:
            continue
        _add(evidences, evidence_id=item.get("evidence_id", f"image-{index}"),
             source_type=item["source_type"], source_ref=item.get("source_ref", item["source_type"]),
             claim=item.get("claim", f"Evidence supplied by {item['source_type']} agent."),
             confidence=item.get("confidence", 0.0), attributes=item.get("attributes", {}))

    # RAG citations are included only if the citation validator marked them valid.
    if rag_result and rag_result.get("verification", {}).get("valid"):
        for index, citation in enumerate(rag_result.get("verification", {}).get("citations", [])):
            if not citation.get("valid"):
                continue
            _add(evidences, evidence_id=f"contract-citation-{index}-{citation.get('clause_id', 'unknown')}",
                 source_type="contract", source_ref=citation.get("source_ref") or citation.get("clause_id", "contract"),
                 claim=f"Clause {citation.get('clause_id')} : {citation.get('quote')}",
                 confidence=1.0, attributes={"clause_id": citation.get("clause_id"), "quote": citation.get("quote")})

    return {
        "claim_id": claim_id,
        "domain": form.get("domain", "auto"),
        "evidences": evidences,
        "fraud": fraud or {"score": 0.0, "signals": ["NOT_EVALUATED: Fraud Aggregator has not run; score is a schema placeholder, not a risk assessment."]},
        "consistency": consistency or {"status": "ambiguous",
                                    "issues": ["NOT_EVALUATED: Consistency Auditor has not run yet.", *document_issues]},
    }
