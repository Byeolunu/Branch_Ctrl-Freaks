from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Any, Literal
class Evidence(BaseModel):
    model_config=ConfigDict(extra="allow")
    evidence_id: str = Field(pattern=r"^ev-[a-z0-9-]+$")
    source_type: Literal["form","image","pdf","audio","contract"]
    claim: str
    confidence: float = Field(ge=0,le=1)
    source_ref: str | None = None
    attributes: dict[str,Any] = Field(default_factory=dict)
class Fraud(BaseModel):
    model_config = ConfigDict(extra="allow")
    score: float = Field(ge=0,le=1)
    signals: list[str] = Field(default_factory=list)
class Consistency(BaseModel):
    status: Literal["consistent","ambiguous","inconsistent"]
    issues: list[str] = Field(default_factory=list)
class EvidenceStore(BaseModel):
    model_config=ConfigDict(extra="allow")
    claim_id: str
    domain: Literal["auto"]
    evidences: list[Evidence]
    fraud: Fraud
    consistency: Consistency

    @model_validator(mode="after")
    def evidence_ids_are_unique(self):
        ids = [item.evidence_id for item in self.evidences]
        if len(ids) != len(set(ids)):
            raise ValueError("evidence_id values must be unique within an EvidenceStore")
        return self
