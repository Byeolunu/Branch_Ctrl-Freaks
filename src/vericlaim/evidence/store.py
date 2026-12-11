import json
from pathlib import Path
import jsonschema
from .models import EvidenceStore

_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "contracts" / "evidence-store.schema.json"


def save_evidence_store(payload: dict, path: str | Path) -> dict:
    validated = EvidenceStore.model_validate(payload).model_dump(mode="json")
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(validated, schema)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(validated, ensure_ascii=False, indent=2), encoding="utf-8")
    return validated
