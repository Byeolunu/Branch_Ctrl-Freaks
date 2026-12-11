"""Separate audio transcription and claim-fact candidate extraction.

This module transcribes audio locally with faster-whisper and emits timestamped
candidate facts for later review. It does not adjudicate claims or read images.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "voice-agent"

DATE_PATTERNS = (
    re.compile(r"\b(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b"),
)
SPOKEN_FRENCH_DATE = re.compile(
    r"\b(\d{1,2})(?:er)?\s+(janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|septembre|octobre|novembre|décembre|decembre)\s+(20\d{2})\b",
    re.IGNORECASE,
)
FRENCH_MONTHS = {
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
}
TIME_PATTERN = re.compile(r"\b([01]?\d|2[0-3])\s*(?:h|:| heures? )\s*([0-5]\d)?\b", re.IGNORECASE)
EVENT_HINTS = {
    "collision": ("collision", "choc", "accident", "impact", "heurt"),
    "glass_damage": ("pare-brise", "vitre", "bris de glace", "glace cassee"),
    "theft": ("vol", "vole", "volee", "derobe"),
    "mechanical_failure": ("panne", "moteur", "mecanique", "ne demarre"),
}
INJURY_TERMS = ("blesse", "blessure", "douleur", "hopital", "ambulance", "injury", "injured")
CITY_LOCATION_PATTERN = re.compile(
    r"\b(?:à|a|dans)\s+([A-ZÀ-ÖØ-Þ][\wÀ-ÿ'-]*(?:\s+[A-ZÀ-ÖØ-Þ][\wÀ-ÿ'-]*){0,2})"
)
NEARBY_LOCATION_PATTERN = re.compile(r"\bprès\s+de\s+((?:la|le|l['’])\s*)?([^,.!?]+)", re.IGNORECASE)
VEHICLE_ID_PATTERN = re.compile(
    r"\b(?:véhicule|vehicle|voiture)\s+(?:fictif(?:ve)?\s+)?([A-Z0-9]+(?:-[A-Z0-9]+)+)\b",
    re.IGNORECASE,
)
MISSING_ESTIMATE_PATTERNS = (
    re.compile(r"\bn['’]ai\s+pas\s+(?:encore\s+)?re(?:ç|c)u\b.{0,32}\bdevis\b", re.IGNORECASE),
    re.compile(r"\bpas\s+encore\s+re(?:ç|c)u\b.{0,32}\bdevis\b", re.IGNORECASE),
    re.compile(r"\bpas\s+de\s+devis\b|\baucun\s+devis\b|\bdevis\s+(?:absent|manquant)\b", re.IGNORECASE),
    re.compile(r"\bhaven['’]t\s+received\b.{0,32}\bestimate\b|\bno\s+estimate\b", re.IGNORECASE),
)


class VoiceAgentError(ValueError):
    """Raised for missing dependencies or unusable audio input."""


def _normalized_date(match: re.Match[str], pattern_index: int) -> str | None:
    try:
        if pattern_index == 0:
            year, month, day = (int(part) for part in match.groups())
        else:
            day, month, year = (int(part) for part in match.groups())
            if year < 100:
                year += 2000
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _fold_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def extract_candidates(segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract conservative, timestamped hints; missing facts remain unknown."""
    fields: dict[str, Any] = {
        "incident_dates": [],
        "incident_times": [],
        "event_type_hints": [],
        "injury_mentions": [],
        "locations": [],
        "vehicle_ids": [],
        "repair_estimate_mentions": [],
        "transcript_description": " ".join(item["text"].strip() for item in segments if item.get("text")).strip(),
    }
    seen_dates: set[tuple[str, int]] = set()
    seen_times: set[tuple[str, int]] = set()
    seen_events: set[tuple[str, int]] = set()
    seen_injuries: set[tuple[str, int]] = set()

    for index, segment in enumerate(segments):
        text = str(segment.get("text", ""))
        lowered = _fold_accents(text)
        for pattern_index, pattern in enumerate(DATE_PATTERNS):
            for match in pattern.finditer(text):
                value = _normalized_date(match, pattern_index)
                if value and (value, index) not in seen_dates:
                    fields["incident_dates"].append({
                        "value": value,
                        "segment_index": index,
                        "start_seconds": segment.get("start"),
                        "end_seconds": segment.get("end"),
                        "quoted_text": match.group(0),
                    })
                    seen_dates.add((value, index))
        for match in SPOKEN_FRENCH_DATE.finditer(text):
            try:
                day, month_name, year = match.groups()
                value = date(int(year), FRENCH_MONTHS[_fold_accents(month_name)], int(day)).isoformat()
            except (ValueError, KeyError):
                continue
            if (value, index) not in seen_dates:
                fields["incident_dates"].append({
                    "value": value,
                    "segment_index": index,
                    "start_seconds": segment.get("start"),
                    "end_seconds": segment.get("end"),
                    "quoted_text": match.group(0),
                })
                seen_dates.add((value, index))
        for match in TIME_PATTERN.finditer(lowered):
            hour, minute = int(match.group(1)), int(match.group(2) or 0)
            value = f"{hour:02d}:{minute:02d}"
            if (value, index) not in seen_times:
                fields["incident_times"].append({
                    "value": value,
                    "segment_index": index,
                    "start_seconds": segment.get("start"),
                    "end_seconds": segment.get("end"),
                    "quoted_text": match.group(0),
                })
                seen_times.add((value, index))
        for event_type, terms in EVENT_HINTS.items():
            hits = [term for term in terms if term in lowered]
            if hits and (event_type, index) not in seen_events:
                fields["event_type_hints"].append({
                    "value": event_type,
                    "matched_terms": hits,
                    "segment_index": index,
                    "start_seconds": segment.get("start"),
                    "end_seconds": segment.get("end"),
                })
                seen_events.add((event_type, index))
        for term in INJURY_TERMS:
            if term in lowered and (term, index) not in seen_injuries:
                before_term = lowered[max(0, lowered.find(term) - 48):lowered.find(term)]
                negation_candidate = bool(re.search(
                    r"(?:personne\s+n['’]a\s+(?:pas\s+)?(?:ete\s+)?|aucun(?:e)?\s+(?:personne\s+)?|ne\s+\w+\s+pas\s+|pas\s+de\s+)",
                    before_term,
                ))
                fields["injury_mentions"].append({
                    "term": term,
                    "segment_index": index,
                    "start_seconds": segment.get("start"),
                    "end_seconds": segment.get("end"),
                    "negation_candidate": negation_candidate,
                    "interpretation": "negation candidate found; human confirmation required"
                    if negation_candidate else "mentioned; human confirmation required",
                })
                seen_injuries.add((term, index))

        location_matches = []
        for match in CITY_LOCATION_PATTERN.finditer(text):
            location_matches.append((match.group(1).strip(), "near_address_or_city", match.group(0)))
        for match in NEARBY_LOCATION_PATTERN.finditer(text):
            place = " ".join(part.strip() for part in (match.group(1) or "", match.group(2)) if part.strip())
            if place:
                location_matches.append((place, "nearby_landmark", match.group(0)))
        for value, relation, quote in location_matches:
            item = {"value": value, "relation": relation, "segment_index": index,
                    "start_seconds": segment.get("start"), "end_seconds": segment.get("end"),
                    "quoted_text": quote}
            if item not in fields["locations"]:
                fields["locations"].append(item)

        for match in VEHICLE_ID_PATTERN.finditer(text):
            item = {"value": match.group(1), "segment_index": index,
                    "start_seconds": segment.get("start"), "end_seconds": segment.get("end"),
                    "quoted_text": match.group(0)}
            if item not in fields["vehicle_ids"]:
                fields["vehicle_ids"].append(item)

        for pattern in MISSING_ESTIMATE_PATTERNS:
            match = pattern.search(text)
            if match:
                item = {"status": "reported_missing", "document": "repair_estimate",
                        "segment_index": index, "start_seconds": segment.get("start"),
                        "end_seconds": segment.get("end"), "quoted_text": match.group(0),
                        "interpretation": "reported by speaker; verify against the claim attachments"}
                if item not in fields["repair_estimate_mentions"]:
                    fields["repair_estimate_mentions"].append(item)
                break

    return fields


def make_review_flags(transcript: str, candidates: dict[str, Any]) -> list[str]:
    flags = []
    if not transcript:
        flags.append("No speech transcript was produced; human review is required.")
    if not candidates["incident_dates"]:
        flags.append("No incident date candidate was extracted; verify the date from the source audio.")
    if len({item["value"] for item in candidates["incident_dates"]}) > 1:
        flags.append("Multiple incident date candidates were heard; confirm the correct date from the source audio.")
    if candidates["injury_mentions"]:
        flags.append("Injury wording was heard; confirm whether it is affirmed or negated from the source audio.")
    if candidates["repair_estimate_mentions"]:
        flags.append("The speaker reports a missing repair estimate; check whether the attachment is actually absent.")
    return flags


def transcribe_audio(
    audio_path: Path,
    model_name: str = "small",
    language: str | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    if not audio_path.is_file():
        raise VoiceAgentError(f"Audio file not found: {audio_path}")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise VoiceAgentError("Install the optional dependency with `python -m pip install -r requirements-voice.txt`.") from exc

    compute_type = "int8" if device == "cpu" else "float16"
    try:
        model = WhisperModel(model_name, device=device, compute_type=compute_type)
        chunks, info = model.transcribe(str(audio_path), language=language, beam_size=5, vad_filter=True)
        segments = [
            {
                "start": round(float(chunk.start), 3),
                "end": round(float(chunk.end), 3),
                "text": chunk.text.strip(),
                "avg_logprob": round(float(chunk.avg_logprob), 4),
                "no_speech_probability": round(float(chunk.no_speech_prob), 4),
            }
            for chunk in chunks
        ]
    except Exception as exc:
        raise VoiceAgentError(f"Audio transcription failed: {exc}") from exc

    transcript = " ".join(item["text"] for item in segments).strip()
    candidates = extract_candidates(segments)
    review_flags = make_review_flags(transcript, candidates)
    return {
        "agent": "vericlaim-voice-agent",
        "audio_file": str(audio_path.resolve()),
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "duration_seconds": round(float(info.duration), 3),
        "transcript": transcript,
        "segments": segments,
        "candidate_facts": candidates,
        "review_flags": review_flags,
        "note": "Candidate extraction uses transparent keyword/date rules. Confirm facts against the audio; this output is not a claim decision.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcribe a claim audio file and extract reviewable fact candidates.")
    parser.add_argument("--audio", type=Path, required=True, help="Audio file path (for example WAV, MP3 or M4A).")
    parser.add_argument("--model", default="small", help="faster-whisper model size or local model path.")
    parser.add_argument("--language", help="Language code such as fr; omit for automatic detection.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Defaults to CPU to avoid competing with image training.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = transcribe_audio(args.audio, args.model, args.language, args.device)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = args.output_dir / f"{args.audio.stem}.voice.json"
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Transcript: {result['transcript']}")
        print(f"Candidate facts: {output_path}")
        if result["review_flags"]:
            print("Review: " + " ".join(result["review_flags"]))
        return 0
    except (VoiceAgentError, OSError, ValueError) as exc:
        print(f"voice-agent: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
