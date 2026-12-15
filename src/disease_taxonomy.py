from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Dict, Iterable, List


@dataclass(frozen=True)
class DiseaseClassMeta:
    class_name: str
    crop_name: str
    disease_name: str
    is_healthy: bool


def _prettify_label(value: str) -> str:
    cleaned = str(value).replace("_", " ").replace("  ", " ").strip()
    return " ".join(cleaned.split()).title()


def parse_plantvillage_label(class_name: str) -> DiseaseClassMeta:
    if "___" in class_name:
        crop_raw, disease_raw = class_name.split("___", maxsplit=1)
    else:
        crop_raw, disease_raw = class_name, "healthy"

    crop_name = _prettify_label(crop_raw)
    disease_name = _prettify_label(disease_raw)
    is_healthy = disease_name.lower() == "healthy"
    return DiseaseClassMeta(
        class_name=class_name,
        crop_name=crop_name,
        disease_name=disease_name,
        is_healthy=is_healthy,
    )


def build_class_metadata(class_names: Iterable[str]) -> List[DiseaseClassMeta]:
    return [parse_plantvillage_label(name) for name in class_names]


def build_metadata_payload(class_names: Iterable[str]) -> Dict:
    metadata = build_class_metadata(class_names)
    crop_to_classes: Dict[str, List[str]] = {}

    for item in metadata:
        crop_to_classes.setdefault(item.crop_name, []).append(item.class_name)

    return {
        "class_names": list(class_names),
        "class_metadata": [asdict(item) for item in metadata],
        "crop_to_classes": crop_to_classes,
    }


TREATMENTS_PATH = Path(__file__).resolve().parent.parent / "data" / "disease_treatments.json"


def _normalize_key_part(text: str | None) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\([^)]*\)", " ", text.lower())
    cleaned = cleaned.replace("pepper, bell", "pepper").replace("pepper,_bell", "pepper")
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned).strip()
    return cleaned


@lru_cache(maxsize=1)
def _load_treatment_kb() -> dict[str, dict]:
    if not TREATMENTS_PATH.exists():
        return {}
    try:
        return json.loads(TREATMENTS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _fallback_treatment(disease_name: str, crop_name: str | None = None) -> str:
    disease = disease_name.lower().strip()

    if disease == "healthy":
        return (
            "Leaf appears healthy. Continue field scouting, keep irrigation balanced, "
            "and maintain preventive nutrition and sanitation."
        )
    if "early blight" in disease or "late blight" in disease or "blight" in disease:
        return (
            "Remove infected leaves, avoid overhead irrigation, improve airflow, and use "
            "a locally recommended fungicide such as copper or mancozeb if symptoms spread."
        )
    if "rust" in disease:
        return (
            "Remove heavily infected foliage, reduce leaf wetness, and apply a labeled "
            "rust fungicide after checking local advisory guidance."
        )
    if "mildew" in disease or "leaf mold" in disease:
        return (
            "Increase ventilation, avoid dense canopy moisture, and use sulfur- or "
            "bicarbonate-based management where appropriate."
        )
    if "bacterial" in disease or "canker" in disease:
        return (
            "Sanitize tools, avoid working in wet fields, remove infected tissue, and "
            "consider copper-based bactericide support if advised locally."
        )
    if "virus" in disease or "mosaic" in disease or "leaf curl" in disease:
        return (
            "Rogue infected plants early, control vectors such as whiteflies and aphids, "
            "and use clean nursery material for the next cycle."
        )
    if "spot" in disease or "scab" in disease or "septoria" in disease:
        return (
            "Remove infected leaves, improve spacing and airflow, and follow a preventive "
            "fungicide schedule if the disease pressure continues."
        )
    if "mite" in disease:
        return (
            "Inspect the underside of leaves, reduce dust stress, and use neem-based or "
            "recommended miticide treatment if infestation increases."
        )
    if "wilt" in disease or "rot" in disease:
        return (
            "Improve drainage, avoid overwatering, remove badly affected plants, and "
            "review soil-borne disease management before replanting."
        )

    crop_hint = f" for {crop_name}" if crop_name else ""
    return (
        f"Apply integrated disease management{crop_hint}: remove infected tissue, "
        "improve field hygiene, and confirm the treatment with a local agronomist or KVK."
    )


def get_disease_guidance(
    disease_name: str,
    crop_name: str | None = None,
    severity_pct: float | None = None,
) -> dict:
    """Return crop- and disease-personalized treatment, organic option, and field tips."""
    norm_disease = _normalize_key_part(disease_name)
    norm_crop = _normalize_key_part(crop_name)

    if norm_disease == "healthy":
        crop_label = crop_name or "this crop"
        return {
            "treatment": (
                f"{crop_label} leaf appears healthy. Continue weekly scouting, keep irrigation "
                "balanced at the root zone, and maintain preventive nutrition."
            ),
            "organic_option": None,
            "tips": [
                f"Scout {crop_label} undersides and lower leaves weekly for early spots or pests.",
                "Water at the base in the morning so foliage dries quickly.",
            ],
            "severity_band": "healthy",
        }

    kb = _load_treatment_kb()
    entry = None
    if norm_crop and norm_disease:
        entry = kb.get(f"{norm_crop}|{norm_disease}")
    if entry is None and norm_disease:
        # Match by disease suffix if crop name wasn't provided or varied slightly
        for key, val in kb.items():
            _, key_disease = key.split("|", 1)
            if key_disease == norm_disease and (not norm_crop or norm_crop in key):
                entry = val
                break

    if entry:
        treatment = entry["treatment"]
        organic_option = entry.get("organic_option")
        tips = list(entry.get("tips", []))
    else:
        treatment = _fallback_treatment(disease_name, crop_name)
        organic_option = None
        tips = []

    severity_band = None
    if severity_pct is not None:
        if severity_pct < 15.0:
            severity_band = "mild"
            prefix = f"Early-stage spot pressure (~{severity_pct:.0f}% leaf area): "
            if organic_option:
                treatment = f"{prefix}{treatment} Organic option: {organic_option}"
            else:
                treatment = f"{prefix}{treatment}"
        elif severity_pct <= 40.0:
            severity_band = "moderate"
            treatment = f"Moderate infection (~{severity_pct:.0f}% leaf area): {treatment}"
        else:
            severity_band = "severe"
            treatment = (
                f"High infection pressure (~{severity_pct:.0f}% leaf area): isolate/remove "
                f"heavily affected foliage immediately. {treatment}"
            )
    elif organic_option:
        treatment = f"{treatment} Organic option: {organic_option}"

    return {
        "treatment": treatment,
        "organic_option": organic_option,
        "tips": tips,
        "severity_band": severity_band,
    }


def suggest_treatment(
    disease_name: str,
    crop_name: str | None = None,
    severity_pct: float | None = None,
) -> str:
    return get_disease_guidance(
        disease_name=disease_name,
        crop_name=crop_name,
        severity_pct=severity_pct,
    )["treatment"]
