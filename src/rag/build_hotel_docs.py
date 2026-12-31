"""Turn the selected Kaggle hotels into short documents for retrieval (RAG). No training.

  python -m src.rag.build_hotel_docs path/to/indian_hotels_with_policies.json

Two files per hotel (facts and policies). Each is short enough to be ONE chunk, so a
chunk can never lose the hotel's name and be mistaken for another hotel's rules.
"""
import json
import re
import sys
from pathlib import Path

from src.rag.search_cli import HOTEL_DOCS_FOLDER

JUNK = {"", "nan", "none", "null", "{{value}}"}
MAX_WORDS = 115


def clean(value) -> str:
    text = " ".join(str(value).replace("|", " ").split())
    return "" if text.lower() in JUNK else text


def number(value) -> float:
    return value if isinstance(value, (int, float)) and value == value and value > 0 else 0


def limit(text: str) -> str:
    return " ".join(text.split()[:MAX_WORDS])


def facts(hotel: dict) -> str:
    name, city = clean(hotel["name"]), clean(hotel["city"])
    place = ", ".join(p for p in (clean(hotel.get("locality")), city, clean(hotel.get("state"))) if p)
    lines = [f"SAMPLE DATA. {name}, {city} - hotel information.",
             f"Location: {place}. Type: {clean(hotel.get('property_type')) or 'Hotel'}."]
    if number(hotel.get("star_rating")):
        lines.append(f"Star rating in the dataset: {hotel['star_rating']}.")
    if number(hotel.get("review_score")):
        lines.append(f"Review score in the dataset: {hotel['review_score']} out of 5.")
    for label, key, most in (("Room types", "room_types", 6), ("Amenities", "amenities", 15)):
        items = [c for c in map(clean, hotel.get(key) or []) if c][:most]
        if items:
            lines.append(f"{label}: {', '.join(items)}.")
    return limit("\n".join(lines))


def policies(hotel: dict) -> str:
    name, city, p = clean(hotel["name"]), clean(hotel["city"]), hotel["policies"]
    cancel, ids, kids = p["cancellation"], p["id_proof"], p["children_and_extra_beds"]
    yes = lambda flag: "yes" if flag else "no"
    return limit("\n".join([
        f"SAMPLE POLICY, not the hotel's real rules. {name}, {city} - cancellation and check-in policy.",
        f"Free cancellation until {cancel['free_cancellation_hours_before_checkin']} hours before check-in. "
        f"Later: {cancel['penalty_after_deadline']} No-show: {cancel['no_show_penalty']}",
        f"Check-in {p['check_in_time']}, check-out {p['check_out_time']}. Minimum check-in age {p['minimum_checkin_age']}.",
        f"Pets allowed: {yes(p['pets_allowed'])}. Couple friendly: {yes(p['couple_friendly'])}. {p['smoking_policy']}",
        f"Accepted ID: {', '.join(ids['accepted_ids'])}. PAN card accepted: {yes(ids['pan_card_accepted'])}.",
        f"Children under {kids['children_stay_free_under_age']} stay free. "
        f"Extra bed: Rs. {kids['extra_bed_charge_per_night']} per night.",
    ]))


def build(hotels: list[dict], folder: Path) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    for hotel in hotels:
        slug = re.sub(r"[^a-z0-9]+", "_", f"{hotel['city']} {hotel['name']}".lower()).strip("_")[:60]
        while slug in used:
            slug += "_2"
        used.add(slug)
        (folder / f"{slug}_info.txt").write_text(facts(hotel), encoding="utf-8")
        (folder / f"{slug}_policy.txt").write_text(policies(hotel), encoding="utf-8")
    return len(used)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(f"Wrote documents for {build(data, HOTEL_DOCS_FOLDER)} hotels into {HOTEL_DOCS_FOLDER}")
