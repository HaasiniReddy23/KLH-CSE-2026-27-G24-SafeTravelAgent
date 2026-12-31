"""Decide WHICH documents a question may search, so 100 look-alike hotel files cannot
crowd out each other (or our own documents).

  a dataset hotel is named          -> only that hotel's files
  a city only the dataset knows     -> our documents + that city's hotel files
  anything else                     -> our documents only

Plain code, no model. Names must be typed in English letters.
"""
import re
from pathlib import Path


def _words(text: str) -> str:
    return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "


class HotelRouter:
    def __init__(self, hotel_folder: Path, core_folder: Path):
        self.names: dict[str, set[str]] = {}   # spoken name -> that hotel's files
        self.cities: dict[str, set[str]] = {}
        self.all_files: set[str] = set()
        core = _words(" ".join(p.read_text(encoding="utf-8") for p in core_folder.glob("*.txt")))
        for path in sorted(hotel_folder.glob("*_info.txt")):
            first = path.read_text(encoding="utf-8").splitlines()[0]
            found = re.match(r"SAMPLE DATA\. (.+), ([^,]+) - hotel information\.", first)
            if not found:
                continue
            name, city = _words(found[1]), _words(found[2])
            files = {path.name, path.name.replace("_info.txt", "_policy.txt")}
            self.all_files |= files
            # people often leave out "Hotel" or the city, but a single word is too vague
            short = name.replace(city, " ")
            for spoken in (name, short, name.replace(" hotel ", " "), short.replace(" hotel ", " ")):
                spoken = _words(spoken)
                if spoken == name or len(spoken.split()) >= 2:
                    if spoken not in core:
                        self.names.setdefault(spoken, set()).update(files)
            if city not in core:
                self.cities.setdefault(city, set()).update(files)

    def where(self, question: str) -> dict | None:
        """A Chroma metadata filter, or None when there are no extra hotels."""
        if not self.all_files:
            return None
        asked = _words(question)
        named = [n for n in self.names if n in asked]
        if named:
            longest = max(map(len, named))
            files = set().union(*(self.names[n] for n in named if len(n) == longest))
            return {"source": {"$in": sorted(files)}}
        in_city = set().union(*(f for c, f in self.cities.items() if c in asked))
        hidden = self.all_files - in_city
        return {"source": {"$nin": sorted(hidden)}}
