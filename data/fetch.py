"""Fetch the corpus from two public-domain US government APIs.

- NHTSA vehicle recalls (api.nhtsa.gov) for a fixed list of popular US models, model years 2020-2024.
  Recall campaigns that span several models/years are merged into one document.
- openFDA medical-device recalls whose root cause is a software problem (api.fda.gov), initiated 2018 or later.

Output: data/corpus/*.jsonl, one document per line:
  {id, domain, title, text, source_url, metadata{...}}

Run: python data/fetch.py   (stdlib only; ~2 minutes; be polite to the APIs)
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).parent / "corpus"
UA = {"User-Agent": "failure-knowledge-copilot/1.0 (open-source research)"}

VEHICLES = [
    ("FORD", "F-150"), ("CHEVROLET", "SILVERADO 1500"), ("RAM", "1500"), ("TOYOTA", "RAV4"),
    ("HONDA", "CR-V"), ("TESLA", "MODEL 3"), ("TESLA", "MODEL Y"), ("HYUNDAI", "TUCSON"),
    ("FORD", "MUSTANG MACH-E"), ("CHEVROLET", "BOLT EV"), ("TOYOTA", "CAMRY"), ("NISSAN", "ROGUE"),
    ("JEEP", "GRAND CHEROKEE"), ("KIA", "TELLURIDE"), ("SUBARU", "OUTBACK"), ("FORD", "EXPLORER"),
    ("HONDA", "CIVIC"), ("VOLKSWAGEN", "ID.4"), ("RIVIAN", "R1T"), ("HYUNDAI", "IONIQ 5"),
]
YEARS = range(2020, 2025)
FDA_ROOT_CAUSES = ["Software design", "Software change control", "Software Design Change",
                   "Software in the Use Environment", "Software Manufacturing/Software Deployment"]


def get_json(url: str) -> dict:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500 and e.code != 429:
                return {}  # e.g. a model year that does not exist
            time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed: {url}")


def fetch_nhtsa() -> list[dict]:
    docs: dict[str, dict] = {}
    for make, model in VEHICLES:
        for year in YEARS:
            q = urllib.parse.urlencode({"make": make, "model": model, "modelYear": year})
            for r in get_json(f"https://api.nhtsa.gov/recalls/recallsByVehicle?{q}").get("results", []):
                cid = r["NHTSACampaignNumber"]
                d = docs.setdefault(cid, {
                    "id": f"NHTSA-{cid}",
                    "domain": "automotive",
                    "title": f"NHTSA recall {cid}: {r.get('Component', '').title()}",
                    "text": "\n".join(filter(None, [
                        f"Component: {r.get('Component', '')}",
                        f"Summary: {r.get('Summary', '')}",
                        f"Consequence: {r.get('Consequence', '')}",
                        f"Remedy: {r.get('Remedy', '')}",
                    ])),
                    "source_url": f"https://www.nhtsa.gov/?nhtsaId={cid}",
                    "metadata": {
                        "manufacturer": r.get("Manufacturer", ""),
                        "component": r.get("Component", ""),
                        "report_date": r.get("ReportReceivedDate", ""),
                        "over_the_air": bool(r.get("overTheAirUpdate")),
                        "park_it": bool(r.get("parkIt")),
                        "vehicles": [],
                        "years": [],
                    },
                })
                v = f"{make} {model}"
                if v not in d["metadata"]["vehicles"]:
                    d["metadata"]["vehicles"].append(v)
                if year not in d["metadata"]["years"]:
                    d["metadata"]["years"].append(year)
            time.sleep(0.25)
        print(f"  NHTSA {make} {model}: {len(docs)} campaigns so far")
    return sorted(docs.values(), key=lambda d: d["id"])


def fetch_fda() -> list[dict]:
    docs = []
    for cause in FDA_ROOT_CAUSES:
        skip = 0
        while True:
            search = f'root_cause_description:"{cause}" AND event_date_initiated:[2018-01-01 TO 2026-12-31]'
            q = urllib.parse.urlencode({"search": search, "limit": 100, "skip": skip})
            res = get_json(f"https://api.fda.gov/device/recall.json?{q}").get("results", [])
            for r in res:
                cfres = r.get("cfres_id", "")
                docs.append({
                    "id": f"FDA-{cfres}",
                    "domain": "medical_device",
                    "title": f"FDA device recall {r.get('product_res_number', cfres)}: "
                             f"{(r.get('openfda') or {}).get('device_name', '') or r.get('product_description', '')[:60]}",
                    "text": "\n".join(filter(None, [
                        f"Device: {(r.get('openfda') or {}).get('device_name', '')}",
                        f"Product: {r.get('product_description', '')[:600]}",
                        f"Reason for recall: {r.get('reason_for_recall', '')}",
                        f"Root cause: {r.get('root_cause_description', '')}",
                        f"Action: {r.get('action', '')[:600]}",
                    ])),
                    "source_url": f"https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfRES/res.cfm?id={cfres}",
                    "metadata": {
                        "firm": r.get("recalling_firm", ""),
                        "root_cause": r.get("root_cause_description", ""),
                        "specialty": (r.get("openfda") or {}).get("medical_specialty_description", ""),
                        "device_class": (r.get("openfda") or {}).get("device_class", ""),
                        "initiated": r.get("event_date_initiated", ""),
                        "years": [int(r["event_date_initiated"][:4])] if r.get("event_date_initiated") else [],
                    },
                })
            if len(res) < 100 or skip >= 900:
                break
            skip += 100
            time.sleep(0.3)
        print(f"  FDA '{cause}': {len(docs)} recalls so far")
    seen, unique = set(), []
    for d in docs:
        if d["id"] not in seen:
            seen.add(d["id"])
            unique.append(d)
    return sorted(unique, key=lambda d: d["id"])


def write(name: str, docs: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"wrote {len(docs)} docs to {OUT / name}")


if __name__ == "__main__":
    write("nhtsa_recalls.jsonl", fetch_nhtsa())
    write("fda_software_recalls.jsonl", fetch_fda())
