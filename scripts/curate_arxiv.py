"""Curate a corpus of permissively licensed, pre-2023 arXiv PDFs for exporting passages.

Three steps, each resumable from its output file:

    .venv/bin/python scripts/curate_arxiv.py harvest     # OAI-PMH metadata -> data/corpus/candidates.jsonl
    .venv/bin/python scripts/curate_arxiv.py select      # stratified sample -> config/corpus.jsonl (committed)
    .venv/bin/python scripts/curate_arxiv.py download    # PDFs -> data/corpus/pdf/ (gitignored)
    .venv/bin/python scripts/curate_arxiv.py replace <id> --reason "..."   # swap an unusable document

Rules:
- License must be in ALLOWED (CC0, CC BY, CC BY-SA). arXiv's default license is excluded.
- Pre-2023 text only. Harvest windows end by 2022-12-31 on the OAI *datestamp*, i.e. the record has
  not changed since. arXiv serves the latest version, so a paper created in 2021 but revised in 2024
  would otherwise bring 2024 text. Created must also be before 2023.
- Split by document, assigned here and stored in the manifest, so eval papers never reach training.

No key is needed. Requests are spaced by DELAY seconds, as arXiv asks of automated clients.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / "data/corpus/candidates.jsonl"
MANIFEST = ROOT / "config/corpus.jsonl"
PDF_DIR = ROOT / "data/corpus/pdf"

OAI = "https://oaipmh.arxiv.org/oai"
PDF_URL = "https://arxiv.org/pdf/{id}"
USER_AGENT = "rnmath-corpus/0.1 (research corpus curation)"
DELAY = 3.0

NS = {"oai": "http://www.openarchives.org/OAI/2.0/", "ax": "http://arxiv.org/OAI/arXiv/"}

ALLOWED = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0-1.0",
    "http://creativecommons.org/licenses/by/4.0/": "CC-BY-4.0",
    "http://creativecommons.org/licenses/by/3.0/": "CC-BY-3.0",
    "http://creativecommons.org/licenses/by-sa/4.0/": "CC-BY-SA-4.0",
    "http://creativecommons.org/licenses/by-sa/3.0/": "CC-BY-SA-3.0",
}

# OAI set -> documents wanted. Weighted toward maths-dense fields; sums to 150.
QUOTA = {
    "math": 30, "stat": 25, "physics": 25, "cs": 20,
    "q-fin": 15, "econ": 15, "eess": 10, "q-bio": 10,
}
YEARS = range(2008, 2023)
FIRST_YEAR = {"econ": 2017, "eess": 2017}  # sets that did not exist earlier
WINDOW_DAYS = 14
EVAL_SHARE = 0.2
CUTOFF = "2023-01-01"


# --------------------------------------------------------------------------------------- harvest

def _get(url: str) -> bytes:
    for attempt in range(5):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                wait = int(e.headers.get("Retry-After") or 30)
                print(f"  {e.code}, waiting {wait}s", file=sys.stderr)
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  {e}, retry {attempt + 1}", file=sys.stderr)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}")


def parse_records(xml: bytes, oai_set: str) -> tuple[list[dict], str | None]:
    """All records of one ListRecords page, filtered or not, plus the resumption token."""
    root = ET.fromstring(xml)
    err = root.find("oai:error", NS)
    if err is not None:
        if err.get("code") == "noRecordsMatch":
            return [], None
        raise RuntimeError(f"OAI error {err.get('code')}: {err.text}")
    out = []
    for rec in root.iterfind(".//oai:record", NS):
        header = rec.find("oai:header", NS)
        if header.get("status") == "deleted":
            continue
        meta = rec.find(".//ax:arXiv", NS)
        if meta is None:
            continue

        def text(tag: str, m=meta) -> str:
            el = m.find(f"ax:{tag}", NS)
            return (el.text or "").strip() if el is not None else ""

        authors = []
        for a in meta.iterfind("ax:authors/ax:author", NS):
            name = " ".join(filter(None, [text("forenames", a), text("keyname", a)]))
            authors.append(name)
        out.append({
            "id": text("id"),
            "set": oai_set,
            "datestamp": header.findtext("oai:datestamp", default="", namespaces=NS),
            "created": text("created"),
            "categories": text("categories").split(),
            "license_url": text("license"),
            "title": " ".join(text("title").split()),
            "authors": authors,
            "comments": " ".join(text("comments").split()),
        })
    tok = root.find(".//oai:resumptionToken", NS)
    token = tok.text.strip() if tok is not None and tok.text and tok.text.strip() else None
    return out, token


def keep(rec: dict) -> str | None:
    """None if the record is usable, else the reason it is not."""
    if rec["license_url"] not in ALLOWED:
        return "license"
    if not rec["created"] or rec["created"] >= CUTOFF:
        return "created"
    if not rec["datestamp"] or rec["datestamp"] >= CUTOFF:
        return "updated"
    if "withdrawn" in rec["comments"].lower():
        return "withdrawn"
    if not rec["categories"] or rec["categories"][0].split(".")[0] not in _primary_prefixes(rec["set"]):
        return "cross-list"
    return None


def _primary_prefixes(oai_set: str) -> set[str]:
    """Primary-category prefixes that belong to an OAI set (physics covers many archives)."""
    if oai_set == "physics":
        return {"physics", "astro-ph", "cond-mat", "gr-qc", "hep-ex", "hep-lat", "hep-ph", "hep-th",
                "math-ph", "nlin", "nucl-ex", "nucl-th", "quant-ph"}
    return {oai_set}


def cmd_harvest(args) -> None:
    rng = random.Random(args.seed)
    CANDIDATES.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if CANDIDATES.exists():
        for ln in CANDIDATES.read_text(encoding="utf-8").splitlines():
            done.add(json.loads(ln)["id"])
    seen_windows = ROOT / "data/corpus/windows.done"
    windows_done = set(seen_windows.read_text().split()) if seen_windows.exists() else set()

    reasons = Counter()
    with CANDIDATES.open("a", encoding="utf-8") as out:
        for oai_set in QUOTA:
            for year in YEARS:
                if year < FIRST_YEAR.get(oai_set, 0):
                    continue
                start = date(year, rng.randint(1, 12), rng.randint(1, 14))
                end = min(start + timedelta(days=WINDOW_DAYS - 1), date(2022, 12, 31))
                key = f"{oai_set}:{start}:{end}"
                if key in windows_done:
                    continue
                params = {"verb": "ListRecords", "metadataPrefix": "arXiv", "set": oai_set,
                          "from": start.isoformat(), "until": end.isoformat()}
                url = OAI + "?" + urllib.parse.urlencode(params)
                kept = total = 0
                while url:
                    recs, token = parse_records(_get(url), oai_set)
                    time.sleep(DELAY)
                    for rec in recs:
                        total += 1
                        why = keep(rec)
                        if why:
                            reasons[why] += 1
                            continue
                        if rec["id"] in done:
                            continue
                        done.add(rec["id"])
                        rec["license"] = ALLOWED[rec["license_url"]]
                        rec["window"] = key
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        kept += 1
                    url = (OAI + "?" + urllib.parse.urlencode(
                        {"verb": "ListRecords", "resumptionToken": token})) if token else None
                out.flush()
                with seen_windows.open("a") as w:
                    w.write(key + "\n")
                print(f"{key}: kept {kept} / {total}", file=sys.stderr)
    print(f"candidates: {len(done)}; dropped {dict(reasons)}", file=sys.stderr)


# ---------------------------------------------------------------------------------------- select

def select(cands: list[dict], quota: dict[str, int], seed: int, eval_share: float) -> list[dict]:
    """Per set: spread picks across years (round-robin over shuffled years), then split by doc."""
    rng = random.Random(seed)
    by_set: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for c in sorted(cands, key=lambda c: c["id"]):
        by_set[c["set"]][c["created"][:4]].append(c)
    chosen = []
    for oai_set, want in quota.items():
        years = by_set.get(oai_set, {})
        for pool in years.values():
            rng.shuffle(pool)
        order = sorted(years)
        rng.shuffle(order)
        picked: list[dict] = []
        while len(picked) < want and any(years[y] for y in order):
            for y in order:
                if years[y] and len(picked) < want:
                    picked.append(years[y].pop())
        if len(picked) < want:
            print(f"{oai_set}: only {len(picked)} of {want} available", file=sys.stderr)
        rng.shuffle(picked)
        n_eval = round(len(picked) * eval_share)
        for i, c in enumerate(picked):
            chosen.append({**c, "split": "eval" if i < n_eval else "train"})
    return chosen


def cmd_select(args) -> None:
    cands = [json.loads(ln) for ln in CANDIDATES.read_text(encoding="utf-8").splitlines() if ln.strip()]
    chosen = select(cands, QUOTA, args.seed, EVAL_SHARE)
    fields = ["id", "split", "set", "categories", "created", "datestamp", "license", "license_url",
              "title", "authors"]
    MANIFEST.write_text("".join(json.dumps({k: c[k] for k in fields}, ensure_ascii=False) + "\n"
                                for c in sorted(chosen, key=lambda c: (c["split"], c["set"], c["id"]))),
                        encoding="utf-8")
    print(f"{len(chosen)} documents -> {MANIFEST.relative_to(ROOT)}", file=sys.stderr)
    for key in ("split", "set", "license"):
        print(f"  by {key}: {dict(Counter(c[key] for c in chosen))}", file=sys.stderr)
    print(f"  by year: {dict(sorted(Counter(c['created'][:4] for c in chosen).items()))}", file=sys.stderr)


# Extension 1 (operator's decision, 2026-11-30): more train documents, weighted toward notation.
# The 30 eval documents stay as they are, so later results stay comparable.
EXTEND_QUOTA = {"math": 45, "physics": 30, "stat": 15, "econ": 5, "q-fin": 5}
# Physics only from its notation-dense primary categories.
DENSE_PHYSICS = ("hep-th", "gr-qc", "quant-ph", "math-ph", "cond-mat.stat-mech", "nlin.")


def cmd_extend(args) -> None:
    """Add train-only documents from unused candidates, and write them as their own manifest too.

    Appends to config/corpus.jsonl (the only source of training documents) and writes the new
    documents alone to --batch-out, which is what the export runs on. Documents replaced out
    earlier are never brought back.
    """
    rows = [json.loads(ln) for ln in MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cands = [json.loads(ln) for ln in CANDIDATES.read_text(encoding="utf-8").splitlines() if ln.strip()]
    used = {r["id"] for r in rows}
    log = ROOT / "data/corpus/replacements.jsonl"
    if log.exists():
        used |= {json.loads(ln)["out"] for ln in log.read_text(encoding="utf-8").splitlines() if ln.strip()}
    pool = [c for c in cands if c["id"] not in used
            and (c["set"] != "physics" or c["categories"][0].startswith(DENSE_PHYSICS))]
    chosen = [{**c, "split": "train"} for c in select(pool, EXTEND_QUOTA, args.seed, 0.0)]
    fields = list(rows[0].keys())
    new = [{k: c.get(k) for k in fields} for c in chosen]
    MANIFEST.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                for r in sorted(rows + new, key=lambda r: (r["split"], r["set"], r["id"]))),
                        encoding="utf-8")
    args.batch_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                      for r in sorted(new, key=lambda r: (r["set"], r["id"]))), encoding="utf-8")
    print(f"{len(new)} train documents added -> {MANIFEST.relative_to(ROOT)} "
          f"(now {len(rows) + len(new)}); batch -> {args.batch_out.relative_to(ROOT)}", file=sys.stderr)
    for key in ("set", "license"):
        print(f"  by {key}: {dict(Counter(c[key] for c in new))}", file=sys.stderr)
    print(f"  by year: {dict(sorted(Counter(c['created'][:4] for c in new).items()))}", file=sys.stderr)


# -------------------------------------------------------------------------------------- download

def pdf_name(arxiv_id: str) -> str:
    return arxiv_id.replace("/", "_") + ".pdf"


def cmd_download(args) -> None:
    rows = [json.loads(ln) for ln in MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    log = ROOT / "data/corpus/downloads.jsonl"
    ok = failed = 0
    for row in rows:
        dest = PDF_DIR / pdf_name(row["id"])
        if dest.exists():
            ok += 1
            continue
        try:
            data = _get(PDF_URL.format(id=row["id"]))
        except Exception as e:
            print(f"{row['id']}: {e}", file=sys.stderr)
            failed += 1
            time.sleep(DELAY)
            continue
        time.sleep(DELAY)
        if not data.startswith(b"%PDF"):
            print(f"{row['id']}: not a PDF ({data[:40]!r})", file=sys.stderr)
            failed += 1
            continue
        dest.write_bytes(data)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": row["id"], "file": dest.name, "bytes": len(data),
                                "sha256": hashlib.sha256(data).hexdigest(),
                                "fetched": date.today().isoformat()}) + "\n")
        ok += 1
        print(f"{row['id']}: {len(data) // 1024} KiB", file=sys.stderr)
    print(f"have {ok} / {len(rows)}; failed {failed}", file=sys.stderr)


def cmd_replace(args) -> None:
    """Swap manifest documents that cannot be used (e.g. no PDF) for unused candidates.

    The replacement comes from the same OAI set, nearest creation year first, chosen with a seeded
    shuffle, and keeps the split. The swap is logged to data/corpus/replacements.jsonl.
    """
    rows = [json.loads(ln) for ln in MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cands = [json.loads(ln) for ln in CANDIDATES.read_text(encoding="utf-8").splitlines() if ln.strip()]
    log = ROOT / "data/corpus/replacements.jsonl"
    used = {r["id"] for r in rows}
    if log.exists():  # never bring back a document that was already replaced out
        used |= {json.loads(ln)["out"] for ln in log.read_text(encoding="utf-8").splitlines() if ln.strip()}
    rng = random.Random(args.seed)
    fields = list(rows[0].keys())
    for bad in args.ids:
        i = next(k for k, r in enumerate(rows) if r["id"] == bad)
        old = rows[i]
        pool = sorted((c for c in cands if c["set"] == old["set"] and c["id"] not in used),
                      key=lambda c: c["id"])
        rng.shuffle(pool)
        pool.sort(key=lambda c: abs(int(c["created"][:4]) - int(old["created"][:4])))
        new = {**{k: pool[0].get(k) for k in fields}, "split": old["split"]}
        rows[i] = new
        used.add(new["id"])
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"out": bad, "in": new["id"], "reason": args.reason,
                                "date": date.today().isoformat()}) + "\n")
        print(f"{bad} -> {new['id']} ({new['set']}, {new['created'][:4]}, {new['split']}): {new['title'][:70]}",
              file=sys.stderr)
    MANIFEST.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                for r in sorted(rows, key=lambda r: (r["split"], r["set"], r["id"]))),
                        encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("harvest")
    h.add_argument("--seed", type=int, default=2022)
    s = sub.add_parser("select")
    s.add_argument("--seed", type=int, default=2022)
    sub.add_parser("download")
    e = sub.add_parser("extend")
    e.add_argument("--seed", type=int, default=2026)
    e.add_argument("--batch-out", type=Path, default=ROOT / "config/corpus-ext1.jsonl")
    r = sub.add_parser("replace")
    r.add_argument("ids", nargs="+")
    r.add_argument("--reason", required=True)
    r.add_argument("--seed", type=int, default=2022)
    args = ap.parse_args()
    {"harvest": cmd_harvest, "select": cmd_select, "download": cmd_download,
     "replace": cmd_replace, "extend": cmd_extend}[args.cmd](args)


if __name__ == "__main__":
    main()
