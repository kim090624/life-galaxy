"""NCBI E-utilities로 종별 미토콘드리아 유전체 기록을 조회하고, RefSeq가 없는 종은 GenBank에서 찾는다.

1단계  분석에 쓴 모든 종의 RefSeq(NC_) 기록을 조회해 출처와 완전성을 확인한다.
2단계  재현율이 0%였던 6개 강에서, RefSeq 기록이 없는 종의 완전한 GenBank 유전체를 찾는다.

사용법: python fetch_ncbi.py "<프로젝트 폴더>"      결과는 '결과' 폴더에 저장된다.
"""
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

API = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
OUT = Path(__file__).parent / "결과"
CLASSES = ["Pycnogonida", "Chilopoda", "Copepoda", "Branchiopoda", "Enoplea", "Gymnolaemata"]
UNNAMED = re.compile(r"\b(sp|cf|aff|nr)\.|\bx\b|environmental|unclassified", re.I)


def call(tool, **params):
    """E-utilities를 호출한다. NCBI 권고에 따라 초당 3회를 넘기지 않는다."""
    data = urllib.parse.urlencode(params).encode()
    for attempt in range(4):
        time.sleep(0.36 + attempt * 2)
        try:
            with urllib.request.urlopen(API + tool + ".fcgi", data, timeout=60) as r:
                return r.read().decode("utf-8")
        except OSError as error:
            print("  다시 시도:", error)
    raise RuntimeError(tool + " 호출 실패")


def summaries(ids):
    """기록 번호 목록의 요약 정보를 300건씩 나누어 받는다."""
    rows = []
    for i in range(0, len(ids), 300):
        text = call("esummary", db="nuccore", id=",".join(ids[i:i + 300]), retmode="json")
        result = json.loads(text, strict=False)["result"]
        rows += [result[uid] for uid in result["uids"]]
    return rows


def search(term):
    """검색식에 맞는 모든 기록의 요약 정보를 받는다."""
    text = call("esearch", db="nuccore", term=term, retmax=5000, retmode="json")
    return summaries(json.loads(text)["esearchresult"]["idlist"])


def is_complete(record):
    return record.get("genome") == "mitochondrion" and record.get("completeness") == "complete"


def find_genbank(name, known):
    """RefSeq 기록이 없는 종의 완전한 GenBank 유전체를 종마다 하나씩 고른다."""
    base = f"{name}[Organism] AND mitochondrion[filter] AND 10000:25000[SLEN]"
    known = known | {r["organism"] for r in search(base + " AND refseq[filter]")}
    found = search(base + " NOT refseq[filter]")
    picked = {}
    for r in sorted(found, key=lambda r: r["accessionversion"]):
        if is_complete(r) and r["organism"] not in known and not UNNAMED.search(r["organism"]):
            picked.setdefault(r["organism"], r)
    return found, picked


def families(taxids):
    """분류 번호를 과(科) 이름으로 바꾼다."""
    out = {}
    for i in range(0, len(taxids), 150):
        root = ET.fromstring(call("efetch", db="taxonomy", id=",".join(taxids[i:i + 150]), retmode="xml"))
        for taxon in root.findall("Taxon"):
            for level in taxon.findall("LineageEx/Taxon"):
                if level.findtext("Rank") == "family":
                    out[taxon.findtext("TaxId")] = level.findtext("ScientificName")
    return out


def main():
    data = pd.read_parquet(Path(sys.argv[1]) / "data/processed/dataset.parquet",
                           columns=["accession", "species", "family", "class_"])
    OUT.mkdir(exist_ok=True)

    print(f"[1단계] RefSeq 기록 {len(data):,}건 조회")
    records = {r["accessionversion"]: r for r in summaries(list(data.accession))}
    with open(OUT / "refseq_records.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["species", "class", "accession", "length", "completeness", "source_accession", "update"])
        for a, s, c in zip(data.accession, data.species, data.class_):
            r = records.get(a, {})
            w.writerow([s, c, a, r.get("slen"), r.get("completeness"), r.get("assemblyacc"), r.get("updatedate")])
    complete = sum(is_complete(r) for r in records.values())
    print(f"  조회 성공 {len(records):,}건, 완전한 유전체 {complete:,}건")

    print("[2단계] RefSeq가 없는 종의 GenBank 유전체 검토")
    stats, rows = {}, []
    for name in CLASSES:
        found, picked = find_genbank(name, set(data.species))
        family = families([str(r["taxid"]) for r in picked.values()])
        old = set(data.family[data.class_ == name])
        new = {family.get(str(r["taxid"]), "") for r in picked.values()} - old - {""}
        stats[name] = dict(reviewed=len(found), species=len(picked), families_before=len(old), new_families=sorted(new))
        rows += [[name, family.get(str(r["taxid"]), ""), r["organism"], r["accessionversion"], r["slen"]] for r in picked.values()]
        print(f"  {name:<13} 검토 {len(found):>3}건  새로 찾은 종 {len(picked):>3}  새로운 과 {len(new)}")
    with open(OUT / "genbank_added.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["class", "family", "species", "accession", "length"], *rows])

    ids = [r[3] for r in rows]
    with open(OUT / "genbank_added.fasta", "w", encoding="utf-8") as f:
        for i in range(0, len(ids), 50):
            f.write(call("efetch", db="nuccore", id=",".join(ids[i:i + 50]), rettype="fasta", retmode="text"))
    summary = dict(date=time.strftime("%Y-%m-%d"), refseq=len(data), found=len(records), complete=complete,
                   added=len(rows), classes=stats)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[완료] GenBank에서 {len(rows)}종의 완전한 유전체를 추가로 확보")


if __name__ == "__main__":
    main()
