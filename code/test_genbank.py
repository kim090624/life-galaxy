"""후속 가설 검정: GenBank에서 찾은 종을 학습에 더하면 재현율이 0%였던 강을 더 잘 맞히는가?

기존 5겹 분할을 그대로 두고, 각 겹에서 평가하는 과와 겹치지 않는 GenBank 종만 학습에 더한다.
평가는 원래의 RefSeq 종으로만 한다. 사용법: python test_genbank.py "<프로젝트 폴더>"
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from src.features import kmer_matrix  # noqa: E402

here = Path(__file__).parent / "결과"
data = root / "data/processed"
mask = np.load(data / "oof_mask.npy")
df = pd.read_parquet(data / "dataset.parquet", columns=["species", "family", "class_"])[mask].reset_index(drop=True)
X = np.load(data / "features_k4.npy")
X = X[mask] if len(X) == len(mask) else X
y, group = df.class_.to_numpy(), df.family.to_numpy()
before = np.array(json.load(open(data / "performance.json", encoding="utf-8"))["4"]["y_pred"])

new = pd.read_csv(here / "genbank_added.csv", encoding="utf-8-sig", keep_default_na=False)
seq = {}
for block in (here / "genbank_added.fasta").read_text(encoding="utf-8").split(">")[1:]:
    head, *lines = block.splitlines()
    seq[head.split()[0]] = "".join(lines).upper()
new = new[(new.family != "") & new.accession.isin(seq)]
Xn, yn, gn = kmer_matrix(pd.Series([seq[a] for a in new.accession]), 4), new["class"].to_numpy(), new.family.to_numpy()

same, after = np.empty(len(y), object), np.empty(len(y), object)
for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, group):
    keep = ~np.isin(gn, group[test])
    for out, extra in ((same, np.zeros(len(gn), bool)), (after, keep)):
        model = RandomForestClassifier(500, class_weight="balanced", random_state=42, n_jobs=6)
        model.fit(np.vstack([X[train], Xn[extra]]), np.r_[y[train], yn[extra]])
        out[test] = model.predict(X[test])
    print("fold", keep.sum(), flush=True)

result = dict(reproduced=float((same == before).mean()), added=len(new),
              f1=[f1_score(y, p.astype(str), average="macro", zero_division=0) for p in (same, after)],
              classes={c: dict(n=int((y == c).sum()), before=int((same[y == c] == c).sum()),
                               after=int((after[y == c] == c).sum())) for c in new["class"].unique()})
(here / "hypothesis.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False))
