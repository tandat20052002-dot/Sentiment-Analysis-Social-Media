"""Thí nghiệm đối chứng chỉ trên Validation, không thay đổi mô hình demo."""
from model import hoc, du_doan, tach_tu
from preprocess import prepare, ROOT
import pandas as pd


def so_sanh():
    tr, v, _ = prepare("en")
    mask = v.text.map(lambda t: any(w.startswith("neg_") for w in tach_tu(t, True)))
    a = hoc(tr.text, tr.y, 3, ghep=False, deu=True)
    b = hoc(tr.text, tr.y, 3, ghep=True, deu=True)
    dung_a = v.y == du_doan(a, v.text)
    dung_b = v.y == du_doan(b, v.text)
    rows = []
    for name, selected in [("Có ghép", mask), ("Không ghép", ~mask)]:
        rows.append({"Nhóm câu": name, "Số câu": selected.sum(),
                     "Đúng khi tắt": (selected & dung_a).sum(),
                     "Đúng khi bật": (selected & dung_b).sum(),
                     "Sai thành đúng": (selected & ~dung_a & dung_b).sum(),
                     "Đúng thành sai": (selected & dung_a & ~dung_b).sum()})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    out = ROOT / "results" / "en"
    out.mkdir(exist_ok=True, parents=True)
    df.to_csv(out / "phu_dinh.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    so_sanh()
