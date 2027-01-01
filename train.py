"""So sánh trên Validation và lưu mô hình thắng. Không dùng nhãn Test."""
import argparse
import json
from time import perf_counter
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from preprocess import LABELS, ROOT, prepare
from model import hoc, du_doan, luu

# Mỗi lần đổi một yếu tố để dễ giải thích khi vấn đáp.
# Tên, ghép sau từ phủ định, xác suất ban đầu đều, hệ số làm trơn
CAU_HINH = [
    ("NB gốc", False, False, 1.0),
    ("NB đều", False, True, 1.0),
    ("NB ghép", True, False, 1.0),
    ("NB ghép đều", True, True, 1.0),
    ("NB ghép đều 0,3", True, True, 0.3),
]


def do_luong(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"Accuracy": accuracy_score(y, pred), "Precision": p, "Recall": r, "F1": f}


def train_model(lang):
    if (ROOT / "results" / lang / "test.json").exists():
        print("Lần chạy này đã chốt Test. Giữ nguyên mô hình và bảng điểm đi kèm.")
        return
    tr, val, audit = prepare(lang)
    out = ROOT / "results" / lang
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    # TweetEval dùng Macro Recall, NEU-ESC dùng Macro F1 trong thí nghiệm này.
    metric = "Recall" if lang == "en" else "F1"
    major = int(tr.y.mode()[0])
    base = do_luong(val.y, [major] * len(val))
    rows = [{"Tên": "Lớp đa số", "Train F1": do_luong(tr.y, [major]*len(tr))["F1"],
             **base, "Giây học": 0.0, "Số từ": 0}]
    best_score = -1
    for name, ghep, deu, alpha in CAU_HINH:
        t0 = perf_counter()
        model = hoc(tr.text, tr.y, len(LABELS[lang]), ghep, deu, alpha)
        sec = perf_counter() - t0
        train_scores = do_luong(tr.y, du_doan(model, tr.text))
        val_scores = do_luong(val.y, du_doan(model, val.text))
        rows.append({"Tên": name, "Train F1": train_scores["F1"], **val_scores,
                     "Giây học": sec, "Số từ": len(model["weights"])})
        print(f"{name} | {metric} macro trên Validation = {val_scores[metric]:.4f}", flush=True)
        if val_scores[metric] > best_score:
            best_score = val_scores[metric]
            best = model
            best.update(name=name, lang=lang, major=major, sizes=audit)

    pd.DataFrame(rows).to_csv(out / "validation.csv", index=False, encoding="utf-8-sig", float_format="%.7f")
    info = {k: v for k, v in best.items() if k != "weights"}
    (out / "lua_chon.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    luu(best, ROOT / "models" / f"{lang}.json.gz")
    print(f"Đã chọn {best['name']}. Xem {out / 'validation.csv'}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lang", choices=LABELS, nargs="?", default="en")
    train_model(parser.parse_args().lang)
