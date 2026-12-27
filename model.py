"""Naive Bayes đa thức viết bằng Python. Toàn bộ tham số học từ Train."""
from collections import Counter
import gzip
import json
from math import log
import re
from preprocess import clean

PHU_DINH = {"no", "not", "never", "cannot", "không", "chẳng", "chưa", "chả", "ko", "khum"}


def tach_tu(text, ghep=False):
    # Giữ từ phủ định và thay từ sau bằng cụm ghép. Không gán nhãn bằng tay.
    text = clean(text).replace("’", "'")
    text = re.sub(r"n['’]t\b", " not", text)
    parts = re.findall(r"[^\W_]+|[.!?,;:]", text)
    tokens = []
    phu_dinh = False
    for word in parts:
        if word in ".,;:!?" or word in {"usertoken", "urltoken"}:
            phu_dinh = False
            continue
        if ghep and phu_dinh:
            tokens.append("neg_" + word)
        else:
            tokens.append(word)
        phu_dinh = word in PHU_DINH
    return tokens


def hoc(texts, ys, so_lop, ghep=False, deu=False, alpha=1.0):
    """Đếm số bài và tần suất từ theo lớp, sau đó tính log xác suất."""
    so_bai = Counter(ys)
    dem = [Counter() for _ in range(so_lop)]
    for text, y in zip(texts, ys, strict=True):
        dem[y].update(tach_tu(text, ghep))

    # Giảm ảnh hưởng của từ hiếm. Chỉ lập từ điển từ dữ liệu huấn luyện.
    tong = Counter()
    for counts in dem:
        tong.update(counts)
    vocab = [w for w, n in tong.items() if n >= 3]
    if not vocab or len(so_bai) != so_lop or alpha <= 0:
        raise ValueError("Kiểm tra lại số lớp, số lần xuất hiện của từ và alpha.")
    prior = []
    weights = {}
    for c in range(so_lop):
        p = 1 / so_lop if deu else so_bai[c] / len(ys)
        prior.append(log(p))
        n = sum(dem[c][w] for w in vocab)
        for w in vocab:
            # Làm trơn để từ chưa gặp trong lớp c không có xác suất bằng 0.
            p_word = (dem[c][w] + alpha) / (n + alpha * len(vocab))
            weights.setdefault(w, []).append(log(p_word))
    return {"prior": prior, "weights": weights, "ghep": ghep, "deu": deu, "alpha": alpha}


def tinh_diem(model, text):
    """Điểm lớp = log xác suất ban đầu + tổng log xác suất của các từ đã biết."""
    scores = model["prior"].copy()
    counts = Counter(tach_tu(text, model["ghep"]))
    known = {}
    for word, freq in counts.items():
        if word not in model["weights"]:
            continue
        known[word] = freq
        for c in range(len(scores)):
            scores[c] += freq * model["weights"][word][c]
    return scores, known


def du_doan(model, texts):
    result = []
    for text in texts:
        scores, _ = tinh_diem(model, text)
        result.append(max(range(len(scores)), key=lambda c: scores[c]))
    return result


def giai_thich(model, text):
    scores, known = tinh_diem(model, text)
    if not known:
        return None
    first, second = sorted(range(len(scores)), key=lambda c: scores[c], reverse=True)[:2]
    # Số dương ủng hộ lớp đứng đầu, số âm ủng hộ lớp đứng thứ hai.
    impacts = {}
    for w, n in known.items():
        weights = model["weights"][w]
        impacts[w] = n * (weights[first] - weights[second])
    return first, second, impacts


def luu(model, file):
    with gzip.open(file, "wt", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False)


def doc(file):
    with gzip.open(file, "rt", encoding="utf-8") as f:
        return json.load(f)
