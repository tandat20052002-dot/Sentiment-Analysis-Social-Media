"""Bài tập đầu tiên. Không cần tải TweetEval, không cần đọc nhãn Test."""
from preprocess import LABELS, ROOT
from model import doc,tinh_diem, tach_tu

def thu_cau(text)
model = doc(ROOT / "models" / "en.json.gz"
print("\nCâu gốc:",text)
print("Tắt ghép:", tach_tu(text, False))
print("Bật ghép:", tach_tu(text, True))
scores, known = tinh_diem(model,text)
if not known:
  print("Chưa nhận ra từ nào đã học.")
  return
for label, score in zip(LABELS["en], scores):
  print(f"{label:12} {score:.3f}")
print("Nhãn có điểm lớn nhất:", LABELS["en"][scores.index(max(scores))])

if__name__== "__main__":
  thu_cau("The movie is good.")
  thu_cau("The movie is not good")                        
