"""Kiểm thử logic bằng ví dụ tối giản. Không thêm mẫu minh họa vào dữ liệu thật."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from math import exp
from model import tach_tu, hoc, du_doan, giai_thich
from quy_tac_vi import theo_quy_tac
from preprocess import clean, read_split


class TestModel(unittest.TestCase):
    def test_punctuation(self):
        self.assertEqual(tach_tu("Not good!", True), ["not", "neg_good"])
        self.assertEqual(tach_tu("Not. Good!", True), ["not", "good"])
        self.assertEqual(tach_tu("I don't like it", True), ["i", "do", "not", "neg_like", "it"])
        self.assertEqual(tach_tu("không tốt", True), ["không", "neg_tốt"])
        self.assertNotIn("linh", clean("@linh hello http://example.com"))

    def test_math(self):
        m = hoc(["a a a", "b b b"], [0, 1], 2)
        self.assertAlmostEqual(exp(m["weights"]["a"][0]), 4/5)
        self.assertAlmostEqual(exp(m["weights"]["a"][1]), 1/5)
        self.assertEqual(du_doan(m, ["a", "b"]), [0, 1])
        self.assertIsNone(giai_thich(m, "xyz"))
        self.assertGreater(giai_thich(m, "a")[2]["a"], 0)

    def test_vietnamese(self):
        self.assertEqual(theo_quy_tac("Bài giảng dễ hiểu")[0], "Tích cực")
        self.assertEqual(theo_quy_tac("Bài giảng không dễ hiểu")[0], "Tiêu cực")
        self.assertEqual(theo_quy_tac("Lớp học lúc 7 giờ")[0], "Chưa rõ")

    def test_dinh_dang_csv(self):
        # Dữ liệu giả lập rất nhỏ chỉ dùng kiểm tra cách đọc cột và mã nhãn.
        with TemporaryDirectory() as temp, patch("preprocess.ROOT", Path(temp)):
            folder = Path(temp) / "data" / "vi"
            folder.mkdir(parents=True)
            p = folder / "test_set.csv"
            p.write_text("Text,Sentiment,Classification\na,0,8\nb,1,2\nc,2,0\nd,3,4\n",
                         encoding="utf-8-sig")
            df = read_split("vi", "test")
            self.assertEqual(df.y.tolist(), [0, 1, 2, 3])
            self.assertNotIn("classification", df)
            self.assertNotIn("y", read_split("vi", "test", labels=False))


if __name__ == "__main__":
    unittest.main()
