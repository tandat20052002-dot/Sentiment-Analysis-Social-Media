"""Chạy bằng python -m streamlit run app.py"""
import streamlit as st
import pandas as pd
from model import doc, giai_thich, tach_tu
from preprocess import ROOT, LABELS
from quy_tac_vi import theo_quy_tac

st.set_page_config(page_title="Phân tích cảm xúc", page_icon="💬", layout="centered")
st.caption("CMP169   /   TRÍ TUỆ NHÂN TẠO")
st.title("Bài đăng thể hiện cảm xúc gì?")
options = ["Tiếng Anh · TweetEval", "Tiếng Việt · Quy tắc", "Tiếng Việt · NEU-ESC"]
mode = st.radio("Chọn cách phân tích", options, horizontal=True)
lang = "en" if mode == options[0] else "vi"
rules = mode == options[1]
model_file = ROOT / "models" / f"{lang}.json.gz"


@st.cache_data
def load_model(path, updated):
    return doc(path)


if rules:
    st.info("Bản minh họa dùng từ điển và quy tắc phủ định. Không dùng để chấm điểm mô hình học máy.")
elif not model_file.exists():
    if lang == "vi":
        st.info("Chưa huấn luyện NEU-ESC. Bạn có thể thử mục Tiếng Việt · Quy tắc ngay.")
        st.markdown("Nếu đã được cấp quyền, tải [ba tệp CSV của NEU-ESC]"
                    "(https://huggingface.co/datasets/hung20gg/NEU-ESC/tree/main) vào data/vi.")
    else:
        st.info("Chạy python download.py trước để lấy dữ liệu.")
    st.code(f"python eda.py {lang}\npython train.py {lang}")
    st.stop()
else:
    model = load_model(str(model_file), model_file.stat().st_mtime_ns)
    names = LABELS[lang]
    st.caption(f"Naive Bayes   /   {model['sizes']['train_dung']:,} bài huấn luyện   /   {len(names)} nhãn")
    if lang == "vi":
        st.caption("NEU-ESC dành cho bình luận giáo dục. Nhãn độc hại là một lớp riêng của bộ dữ liệu.")

samples = (["The movie is good.", "The movie is not good.", "The movie starts at 7 pm."]
           if lang == "en" else
           ["Bài giảng rất dễ hiểu.", "Bài giảng không dễ hiểu.", "Lớp học bắt đầu lúc 7 giờ."])
sample = st.selectbox("Thử một câu hoặc chọn tự nhập", ["Tự nhập"] + samples, key=mode)
text = st.text_area("Nội dung bài đăng", "" if sample == "Tự nhập" else sample,
                    key=mode + sample, max_chars=1000, height=110)
if st.button("Phân tích", type="primary"):
    if not text.strip():
        st.warning("Bạn hãy nhập một câu trước.")
    elif rules:
        label, terms = theo_quy_tac(text)
        st.subheader(label)
        if terms:
            st.write("Cụm từ tìm được")
            st.dataframe(pd.DataFrame(terms, columns=["Cụm từ", "Điểm"]), hide_index=True)
            st.caption("Tổng dương là tích cực, tổng âm là tiêu cực. Tổng bằng 0 thì chưa rõ.")
        else:
            st.write("Chưa nhận ra từ thể hiện cảm xúc trong từ điển nhỏ.")
    else:
        result = giai_thich(model, text)
        if result is None:
            st.warning("Không có từ nào trong từ vựng đã học. Thử câu khác hoặc kiểm tra ngôn ngữ.")
        else:
            first, second, impacts = result
            st.subheader("Dự đoán · " + names[first])
            st.write("Các từ sau xử lý")
            st.code("   ".join(tach_tu(text, model["ghep"])), language=None)
            detail = sorted(impacts.items(), key=lambda pair: -abs(pair[1]))[:6]
            st.write(f"Vì sao mô hình nghiêng về lớp {names[first].lower()}?")
            st.caption(f"Điểm dương ủng hộ {names[first].lower()}, điểm âm ủng hộ "
                       f"{names[second].lower()} (lớp thứ hai). Đây là chênh lệch điểm log của từng từ.")
            st.dataframe(pd.DataFrame([(w, round(d, 3)) for w, d in detail],
                                      columns=["Từ đã học", "Chênh lệch"]), hide_index=True)
            if model["deu"] is False:
                st.caption("Điểm tổng còn phụ thuộc vào tỷ lệ các lớp trong tập Train.")
            st.caption("Kết quả chỉ để tham khảo. Câu mỉa mai hoặc thiếu ngữ cảnh có thể bị hiểu sai.")

if not rules:
    path = ROOT / "results" / lang
    if not (path / "lua_chon.json").exists():
        path = ROOT / "minh_chung" / lang
    if (path / "ma_tran.png").exists():
        with st.expander("Xem ma trận nhầm lẫn trên Test"):
            st.image(str(path / "ma_tran.png"))
            st.write("Đọc từng hàng theo nhãn gốc. Các ô trên đường chéo là số dự đoán đúng.")
