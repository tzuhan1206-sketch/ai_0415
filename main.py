from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


MODEL_FILES = {
    "KNN": "KNN_model.joblib",
    "羅吉斯迴歸": "LogisticRegression_model.joblib",
    "高斯貝葉斯": "GaussianNB_model.joblib",
    "XGBoost": "XGBoost_model.joblib",
}

CLASS_NAMES = {
    0: "Iris-setosa",
    1: "Iris-versicolor",
    2: "Iris-virginica",
}


@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


@st.cache_resource
def load_scaler():
    candidates = [Path("scaler_iris.joblib"), Path("scaler.joblib")]
    for path in candidates:
        if path.exists():
            return joblib.load(path), str(path)
    raise FileNotFoundError("找不到 scaler_iris.joblib 或 scaler.joblib")


def main():
    st.set_page_config(page_title="Iris 分類模型預測", page_icon="🌸", layout="centered")

    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(120deg, #f7fbff 0%, #dff2e4 100%);
        }
        .hero {
            border-radius: 18px;
            padding: 1rem 1.2rem;
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid #d5e6d8;
            box-shadow: 0 10px 24px rgba(26, 74, 45, 0.08);
            margin-bottom: 1rem;
        }
        .result-box {
            border-radius: 14px;
            padding: 0.8rem 1rem;
            background: #f3fff4;
            border: 1px solid #9fd6a7;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='hero'><h2>Iris 分類模型預測</h2><p>選擇模型，設定 4 個 iris 特徵後按下預測。</p></div>",
        unsafe_allow_html=True,
    )

    selected_model = st.selectbox("選擇分類模型", list(MODEL_FILES.keys()))
    model_path = MODEL_FILES[selected_model]

    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.slider("花萼長度 (cm)", min_value=4.0, max_value=8.0, value=5.8, step=0.1)
        sepal_width = st.slider("花萼寬度 (cm)", min_value=2.0, max_value=4.5, value=3.0, step=0.1)
    with col2:
        petal_length = st.slider("花瓣長度 (cm)", min_value=1.0, max_value=7.0, value=3.8, step=0.1)
        petal_width = st.slider("花瓣寬度 (cm)", min_value=0.1, max_value=2.8, value=1.2, step=0.1)

    raw_input = np.array([[sepal_length, sepal_width, petal_length, petal_width]], dtype=float)

    if st.button("開始預測", use_container_width=True):
        try:
            scaler, scaler_name = load_scaler()
            model = load_model(model_path)
            scaled_input = scaler.transform(raw_input)
            prediction = int(model.predict(scaled_input)[0])
            species = CLASS_NAMES.get(prediction, f"類別 {prediction}")

            st.markdown(
                f"<div class='result-box'><b>預測結果：</b> {species}</div>",
                unsafe_allow_html=True,
            )
            st.caption(f"使用模型：{selected_model} | 標準化檔案：{scaler_name}")

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(scaled_input)[0]
                st.write("各類別機率：")
                proba_df = pd.DataFrame(
                    {
                        "類別": ["Iris-setosa", "Iris-versicolor", "Iris-virginica"],
                        "機率": [float(proba[0]), float(proba[1]), float(proba[2])],
                    }
                )
                st.bar_chart(proba_df, x="類別", y="機率")
        except Exception as exc:
            st.error(f"預測失敗：{exc}")


if __name__ == "__main__":
    main()
