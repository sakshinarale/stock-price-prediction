"""Web application. Run with:  streamlit run app.py"""
import hashlib
import io

import matplotlib.pyplot as plt
import streamlit as st

import charts
from model import load_data, run_prediction

st.set_page_config(page_title="Stock Price Prediction", page_icon="📈", layout="wide")

st.markdown("""
<style>
[data-testid="stSidebar"] { background: #0b2f6b; }
[data-testid="stSidebar"] * { color: #ffffff; }
.banner { background: linear-gradient(90deg,#08275c,#1565e8); color:#fff;
          padding: 18px; border-radius: 12px; text-align: center; margin-bottom: 14px; }
.banner h1 { color:#fff; margin:0; padding:0; }
.banner p { margin:6px 0 0; }
.next { background:#e6f6ea; border:1px solid #9fd8ad; color:#14692b; border-radius:10px;
        padding:16px; text-align:center; font-size:1.35rem; font-weight:700; }
[data-testid="stMetric"] { border:1px solid #dbe3f0; border-radius:10px; padding:12px; }

/* Sidebar menu buttons */
[data-testid="stSidebar"] [data-testid="stRadio"],
[data-testid="stSidebar"] div[role="radiogroup"] { width: 100%; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 18px; margin-top: 10px; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
    width: 100%; margin: 0; padding: 14px 16px; border-radius: 10px;
    background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.18);
    cursor: pointer; transition: all 0.2s; }
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255,255,255,0.20); transform: translateX(4px); }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #1565e8; border-color: #6ea8ff; box-shadow: 0 4px 12px rgba(0,0,0,0.3); }
[data-testid="stSidebar"] div[role="radiogroup"] label p { font-size: 17px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("## 📈 Stock Price Prediction\nUsing Linear Regression")
page = st.sidebar.radio("Menu", ["Home", "Upload Dataset", "View Data", "Train Model",
                                 "Predict Prices", "Download Results"])
st.sidebar.markdown("---\n*Predict • Analyze • Grow*")

st.markdown('<div class="banner"><h1>Stock Price Prediction</h1>'
            '<p>Upload a stock dataset and predict the next closing price using Linear Regression</p></div>',
            unsafe_allow_html=True)

state = st.session_state


def upload_section():
    left, middle = st.columns([1, 2])
    company = left.selectbox("Select Company:", ["TCS", "Infosys", "Reliance", "Other"])
    if company == "Other":
        company = left.text_input("Company name:", "My Company")
    uploaded = middle.file_uploader("Upload Dataset (CSV):", type="csv")

    if uploaded is not None:
        content = uploaded.getvalue()
        key = (company, hashlib.md5(content).hexdigest())
        if state.get("key") != key:
            # New file or company: forget the old data and the old model
            for name in ["data", "report", "output", "key"]:
                state.pop(name, None)
            try:
                state["data"], state["report"] = load_data(io.BytesIO(content))
                state["key"], state["company"], state["file"] = key, company, uploaded.name
            except Exception as error:
                st.error(f"Could not read this file. {error}")

    if "data" in state:
        st.caption(f"Loaded **{state['file']}** as **{state['company']}** "
                   f"({state['report']['rows_used']} rows)")


def train():
    # A fresh model is trained for every company's data
    state["output"] = run_prediction(state["data"])


def need(name, message):
    if name not in state:
        st.info(message)
        return False
    return True


def show_metrics():
    m = state["output"]["metrics"]
    for column, (label, value) in zip(st.columns(4), [
            ("R² Score", m["R2"]), ("MAE", m["MAE"]), ("MSE", m["MSE"]), ("RMSE", m["RMSE"])]):
        column.metric(label, f"{value:,.2f}")
    out = state["output"]
    st.caption(f"Tested on the newest {out['test_rows']} days. For comparison, simply guessing "
               f"'tomorrow = today' gives MAE {out['baseline_mae']:,.2f}.")


def show_graphs():
    left, right = st.columns(2)
    for column, chart in [(left, charts.trend_chart), (right, charts.scatter_chart)]:
        figure = chart(state["output"]["results"])
        column.pyplot(figure)
        plt.close(figure)


def show_next_price():
    out = state["output"]
    st.markdown(f'<div class="next">✅ Next Trading Day Predicted Price: ₹ {out["next_price"]:,.2f}</div>',
                unsafe_allow_html=True)
    st.caption(f"Last close in the file: ₹ {out['last_close']:,.2f} on {out['last_date']:%d %b %Y}. "
               "Educational estimate only, not investment advice.")


if page in ("Home", "Upload Dataset"):
    upload_section()

if page == "Home":
    if st.button("▶ Run Prediction", type="primary", disabled="data" not in state):
        train()
    if need("output", "Upload a CSV file and click Run Prediction."):
        show_metrics()
        show_graphs()
        show_next_price()

elif page == "Upload Dataset":
    if need("data", "Required columns: Date, Open, High, Low, Close, Volume."):
        st.dataframe(state["data"].head())

elif page == "View Data":
    if need("data", "Upload a dataset first (Home or Upload Dataset)."):
        data, report = state["data"], state["report"]
        st.subheader(f"{state['company']} data")
        st.write(f"Rows read: {report['rows_read']} | Incomplete or invalid removed: "
                 f"{report['incomplete_removed']} | Duplicate dates removed: "
                 f"{report['duplicates_removed']} | Rows used: {report['rows_used']}")
        st.dataframe(data)
        st.subheader("Summary statistics")
        st.dataframe(data.describe())
        for chart in (charts.price_history_chart, charts.volume_chart):
            figure = chart(data)
            st.pyplot(figure)
            plt.close(figure)

elif page == "Train Model":
    if need("data", "Upload a dataset first."):
        st.write("The oldest 80% of days train the model; the newest 20% test it.")
        if st.button("Train Model", type="primary"):
            train()
        if "output" in state:
            st.success(f"Trained on {state['output']['train_rows']} days.")
            show_metrics()

elif page == "Predict Prices":
    if need("output", "Train the model first."):
        show_next_price()
        show_graphs()
        st.dataframe(state["output"]["results"])

elif page == "Download Results":
    if need("output", "Train the model first."):
        st.download_button("⬇ Download Prediction CSV",
                           state["output"]["results"].to_csv(index=False),
                           file_name=f"{state['company']}_predictions.csv", mime="text/csv")
