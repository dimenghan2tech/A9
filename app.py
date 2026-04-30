import random
from typing import Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from transformers import pipeline
except Exception:
    pipeline = None


st.set_page_config(
    page_title="细粒度情感分析与舆情监测平台",
    page_icon="📊",
    layout="wide",
)


MODEL_NAME = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
LABEL_MAP = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
    "pos": "Positive",
    "neg": "Negative",
    "neu": "Neutral",
    "5 stars": "Positive",
    "4 stars": "Positive",
    "3 stars": "Neutral",
    "2 stars": "Negative",
    "1 star": "Negative",
}
DISPLAY_MAP = {
    "Positive": ("积极", "#16a34a"),
    "Negative": ("消极", "#dc2626"),
    "Neutral": ("中性", "#d97706"),
}
SAMPLE_COMMENTS = [
    "这款耳机的降噪效果很惊艳，坐地铁也很安静。",
    "物流速度挺快，包装也完整，整体体验不错。",
    "外观设计时尚，但续航表现一般。",
    "用了两天就开始发热，真的有点失望。",
    "屏幕显示很细腻，打游戏特别流畅。",
    "拍照效果中规中矩，没有宣传里那么强。",
    "客服回复很耐心，问题很快就解决了。",
    "手机玩游戏半小时就没电了。",
    "在太阳底下根本看不清屏幕上的字。",
    "音质还可以，价格也比较合理。",
    "开机速度非常慢，每次都要等很久。",
    "系统操作顺手，日常办公完全够用。",
]
POSITIVE_HINTS = ["好", "棒", "满意", "喜欢", "流畅", "惊艳", "值得", "舒服", "细腻", "安静", "时尚", "耐心"]
NEGATIVE_HINTS = ["差", "垃圾", "失望", "发热", "没电", "看不清", "卡", "慢", "问题", "糟糕", "模糊", "崩溃"]


def inject_style() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg-main: #f6fbff;
            --bg-soft: #ffffff;
            --bg-accent: #eaf4ff;
            --text-main: #0f172a;
            --text-soft: #475569;
            --border: #d7e6f5;
            --shadow: 0 18px 40px rgba(30, 41, 59, 0.08);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(56, 189, 248, 0.22), transparent 28%),
                radial-gradient(circle at top right, rgba(251, 191, 36, 0.18), transparent 25%),
                linear-gradient(180deg, #f9fcff 0%, #eef7ff 45%, #f8fbff 100%);
            color: var(--text-main);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        h1, h2, h3, p, label, div, span {
            color: var(--text-main);
        }

        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(255,255,255,0.98), rgba(239,248,255,0.96));
            border: 1px solid var(--border);
            padding: 14px;
            border-radius: 18px;
            box-shadow: var(--shadow);
        }

        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"],
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: var(--text-main) !important;
        }

        .glass-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.96), rgba(241,248,255,0.92));
            border: 1px solid var(--border);
            border-radius: 22px;
            padding: 20px 22px;
            box-shadow: var(--shadow);
            margin-bottom: 16px;
        }

        .tag-pill {
            display: inline-block;
            padding: 5px 12px;
            border-radius: 999px;
            background: #dbeafe;
            color: #1d4ed8;
            font-size: 14px;
            font-weight: 600;
            margin-bottom: 10px;
        }

        .small-note {
            color: var(--text-soft) !important;
            font-size: 14px;
            line-height: 1.75;
        }

        .stTextArea textarea {
            background: #ffffff !important;
            color: #0f172a !important;
            border-radius: 16px !important;
            border: 1px solid var(--border) !important;
        }

        .stButton > button {
            border-radius: 14px;
            border: 1px solid #bfdbfe;
            background: linear-gradient(90deg, #2563eb, #0ea5e9);
            color: #f8fafc;
            font-weight: 600;
        }

        .stButton > button:hover {
            border-color: #93c5fd;
            color: #ffffff;
        }

        .stAlert {
            border-radius: 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="正在加载 Hugging Face 情感模型...")
def load_sentiment_pipeline():
    if pipeline is None:
        return None
    try:
        return pipeline("sentiment-analysis", model=MODEL_NAME)
    except Exception:
        return None


def normalize_label(raw_label: str) -> str:
    label = raw_label.strip().lower()
    if label in LABEL_MAP:
        return LABEL_MAP[label]
    if "pos" in label or "star 4" in label or "star 5" in label:
        return "Positive"
    if "neg" in label or "star 1" in label or "star 2" in label:
        return "Negative"
    return "Neutral"


def fallback_sentiment(text: str) -> Dict[str, float]:
    text = text.strip()
    pos_hits = sum(word in text for word in POSITIVE_HINTS)
    neg_hits = sum(word in text for word in NEGATIVE_HINTS)

    if pos_hits > neg_hits:
        score = min(0.62 + 0.08 * pos_hits, 0.95)
        return {"label": "Positive", "score": round(score, 4), "source": "fallback"}
    if neg_hits > pos_hits:
        score = min(0.62 + 0.08 * neg_hits, 0.95)
        return {"label": "Negative", "score": round(score, 4), "source": "fallback"}
    return {"label": "Neutral", "score": 0.55, "source": "fallback"}


def analyze_sentiment(text: str) -> Dict[str, float]:
    text = text.strip()
    if not text:
        return {"label": "Neutral", "score": 0.0, "source": "empty"}

    sentiment_pipe = load_sentiment_pipeline()
    if sentiment_pipe is not None:
        try:
            result = sentiment_pipe(text[:512])[0]
            return {
                "label": normalize_label(result["label"]),
                "score": float(result["score"]),
                "source": "huggingface",
            }
        except Exception:
            pass

    return fallback_sentiment(text)


def build_gauge(score: float, label: str) -> go.Figure:
    zh_label, color = DISPLAY_MAP[label]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(score * 100, 1),
            number={"suffix": "%", "font": {"size": 34, "color": "#0f172a"}},
            title={"text": f"{zh_label}置信度", "font": {"size": 20, "color": "#1e3a8a"}},
            gauge={
                "shape": "angular",
                "axis": {"range": [0, 100], "tickcolor": "#64748b", "tickwidth": 1},
                "bar": {"color": color, "thickness": 0.5},
                "bgcolor": "#eef6ff",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 33], "color": "rgba(220, 38, 38, 0.14)"},
                    {"range": [33, 66], "color": "rgba(217, 119, 6, 0.14)"},
                    {"range": [66, 100], "color": "rgba(22, 163, 74, 0.14)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#0f172a"},
        margin={"l": 20, "r": 20, "t": 80, "b": 20},
        height=320,
    )
    return fig


def build_pie(counts: Dict[str, int]) -> go.Figure:
    labels = ["Positive", "Neutral", "Negative"]
    values = [counts.get(label, 0) for label in labels]
    colors = ["#16a34a", "#d97706", "#dc2626"]
    fig = px.pie(
        names=labels,
        values=values,
        hole=0.48,
        color=labels,
        color_discrete_map=dict(zip(labels, colors)),
    )
    fig.update_traces(
        textinfo="label+percent",
        textfont={"size": 16, "color": "#0f172a"},
        marker={"line": {"color": "#ffffff", "width": 3}},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="情感类别",
        font={"color": "#0f172a"},
        margin={"l": 20, "r": 20, "t": 30, "b": 10},
        height=420,
    )
    return fig


def generate_test_data() -> List[str]:
    size = random.randint(10, 12)
    return random.sample(SAMPLE_COMMENTS, size)


def render_result_card(result: Dict[str, float], prefix: str = "") -> None:
    label = result["label"]
    zh_label, color = DISPLAY_MAP[label]
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="tag-pill">{prefix}模型输出</div>
            <h3 style="margin: 0; color: {color};">{zh_label} / {label}</h3>
            <p class="small-note" style="margin-top: 10px;">
                置信度：<strong>{result["score"]:.2%}</strong>
                &nbsp;&nbsp;推理来源：<strong>{result["source"]}</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


inject_style()

st.markdown(
    """
    <div class="glass-card">
        <div class="tag-pill">NLP Sentiment Analysis Lab</div>
        <h1 style="margin-bottom: 8px;">细粒度情感分析与舆情监测 Web 平台</h1>
        <p class="small-note">
            基于 Streamlit + Hugging Face + Plotly，覆盖单文本情感分类、显式与隐式表达对比，以及批量舆情分析仪表盘。
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    ["模块 1｜基础情感分类", "模块 2｜显式 vs 隐式情感", "模块 3｜舆情挖掘仪表盘"]
)

with tab1:
    st.markdown(
        """
        <div class="glass-card">
            <h3>单文本情感极性分析</h3>
            <p class="small-note">
                输入一段中文商品评论，系统会输出情感标签以及对应置信度。置信度越高，说明模型越确信当前判断。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    text_1 = st.text_area(
        "请输入中文商品评论",
        value="这款手机外观漂亮、运行流畅，拍照也很清晰，我很满意。",
        height=140,
    )
    if st.button("分析这条评论", key="single_analysis", use_container_width=True):
        result = analyze_sentiment(text_1)
        col1, col2 = st.columns([1, 1.2])
        with col1:
            render_result_card(result)
        with col2:
            st.plotly_chart(
                build_gauge(result["score"], result["label"]),
                key="single_gauge_chart",
                use_container_width=True,
            )

    st.info("观察建议：分别输入明显好评与差评，比较标签变化与仪表盘刻度变化，理解“分类结果 + 置信度”在真实工程中的意义。")

with tab2:
    st.markdown(
        """
        <div class="glass-card">
            <h3>显式情感与隐式情感</h3>
            <p class="small-note">
                显式情感：带有明显褒贬词，如“太棒了”“太差了”。<br>
                隐式情感：不直接出现情感词，但通过客观事实间接体现态度，如“手机玩游戏半小时就没电了”。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        explicit_text = st.text_area(
            "显式情感评价",
            value="这屏幕画质太垃圾了，完全不值这个价格。",
            height=120,
        )
    with col2:
        implicit_text = st.text_area(
            "隐式客观描述",
            value="在太阳底下根本看不清屏幕上的字。",
            height=120,
        )

    if st.button("对比分析两种表达", key="compare_analysis", use_container_width=True):
        explicit_result = analyze_sentiment(explicit_text)
        implicit_result = analyze_sentiment(implicit_text)

        col1, col2 = st.columns(2)
        with col1:
            render_result_card(explicit_result, "显式情感｜")
            st.plotly_chart(
                build_gauge(explicit_result["score"], explicit_result["label"]),
                key="explicit_gauge_chart",
                use_container_width=True,
            )
        with col2:
            render_result_card(implicit_result, "隐式情感｜")
            st.plotly_chart(
                build_gauge(implicit_result["score"], implicit_result["label"]),
                key="implicit_gauge_chart",
                use_container_width=True,
            )

        st.warning("观察重点：小模型通常更容易识别显式褒贬词，对隐式情感的理解可能不够稳定，这正是情感分析在真实场景中的难点之一。")

with tab3:
    st.markdown(
        """
        <div class="glass-card">
            <h3>批量舆情分析与可视化仪表盘</h3>
            <p class="small-note">
                点击按钮后自动生成 10-12 条模拟评论，并完成批量情感分析、比例统计与图表展示。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "batch_comments" not in st.session_state:
        st.session_state.batch_comments = generate_test_data()

    col_a, col_b = st.columns([0.8, 1.2])
    with col_a:
        if st.button("生成测试舆情数据", key="regen_data", use_container_width=True):
            st.session_state.batch_comments = generate_test_data()
        if st.button("执行批量情感分析", key="batch_analysis", use_container_width=True):
            batch_results = [analyze_sentiment(text) for text in st.session_state.batch_comments]
            records = []
            for text, result in zip(st.session_state.batch_comments, batch_results):
                records.append(
                    {
                        "评论文本": text,
                        "情感标签": result["label"],
                        "置信度": round(result["score"], 4),
                    }
                )
            st.session_state.batch_df = pd.DataFrame(records)

    with col_b:
        st.markdown(
            """
            <div class="glass-card">
                <div class="tag-pill">模拟评论样本</div>
            """,
            unsafe_allow_html=True,
        )
        for i, comment in enumerate(st.session_state.batch_comments, start=1):
            st.write(f"{i}. {comment}")
        st.markdown("</div>", unsafe_allow_html=True)

    if "batch_df" in st.session_state:
        df = st.session_state.batch_df
        counts = df["情感标签"].value_counts().to_dict()

        metric1, metric2, metric3, metric4 = st.columns(4)
        metric1.metric("总评论数", len(df))
        metric2.metric("积极", counts.get("Positive", 0))
        metric3.metric("中性", counts.get("Neutral", 0))
        metric4.metric("消极", counts.get("Negative", 0))

        chart_col, table_col = st.columns([1.05, 1])
        with chart_col:
            st.plotly_chart(
                build_pie(counts),
                key="batch_pie_chart",
                use_container_width=True,
            )
        with table_col:
            st.dataframe(df, use_container_width=True, hide_index=True)

        st.success("图表已经生成。你可以从宏观比例中观察整体口碑走向，并进一步联想到商业决策中的产品优化与风险预警。")

st.caption("提示：若本机首次运行无法联网下载 Hugging Face 模型，应用会自动切换到演示用规则回退模式，以保证页面可正常展示实验流程。")
