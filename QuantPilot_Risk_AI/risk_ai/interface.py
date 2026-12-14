"""QuantAmplitude navigation, branding and chart styling."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path

from PIL import Image
import streamlit as st

from .config import BOURSE_ROOT

VIEWS = {
    "Prochaine séance": "Prévisions",
    "Prévisions vs résultats observés": "Prévisions vs résultats observés",
    "Signaux archivés": "Signaux archivés",
    "Rejeu hors échantillon": "Rejeu hors échantillon",
}


@st.cache_data
def logo_data(path, modified_ns):
    with Image.open(path) as source:
        rgba = source.convert("RGBA")
        bounds = rgba.getchannel("A").getbbox()
        with BytesIO() as output:
            rgba.crop(bounds).save(output, format="PNG")
            return b64encode(output.getvalue()).decode("ascii")


def navigation():
    with st.container(key="quant_header"):
        logo, menu, appearance = st.columns([1.4, 1, 0.55], vertical_alignment="center")
        with menu:
            page = st.selectbox("Navigation", list(VIEWS), format_func=VIEWS.get, key="dashboard_view")
        with appearance:
            theme = st.radio("Thème", ["Clair", "Sombre"], horizontal=True, key="qa_theme")
        dark = theme == "Sombre"
        brand_classes = ["qa-brand"]
        if dark:
            brand_classes.append("qa-dark")
        if st.get_option("theme.base") == "dark":
            brand_classes.append("qa-native-dark")
        path = BOURSE_ROOT / "assets" / ("QuantAmplitudeDark.png" if dark else "QuantAmplitudeClear.png")
        with logo:
            st.html(f'<div class="{" ".join(brand_classes)}">'
                    f'<img src="data:image/png;base64,{logo_data(path, path.stat().st_mtime_ns)}" '
                    'alt="QuantAmplitude"></div>')
    st.html(Path(__file__).with_name("interface.css"))
    return page


def chart_colors():
    if st.session_state.get("qa_theme") == "Sombre":
        return {"text": "#EAF0EB", "grid": "#424B46", "line": "#C6ED85", "threshold": "#A4BBCC"}
    return {"text": "#26332D", "grid": "#DEE7DF", "line": "#21634D", "threshold": "#67508C"}


def style_chart(figure, y_title, height=285):
    colors = chart_colors()
    figure.update_layout(
        template="plotly_white", height=height, font=dict(color=colors["text"], family="Arial"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=18, t=38, b=16), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1),
        xaxis=dict(gridcolor=colors["grid"]), yaxis=dict(title=y_title, gridcolor=colors["grid"]),
    )
    return figure
