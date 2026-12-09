
from pathlib import Path

import pandas as pd
import streamlit as st

import processing as ip

st.set_page_config(
    page_title="Smart Image Enhancement Studio",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 3.5rem;
    max-width: 1200px;
}
.hero {
    padding: 1.4rem 1.6rem;
    border-radius: 16px;
    margin-bottom: 1rem;
    background: linear-gradient(120deg, #4f46e5, #0891b2);
    color: white;
}
.hero h1 {
    color: white;
    margin: 0;
    font-size: clamp(1.4rem, 4vw, 2.2rem);
}
.hero p {
    margin: .4rem 0 0;
}
[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,.25);
    border-radius: 12px;
    padding: .7rem 1rem;
}
</style>

<div class="hero">
<h1>Smart Image Enhancement Studio</h1>
<p>Upload a photo, enhance it, compare and download.</p>
</div>
""", unsafe_allow_html=True)

DEFAULTS = {
    "brightness": 0,
    "contrast": 1.0,
    "method": "None",
    "clip": 2.0
}

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def reset():
    st.session_state.update(DEFAULTS)


uploaded = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"]
)

with st.sidebar:
    st.header("Adjustments")

    st.slider("Brightness", -100, 100, key="brightness")

    st.slider(
        "Contrast", 0.5, 2.0,
        step=0.05, key="contrast"
    )

    st.radio(
        "Histogram equalization",
        ["None", "Global", "CLAHE"],
        key="method",
        help="Global adjusts the whole image. CLAHE works locally."
    )

    st.slider(
        "CLAHE clip limit", 1.0, 5.0,
        step=0.5, key="clip",
        disabled=st.session_state.method != "CLAHE"
    )

    st.button("Reset all", on_click=reset, width="stretch")


if uploaded is None:
    st.info("Upload an image to begin.")
    st.stop()

try:
    original, alpha = ip.load_image(uploaded.getvalue())
except ValueError as err:
    st.error(str(err))
    st.stop()


s = st.session_state

result = ip.enhance(
    original,
    s.brightness,
    s.contrast,
    s.method,
    s.clip
)

(mean_a, std_a) = ip.stats(original)
(mean_b, std_b) = ip.stats(result)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Image Size",
    f"{original.shape[1]} × {original.shape[0]}"
)

c2.metric(
    "Mean Brightness",
    f"{mean_b:.1f}",
    f"{mean_b - mean_a:+.1f}"
)

c3.metric(
    "Contrast (Std Dev)",
    f"{std_b:.1f}",
    f"{std_b - std_a:+.1f}"
)


tab_compare, tab_hist, tab_download = st.tabs([
    "🖼️ Compare",
    "📊 Histograms",
    "⬇️ Download"
])


with tab_compare:
    mode = st.radio(
        "View",
        ["Side by side", "Split slider"],
        horizontal=True
    )

    if mode == "Side by side":
        left, right = st.columns(2)

        left.image(original, caption="Before", width="stretch")
        right.image(result, caption="After", width="stretch")

    else:
        position = st.slider(
            "Divider position (%)", 0, 100, 50
        )

        st.image(
            ip.compare(original, result, position),
            caption="Left: Before | Right: After",
            width="stretch"
        )


with tab_hist:
    channel_colors = {
        "Red": "#ef4444",
        "Green": "#22c55e",
        "Blue": "#3b82f6",
        "Luminance": "#9ca3af"
    }

    selected = st.multiselect(
        "Channels",
        list(channel_colors),
        default=["Luminance"]
    )

    if not selected:
        st.warning("Select at least one channel.")
    else:
        for column, title, image in zip(
            st.columns(2),
            ["Before", "After"],
            [original, result]
        ):
            column.subheader(title)

            data = pd.DataFrame(
                ip.histogram(image)
            )[selected]

            column.line_chart(
                data,
                color=[channel_colors[c] for c in selected],
                x_label="Pixel intensity",
                y_label="Pixel count"
            )


with tab_download:
    fmt = st.radio(
        "Format",
        ["PNG", "JPEG"],
        horizontal=True
    )

    quality = (
        st.slider("JPEG quality", 50, 100, 95)
        if fmt == "JPEG" else 95
    )

    ext = "png" if fmt == "PNG" else "jpg"

    st.download_button(
        "Download enhanced image",
        data=ip.encode(result, alpha, fmt, quality),
        file_name=f"{Path(uploaded.name).stem}_enhanced.{ext}",
        mime=f"image/{fmt.lower()}",
        type="primary",
        on_click="ignore"
    )
