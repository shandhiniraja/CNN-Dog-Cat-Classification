"""Reusable modern UI/UX components, CSS theme, and SVG visuals for Streamlit."""
import html
from typing import Dict

import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

code, pre, .mono {
  font-family: 'JetBrains Mono', Consolas, monospace !important;
}

.block-container {
  padding-top: 1.5rem;
  padding-bottom: 2.5rem;
  max-width: 1260px;
}

/* Sidebar refinement */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0f172a 0%, #0b1120 100%);
  border-right: 1px solid rgba(148, 163, 184, 0.14);
}

/* Hero Banner */
.hero-card {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1.5rem;
  padding: 1.65rem 2rem;
  border-radius: 18px;
  background: radial-gradient(circle at top right, rgba(99, 102, 241, 0.28), transparent 55%),
              radial-gradient(circle at bottom left, rgba(6, 182, 212, 0.22), transparent 55%),
              linear-gradient(135deg, #111827 0%, #0f172a 100%);
  border: 1px solid rgba(99, 102, 241, 0.35);
  box-shadow: 0 18px 40px -18px rgba(0, 0, 0, 0.65);
  margin-bottom: 1.35rem;
}

.hero-title {
  margin: 0 0 0.4rem 0;
  font-size: 1.95rem;
  font-weight: 800;
  letter-spacing: -0.025em;
  color: #f8fafc;
  line-height: 1.2;
}

.hero-subtitle {
  margin: 0 0 0.85rem 0;
  color: #cbd5e1;
  font-size: 0.98rem;
  line-height: 1.5;
  max-width: 740px;
}

.badge-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
}

.tech-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.28rem 0.72rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  background: rgba(99, 102, 241, 0.16);
  border: 1px solid rgba(129, 140, 248, 0.32);
  color: #c7d2fe;
}

.tech-badge.cat {
  background: rgba(6, 182, 212, 0.14);
  border-color: rgba(34, 211, 238, 0.35);
  color: #a5f3fc;
}

.tech-badge.dog {
  background: rgba(249, 115, 22, 0.14);
  border-color: rgba(251, 146, 60, 0.35);
  color: #fed7aa;
}

/* KPI Cards */
.kpi-card {
  background: linear-gradient(180deg, rgba(30, 41, 59, 0.72) 0%, rgba(15, 23, 42, 0.9) 100%);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-top: 3px solid var(--accent, #6366f1);
  border-radius: 14px;
  padding: 1rem 1.15rem;
  margin-bottom: 0.65rem;
}

.kpi-label {
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #94a3b8;
  font-weight: 600;
  margin-bottom: 0.3rem;
}

.kpi-value {
  font-size: 1.7rem;
  font-weight: 800;
  color: #f8fafc;
  line-height: 1.15;
}

.kpi-sub {
  font-size: 0.8rem;
  color: #cbd5e1;
  margin-top: 0.25rem;
}

/* Section Cards */
.glass-panel {
  background: rgba(17, 24, 39, 0.72);
  border: 1px solid rgba(148, 163, 184, 0.15);
  border-radius: 16px;
  padding: 1.15rem 1.25rem;
  margin-bottom: 1rem;
}

/* Image Metadata Pills */
.meta-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(115px, 1fr));
  gap: 0.55rem;
  margin-top: 0.7rem;
}

.meta-pill {
  background: rgba(30, 41, 59, 0.75);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: 10px;
  padding: 0.5rem 0.7rem;
}

.meta-pill-k {
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #94a3b8;
}

.meta-pill-v {
  font-size: 0.88rem;
  font-weight: 700;
  color: #f1f5f9;
  margin-top: 0.1rem;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

/* Prediction Result Card */
.result-banner {
  border-radius: 16px;
  padding: 1.35rem 1.5rem;
  color: #ffffff;
  margin-bottom: 0.9rem;
  box-shadow: 0 14px 32px -14px rgba(0, 0, 0, 0.65);
}

.result-banner.dog {
  background: linear-gradient(135deg, #ea580c 0%, #f59e0b 100%);
  border: 1px solid rgba(253, 186, 116, 0.45);
}

.result-banner.cat {
  background: linear-gradient(135deg, #2563eb 0%, #06b6d4 100%);
  border: 1px solid rgba(103, 232, 249, 0.45);
}

.result-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.8rem;
  flex-wrap: wrap;
}

.result-class {
  font-size: 2.1rem;
  font-weight: 800;
  margin: 0;
  line-height: 1.1;
}

.result-pill {
  background: rgba(15, 23, 42, 0.28);
  border: 1px solid rgba(255, 255, 255, 0.35);
  border-radius: 999px;
  padding: 0.3rem 0.78rem;
  font-size: 0.8rem;
  font-weight: 700;
}

.result-conf {
  margin-top: 0.5rem;
  font-size: 1.05rem;
  font-weight: 600;
  opacity: 0.96;
}

/* Dual Probability Cards */
.prob-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0.75rem;
  margin: 0.75rem 0 0.9rem 0;
}

.prob-box {
  background: rgba(15, 23, 42, 0.82);
  border-radius: 12px;
  padding: 0.85rem 1rem;
  border: 1px solid rgba(148, 163, 184, 0.16);
}

.prob-box.cat { border-left: 4px solid #06b6d4; }
.prob-box.dog { border-left: 4px solid #f97316; }

.prob-title {
  font-size: 0.82rem;
  color: #94a3b8;
  font-weight: 600;
}

.prob-num {
  font-size: 1.45rem;
  font-weight: 800;
  color: #f8fafc;
  margin: 0.15rem 0 0.45rem 0;
}

.prob-track {
  width: 100%;
  height: 7px;
  background: rgba(148, 163, 184, 0.18);
  border-radius: 999px;
  overflow: hidden;
}

.prob-fill-cat { height: 100%; background: linear-gradient(90deg, #2563eb, #06b6d4); border-radius: 999px; }
.prob-fill-dog { height: 100%; background: linear-gradient(90deg, #ea580c, #f59e0b); border-radius: 999px; }

/* CNN Architecture Flow */
.cnn-flow {
  display: flex;
  flex-wrap: wrap;
  align-items: stretch;
  gap: 0.55rem;
  margin: 0.75rem 0 1rem 0;
}

.cnn-node {
  flex: 1 1 135px;
  background: rgba(15, 23, 42, 0.9);
  border: 1px solid rgba(148, 163, 184, 0.2);
  border-radius: 12px;
  padding: 0.75rem 0.8rem;
  text-align: center;
}

.cnn-node.conv {
  background: linear-gradient(180deg, rgba(99, 102, 241, 0.22) 0%, rgba(15, 23, 42, 0.95) 100%);
  border-color: rgba(129, 140, 248, 0.55);
}

.cnn-node.head {
  background: linear-gradient(180deg, rgba(16, 185, 129, 0.18) 0%, rgba(15, 23, 42, 0.95) 100%);
  border-color: rgba(52, 211, 153, 0.45);
}

.cnn-node-tag {
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #a5b4fc;
  font-weight: 700;
}

.cnn-node-title {
  font-size: 0.9rem;
  font-weight: 700;
  color: #f8fafc;
  margin: 0.2rem 0;
}

.cnn-node-shape {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.76rem;
  color: #38bdf8;
}

.cnn-node-sub {
  font-size: 0.73rem;
  color: #94a3b8;
  margin-top: 0.2rem;
}

/* Step-by-Step Conv Explainer Cards */
.stage-card {
  background: rgba(15, 23, 42, 0.86);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-left: 4px solid var(--stage-color, #6366f1);
  border-radius: 12px;
  padding: 1rem 1.15rem;
  margin-bottom: 0.75rem;
}

.stage-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-bottom: 0.35rem;
}

.stage-title {
  font-size: 1rem;
  font-weight: 700;
  color: #f8fafc;
}

.stage-shape {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  background: rgba(99, 102, 241, 0.18);
  color: #c7d2fe;
  padding: 0.2rem 0.55rem;
  border-radius: 6px;
}

.stage-body {
  color: #cbd5e1;
  font-size: 0.9rem;
  line-height: 1.5;
}

@media (max-width: 768px) {
  .hero-card {
    flex-direction: column;
    align-items: flex-start;
    padding: 1.25rem;
  }
  .hero-title { font-size: 1.48rem; }
  .prob-grid { grid-template-columns: 1fr; }
  .result-class { font-size: 1.7rem; }
}
</style>
"""

HERO_SVG = """
<svg width="118" height="84" viewBox="0 0 118 84" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="2" y="2" width="114" height="80" rx="16" fill="rgba(15,23,42,0.75)" stroke="rgba(129,140,248,0.4)"/>
  <!-- Cat Silhouette -->
  <path d="M22 58C22 44 29 36 39 36C49 36 56 44 56 58H22Z" fill="#06b6d4" fill-opacity="0.22" stroke="#22d3ee" stroke-width="2"/>
  <path d="M26 39L24 25L34 34" fill="#06b6d4" fill-opacity="0.25" stroke="#22d3ee" stroke-width="2" stroke-linejoin="round"/>
  <path d="M52 39L54 25L44 34" fill="#06b6d4" fill-opacity="0.25" stroke="#22d3ee" stroke-width="2" stroke-linejoin="round"/>
  <circle cx="34" cy="46" r="2.2" fill="#a5f3fc"/>
  <circle cx="44" cy="46" r="2.2" fill="#a5f3fc"/>
  <!-- Dog Silhouette -->
  <path d="M62 58C62 43 70 35 80 35C90 35 98 43 98 58H62Z" fill="#f97316" fill-opacity="0.22" stroke="#fb923c" stroke-width="2"/>
  <path d="M65 37C60 39 58 46 61 52" stroke="#fb923c" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M95 37C100 39 102 46 99 52" stroke="#fb923c" stroke-width="2.2" stroke-linecap="round"/>
  <circle cx="75" cy="46" r="2.2" fill="#fed7aa"/>
  <circle cx="85" cy="46" r="2.2" fill="#fed7aa"/>
  <ellipse cx="80" cy="51.5" rx="3" ry="2.2" fill="#fb923c"/>
  <!-- Neural link -->
  <path d="M46 21H72" stroke="#818cf8" stroke-width="1.6" stroke-dasharray="3 3"/>
  <circle cx="59" cy="21" r="4" fill="#6366f1"/>
</svg>
"""


def inject_custom_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero() -> None:
    hero_html = (
        '<div class="hero-card">'
        '<div>'
        '<div class="hero-title">🐾 PawsAI Studio — Dog vs Cat Classifier</div>'
        '<p class="hero-subtitle">Industry-grade binary vision workspace powered by a '
        'custom <strong>3-Layer Convolutional Neural Network</strong> in TensorFlow/Keras. '
        'Upload an image for real-time classification, inspect session analytics, and explore '
        'authentic model evaluation metrics.</p>'
        '<div class="badge-row">'
        '<span class="tech-badge">🧠 3 Conv2D + MaxPool Blocks</span>'
        '<span class="tech-badge cat">🐱 Cat (Class 0)</span>'
        '<span class="tech-badge dog">🐶 Dog (Class 1)</span>'
        '<span class="tech-badge">📐 150×150 RGB Input</span>'
        '</div>'
        '</div>'
        f'<div>{HERO_SVG}</div>'
        '</div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtext: str = "", accent: str = "#6366f1") -> None:
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtext)
    card = (
        f'<div class="kpi-card" style="--accent: {accent};">'
        f'<div class="kpi-label">{safe_label}</div>'
        f'<div class="kpi-value">{safe_value}</div>'
        f'<div class="kpi-sub">{safe_sub}</div>'
        '</div>'
    )
    st.markdown(card, unsafe_allow_html=True)


def render_image_metadata(meta: Dict[str, object]) -> None:
    name = html.escape(str(meta.get("name", "image")))
    dims = f"{meta.get('width', 0)} × {meta.get('height', 0)} px"
    fmt = html.escape(str(meta.get("format", "IMG")))
    size_kb = f"{meta.get('size_kb', 0)} KB"
    grid = (
        '<div class="meta-grid">'
        f'<div class="meta-pill"><div class="meta-pill-k">Filename</div><div class="meta-pill-v" title="{name}">{name}</div></div>'
        f'<div class="meta-pill"><div class="meta-pill-k">Dimensions</div><div class="meta-pill-v">{dims}</div></div>'
        f'<div class="meta-pill"><div class="meta-pill-k">Format</div><div class="meta-pill-v">{fmt}</div></div>'
        f'<div class="meta-pill"><div class="meta-pill-k">File Size</div><div class="meta-pill-v">{size_kb}</div></div>'
        '</div>'
    )
    st.markdown(grid, unsafe_allow_html=True)


def render_prediction_banner(result: Dict[str, object]) -> None:
    is_dog = result["label"] == "Dog"
    cls_css = "dog" if is_dog else "cat"
    emoji = "🐶" if is_dog else "🐱"
    conf = float(result["confidence"])
    prob_cat = float(result["prob_cat"]) * 100.0
    prob_dog = float(result["prob_dog"]) * 100.0
    certainty = html.escape(str(result.get("certainty", "")))
    latency = result.get("inference_ms", 0)

    banner_html = (
        f'<div class="result-banner {cls_css}">'
        '<div class="result-top">'
        f'<div class="result-class">{emoji} {result["label"]}</div>'
        f'<div class="result-pill">{certainty} · {latency} ms</div>'
        '</div>'
        f'<div class="result-conf">Prediction Confidence: <strong>{conf:.2f}%</strong></div>'
        '</div>'
    )
    st.markdown(banner_html, unsafe_allow_html=True)
    st.progress(min(max(conf / 100.0, 0.0), 1.0))

    prob_html = (
        '<div class="prob-grid">'
        '<div class="prob-box cat">'
        '<div class="prob-title">🐱 Cat Probability</div>'
        f'<div class="prob-num">{prob_cat:.2f}%</div>'
        f'<div class="prob-track"><div class="prob-fill-cat" style="width:{prob_cat:.1f}%;"></div></div>'
        '</div>'
        '<div class="prob-box dog">'
        '<div class="prob-title">🐶 Dog Probability</div>'
        f'<div class="prob-num">{prob_dog:.2f}%</div>'
        f'<div class="prob-track"><div class="prob-fill-dog" style="width:{prob_dog:.1f}%;"></div></div>'
        '</div>'
        '</div>'
    )
    st.markdown(prob_html, unsafe_allow_html=True)


def render_architecture_diagram() -> None:
    """Render a crisp visual block diagram of the preserved 3-layer CNN."""
    nodes = [
        ("", "Input & Prep", "Augment + 1/255", "150×150×3", "RGB Tensor"),
        ("conv", "Conv Block 1", "Conv2D (32, 3×3)", "74×74×32", "ReLU + MaxPool 2×2"),
        ("conv", "Conv Block 2", "Conv2D (64, 3×3)", "36×36×64", "ReLU + MaxPool 2×2"),
        ("conv", "Conv Block 3", "Conv2D (128, 3×3)", "17×17×128", "ReLU + MaxPool 2×2"),
        ("head", "Classifier Head", "Dense 128 + Drop 0.5", "36,992 → 128", "Flatten + ReLU"),
        ("head", "Output Layer", "Dense 1 (Sigmoid)", "1 Scalar", "P(Dog) ≥ 0.5"),
    ]
    cards = []
    for cls, tag, title, shape, sub in nodes:
        cards.append(
            f'<div class="cnn-node {cls}">'
            f'<div class="cnn-node-tag">{tag}</div>'
            f'<div class="cnn-node-title">{title}</div>'
            f'<div class="cnn-node-shape">{shape}</div>'
            f'<div class="cnn-node-sub">{sub}</div>'
            '</div>'
        )
    st.markdown(f'<div class="cnn-flow">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_cnn_layer_explainer() -> None:
    """Explain step-by-step how an image flows through the 3 convolutional layers."""
    stages = [
        (
            "#38bdf8",
            "Stage 0 · Preprocessing & Normalization",
            "150×150×3 → [0.0, 1.0]",
            "Uploaded JPG/PNG images are EXIF-corrected, converted to RGB (compositing any "
            "transparency onto white), resized to 150×150 pixels, and normalized via the "
            "built-in Rescaling(1/255) layer. During training, RandomFlip, RandomRotation, "
            "and RandomZoom increase generalization.",
        ),
        (
            "#6366f1",
            "Convolutional Layer 1 · Low-Level Visual Primitives",
            "Conv2D(32, 3×3, ReLU) → 148×148×32 → MaxPool → 74×74×32",
            "32 learnable 3×3 kernels slide across the RGB input to detect foundational "
            "structures such as vertical/horizontal edges, sharp contours, color gradients, "
            "and dark-light boundaries. MaxPooling2D(2×2) halves width and height to retain "
            "the strongest activations while reducing spatial sensitivity.",
        ),
        (
            "#8b5cf6",
            "Convolutional Layer 2 · Mid-Level Textures & Patterns",
            "Conv2D(64, 3×3, ReLU) → 72×72×64 → MaxPool → 36×36×64",
            "64 deeper 3×3 filters combine the Layer 1 edge maps into recognizable textures "
            "and local motifs: fur grain, whisker strokes, eye rings, nose contours, and "
            "collar or ear-edge curves. Pooling again compresses spatial size to 36×36.",
        ),
        (
            "#a855f7",
            "Convolutional Layer 3 · High-Level Semantic Parts",
            "Conv2D(128, 3×3, ReLU) → 34×34×128 → MaxPool → 17×17×128",
            "128 specialized filters aggregate mid-level patterns into class-discriminative "
            "anatomical parts—such as pointed triangular cat ears vs floppy or broad dog ears, "
            "snout geometry, muzzle proportions, and facial symmetry—before the final 2×2 "
            "pooling produces a compact 17×17×128 feature volume.",
        ),
        (
            "#10b981",
            "Classification Head · Decision & Probability Output",
            "Flatten(36,992) → Dense(128, ReLU) → Dropout(0.5) → Dense(1, Sigmoid)",
            "Flatten reshapes the 17×17×128 tensor into a 36,992-element vector. A 128-unit "
            "Dense layer weighs global part combinations, Dropout(0.5) prevents co-adaptation "
            "during training, and the final Sigmoid neuron outputs P(Dog) ∈ [0, 1]. Scores "
            "≥ 0.50 classify as Dog; scores < 0.50 classify as Cat (with P(Cat) = 1 − P(Dog)).",
        ),
    ]
    for color, title, shape, body in stages:
        card = (
            f'<div class="stage-card" style="--stage-color:{color};">'
            '<div class="stage-head">'
            f'<div class="stage-title">{title}</div>'
            f'<div class="stage-shape">{shape}</div>'
            '</div>'
            f'<div class="stage-body">{body}</div>'
            '</div>'
        )
        st.markdown(card, unsafe_allow_html=True)
