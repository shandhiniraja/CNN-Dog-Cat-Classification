"""Streamlit web application for Dog vs Cat 3-Layer CNN Classification.

Run from the project root:
    streamlit run app.py
"""
from datetime import datetime
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils.config import (
    ALLOWED_IMAGE_TYPES, APP_TITLE, CLASS_LABELS, CONFUSION_MATRIX_PLOT,
    DECISION_THRESHOLD, DROPOUT_RATE, HISTORY_PLOT, IMG_SIZE, LEARNING_RATE,
    LOW_CONFIDENCE_THRESHOLD, MAX_HISTORY_ITEMS, MODEL_PATH,
)
from utils.data_loader import get_dataset_summary
from utils.inference import (
    get_model_file_info, load_classification_report, load_keras_model,
    load_test_metrics, load_training_history, predict_image,
)
from utils.model_spec import (
    CONV_PARAMETERS, HEAD_PARAMETERS, TOTAL_PARAMETERS, get_architecture_dataframe,
)
from utils.preprocessing import load_and_validate_image
from utils.ui_components import (
    inject_custom_css, render_architecture_diagram, render_cnn_layer_explainer,
    render_hero, render_image_metadata, render_kpi_card, render_prediction_banner,
)
from utils.visualization import (
    plot_cnn_tensor_progression, plot_confusion_matrix, plot_probabilities,
    plot_session_distribution, plot_training_history,
)

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------ Caching
@st.cache_resource(show_spinner="Loading 3-layer CNN model...")
def _load_model_cached(cache_key: str):
    """Cache the loaded Keras model keyed by file path & mtime."""
    _ = cache_key
    return load_keras_model(MODEL_PATH)


def get_model():
    """Safely load the trained model without crashing the UI if unavailable."""
    info = get_model_file_info(MODEL_PATH)
    cache_key = f"{info['path']}|{info['modified']}|{info['size_mb']}"
    try:
        return _load_model_cached(cache_key), None
    except Exception as error:
        return None, str(error)


# ------------------------------------------------------------------ Session State
def init_session_state() -> None:
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("current_result", None)
    st.session_state.setdefault("history", [])


def clear_prediction_only() -> None:
    """Clear only the displayed prediction while keeping the uploaded image."""
    st.session_state.current_result = None


def reset_uploader_and_prediction() -> None:
    """Increment uploader key to allow uploading another image cleanly."""
    st.session_state.uploader_key += 1
    st.session_state.current_result = None


def clear_history() -> None:
    st.session_state.history = []


def record_prediction(result: Dict[str, Any], meta: Dict[str, Any]) -> None:
    entry = {
        "Timestamp": datetime.now().strftime("%H:%M:%S"),
        "Filename": meta.get("name", "image"),
        "Dimensions": f"{meta.get('width', 0)}×{meta.get('height', 0)}",
        "Prediction": result["label"],
        "Confidence (%)": round(float(result["confidence"]), 2),
        "Cat Prob (%)": round(float(result["prob_cat"]) * 100.0, 2),
        "Dog Prob (%)": round(float(result["prob_dog"]) * 100.0, 2),
        "Latency (ms)": result["inference_ms"],
    }
    history = st.session_state.history
    history.insert(0, entry)
    if len(history) > MAX_HISTORY_ITEMS:
        del history[MAX_HISTORY_ITEMS:]


# ------------------------------------------------------------------ Sidebar
def render_sidebar(model: Optional[Any], model_error: Optional[str]) -> str:
    with st.sidebar:
        st.markdown("### 🐾 Navigation")
        page = st.radio(
            "Select workspace view",
            [
                "🔍 Classifier Studio",
                "📊 Analytics Dashboard",
                "📈 Model Performance",
                "🧠 CNN Architecture & Guide",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### ⚙️ Model Status")
        model_info = get_model_file_info(MODEL_PATH)
        if model is not None:
            st.success("3-Layer CNN Loaded & Ready", icon="✅")
            st.caption(
                f"File: `models/dog_cat_cnn.keras` ({model_info['size_mb']} MB)  \n"
                f"Input: `{IMG_SIZE[0]}×{IMG_SIZE[1]}×3` · Threshold: `{DECISION_THRESHOLD}`"
            )
        else:
            st.warning("Model Not Active", icon="⚠️")
            if not model_info["exists"]:
                st.caption("No trained weights found at `models/dog_cat_cnn.keras`.")
            else:
                st.caption(f"Model could not be loaded: {model_error}")

        st.divider()
        history = st.session_state.history
        total = len(history)
        dogs = sum(1 for item in history if item["Prediction"] == "Dog")
        cats = total - dogs
        st.markdown("### 📌 Session Snapshot")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total", total)
        c2.metric("🐶 Dog", dogs)
        c3.metric("🐱 Cat", cats)

        if total > 0:
            st.button("Clear Session History", on_click=clear_history)

    return page


# ------------------------------------------------------------------ Page 1: Classifier
def render_classifier_page(model: Optional[Any], model_error: Optional[str]) -> None:
    st.subheader("🔍 Real-Time Image Classification")

    if model is None:
        st.warning(
            "The trained model is currently unavailable, so predictions are disabled. "
            "Train the model with `python train.py` (after preparing the dataset) and "
            f"refresh this page.\n\n**Details:** `{model_error}`"
        )

    uploaded = st.file_uploader(
        "Drag and drop a Dog or Cat image (JPG, JPEG, PNG)",
        type=list(ALLOWED_IMAGE_TYPES),
        key=f"uploader_{st.session_state.uploader_key}",
        help="Supported formats: JPG, JPEG, PNG. Images are resized to 150×150 RGB for inference.",
    )

    if uploaded is None:
        st.info(
            "👆 Drag and drop an image above or click **Browse files** to preview "
            "it and run the 3-layer CNN classifier."
        )
        return

    try:
        image, meta = load_and_validate_image(uploaded)
    except ValueError as err:
        st.error(f"Invalid image file: {err}")
        st.button("🔄 Upload Another Image", on_click=reset_uploader_and_prediction)
        return

    file_id = f"{uploaded.name}-{uploaded.size}"
    col_preview, col_result = st.columns([1.0, 1.15], gap="large")

    with col_preview:
        st.markdown("#### 🖼️ Image Preview")
        st.image(
            image,
            caption=f"{meta['name']} ({meta['width']} × {meta['height']} px)",
            width=420,
        )
        render_image_metadata(meta)

    with col_result:
        st.markdown("#### 🎯 Prediction & Probabilities")
        btn_col1, btn_col2, btn_col3 = st.columns([1.2, 1.0, 1.2])
        predict_clicked = btn_col1.button(
            "🔮 Predict",
            type="primary",
            disabled=model is None,
            use_container_width=True,
        )
        btn_col2.button(
            "🧹 Clear",
            on_click=clear_prediction_only,
            use_container_width=True,
            help="Clear the current prediction while keeping this image.",
        )
        btn_col3.button(
            "🔄 New Image",
            on_click=reset_uploader_and_prediction,
            use_container_width=True,
            help="Reset and upload another image.",
        )

        if predict_clicked and model is not None:
            try:
                with st.spinner("Running 3-layer CNN forward pass..."):
                    result = predict_image(model, image)
                result["file_id"] = file_id
                st.session_state.current_result = result
                record_prediction(result, meta)
            except Exception as err:
                st.error(f"Prediction failed: {err}")

        stored = st.session_state.current_result
        if stored and stored.get("file_id") == file_id:
            render_prediction_banner(stored)
            if stored["confidence"] < LOW_CONFIDENCE_THRESHOLD:
                st.warning(
                    "Low confidence prediction (< 60%). The image may be ambiguous, "
                    "heavily cropped, or outside the Dog/Cat visual domain."
                )

            fig = plot_probabilities(stored["prob_cat"], stored["prob_dog"], dark_mode=True)
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "Binary sigmoid classifier: outputs P(Dog) directly and P(Cat) = 1 − P(Dog) "
                f"with decision threshold {DECISION_THRESHOLD:.2f}."
            )
        else:
            st.info("Image validated and ready. Click **Predict** to classify as Dog or Cat.")


# ------------------------------------------------------------------ Page 2: Dashboard
def render_dashboard_page() -> None:
    st.subheader("📊 Classification Analytics Dashboard")
    history = st.session_state.history
    total = len(history)

    if total == 0:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Total Classified", "0", "Images in this session", "#6366f1")
        with c2:
            render_kpi_card("Dog Predictions", "0", "0.0% of total", "#f97316")
        with c3:
            render_kpi_card("Cat Predictions", "0", "0.0% of total", "#06b6d4")
        with c4:
            render_kpi_card("Avg Confidence", "—", "No predictions yet", "#10b981")

        st.info(
            "No images have been classified in this session yet. Switch to "
            "**🔍 Classifier Studio**, upload a Dog or Cat image, and click **Predict** "
            "to populate live analytics and prediction history."
        )
        return

    dogs = sum(1 for item in history if item["Prediction"] == "Dog")
    cats = total - dogs
    avg_conf = sum(item["Confidence (%)"] for item in history) / total
    avg_latency = sum(item["Latency (ms)"] for item in history) / total

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Classified", str(total), f"Avg latency: {avg_latency:.1f} ms", "#6366f1"
        )
    with c2:
        render_kpi_card(
            "Dog Predictions", str(dogs), f"{(dogs / total) * 100:.1f}% of session", "#f97316"
        )
    with c3:
        render_kpi_card(
            "Cat Predictions", str(cats), f"{(cats / total) * 100:.1f}% of session", "#06b6d4"
        )
    with c4:
        render_kpi_card(
            "Avg Confidence", f"{avg_conf:.2f}%", "Mean top-class probability", "#10b981"
        )

    col_chart, col_recent = st.columns([1.0, 1.35], gap="large")
    df_history = pd.DataFrame(history)

    with col_chart:
        st.markdown("#### Class Breakdown")
        fig = plot_session_distribution(cats, dogs, dark_mode=True)
        st.pyplot(fig)
        plt.close(fig)

    with col_recent:
        st.markdown("#### Recent Prediction History")
        st.dataframe(df_history, hide_index=True)

        dl_col, clr_col = st.columns([1.3, 1.0])
        csv_bytes = df_history.to_csv(index=False).encode("utf-8")
        dl_col.download_button(
            "⬇️ Download History (CSV)",
            data=csv_bytes,
            file_name="dog_cat_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
        clr_col.button(
            "🗑️ Clear History",
            on_click=clear_history,
            use_container_width=True,
        )


# ------------------------------------------------------------------ Page 3: Model Performance
def render_performance_page() -> None:
    st.subheader("📈 Model Performance & Evaluation")
    st.caption(
        "All metrics below are loaded directly from actual training (`training_history.csv`) "
        "and held-out test evaluation (`test_metrics.json`) artifacts. No synthetic metrics are used."
    )

    # --- 1. Training & Validation Curves ---
    st.markdown("### 1. Training & Validation Metrics")
    history_df = load_training_history()

    if history_df is not None:
        best_epoch = int(history_df["val_loss"].idxmin())
        best_row = history_df.loc[best_epoch]
        final_row = history_df.iloc[-1]

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Training Accuracy",
                f"{final_row['accuracy'] * 100:.2f}%",
                f"Best epoch ({best_epoch}): {best_row['accuracy'] * 100:.2f}%",
                "#38bdf8",
            )
        with k2:
            render_kpi_card(
                "Validation Accuracy",
                f"{best_row['val_accuracy'] * 100:.2f}%",
                f"Final epoch: {final_row['val_accuracy'] * 100:.2f}%",
                "#f97316",
            )
        with k3:
            render_kpi_card(
                "Training Loss",
                f"{final_row['loss']:.4f}",
                f"Best epoch ({best_epoch}): {best_row['loss']:.4f}",
                "#6366f1",
            )
        with k4:
            render_kpi_card(
                "Validation Loss",
                f"{best_row['val_loss']:.4f}",
                f"Lowest at epoch {best_epoch} of {len(history_df)}",
                "#10b981",
            )

        fig = plot_training_history(history_df, dark_mode=True)
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("View Epoch-by-Epoch Training History Table"):
            display_df = history_df.copy()
            display_df["accuracy"] = (display_df["accuracy"] * 100).round(2)
            display_df["val_accuracy"] = (display_df["val_accuracy"] * 100).round(2)
            display_df = display_df.rename(
                columns={
                    "accuracy": "Train Acc (%)",
                    "val_accuracy": "Val Acc (%)",
                    "loss": "Train Loss",
                    "val_loss": "Val Loss",
                }
            )
            st.dataframe(display_df)
    elif HISTORY_PLOT.exists():
        st.image(str(HISTORY_PLOT))
    else:
        st.info(
            "No training history found yet (`models/training_history.csv`). "
            "Run `python train.py` to train the 3-layer CNN and record real accuracy/loss curves."
        )

    st.divider()

    # --- 2. Test Set Evaluation ---
    st.markdown("### 2. Held-Out Test Set Evaluation")
    metrics = load_test_metrics()
    report_df = load_classification_report()

    if metrics is None:
        st.info(
            "No test evaluation results found yet (`models/test_metrics.json`). "
            "After training, run `python evaluate.py` to compute confusion matrix, precision, "
            "recall, and F1-score on the unseen test split."
        )
    else:
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            render_kpi_card(
                "Test Accuracy",
                f"{metrics['test_accuracy'] * 100:.2f}%",
                f"Loss: {metrics['test_loss']:.4f}",
                "#10b981",
            )
        with m2:
            render_kpi_card(
                "Macro Precision",
                f"{metrics['macro_precision']:.4f}",
                "Mean across Cat & Dog",
                "#38bdf8",
            )
        with m3:
            render_kpi_card(
                "Macro Recall",
                f"{metrics['macro_recall']:.4f}",
                "Mean across Cat & Dog",
                "#6366f1",
            )
        with m4:
            render_kpi_card(
                "Macro F1-Score",
                f"{metrics['macro_f1']:.4f}",
                "Harmonic mean of P & R",
                "#f97316",
            )
        with m5:
            render_kpi_card(
                "Test Images",
                str(metrics["num_test_images"]),
                "Unseen held-out samples",
                "#a855f7",
            )

        col_cm, col_rep = st.columns([1.0, 1.2], gap="large")
        with col_cm:
            st.markdown("#### Confusion Matrix")
            if "confusion_matrix" in metrics:
                fig_cm = plot_confusion_matrix(
                    metrics["confusion_matrix"], CLASS_LABELS, dark_mode=True
                )
                st.pyplot(fig_cm)
                plt.close(fig_cm)
            elif CONFUSION_MATRIX_PLOT.exists():
                st.image(str(CONFUSION_MATRIX_PLOT), width=450)
            else:
                st.info("Confusion matrix plot not found. Re-run `python evaluate.py`.")

        with col_rep:
            st.markdown("#### Precision, Recall & F1-Score")
            if report_df is not None:
                formatted = report_df.rename(
                    columns={
                        "precision": "Precision",
                        "recall": "Recall",
                        "f1-score": "F1-Score",
                        "support": "Support",
                    }
                )
                st.dataframe(formatted)
            elif "per_class" in metrics:
                per_class = pd.DataFrame(metrics["per_class"]).T.rename(
                    columns={
                        "precision": "Precision",
                        "recall": "Recall",
                        "f1-score": "F1-Score",
                        "support": "Support",
                    }
                )
                st.dataframe(per_class)

    st.divider()

    # --- 3. 3-Layer CNN Architecture Visualization ---
    st.markdown("### 3. Three-Layer CNN Architecture Visualization")
    render_architecture_diagram()
    fig_arch = plot_cnn_tensor_progression(dark_mode=True)
    st.pyplot(fig_arch)
    plt.close(fig_arch)


# ------------------------------------------------------------------ Page 4: Architecture & Guide
def render_architecture_page(model: Optional[Any]) -> None:
    st.subheader("🧠 3-Layer CNN Architecture & Technical Guide")

    render_architecture_diagram()

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_kpi_card("Conv2D Layers", "3", "32 → 64 → 128 filters (3×3)", "#6366f1")
    with p2:
        render_kpi_card(
            "Total Parameters", f"{TOTAL_PARAMETERS:,}", "Trainable weights", "#38bdf8"
        )
    with p3:
        render_kpi_card(
            "Conv Block Params",
            f"{CONV_PARAMETERS:,}",
            f"{(CONV_PARAMETERS / TOTAL_PARAMETERS) * 100:.2f}% of total",
            "#a855f7",
        )
    with p4:
        render_kpi_card(
            "Dense Head Params",
            f"{HEAD_PARAMETERS:,}",
            f"{(HEAD_PARAMETERS / TOTAL_PARAMETERS) * 100:.2f}% of total",
            "#10b981",
        )

    st.markdown("### 🔬 How the CNN Processes an Image Through 3 Convolutional Layers")
    render_cnn_layer_explainer()

    st.markdown("### 📋 Layer-by-Layer Specification")
    st.dataframe(get_architecture_dataframe(), hide_index=True)

    if model is not None:
        with st.expander("Inspect Live Keras `model.summary()`"):
            lines = []
            model.summary(print_fn=lambda line, **kwargs: lines.append(line))
            st.code("\n".join(lines), language="text")

    st.divider()
    col_info, col_data = st.columns(2, gap="large")

    with col_info:
        st.markdown("### ⚙️ Model & Training Configuration")
        model_info = get_model_file_info(MODEL_PATH)
        st.markdown(
            f"- **Architecture:** Sequential CNN (`dog_cat_cnn_3conv`, 3 Conv2D layers)\n"
            f"- **Input Shape:** `{IMG_SIZE[0]} × {IMG_SIZE[1]} × 3` (RGB)\n"
            f"- **Loss Function:** Binary Crossentropy\n"
            f"- **Optimizer:** Adam (`lr = {LEARNING_RATE}` with `ReduceLROnPlateau`)\n"
            f"- **Regularization:** Data Augmentation + Dropout (`{DROPOUT_RATE}`) + EarlyStopping\n"
            f"- **Decision Threshold:** `{DECISION_THRESHOLD}` (`>= 0.5` → Dog, `< 0.5` → Cat)\n"
            f"- **Model File:** `{model_info['path']}` ({'Available, ' + str(model_info['size_mb']) + ' MB' if model_info['exists'] else 'Not trained yet'})"
        )

    with col_data:
        st.markdown("### 🗂️ Dataset Split Status (70% / 15% / 15%)")
        split_summary = get_dataset_summary()
        split_rows = [
            {
                "Split": split.capitalize(),
                "Cat Images": counts["cat"],
                "Dog Images": counts["dog"],
                "Total": counts["total"],
            }
            for split, counts in split_summary.items()
        ]
        st.dataframe(pd.DataFrame(split_rows), hide_index=True)
        total_ds = sum(r["Total"] for r in split_rows)
        if total_ds == 0:
            st.caption(
                "Dataset folders are currently empty. Extract Kaggle/Microsoft Dogs vs Cats "
                "into `dataset/raw/` and run `python -m utils.prepare_dataset`."
            )


# ------------------------------------------------------------------ Main
def main() -> None:
    init_session_state()
    inject_custom_css()
    model, model_error = get_model()
    selected_page = render_sidebar(model, model_error)
    render_hero()

    if selected_page == "🔍 Classifier Studio":
        render_classifier_page(model, model_error)
    elif selected_page == "📊 Analytics Dashboard":
        render_dashboard_page()
    elif selected_page == "📈 Model Performance":
        render_performance_page()
    elif selected_page == "🧠 CNN Architecture & Guide":
        render_architecture_page(model)


if __name__ == "__main__":
    main()
