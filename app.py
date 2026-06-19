from __future__ import annotations

import os
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml
from PIL import Image

# ---------------------------------------------------------------------------
# Lazy YOLO import – avoids libGL crash on headless Streamlit Cloud hosts
# ---------------------------------------------------------------------------
YOLO = None  # populated inside load_model()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model" / "best.pt"
DATA_YAML_PATH = BASE_DIR / "data.yaml"
TRAINING_DATA_ZIP = BASE_DIR / "training_data_zip.zip"
TRAINING_DATA_DIR = BASE_DIR / "training_data"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------------------------------------------------------------------------
# Confidence – tuned for good helmet detection recall without too many FP
# ---------------------------------------------------------------------------
DEFAULT_CONFIDENCE = 0.25
DEFAULT_LINE_WIDTH = 2

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Helmet Detection System",
    page_icon="🪖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { overflow-x: hidden; }
    .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        width: 100%;
        max-width: min(1120px, calc(100vw - 2rem));
    }
    section[data-testid="stSidebar"] { min-width: 270px; }
    h1, h2, h3 {
        max-width: 100%;
        white-space: normal !important;
        overflow-wrap: break-word !important;
        word-break: normal !important;
        line-height: 1.18 !important;
        letter-spacing: 0 !important;
    }
    h1 { font-size: clamp(1.45rem, 2.5vw, 2rem) !important; }
    h2 { font-size: clamp(1.2rem, 2vw, 1.45rem) !important; }
    h3 { font-size: clamp(1rem, 1.5vw, 1.2rem) !important; }
    .muted {
        color: #667085;
        font-size: .98rem;
        line-height: 1.5;
        overflow-wrap: break-word;
        max-width: 100%;
    }
    .status-good { color: #047857; font-weight: 700; }
    .status-bad  { color: #b42318; font-weight: 700; }
    p, li, div, span { max-width: 100%; overflow-wrap: break-word; word-break: normal; }
    div[data-testid="column"] { min-width: 0; }
    button, label, textarea, input { max-width: 100%; }
    [data-testid="stDataFrame"] { width: 100%; }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 14px 16px;
    }
    [data-testid="stImage"] img {
        width: 100% !important;
        height: 450px !important;
        object-fit: contain !important;
        border-radius: 10px;
    }
    [data-testid="stFileUploader"] { width: 100%; }
    .stButton button { width: 100%; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Training data extraction helper
# ---------------------------------------------------------------------------
def ensure_training_data() -> bool:
    """
    Extract training_data_zip.zip into BASE_DIR if not already extracted.
    Returns True when training data is available, False otherwise.
    """
    if TRAINING_DATA_DIR.exists():
        return True

    if not TRAINING_DATA_ZIP.exists():
        return False

    try:
        with zipfile.ZipFile(str(TRAINING_DATA_ZIP), "r") as zf:
            zf.extractall(str(BASE_DIR))
        return TRAINING_DATA_DIR.exists()
    except Exception as exc:
        st.error(f"Failed to extract training data: {exc}")
        return False


# ---------------------------------------------------------------------------
# YOLO model loader
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLO model…")
def load_model(model_path: str):
    global YOLO
    if YOLO is None:
        try:
            from ultralytics import YOLO as _YOLO  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                f"Ultralytics failed to import (often missing libGL on host): {exc}"
            )
        YOLO = _YOLO

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return YOLO(str(path))


# ---------------------------------------------------------------------------
# Dataset config helpers
# ---------------------------------------------------------------------------
def load_dataset_config(path: str) -> dict:
    yaml_path = Path(path)
    if not yaml_path.exists():
        return {"nc": 1, "names": {0: "Helmet"}}
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    # Normalise Windows back-slashes so paths work on Linux
    for key in ("train", "val", "test", "path"):
        if isinstance(data.get(key), str):
            data[key] = data[key].replace("\\", "/")
    return data


def normalize_names(names: object) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, list):
        return {i: str(v) for i, v in enumerate(names)}
    return {0: "Helmet"}


def count_files(path: Path, extensions: set[str]) -> int:
    if not path.exists():
        return 0
    return sum(
        1 for f in path.rglob("*")
        if f.is_file() and f.suffix.lower() in extensions
    )


# ---------------------------------------------------------------------------
# Dataset analytics (NOT cached – depends on file system state after extract)
# ---------------------------------------------------------------------------
def collect_dataset_stats() -> tuple[pd.DataFrame, pd.DataFrame]:
    config = load_dataset_config(str(DATA_YAML_PATH))

    dataset_root = Path(config.get("path", "training_data"))
    if not dataset_root.is_absolute():
        dataset_root = BASE_DIR / dataset_root

    if not dataset_root.exists():
        return (
            pd.DataFrame(columns=["Split", "Images", "Labels"]),
            pd.DataFrame(columns=["Class", "Boxes"]),
        )

    rows = []
    for split in ("train", "val", "test"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        img_count = count_files(image_dir, IMAGE_EXTENSIONS)
        lbl_count = count_files(label_dir, {".txt"})
        if img_count or lbl_count:
            rows.append({"Split": split.title(), "Images": img_count, "Labels": lbl_count})

    split_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Split", "Images", "Labels"])

    names = normalize_names(config.get("names", {0: "Helmet"}))
    class_counts: dict[str, int] = {name: 0 for name in names.values()}

    labels_root = dataset_root / "labels"
    if labels_root.exists():
        for label_file in labels_root.rglob("*.txt"):
            try:
                for line in label_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.strip().split()
                    if parts and parts[0].isdigit():
                        cname = names.get(int(parts[0]), f"Class {parts[0]}")
                        class_counts[cname] = class_counts.get(cname, 0) + 1
            except Exception:
                pass

    class_df = pd.DataFrame(
        [{"Class": k, "Boxes": v} for k, v in class_counts.items()]
    )
    return split_df, class_df


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def image_to_temp_file(image: Image.Image) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        image.save(tmp.name, format="PNG")
        return tmp.name


def run_prediction(model, image: Image.Image, conf: float) -> tuple[Image.Image, pd.DataFrame]:
    image_path = image_to_temp_file(image)
    try:
        results = model.predict(source=image_path, conf=conf, verbose=False)
        result = results[0]
        annotated = Image.fromarray(result.plot()[:, :, ::-1])

        rows = []
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            class_name = str(result.names.get(cls_id, f"Class {cls_id}"))
            confidence = float(box.conf[0].item())
            xmin, ymin, xmax, ymax = [float(v) for v in box.xyxy[0].tolist()]
            rows.append({
                "Class": class_name,
                "Confidence": round(confidence * 100, 2),
                "Xmin": round(xmin, 1),
                "Ymin": round(ymin, 1),
                "Xmax": round(xmax, 1),
                "Ymax": round(ymax, 1),
            })
        return annotated, pd.DataFrame(rows)
    finally:
        if os.path.exists(image_path):
            os.remove(image_path)


def metric_value(box_metrics: object, attr: str) -> float | None:
    if box_metrics is None or not hasattr(box_metrics, attr):
        return None
    try:
        return float(getattr(box_metrics, attr))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def sidebar() -> str:
    st.sidebar.title("🪖 Helmet Detection")
    st.sidebar.caption("YOLOv8n · Streamlit")
    page = st.sidebar.radio(
        "Navigation",
        ["Project Overview", "Test Detection", "Dataset Analytics", "Evaluation Metrics"],
    )
    st.sidebar.divider()
    st.sidebar.write("**Model status**")
    if MODEL_PATH.exists():
        st.sidebar.success("✅ best_model/best.pt found")
    else:
        st.sidebar.error("❌ Model file missing")

    st.sidebar.write("**Training data**")
    if TRAINING_DATA_DIR.exists():
        st.sidebar.success("✅ training_data/ ready")
    elif TRAINING_DATA_ZIP.exists():
        st.sidebar.info("⏳ ZIP found – will extract on Analytics/Eval pages")
    else:
        st.sidebar.warning("⚠️ training_data_zip.zip missing")

    return page


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def project_overview() -> None:
    st.title("Smart Helmet Detection System")
    st.markdown(
        '<div class="muted">Detect whether a rider / person is wearing a helmet using YOLOv8n.</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    col1, col2 = st.columns([1.25, 1])
    with col1:
        st.subheader("Project Objective")
        st.write(
            "Detect whether a person is wearing a helmet using a trained YOLOv8n model. "
            "The app provides image-based testing, dataset analytics, evaluation metrics, "
            "and can be extended for live camera-based detection."
        )
        st.subheader("Applications")
        st.markdown(
            "- Traffic Surveillance\n"
            "- Rider Safety Monitoring\n"
            "- Accident Prevention\n"
            "- Smart City Applications\n"
            "- Automated Safety Compliance"
        )
    with col2:
        st.subheader("Technology Stack")
        stack = pd.DataFrame({
            "Component": ["Language", "Computer Vision", "Detection Model", "UI", "Tracking"],
            "Tool": ["Python 3", "OpenCV", "YOLOv8n / Ultralytics", "Streamlit", "MLflow"],
        })
        st.dataframe(stack, hide_index=True, use_container_width=True)

    st.subheader("Workflow")
    st.info(
        "Upload image → preprocess → run YOLO prediction → draw bounding boxes → "
        "display result with confidence score"
    )

    st.subheader("Confidence Threshold")
    st.info(
        f"The model uses a confidence threshold of **{DEFAULT_CONFIDENCE}** "
        "for balanced precision/recall on helmet detection. "
        "Adjust via the slider on the Test Detection page."
    )


def test_detection(model) -> None:
    st.title("Test Detection")
    st.markdown(
        '<div class="muted">Upload an image and run the YOLO helmet detector.</div>',
        unsafe_allow_html=True,
    )

    conf = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=DEFAULT_CONFIDENCE,
        step=0.05,
        help="Lower = more detections (higher recall); Higher = fewer but more certain detections.",
    )

    upload_col, button_col = st.columns([1, 1])
    with upload_col:
        uploaded_file = st.file_uploader(
            "Upload rider image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )
    with button_col:
        st.write("")
        st.write("")
        detect_btn = st.button("🔍 Detect Helmet", type="primary", use_container_width=True)

    if uploaded_file is None:
        st.info("Upload an image to enable detection.")
        return

    image = Image.open(uploaded_file).convert("RGB")

    if not detect_btn:
        left_col, right_col = st.columns(2)
        with left_col:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)
        with right_col:
            st.subheader("Detection Result")
            st.info("Press **Detect Helmet** to run the model.")
        return

    with st.spinner("Running YOLO inference…"):
        annotated, predictions = run_prediction(model, image, conf)

    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)
    with right_col:
        st.subheader("Detection Result")
        st.image(annotated, use_container_width=True)

    st.markdown("---")
    if predictions.empty:
        st.error("⚠️ No helmet detected in this image. Try lowering the confidence threshold.")
    else:
        best = predictions.sort_values("Confidence", ascending=False).iloc[0]
        st.success(f"✅ Detected **{best['Class']}** with **{best['Confidence']:.2f}%** confidence.")
        st.dataframe(predictions, hide_index=True, use_container_width=True)


def dataset_analytics() -> None:
    st.title("Dataset Analytics")

    # Extract zip if needed
    if not TRAINING_DATA_DIR.exists():
        if TRAINING_DATA_ZIP.exists():
            with st.spinner("Extracting training data (first run)…"):
                ok = ensure_training_data()
            if not ok:
                st.error("Could not extract training_data_zip.zip.")
                return
        else:
            st.warning(
                "training_data/ folder not found and training_data_zip.zip is also missing. "
                "Analytics requires the training data to be present."
            )
            st.info(
                "**How to fix:** Place `training_data_zip.zip` in the same folder as `app.py` "
                "and redeploy, OR extract the zip locally so `training_data/` exists alongside `app.py`."
            )
            return

    split_df, class_df = collect_dataset_stats()

    total_images = int(split_df["Images"].sum()) if not split_df.empty else 0
    total_labels = int(split_df["Labels"].sum()) if not split_df.empty else 0
    total_boxes = int(class_df["Boxes"].sum()) if not class_df.empty else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Images", total_images)
    c2.metric("Label Files", total_labels)
    c3.metric("Annotated Objects", total_boxes)

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Images & Labels by Split")
        if split_df.empty:
            st.warning("No dataset split folders found inside training_data/.")
        else:
            st.bar_chart(split_df.set_index("Split")[["Images", "Labels"]])
            st.dataframe(split_df, hide_index=True, use_container_width=True)

    with col2:
        st.subheader("Class Distribution")
        if class_df.empty or total_boxes == 0:
            st.warning("No annotation files found — class counts are empty.")
        else:
            st.bar_chart(class_df.set_index("Class")["Boxes"])
            st.dataframe(class_df, hide_index=True, use_container_width=True)


def evaluation_metrics(model) -> None:
    st.title("Evaluation Metrics")
    st.markdown(
        '<div class="muted">View model details and optionally run validation on the bundled dataset.</div>',
        unsafe_allow_html=True,
    )

    config = load_dataset_config(str(DATA_YAML_PATH))
    names = normalize_names(config.get("names", {0: "Helmet"}))

    model_names = getattr(model, "names", {})
    model_classes = (
        ", ".join(str(v) for v in model_names.values())
        if isinstance(model_names, dict)
        else str(model_names)
    )

    # ── Model summary metrics ──────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", "YOLOv8n")
    c2.metric("Classes", len(model_names) if isinstance(model_names, dict) else config.get("nc", 1))
    c3.metric("Conf Threshold", f"{DEFAULT_CONFIDENCE:.2f}")
    c4.metric("Image Size", "640")

    st.divider()

    # ── Model details table ────────────────────────────────────────────────
    st.subheader("Model Details")
    details = pd.DataFrame([
        {"Property": "Weights",          "Value": str(MODEL_PATH.relative_to(BASE_DIR))},
        {"Property": "Dataset Config",   "Value": str(DATA_YAML_PATH.relative_to(BASE_DIR))},
        {"Property": "Dataset Classes",  "Value": ", ".join(names.values()) or "N/A"},
        {"Property": "Model Classes",    "Value": model_classes or "N/A"},
        {"Property": "Framework",        "Value": "Ultralytics YOLO"},
    ])
    st.dataframe(details, hide_index=True, use_container_width=True)

    st.divider()

    # ── Validation ─────────────────────────────────────────────────────────
    st.subheader("Run Evaluation")

    # Extract data first if needed
    data_available = TRAINING_DATA_DIR.exists()
    if not data_available and TRAINING_DATA_ZIP.exists():
        if st.button("Extract training data before validation"):
            with st.spinner("Extracting…"):
                data_available = ensure_training_data()

    model_ok = MODEL_PATH.exists()
    yaml_ok = DATA_YAML_PATH.exists()

    if not model_ok:
        st.warning("Model file (best_model/best.pt) is missing — validation disabled.")
    if not yaml_ok:
        st.warning("data.yaml is missing — validation disabled.")
    if not data_available:
        st.warning(
            "training_data/ is not available. "
            "The zip will be extracted automatically when you click Run Validation."
        )

    can_validate = model_ok and yaml_ok

    st.write("Click the button below to evaluate the model on the validation split.")

    if st.button("▶ Run Validation", type="primary", disabled=not can_validate):
        # Ensure data is extracted
        if not TRAINING_DATA_DIR.exists():
            with st.spinner("Extracting training data…"):
                ok = ensure_training_data()
            if not ok:
                st.error(
                    "training_data/ could not be extracted. "
                    "Ensure training_data_zip.zip is present in the project root."
                )
                return

        # Verify val images exist
        val_images = TRAINING_DATA_DIR / "images" / "val"
        if not val_images.exists():
            st.error(f"Validation images folder not found: {val_images}")
            return

        # Build a patched data.yaml with absolute paths so model.val() works
        # regardless of the working directory Streamlit sets at runtime
        patched_yaml_path = BASE_DIR / "_runtime_data.yaml"
        try:
            runtime_cfg = config.copy()
            runtime_cfg["path"] = str(TRAINING_DATA_DIR)  # absolute
            runtime_cfg["train"] = "images/train"
            runtime_cfg["val"] = "images/val"
            with open(str(patched_yaml_path), "w", encoding="utf-8") as f:
                yaml.dump(runtime_cfg, f, default_flow_style=False, allow_unicode=True)
        except Exception as exc:
            st.error(f"Could not write runtime data.yaml: {exc}")
            return

        try:
            with st.spinner("Running validation — this may take a minute…"):
                metrics = model.val(
                    data=str(patched_yaml_path),
                    imgsz=640,
                    conf=DEFAULT_CONFIDENCE,
                    verbose=False,
                    plots=False,
                    save=False,
                )
        except Exception as exc:
            st.error(f"Validation failed: {exc}")
            return
        finally:
            # Clean up patched yaml
            if patched_yaml_path.exists():
                patched_yaml_path.unlink(missing_ok=True)

        box = getattr(metrics, "box", None)

        metric_rows = pd.DataFrame([
            {"Metric": "Precision", "Value": metric_value(box, "mp")},
            {"Metric": "Recall",    "Value": metric_value(box, "mr")},
            {"Metric": "mAP50",     "Value": metric_value(box, "map50")},
            {"Metric": "mAP50-95",  "Value": metric_value(box, "map")},
        ])

        display_rows = metric_rows.copy()
        display_rows["Value"] = display_rows["Value"].apply(
            lambda x: f"{x * 100:.2f}%" if pd.notna(x) and x is not None else "N/A"
        )

        st.success("✅ Validation completed successfully.")
        st.dataframe(display_rows, hide_index=True, use_container_width=True)

        # Metric cards
        valid = metric_rows.set_index("Metric")["Value"]
        m1, m2, m3, m4 = st.columns(4)
        for col, key in zip([m1, m2, m3, m4], ["Precision", "Recall", "mAP50", "mAP50-95"]):
            v = valid.get(key)
            if v is not None and pd.notna(v):
                col.metric(key, f"{float(v) * 100:.2f}%")

        # Bar chart (numeric values only)
        chart_df = metric_rows.dropna(subset=["Value"])
        chart_df = chart_df[chart_df["Value"].apply(lambda x: x is not None)]
        if not chart_df.empty:
            st.subheader("Metrics Chart")
            st.bar_chart(chart_df.set_index("Metric")["Value"])

    st.divider()
    st.subheader("Equivalent YOLO CLI Command")
    st.code(
        "yolo val model=best_model/best.pt data=data.yaml imgsz=640",
        language="bash",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    page = sidebar()

    try:
        model = load_model(str(MODEL_PATH))
    except Exception as exc:
        st.error(f"Could not load model: {exc}")
        st.stop()

    if page == "Project Overview":
        project_overview()
    elif page == "Test Detection":
        test_detection(model)
    elif page == "Dataset Analytics":
        dataset_analytics()
    elif page == "Evaluation Metrics":
        evaluation_metrics(model)


if __name__ == "__main__":
    main()
