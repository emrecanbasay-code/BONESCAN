from typing import Any
import singleinference_yolov7
from singleinference_yolov7 import SingleInference_YOLOV7
import os
import streamlit as st
import logging
import requests
from PIL import Image
from io import BytesIO
import numpy as np
import cv2
import hashlib
import torch
from streamlit_paste_button import paste_image_button as pbutton
from fracture_classifier import FractureClassifier, combine, heatmap_overlay
import tiled_inference


@st.cache_resource(show_spinner="Loading second-opinion model (first run downloads ~110 MB)...")
def load_classifier():
    return FractureClassifier()

st.set_page_config(
    page_title="Bone Fracture Detection",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern Medical Dashboard CSS
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    :root {
        --medical-blue: #004a99;
        --medical-blue-hover: #003366;
        --bg-color: #f8f9fa;
        --card-bg: #ffffff;
        --text-primary: #212529;
        --text-secondary: #6c757d;
        --success: #28a745;
        --warning: #ffc107;
        --danger: #dc3545;
        --border-radius: 12px;
        --shadow: 0 2px 12px rgba(0,0,0,0.08);
    }

    html {
        font-family: 'Inter', sans-serif;
    }

    /* Main container styling */
    .main .block-container {
        background-color: var(--bg-color);
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    /* Header styling */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 2rem 0;
        margin-bottom: 1rem;
    }

    .main-header h1 {
        color: var(--medical-blue);
        font-weight: 700;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }

    .main-header p {
        color: var(--text-secondary);
        font-size: 1rem;
        font-weight: 400;
    }

    /* Card styling */
    .card {
        background: var(--card-bg);
        border-radius: var(--border-radius);
        box-shadow: var(--shadow);
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    .input-card {
        background: var(--card-bg);
        border-radius: var(--border-radius);
        box-shadow: var(--shadow);
        padding: 2rem;
        text-align: center;
        border: 2px dashed #dee2e6;
        transition: all 0.3s ease;
    }

    .input-card:hover {
        border-color: var(--medical-blue);
    }

    /* Button styling */
    .stButton > button {
        background-color: var(--medical-blue) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.75rem 2rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
    }

    .stButton > button:hover {
        background-color: var(--medical-blue-hover) !important;
        box-shadow: 0 4px 12px rgba(0,74,153,0.3) !important;
    }

    /* File uploader styling */
    .uploadedFile {
        border-radius: 8px;
    }

    /* Image container */
    .image-container {
        background: var(--card-bg);
        border-radius: var(--border-radius);
        box-shadow: var(--shadow);
        padding: 1rem;
        text-align: center;
    }

    .image-container img {
        border-radius: 8px;
        max-width: 100%;
    }

    .image-container p {
        color: var(--text-secondary);
        font-size: 0.9rem;
        margin-top: 0.5rem;
        font-weight: 500;
    }

    /* Metrics container */
    .metrics-container {
        display: flex;
        justify-content: space-around;
        gap: 1rem;
        margin-top: 1rem;
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: var(--card-bg) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    /* Sidebar styling */
    .css-1d391kg {
        background-color: var(--card-bg);
    }

    .css-1d391kg .e1nzilvr1 {
        background-color: var(--bg-color);
    }

    /* Signature styling */
    .signature {
        position: fixed;
        bottom: 1rem;
        right: 1.5rem;
        color: var(--text-secondary);
        font-size: 0.75rem;
        font-weight: 400;
        opacity: 0.7;
        z-index: 999;
        pointer-events: none;
    }

    /* Status indicators */
    .status-detected {
        color: var(--success);
        font-weight: 600;
    }

    .status-clear {
        color: var(--success);
        font-weight: 600;
    }

    /* Quick capture guide */
    .guide-card {
        background: var(--card-bg);
        border-radius: var(--border-radius);
        box-shadow: var(--shadow);
        padding: 1.25rem 1.5rem;
        border-left: 4px solid var(--medical-blue);
    }

    .guide-card h4 {
        color: var(--medical-blue);
        margin: 0 0 0.9rem 0;
        font-weight: 700;
    }

    .guide-step {
        display: flex;
        align-items: flex-start;
        gap: 0.75rem;
        margin-bottom: 0.85rem;
    }

    .guide-step:last-child { margin-bottom: 0; }

    .step-num {
        flex: 0 0 1.75rem;
        height: 1.75rem;
        border-radius: 50%;
        background: var(--medical-blue);
        color: #fff;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.9rem;
    }

    .step-body { color: var(--text-primary); line-height: 1.5; }
    .step-body small { color: var(--text-secondary); }

    kbd {
        display: inline-block;
        min-width: 1.6rem;
        padding: 0.1rem 0.45rem;
        margin: 0 0.1rem;
        border: 1px solid #c8ced6;
        border-bottom-width: 3px;
        border-radius: 6px;
        background: #f1f3f5;
        color: #212529;
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        font-weight: 600;
        text-align: center;
    }

    .paste-hint {
        color: var(--text-secondary);
        font-size: 0.85rem;
        text-align: center;
        margin-top: 0.4rem;
    }

    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>

    <div class="signature">By Md. ECB</div>
    """,
    unsafe_allow_html=True,
)


class Streamlit_YOLOV7(SingleInference_YOLOV7):
    '''
    Streamlit app for bone fracture detection in X-ray images
    '''

    def __init__(self):
        self.logging_main = logging
        self.logging_main.basicConfig(level=self.logging_main.DEBUG)

    def new_yolo_model(self, img_size, path_yolov7_weights, path_img_i, device_i='cpu'):
        '''
        Initialize YOLOv7 model for inference.

        INPUTS:
        img_size: int - YOLOv7 model size (square, e.g., 640 for 640x640)
        path_yolov7_weights: str - Path to YOLOv7 weights file
        path_img_i: str - Path to default image (not used in new design)
        device_i: str - Device to run inference on ('cpu' or 'cuda')

        OUTPUT:
        predicted_bboxes_PascalVOC: list - Detection results with format
                                         (name, x0, y0, x1, y1, score)

        CREDIT:
        YOLOv7: https://github.com/WongKinYiu/yolov7
        @article{wang2022yolov7,
            title={{YOLOv7}: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors},
            author={Wang, Chien-Yao and Bochkovskiy, Alexey and Liao, Hong-Yuan Mark},
            journal={arXiv preprint arXiv:2207.02696},
            year={2022}
        }
        '''
        super().__init__(img_size, path_yolov7_weights, path_img_i, device_i=device_i)

    def init_session_state(self):
        """Initialize Streamlit session state variables."""
        defaults = {
            'current_image': None,   # RGB numpy array being shown/analyzed
            'image_key': None,       # hash of current_image
            'paste_key': None,       # hash of the last pasted image we saw
            'upload_key': None,      # file_id of the last uploaded file we saw
            'result_key': None,      # (image_key, conf) the stored result belongs to
            'predictions': None,
            'result_image': None,
            'clf_result': None,      # second-opinion classifier output
            'clf_error': None,
            'pred_sources': None,  # 'full' or 'tileN' per prediction
        }
        for k, v in defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

    @staticmethod
    def _hash_image(arr):
        return hashlib.sha1(arr.tobytes()).hexdigest() + str(arr.shape)

    def _set_image(self, arr):
        st.session_state.current_image = arr
        st.session_state.image_key = self._hash_image(arr)

    def render_header(self):
        """Render application header."""
        st.markdown(
            """
            <div class="main-header">
                <h1>🦴 Bone Fracture Detection</h1>
                <p>AI-Powered X-Ray Analysis for Medical Professionals</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    def render_sidebar(self):
        """Render sidebar with settings."""
        with st.sidebar:
            st.markdown("### ⚙️ Settings")
            st.divider()

            st.write("**Confidence Threshold**")
            self.conf_selection = st.select_slider(
                'Detection Sensitivity',
                options=[0.05, 0.1, 0.15, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                        0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
                value=0.05,
                format_func=lambda x: f"{x:.2f}"
            )

            self.use_tiles = st.toggle(
                "High-sensitivity scan (tiles)",
                value=True,
                help="Also scans overlapping parts of the image up close and merges the results "
                     "with the whole-image scan. Finds more small fractures but also more false "
                     "alarms, and takes about 4-6x longer. Boxes found only in a tile are drawn in blue."
            )

            self.use_clf = st.toggle(
                "Second opinion (ConvNeXt)",
                value=True,
                help="Adds an image-level fracture probability from a ConvNeXt-Tiny "
                     "classifier trained on adult FracAtlas X-rays (hand, leg, hip, shoulder). "
                     "It never removes YOLO boxes; it only adds a warning when the two disagree."
            )

            st.divider()

            st.markdown("### 📊 Model Info")
            st.info("""
            **Model:** YOLOv7
            **Input Size:** 2560x2560
            **Classes:** Fracture Detection

            Trained on appendicular
            X-ray images.
            """)

            st.divider()
            st.caption("⚠️ **Not for medical diagnosis**")
            st.caption("This tool is for research and educational purposes only.")

    def render_capture_guide(self):
        """Step-by-step guide: screenshot shortcut -> paste -> automatic analysis."""
        st.markdown(
            """
            <div class="guide-card">
                <h4>⚡ Analyze in 3 steps</h4>
                <div class="guide-step">
                    <div class="step-num">1</div>
                    <div class="step-body">
                        Take a screenshot of the X-ray<br>
                        <b>Windows:</b> <kbd>⊞ Win</kbd>+<kbd>Shift</kbd>+<kbd>S</kbd><br>
                        <b>Mac:</b> <kbd>⌘ Cmd</kbd>+<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>4</kbd>
                    </div>
                </div>
                <div class="guide-step">
                    <div class="step-num">2</div>
                    <div class="step-body">
                        Drag a box around the X-ray only<br>
                        <small>It is copied to the clipboard automatically. Leave out names and patient details.</small>
                    </div>
                </div>
                <div class="guide-step">
                    <div class="step-num">3</div>
                    <div class="step-body">
                        Click <b>📋 Paste X-Ray</b>. Analysis starts on its own.<br>
                        <small>You can also right-click an image in the browser → <i>Copy image</i>, or upload a file.</small>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    def get_input_panel(self):
        """Render paste button, file uploader and capture guide.

        A new image (pasted or uploaded) replaces the current one; analysis is
        triggered automatically in main().
        """
        col_guide, col_input = st.columns([3, 2], gap="large")

        with col_guide:
            self.render_capture_guide()

        with col_input:
            paste_result = pbutton(
                label="📋 Paste X-Ray",
                text_color="#ffffff",
                background_color="#004a99",
                hover_background_color="#003366",
                key="paste_btn",
                errors="raise",
            )
            st.markdown('<div class="paste-hint">or upload a file</div>', unsafe_allow_html=True)
            uploaded_img = st.file_uploader(
                '📁 Upload X-Ray Image',
                type=['jpg', 'jpeg', 'png'],
                label_visibility="collapsed"
            )

        # The paste component keeps returning its last image on every rerun, so
        # only react when the pasted image actually changes.
        if paste_result.image_data is not None:
            arr = np.array(paste_result.image_data.convert('RGB'))
            key = self._hash_image(arr)
            if key != st.session_state.paste_key:
                st.session_state.paste_key = key
                self._set_image(arr)

        if uploaded_img is not None and uploaded_img.file_id != st.session_state.upload_key:
            st.session_state.upload_key = uploaded_img.file_id
            img = Image.open(BytesIO(uploaded_img.getvalue()))
            self._set_image(np.array(img.convert('RGB')))

        return st.session_state.current_image

    def render_empty_state(self):
        """Render empty state when no image is provided yet."""
        st.markdown(
            """
            <div class="input-card">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🩻</div>
                <h3 style="color: var(--text-primary); margin-bottom: 0.25rem;">
                    Waiting for an X-ray
                </h3>
                <p style="color: var(--text-secondary); margin: 0;">
                    Results appear here automatically after you paste or upload an image.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    def run_prediction(self):
        """Run YOLOv7 inference on the current image and store the result."""
        self.conf_thres = self.conf_selection

        rgb = st.session_state.current_image
        with st.spinner('🤖 Analyzing X-ray...' + (' (high-sensitivity scan)' if self.use_tiles else '')):
            with torch.inference_mode():
                dets = tiled_inference.detect(self, rgb, tiles=self.use_tiles)

        # Same layout as before: (name, x0, y0, x1, y1, score), now in original image pixels
        st.session_state.predictions = [[d["label"], *d["box"], d["confidence"]] for d in dets]
        st.session_state.pred_sources = [d["source"] for d in dets]
        st.session_state.result_image = Image.fromarray(tiled_inference.draw(rgb, dets)).convert('RGB')

        st.session_state.clf_result = None
        st.session_state.clf_error = None
        if self.use_clf:
            try:
                st.session_state.clf_result = load_classifier().predict(st.session_state.current_image)
            except Exception as e:  # the app keeps working with YOLO alone
                self.logging_main.exception("Second-opinion classifier failed")
                st.session_state.clf_error = str(e)

        st.session_state.result_key = self._result_key()

    def _result_key(self):
        return (st.session_state.image_key, self.conf_selection, self.use_clf, self.use_tiles)

    def display_results(self):
        """Display detection results in dashboard format."""
        if st.session_state.predictions is None:
            return

        predictions = st.session_state.predictions

        # Calculate metrics
        fracture_count = len(predictions)
        avg_confidence = np.mean([p[-1] for p in predictions]) * 100 if predictions else 0
        max_confidence = np.max([p[-1] for p in predictions]) * 100 if predictions else 0

        # Status based on YOLO boxes plus the second-opinion classifier
        clf = st.session_state.clf_result
        code, status, explanation = combine(fracture_count, clf)
        flagged = code in ("agree_fracture", "yolo_fracture", "clf_fracture") or (code == "yolo_only" and fracture_count > 0)
        status_color = "🔴" if flagged else ("🟡" if code == "unsure" else "🟢")

        # Display metrics row
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(label="Fractures Found", value=fracture_count, delta="Detected" if fracture_count > 0 else "Clear")

        with col2:
            st.metric(label="Avg. Confidence", value=f"{avg_confidence:.1f}%")

        with col3:
            st.metric(label="Max Confidence", value=f"{max_confidence:.1f}%")

        with col4:
            st.metric(label="Status", value=status, delta=status_color if flagged or code == "unsure" else "✓ Clear")

        if clf is not None:
            msg = (f"**Second opinion (ConvNeXt):** fracture probability **{clf['probability'] * 100:.0f}%**. "
                   f"{explanation}")
            if code == "clf_fracture":
                st.warning("⚠️ " + msg)
            elif code in ("yolo_fracture", "unsure"):
                st.info(msg)
            else:
                st.caption(msg)
        elif st.session_state.clf_error:
            st.caption(f"Second opinion unavailable: {st.session_state.clf_error}")

        # Side-by-side images
        st.markdown("### 🔍 Comparison View")
        cam = clf.get("cam") if clf is not None else None
        show_heat = False
        if cam is not None:
            show_heat = st.toggle(
                "Show heatmap (Grad-CAM)",
                value=False,
                key="show_heatmap",
                help="Colours the areas the ConvNeXt classifier relied on for its fracture "
                     "probability (red = most). It is coarse (12x12) and is not a fracture "
                     "location; YOLO boxes stay on top. Switching it does not re-run the analysis."
            )
        result_view = st.session_state.result_image
        if show_heat:
            # Harita önce grafiye, kutular sonra üstüne: kutular renk almaz.
            sources = st.session_state.get("pred_sources") or ["full"] * len(predictions)
            dets = [{"label": p[0], "box": p[1:5], "confidence": p[-1], "source": s}
                    for p, s in zip(predictions, sources)]
            result_view = tiled_inference.draw(heatmap_overlay(st.session_state.current_image, cam), dets)
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Original X-Ray")
            st.image(
                st.session_state.current_image,
                use_container_width=True,
                output_format="auto"
            )

        with col2:
            st.markdown("#### AI Detection" + (" + Heatmap" if show_heat else ""))
            st.image(
                result_view,
                use_container_width=True,
                output_format="auto"
            )
            if show_heat:
                st.caption("Heatmap: where the classifier looked, not where the fracture is.")

        # Detailed results expander
        if predictions:
            with st.expander("📋 Detailed Detection Results"):
                # Create data for table
                table_data = []
                sources = st.session_state.get("pred_sources") or ["full"] * len(predictions)
                for i, (pred, src) in enumerate(zip(predictions, sources), 1):
                    table_data.append({
                        "#": i,
                        "Class": pred[0],
                        "Confidence": f"{pred[-1] * 100:.2f}%",
                        "Found in": "whole image" if src == "full" else f"close-up {src[4:]}",
                        "Bounding Box": f"({pred[1]:.0f}, {pred[2]:.0f}) → ({pred[3]:.0f}, {pred[4]:.0f})"
                    })

                # Display as table
                st.table(table_data)
        elif code in ("agree_clear", "yolo_only"):
            st.success("✅ No fractures detected in the uploaded X-ray image.")

    def main(self):
        """Main application flow: new image -> automatic analysis -> results."""
        self.init_session_state()
        self.render_header()
        self.render_sidebar()

        self.get_input_panel()

        if st.session_state.current_image is None:
            st.markdown("")
            self.render_empty_state()
            return

        # Analyze automatically whenever the image or the threshold changes.
        if st.session_state.result_key != self._result_key():
            self.run_prediction()

        st.markdown("---")
        self.display_results()



if __name__ == '__main__':
    app = Streamlit_YOLOV7()

    # INPUTS for YOLOv7
    img_size = 2560
    path_yolov7_weights = "weights/best.pt"
    path_img_i = ""  # Empty - no default image

    # Initialize model
    app.new_yolo_model(img_size, path_yolov7_weights, path_img_i)
    app.conf_thres = 0.05

    # Load the YOLOv7 model
    app.load_model()

    # Run the app
    app.main()
