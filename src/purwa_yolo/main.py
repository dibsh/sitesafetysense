import numpy as np
import streamlit as st
import supervision as sv
from ultralytics import YOLO
from PIL import Image 
from io import BytesIO
from pathlib import Path
from collections import Counter

# Get project root directory (2 levels up from this file)
PROJECT_ROOT = Path(__file__).parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Cache model loading - models are loaded only once per type
@st.cache_resource
def load_model(model_name: str):
    """Load YOLO model with caching for performance"""
    model_path = MODELS_DIR / model_name
    return YOLO(str(model_path))

# Cache annotators - reuse same annotator objects
@st.cache_resource
def get_annotators():
    """Get cached annotator objects"""
    return sv.BoxAnnotator(), sv.LabelAnnotator()

def detector_pipeline_pillow(image_bytes, model):
    """Optimized detection pipeline"""
    # Load and convert image
    pil_image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image_np_rgb = np.array(pil_image)
    
    # Run inference
    results = model(
        image_np_rgb,
        conf=0.25, 
        verbose=False
    )[0] 
    detections = sv.Detections.from_ultralytics(results).with_nms()
    
    # Get cached annotators
    box_annotator, label_annotator = get_annotators()
    
    # Annotate image
    annotated_image = pil_image.copy()
    annotated_image = box_annotator.annotate(scene=annotated_image, detections=detections)
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections)
    annotated_image_np = np.asarray(annotated_image)
    
    # Optimized class counting using Counter
    class_names = detections.data.get("class_name", [])
    classcounts = dict(Counter(class_names))
    
    return annotated_image_np, classcounts, detections

def analyse_ppe(detections):

    # Store each detected person's PPE information
    workers = []

    # Get class names from detections
    class_names = detections.data.get("class_name", [])

    # Get bounding boxes
    boxes = detections.xyxy

    # Loop through every detected person
    for i, class_name in enumerate(class_names):

        if class_name == "person":

            person_box = boxes[i]

            worker = {
                "worker_id": len(workers) + 1,
                "helmet": "Not detected",
                "vest": "Not detected"
            }

            # Check other detections against this person
            for j, other_class in enumerate(class_names):

                if other_class in ["helmet", "no-helmet",
                                   "vest", "no-vest"]:

                    other_box = boxes[j]

                    # Calculate the centre of the PPE bounding box
                    center_x = (other_box[0] + other_box[2]) / 2
                    center_y = (other_box[1] + other_box[3]) / 2

                    # Check if PPE centre is inside person box
                    if (person_box[0] <= center_x <= person_box[2] and
                        person_box[1] <= center_y <= person_box[3]):

                        if other_class in ["helmet", "no-helmet"]:
                            worker["helmet"] = other_class

                        elif other_class in ["vest", "no-vest"]:
                            worker["vest"] = other_class

            workers.append(worker)

            # Determine each worker's PPE compliance
            for worker in workers:

                if worker["helmet"] == "helmet" and worker["vest"] == "vest":
                    worker["status"] = "Compliant"

                elif worker["helmet"] == "Not detected" or worker["vest"] == "Not detected":
                    worker["status"] = "Incomplete Detection"

                else:
                    worker["status"] = "Non-Compliant"

    return workers

def calculate_safety_statistics(workers):

    total_workers = len(workers)

    compliant_workers = sum(
        1 for worker in workers
        if worker["status"] == "Compliant"
    )

    non_compliant_workers = sum(
        1 for worker in workers
        if worker["status"] == "Non-Compliant"
    )

    incomplete_workers = sum(
        1 for worker in workers
        if worker["status"] == "Incomplete Detection"
    )

    # Calculate compliance percentage
    if total_workers > 0:
        compliance_rate = (compliant_workers / total_workers) * 100
    else:
        compliance_rate = 0

    return {
        "total_workers": total_workers,
        "compliant_workers": compliant_workers,
        "non_compliant_workers": non_compliant_workers,
        "incomplete_workers": incomplete_workers,
        "compliance_rate": compliance_rate
    }

def generate_safety_recommendations(workers):

    recommendations = []

    for worker in workers:

        worker_id = worker["worker_id"]

        # Helmet violation
        if worker["helmet"] == "no-helmet":
            recommendations.append({
                "worker": worker_id,
                "issue": "Missing Safety Helmet",
                "severity": "High",
                "recommendation": "Ensure the worker wears an approved safety helmet."
            })

        # Vest violation
        if worker["vest"] == "no-vest":
            recommendations.append({
                "worker": worker_id,
                "issue": "Missing Safety Vest",
                "severity": "Medium",
                "recommendation": "Ensure the worker wears a high-visibility safety vest."
            })

        # Incomplete detection
        if worker["status"] == "Incomplete Detection":
            recommendations.append({
                "worker": worker_id,
                "issue": "Incomplete PPE Detection",
                "severity": "Review",
                "recommendation": "Review the image to verify whether the worker is wearing the required PPE."
            })

    return recommendations

# --- Bagian Streamlit Utama ---


# Dashboard styling

st.markdown("""
<style>
.stApp {
    background-color: #F4F6F8;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1500px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* General text */
p, li, label {
    font-size: 13px !important;
}

/* Main section heading */
h2 {
    font-size: 21px !important;
    font-weight: 650 !important;
}

/* Three dashboard column headings */
h3 {
    font-size: 16px !important;
    font-weight: 600 !important;
}

/* Smaller result headings */
.stMarkdown h4 {
    font-size: 14px !important;
    font-weight: 600 !important;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    font-size: 11px !important;
}

/* Metric values */
[data-testid="stMetricValue"] {
    font-size: 19px !important;
}

/* Metric descriptions */
[data-testid="stMetricDelta"] {
    font-size: 11px !important;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E5E9EF;
    padding: 12px;
    border-radius: 10px;
}

[data-testid="stMetricLabel"] {
    font-size: 12px;
}

[data-testid="stMetricValue"] {
    font-size: 23px;
}

.stButton button {
    border-radius: 8px;
    font-weight: 600;
    min-height: 42px;
}

[data-testid="stFileUploader"] {
    background-color: white;
    border-radius: 10px;
}

[data-testid="stAlert"] {
    border-radius: 8px;
}

/* Dashboard column headings */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8EE;
    border-radius: 12px;
}

/* Column heading colours */
.dashboard-upload {
    background-color: #EAF3FA;
    border-left: 4px solid #4385B5;
}

.dashboard-detection {
    background-color: #E8F5F3;
    border-left: 4px solid #238B8E;
}

.dashboard-analysis {
    background-color: #EDF0F8;
    border-left: 4px solid #526A9B;
}

.dashboard-heading {
    padding: 10px 12px;
    border-radius: 7px;
    font-size: 15px;
    font-weight: 650;
    color: #243746;
    margin-bottom: 14px;
}

</style>
""", unsafe_allow_html=True)


# App header

st.markdown("""
<div style="
    background-color: white;
    padding: 22px 26px;
    border-radius: 12px;
    border-left: 5px solid #238B8E;
    margin-bottom: 24px;
">
    <h1 style="
        font-size: 30px;
        font-weight: 750;
        color: #243746;
        margin: 0;
    ">
        🏗️ SiteSense
    </h1>
    <p style="
        font-size: 16px;
        font-weight: 600;
        color: #238B8E;
        margin: 3px 0 8px 0;
    ">
        Smarter Construction Safety.
    </p>
    <p style="
        font-size: 13px;
        color: #6B7785;
        margin: 0;
    ">
        AI-powered construction site monitoring, PPE detection,
        and safety compliance assessment.
    </p>
</div>
""", unsafe_allow_html=True)


# Main heading

st.markdown("""
<div style="margin-bottom: 20px;">
    <h2 style="font-size: 22px; margin-bottom: 4px;">
        Object Detection & Safety Analysis
    </h2>
    <p style="color: #7B8794; margin-top: 0;">
        Upload a construction site image to detect workers,
        evaluate their PPE compliance and generate a safety insight report.
    </p>
</div>
""", unsafe_allow_html=True)

# # Multiple model selection (Made as comment now, was used for comparison of several trained models)

# st.markdown("### ⚙️ Model Configuration")

# model_files = [
#     file.name for file in MODELS_DIR.glob("*.pt")
# ]

# if not model_files:
#     st.error("No trained models found in the models folder.")
#     st.stop()

# selected_model = st.selectbox(
#     "Select trained model",
#     model_files
# )

# with st.spinner(f"Loading {selected_model}..."):
#     model = load_model(selected_model)

# st.success(f"Model loaded: {selected_model}")

# Singular model selection
# Load trained model
MODEL_NAME = "last_constructionv2.pt"
model = load_model(MODEL_NAME)

# Initialise session state

if "detection_results" not in st.session_state:
    st.session_state.detection_results = None


# Dashboard columns

left_col, middle_col, right_col = st.columns(
    [1, 1.3, 1.3],
    gap="medium"
)


# Image upload
with left_col:
    with st.container(border=True):

        st.markdown("""
        <div class="dashboard-heading dashboard-upload">
            📤 Image Upload
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose construction site image",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded_file is not None:

            st.image(
                uploaded_file,
                caption="Original Image",
                width="stretch"
            )

            if st.button(
                "🔍 Detect Objects",
                type="primary",
                width="stretch"
            ):

                bytes_data = uploaded_file.getvalue()

                with st.spinner("Analysing construction site..."):

                    annotated_image_rgb, classcounts, detections = (
                        detector_pipeline_pillow(bytes_data, model)
                    )

                    workers = analyse_ppe(detections)

                    statistics = calculate_safety_statistics(workers)

                    recommendations = generate_safety_recommendations(workers)

                    st.session_state.detection_results = {
                        "image": annotated_image_rgb,
                        "classcounts": classcounts,
                        "workers": workers,
                        "statistics": statistics,
                        "recommendations": recommendations
                    }

                st.success("Image analysis completed!")


# Retrieve results
results = st.session_state.detection_results


# Detection results

with middle_col:
    with st.container(border=True):

        st.markdown("""
        <div class="dashboard-heading dashboard-analysis">
            🎯 Object Detection
        </div>
        """, unsafe_allow_html=True)

        if results is not None:

            st.image(
                results["image"],
                caption="Detected Objects",
                width="stretch"
            )

            # Function for showing results
            def display_stat_card(title, value, bg_color, accent_color, height=85):
                st.markdown(
                    f"""
                    <div style="
                        background-color: {bg_color};
                        border-top: 3px solid {accent_color};
                        border-radius: 8px;
                        padding: 8px 6px;
                        height: {height}px;
                        display: flex;
                        flex-direction: column;
                        justify-content: center;
                        align-items: center;
                        text-align: center;
                        box-sizing: border-box;
                    ">
                        <div style="
                            font-size: 10px;
                            line-height: 1.2;
                            height: 24px;
                            display: flex;
                            align-items: center;
                            justify-content: center;
                            overflow-wrap: anywhere;
                            color: #526A7A;
                        ">
                            {title}
                        </div>
                        <div style="
                            font-size: 20px;
                            font-weight: 700;
                            color: #34495E;
                        ">
                            {value}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Object detection counts
            classcounts = results["classcounts"]
            st.markdown("#### Detected Objects")

            display_stat_card("Person", classcounts.get("person", 0), "#F0F5F8", "#527D96", height=55)

            display_stat_card("Helmet", classcounts.get("helmet", 0), "#EDF4F5", "#527F83", height=55)

            display_stat_card("No Helmet", classcounts.get("no-helmet", 0), "#F0F5F8", "#527D96", height=55)

            display_stat_card("Safety Vest", classcounts.get("vest", 0), "#EDF4F5", "#527F83", height=55)

            display_stat_card("No Safety Vest", classcounts.get("no-vest", 0), "#F0F5F8", "#527D96", height=55)

        else:

            st.info(
                "Detection results will appear here after "
                "you upload an image and run detection."
            )


# Safety analysis

with right_col:
    with st.container(border=True):

        st.markdown("""
        <div class="dashboard-heading dashboard-analysis">
            📊 Safety Analysis
        </div>
        """, unsafe_allow_html=True)

        if results is not None:

            st.markdown("#### 👷 Worker PPE Compliance")

            if results["workers"]:

                for worker in results["workers"]:

                    # Assign status indicator
                    if worker["status"] == "Compliant":
                        status_icon = "🟢"

                    elif worker["status"] == "Non-Compliant":
                        status_icon = "🔴"

                    else:
                        status_icon = "🟡"

                    # Compact expandable worker section
                    with st.expander(
                        f"👷 Worker {worker['worker_id']}  |  "
                        f"{status_icon} {worker['status']}",
                        expanded=False
                    ):

                        helmet_col, vest_col = st.columns(2)

                        with helmet_col:
                            st.caption("HELMET")
                            st.write(worker["helmet"])

                        with vest_col:
                            st.caption("SAFETY VEST")
                            st.write(worker["vest"])

            else:
                st.info("No workers detected in this image.")

            # Overall Safety Statistics

            statistics = results["statistics"]

            st.markdown("#### Overall Safety Statistics")

            # Statistics cards
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                display_stat_card(
                    "Total Workers",
                    statistics["total_workers"],
                    "#EAF2F8",
                    "#4385B5"
                )

            with col2:
                display_stat_card(
                    "Compliant",
                    statistics["compliant_workers"],
                    "#E9F5EF",
                    "#31966A"
                )

            with col3:
                display_stat_card(
                    "Non-Compliant",
                    statistics["non_compliant_workers"],
                    "#FBEDEC",
                    "#D66B65"
                )

            with col4:
                display_stat_card(
                    "Incomplete Detection",
                    statistics["incomplete_workers"],
                    "#F8F2E6",
                    "#C49A43"
                )


            # PPE Compliance Rate

            compliance_rate = statistics["compliance_rate"]
            progress = min(max(compliance_rate, 0), 100)

            if compliance_rate >= 80:
                status_text = "Good PPE compliance"
                status_color = "#27845C"

            elif compliance_rate >= 50:
                status_text = "PPE compliance needs improvement"
                status_color = "#A47A2E"

            else:
                status_text = "Poor PPE compliance"
                status_color = "#C4514B"


            st.markdown("#### PPE Compliance Rate")

            # Circular compliance indicator
            st.markdown(
                f"""
            <div style="background:#F0F6F6; border:1px solid #DCE9E8; border-radius:10px; padding:16px; display:flex; align-items:center; gap:18px;">
            <div style="width:86px; height:86px; min-width:86px; border-radius:50%; background:conic-gradient(#238B8E {progress * 3.6}deg, #DCE6E5 {progress * 3.6}deg); display:flex; align-items:center; justify-content:center;">
            <div style="width:68px; height:68px; border-radius:50%; background:#F0F6F6; display:flex; align-items:center; justify-content:center; font-size:17px; font-weight:750; color:#238B8E;">
            {compliance_rate:.1f}%
            </div>
            </div>
            <div style="flex:1;">
            <strong style="font-size:14px; color:#34495E;">Overall Compliance</strong>
            <p style="font-size:12px; color:#6B7785; margin:5px 0;">
            {statistics["compliant_workers"]} out of {statistics["total_workers"]} workers compliant
            </p>
            <p style="font-size:12px; font-weight:650; color:{status_color}; margin:7px 0 0 0;">
            {status_text}
            </p>
            </div>
            </div>
            """,
                unsafe_allow_html=True
            )



            st.markdown("#### 🚨 Safety Alerts & Recommendations")

            recommendations = results["recommendations"]

            if recommendations:

                for item in recommendations:

                    message = (
                        f"Worker {item['worker']}: {item['issue']}\n\n"
                        f"Action: {item['recommendation']}"
                    )

                    if item["severity"] == "High":
                        st.error(message)

                    elif item["severity"] == "Medium":
                        st.warning(message)

                    else:
                        st.info(message)

            else:

                st.success(
                    "No PPE violations detected. "
                    "All workers with complete detections are compliant."
                )

        else:

            st.info(
                "Worker compliance, safety statistics, "
                "and recommendations will appear here."
            )
