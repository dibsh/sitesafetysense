# 🏗️ SiteSense – Smarter Construction Safety

**An AI-powered construction safety monitoring application using computer vision to detect workers, assess PPE compliance, and generate safety insights.**

SiteSense uses **YOLO26n** to analyse uploaded construction site images, identifying workers and their Personal Protective Equipment (PPE), including safety helmets and high-visibility vests.

## ✨ Key Features

- **Object Detection:** Identifies workers, helmets, missing helmets, vests, and missing vests.
- **PPE Compliance Assessment:** Evaluates individual workers based on detected PPE.
- **Safety Statistics:** Summarises worker counts and overall compliance rates.
- **Safety Insights:** Identifies potential PPE violations and generates recommendations.
- **Interactive Dashboard:** Displays annotated images, detection results, and safety analysis.

## 🧠 Model Information

- **Architecture:** YOLO26n (Nano)
- **Framework:** Ultralytics
- **Classes:** `person`, `helmet`, `no-helmet`, `vest`, `no-vest`


## 🛠️ Technology Stack

- Python
- YOLO26n / Ultralytics
- Streamlit
- Poetry

## 🚀 Getting Started 

### Streamlit Simulation

Streamlit link: [SiteSense Website](https://moviediscovery-cinemind.streamlit.app/#cine-mind)

### Local Installation

**1. Clone the repository**

```

**2. Install dependencies**

```bash
poetry install
```

**3. Run the application**

```bash
poetry run streamlit run src/purwa_yolo/main.py
```

## 📌 Project Note

SiteSense is a prototype for AI-assisted construction safety monitoring. Its results and recommendations are intended to support, not replace, professional safety inspections. Further improvements still required.

**From object detection to actionable safety insights.**