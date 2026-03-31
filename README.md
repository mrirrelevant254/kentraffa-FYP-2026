# 🚦 KenTraffa — Computer Vision-Based Adaptive Traffic Management System

**Geofry Mwangi Burugu | SC200/0397/2022**  
**Murang'a University of Technology | FYP 2026**

---

## 📋 Overview

KenTraffa is a fully indigenous, open-source, computer vision-based adaptive
traffic signal control system designed for Kenyan urban intersections.
It uses YOLOv8 to detect vehicles in real time and dynamically allocates
green time proportional to detected vehicle demand — replacing obsolete
fixed-time controllers.

### Key Results (SUMO Simulation)
| Metric | Fixed-Time | KenTraffa Adaptive | Improvement |
|--------|-----------|-------------------|-------------|
| Avg Wait Time | 5.72s | 3.18s | **44.4% ↓** |
| Avg Queue Length | 11.79 | 8.72 | **26.0% ↓** |

---

## 🗂️ Project Structure
```
KenTraffa-FYP-2026/
├── detection/          # YOLOv8 vehicle detection module
├── control/            # Adaptive signal control algorithm
├── dashboard/          # Streamlit live dashboard
├── simulation/         # SUMO/TraCI simulation & evaluation
├── utils/              # Zone counter and helpers
├── models/             # YOLO model weights
├── data/               # Video footage
├── config.py           # Central configuration
└── main.py             # Single entry point
```

---

## ⚙️ Setup

### Requirements
- Python 3.10+
- SUMO 1.18+ (for simulation only)

### Installation
```bash
# Clone the repository
git clone https://github.com/mrirrelevant254/KenTraffa-FYP-2026.git
cd KenTraffa-FYP-2026

# Create virtual environment
py -3.10 -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Linux/Mac

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

## 🚀 Usage
```bash
# Launch live dashboard (recommended)
python main.py --mode dashboard

# Run detection on video file
python main.py --mode detect

# Run SUMO simulation evaluation
python main.py --mode simulate

# Visualize simulation results
python main.py --mode results
```

---

## 🧠 System Architecture
```
Camera Feed → YOLOv8 Detection → Zone Counter → Adaptive Controller → Signal Output
                                      ↑                    ↓
                               Vehicle Counts      Green Time Allocation
                               (N/S/E/W)          (proportional demand)
```

### Key Features
- **Real-time detection** of 5 Kenyan vehicle classes (car, matatu, boda-boda, truck, bicycle)
- **Fairness-aware** green time allocation proportional to demand
- **Emergency vehicle pre-emption** — immediate green for ambulances
- **Anti-starvation** — no direction waits more than 2× MAX_GREEN
- **Pedestrian clearance** enforcement on every phase
- **Solar/battery resilient** — designed for Kenya's power supply challenges

---

## 📊 Results

![Simulation Results](simulation/results/kentraffa_results.png)

---

## 📚 Tech Stack

| Component | Technology |
|-----------|-----------|
| Detection | YOLOv8n (Ultralytics) |
| Computer Vision | OpenCV 4.9 |
| Deep Learning | PyTorch 2.x |
| Simulation | SUMO 1.18 + TraCI |
| Dashboard | Streamlit |
| Hardware Target | NVIDIA Jetson / Raspberry Pi 5 |

---

## 📄 License

MIT License — free to use, modify, and deploy.

---

## 🙏 Acknowledgements

Supervisor: Mr. Tirus  
Department of Computer Science, Murang'a University of Technology  
Dedicated to every matatu driver and boda-boda rider stuck in Nairobi traffic.