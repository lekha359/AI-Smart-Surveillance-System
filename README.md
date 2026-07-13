# AI Smart Surveillance System

> **An AI-powered real-time surveillance solution for intelligent person detection, occupancy analytics, and suspicious activity monitoring using YOLOv8 and OpenCV.**

---

## Overview

AI Smart Surveillance System is a computer vision-based surveillance platform designed to automate real-time monitoring using deep learning.

The system detects and tracks individuals from a live video stream, performs entry and exit analytics, estimates occupancy, and identifies suspicious interactions based on spatial proximity.

The solution aims to reduce manual surveillance effort while improving situational awareness and enabling faster security response.

---

## Problem Statement

Traditional CCTV surveillance requires continuous human monitoring, making it difficult to identify suspicious activities promptly and accurately.

This project addresses these limitations by integrating artificial intelligence into surveillance workflows, enabling automated monitoring, occupancy analysis, and intelligent event detection.

---

## Key Features

- Real-Time Person Detection
- Multi-Object Tracking using YOLOv8
- Entry and Exit Counting
- Live Occupancy Estimation
- Distance-Based Suspicious Activity Detection
- Last-Seen Position Tracking
- Visual Alert Generation
- Real-Time Monitoring Dashboard

---

## Technology Stack

| Category | Technology |
|----------|------------|
| Language | Python |
| Computer Vision | OpenCV |
| Deep Learning | YOLOv8 |
| Framework | Ultralytics |
| Numerical Computing | NumPy |

---

## System Workflow

```text
Live Camera
      │
      ▼
OpenCV Video Capture
      │
      ▼
YOLOv8 Person Detection
      │
      ▼
Object Tracking
      │
      ├───────────────┐
      ▼               ▼
Entry/Exit Count   Occupancy Analytics
      │               │
      └──────┬────────┘
             ▼
Suspicious Activity Detection
             │
             ▼
Alert Generation
             │
             ▼
Live Surveillance Dashboard
```

---

## Project Structure

```
AI-Smart-Surveillance-System
│
├── assets/
│   ├── detection.png
│   ├── suspicious.png
│   └── alert.png
│
├── detect.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/lekha359/AI-Smart-Surveillance-System.git
```

Navigate into the project directory

```bash
cd AI-Smart-Surveillance-System
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python detect.py
```

---

## Results

### Person Detection

![Detection](assets/detection.png)

### Suspicious Activity Detection

![Suspicious](assets/suspicious.png)

### Alert Generation

![Alert](assets/alert.png)

---

## Applications

- Smart Surveillance
- Campus Security
- Corporate Offices
- Retail Stores
- Shopping Malls
- Airports
- Railway Stations
- Public Infrastructure

---

## Future Enhancements

- Face Recognition
- Weapon Detection
- Fire and Smoke Detection
- Multi-Camera Integration
- Cloud-Based Monitoring
- Mobile Alert System
- Automated Incident Logging

---

## Author

**Lekha**

Developed as part of the **HackZen 2026** Hackathon.

---

## License

This project is intended for academic and research purposes.
