# CNN Image Classification (MNIST) & Streamlit Application

**Unlox AIML Minor Project 7** — Varun D Sawalkar

This repository contains the complete single-file Python implementation (`Varun_D_Sawalkar_CNN_Streamlit_Project.py`), the 6-page PDF report (`docs/Varun_D_Sawalkar_CNN_Streamlit_Report.pdf`), and ready-to-deploy configurations for **GitHub**, **Vercel**, and **Streamlit Community Cloud**.

---

## Project Overview

| Part | Description | Key Verified Results |
| :--- | :--- | :--- |
| **Part A — CNN (MNIST)** | PyTorch `MNISTConvNet` (2 Conv+BN+ReLU+MaxPool blocks, Dropout 0.25, 105,962 params) trained for 6 epochs on 50,000 train / 10,000 val / 10,000 test images | **98.96% Test Accuracy** (9,896 / 10,000 correct), Test Loss `0.0317`, Val Accuracy `98.88%` |
| **Part B — Streamlit App** | Interactive **Student Marks & SGPA Performance Calculator** with 10-point grading, validation guardrails, KPI cards, bar chart, and `.txt` export | Verified valid run (`411/500`, `82.20%`, `8.83 SGPA`) & invalid-input handling with zero crashes |

---

## Repository Structure

```text
.
├── Varun_D_Sawalkar_CNN_Streamlit_Project.py   # Single-file submission (Part A + Part B)
├── index.html                                  # Vercel-ready interactive web app + CNN showcase
├── vercel.json                                 # Vercel routing configuration
├── requirements.txt                            # Lightweight deps for Streamlit Community Cloud
├── requirements-cnn.txt                        # Full local deps (includes PyTorch + TorchVision)
├── .streamlit/config.toml                      # Streamlit theme & headless server config
├── .gitignore                                  # Excludes datasets, caches, and virtualenvs
├── LICENSE                                     # MIT License
├── docs/
│   └── Varun_D_Sawalkar_CNN_Streamlit_Report.pdf
└── assets/                                     # Verified high-DPI CNN evaluation figures
```

---

## Run Locally

### 1. Install dependencies
```bash
pip install -r requirements-cnn.txt
```

### 2. Run Part A (CNN Training & Evaluation)
```bash
python Varun_D_Sawalkar_CNN_Streamlit_Project.py --epochs 6
```

### 3. Run Part B (Streamlit Web App)
```bash
streamlit run Varun_D_Sawalkar_CNN_Streamlit_Project.py
```

---

## Deploy to GitHub

```bash
git init
git add .
git commit -m "Add Unlox AIML Minor Project 7 (MNIST CNN + Streamlit App)"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

---

## Deploy to Vercel (Instant Live Web App)

> **Note:** Streamlit requires persistent WebSockets and cannot run natively on Vercel's stateless serverless runtime. This repository includes a matching `index.html` + `vercel.json` web build (with the exact same SGPA calculator logic, validation rules, and verified MNIST CNN results) so Vercel deploys cleanly in seconds.

1. Go to [vercel.com/new](https://vercel.com/new) and import your GitHub repository.
2. Keep **Framework Preset** as `Other` and leave Build Command empty.
3. Click **Deploy** — your live `.vercel.app` site will go live immediately.

---

## Deploy the Python Streamlit App (Streamlit Community Cloud)

1. Go to [share.streamlit.io](https://share.streamlit.io/) and connect your GitHub repository.
2. Set **Main file path** to `Varun_D_Sawalkar_CNN_Streamlit_Project.py`.
3. Click **Deploy** (it automatically installs `requirements.txt` and applies `.streamlit/config.toml`).
