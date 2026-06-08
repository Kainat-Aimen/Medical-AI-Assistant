# 🏥 Medical AI Assistant

An AI-powered medical imaging assistant that leverages deep learning to analyze 
MRI scans, CT scans, and X-rays for fracture detection — built to support 
diagnostic workflows using computer vision.

---

## 🧠 Models

Three trained models are hosted on Hugging Face:
👉 [Kainat-Saleem/ai-health-assistant](https://huggingface.co/Kainat-Saleem/ai-health-assistant)

| Model | File | Size | Purpose |
|-------|------|------|---------|
| MRI Analyzer | `best_mri_model.h5` | 110 MB | MRI scan classification |
| CT Scan Analyzer | `ct_scan_final_best.h5` | 108 MB | CT scan analysis |
| Fracture Detector | `fracture_model_resnet50.h5` | 99.7 MB | Bone fracture detection (ResNet50) |

---

## 🛠️ Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow / Keras
- **Architecture:** ResNet50 (transfer learning)
- **Model Format:** HDF5 (.h5)
- **Model Hosting:** Hugging Face Hub

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Kainat-Aimen/Medical-AI-Assistant.git
cd Medical-AI-Assistant
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download models from Hugging Face
```python
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="Kainat-Saleem/ai-health-assistant",
    filename="fracture_model_resnet50.h5"
)
```

### 4. Run the assistant
```bash
python app.py
```

---

## 📁 Project Structure

```
Medical-AI-Assistant/
├── app.py                  # Main application
├── gemini_helper.py        # Gemini API integration
├── gradcam_helper.py       # Grad-CAM visualization
├── requirements.txt        # Dependencies
└── templates/
    └── index.html          # Frontend UI
```

## 👤 Author

**Kainat Aimen Saleem**  
🔗 [GitHub](https://github.com/Kainat-Aimen) | 
[LinkedIn](https://www.linkedin.com/in/kainat-aimen-saleem) | 
[Hugging Face](https://huggingface.co/Kainat-Saleem)
