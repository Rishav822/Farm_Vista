# 🌾 FarmVista: Farming with Foresight

**FarmVista** is an advanced AI-driven agricultural platform designed to empower farmers with data-backed insights. By leveraging Machine Learning, Computer Vision, and Time-Series Forecasting, FarmVista helps farmers maximize yields, prevent crop gluts, and ensure sustainable income.

---

## 🚀 Project Vision
The core mission of FarmVista is to transition modern farming from "price-chasing" to "risk-aware" decision-making. We aim to combat oversupply, reduce food waste, and stabilize the agricultural economy through localized, data-driven recommendations.

---

## ✨ Key Features & Modules

### 1. 🚜 Smart Crop Recommendation
Uses an optimized **Random Forest & XGBoost** ensemble model to recommend the most suitable crops based on:
- **Soil Parameters**: Nitrogen (N), Phosphorous (P), Potassium (K), and pH levels.
- **Climate Data**: Temperature, Humidity, and Rainfall patterns.
- **Economic In-fill**: Models engineered to consider district-specific historical data.

### 2. 🔍 Real-time Plant Disease Detection
Leverages a **State-of-the-art ResNet18 (Deep Learning)** model to identify plant diseases from images.
- **Instant Diagnosis**: Detects diseases with high confidence scores.
- **Remedies & Prevention**: Provides tailored treatment plans and long-term prevention strategies.
- **Interactive UI**: Seamless camera integration for field-side scanning.

### 3. 🧪 Soil Type Classification
A dual-method approach to soil analysis:
- **Physical Traits**: Classifies soil (Black, Red, Loamy, etc.) using Decision Trees based on color, texture, and drainage.
- **Chemical Traits**: Infers fertility and acidity (Acidic/Neutral/Alkaline) from pH and NPK values.

### 4. 📈 Market Demand Forecasting
Powered by **Facebook Prophet**, this module predicts future crop demand.
- **Trend Analysis**: Visualizes market demand cycles over a 6-month horizon.
- **Glut Prevention**: Detects signs of oversupply in local markets and suggests redirection to stable alternative districts.

### 5. 🌍 Multi-lingual & Inclusive Design
- **Native Support**: Integrated translation engine for local languages.
- **Voice Features**: Speech-to-text capabilities for hands-free interaction in the field.
- **Premium UI**: Modern, glassmorphic design system using Flutter's high-performance rendering.

---

## 🛠 Tech Stack

### **Frontend**
- **Framework**: [Flutter](https://flutter.dev/) (Dart)
- **State Management**: Riverpod / Provider
- **Local Storage**: Shared Preferences
- **Backend API**: Cloud Firestore & RESTful APIs

### **Backend (Intelligence Layer)**
- **Language**: Python 3.9+
- **API Framework**: [FastAPI](https://fastapi.tiangolo.com/) (Uvicorn)
- **Machine Learning**: Scikit-learn, XGBoost, Joblib
- **Deep Learning**: PyTorch (Torchvision)
- **Forecasting**: Facebook Prophet
- **Data Handling**: Pandas, NumPy
- **Spatial Analysis**: GeoPy

### **Services**
- **Auth/Database**: Firebase (Auth, Firestore)
- **Testing**: Postman
- **Tunneling**: Ngrok (for local development exposing)

---

## 📂 Project Structure

```bash
FarmVista/
├── lib/                  # Flutter application source
│   ├── features/         # Module-based features (Auth, Home, Plant Disease, etc.)
│   ├── core/             # Utility classes and theme configurations
│   └── widgets/          # Reusable UI components
├── mad ml/               # Python Backend (V3 Intelligence Layer)
│   ├── api.py            # FastAPI Entry point
│   ├── plant.py          # CV logic for disease detection
│   └── models/           # Pre-trained .pth and .pkl files
├── assets/               # Local images and translation files
├── android/ & ios/       # Platform-specific configurations
└── MLM.py                # Legacy/Standalone ML logic source
```

---

## ⚙️ Setup & Installation

### **1. Prerequisites**
- Flutter SDK (latest stable)
- Python 3.9+
- Firebase Project setup

### **2. Backend Setup**
Navigate to the `mad ml` directory:
```bash
cd "mad ml"
pip install -r requirements.txt
python api.py
```
*Note: Ensure `best_model.pth` and `.pkl` files are present in the directory.*

### **3. Frontend Setup**
Navigate to the root directory:
```bash
flutter pub get
# Connect an emulator or physical device
flutter run
```

---

## 📊 Data Sources
The models are trained on curated datasets from:
1. [Data.gov.in](https://www.data.gov.in/): Market trends and commodity pricing.
2. [Kaggle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset): Soil and weather parameters.
3. **PlantVillage**: High-resolution images for plant disease classification.

---

## 🤝 Contributing
Contributions are welcome! Please fork the repository and submit a pull request for any feature enhancements or bug fixes.

---

## 📄 License
This project is for educational/prototype purposes.

---
*Developed with ❤️ for the farming community.*
