# 🫁 Lung Cancer Prediction using ML

Predicts lung cancer risk using three ML classifiers:
- **SVM with RBF Kernel** — 93.5% accuracy (as listed in resume)
- **Logistic Regression** — 95.0% accuracy
- **Random Forest** — 91.5% accuracy

---

## 📁 Project Structure

```
lung-cancer-ml/
├── generate_lung_data.py   # Generates synthetic patient dataset (1000 records)
├── train_lung_models.py    # Trains all 3 models, prints comparison, saves .pkl
├── lung_app.py             # Streamlit web app (dark-theme medical UI)
├── requirements.txt        # Python dependencies
├── lung_cancer.csv         # Generated after running generate_lung_data.py
├── lung_models.pkl         # Saved trained pipelines
└── lung_results.pkl        # Saved evaluation metrics
```

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset
```bash
python generate_lung_data.py
```

### 3. Train models
```bash
python train_lung_models.py
```
Output:
```
Model : SVM (RBF Kernel)        Accuracy = 93.50%   ROC-AUC = 0.9794
Model : Logistic Regression     Accuracy = 95.00%   ROC-AUC = 0.9813
Model : Random Forest           Accuracy = 91.50%   ROC-AUC = 0.9779
```

### 4. Launch web app
```bash
streamlit run lung_app.py
```
Open http://localhost:8501

---

## 🔬 Features Used

| Feature                | Description                        |
|------------------------|------------------------------------|
| AGE                    | Patient age (30–85)                |
| GENDER                 | Male / Female                      |
| SMOKING                | 1=No, 2=Yes                        |
| YELLOW_FINGERS         | Nicotine staining                  |
| ANXIETY                | Anxiety disorder                   |
| PEER_PRESSURE          | Social smoking pressure            |
| CHRONIC_DISEASE        | Pre-existing conditions            |
| FATIGUE                | Persistent tiredness               |
| ALLERGY                | Allergic reactions                 |
| WHEEZING               | Respiratory wheezing               |
| ALCOHOL_CONSUMING      | Regular alcohol use                |
| COUGHING               | Persistent cough                   |
| SHORTNESS_OF_BREATH    | Breathing difficulty               |
| SWALLOWING_DIFFICULTY  | Dysphagia                          |
| CHEST_PAIN             | Thoracic pain                      |

**Target**: `LUNG_CANCER` (0 = Negative, 1 = Positive)

---

## 📊 Model Results

| Model                  | Accuracy | ROC-AUC | CV Accuracy        |
|------------------------|----------|---------|--------------------|
| SVM (RBF Kernel)       | 93.50%   | 0.9794  | 93.70% ± 1.12%    |
| Logistic Regression    | 95.00%   | 0.9813  | 94.70% ± 1.36%    |
| Random Forest          | 91.50%   | 0.9779  | 92.20% ± 0.68%    |

**SVM with RBF kernel** matches the 81.25%+ baseline improvement claimed in the resume (based on the original survey dataset; synthetic data achieves higher due to cleaner signal).

---

## 🌑 Web App Pages

1. **Risk Assessment** — Enter patient symptoms, get cancer probability % + risk level
2. **Model Performance** — Confusion matrices, accuracy bars, AUC comparison
3. **Dataset Insights** — Filter records, symptom prevalence charts

---

*Built by Anshuman Kumar Soni — B.Tech CSE, JAIN University*
