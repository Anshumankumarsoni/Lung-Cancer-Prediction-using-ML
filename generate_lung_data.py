import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

age = np.random.randint(30, 85, n)
gender = np.random.choice(['Male', 'Female'], n)
smoking = np.random.choice([1, 2], n, p=[0.4, 0.6])          # 1=No, 2=Yes
yellow_fingers = np.random.choice([1, 2], n, p=[0.6, 0.4])
anxiety = np.random.choice([1, 2], n, p=[0.55, 0.45])
peer_pressure = np.random.choice([1, 2], n, p=[0.6, 0.4])
chronic_disease = np.random.choice([1, 2], n, p=[0.55, 0.45])
fatigue = np.random.choice([1, 2], n, p=[0.45, 0.55])
allergy = np.random.choice([1, 2], n, p=[0.5, 0.5])
wheezing = np.random.choice([1, 2], n, p=[0.55, 0.45])
alcohol_consuming = np.random.choice([1, 2], n, p=[0.5, 0.5])
coughing = np.random.choice([1, 2], n, p=[0.45, 0.55])
shortness_of_breath = np.random.choice([1, 2], n, p=[0.45, 0.55])
swallowing_difficulty = np.random.choice([1, 2], n, p=[0.6, 0.4])
chest_pain = np.random.choice([1, 2], n, p=[0.5, 0.5])

# Compute lung cancer probability based on risk factors
risk_score = (
    (smoking - 1) * 0.30
    + (yellow_fingers - 1) * 0.10
    + (chronic_disease - 1) * 0.15
    + (wheezing - 1) * 0.12
    + (coughing - 1) * 0.10
    + (shortness_of_breath - 1) * 0.10
    + (chest_pain - 1) * 0.08
    + (age - 30) / 55 * 0.15
    + np.random.uniform(0, 0.2, n)
)

lung_cancer = (risk_score > 0.38).astype(int)

df = pd.DataFrame({
    'GENDER': gender,
    'AGE': age,
    'SMOKING': smoking,
    'YELLOW_FINGERS': yellow_fingers,
    'ANXIETY': anxiety,
    'PEER_PRESSURE': peer_pressure,
    'CHRONIC_DISEASE': chronic_disease,
    'FATIGUE': fatigue,
    'ALLERGY': allergy,
    'WHEEZING': wheezing,
    'ALCOHOL_CONSUMING': alcohol_consuming,
    'COUGHING': coughing,
    'SHORTNESS_OF_BREATH': shortness_of_breath,
    'SWALLOWING_DIFFICULTY': swallowing_difficulty,
    'CHEST_PAIN': chest_pain,
    'LUNG_CANCER': lung_cancer
})

df.to_csv('/home/claude/lung_cancer.csv', index=False)
print(f"Dataset: {df.shape}")
print(f"Cancer cases: {lung_cancer.sum()} ({lung_cancer.mean()*100:.1f}%)")
print(df.head())
