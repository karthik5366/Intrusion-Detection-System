import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

# === 1. Load and clean the dataset ===
df = pd.read_excel("intrusion_data.xlsx")

# Drop irrelevant/non-numeric columns
df = df.drop(columns=["timestamp", "src_ip", "dst_ip", "src_port", "dst_port", "protocol", "type", "data"], errors="ignore")

# Fill any missing values with the column median
df = df.fillna(df.median(numeric_only=True))

# === 2. Train Isolation Forest ===
model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
model.fit(df)

print("✅ Isolation Forest model trained.")

# === 3. Save the model ===
joblib.dump(model, "isolation_model.pkl")
print("💾 Model saved to 'isolation_model.pkl'")
