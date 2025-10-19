import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# === 1. Load the dataset ===
df = pd.read_excel("intrusion_data.xlsx")

# Drop rows with missing values (optional but recommended)
df = df.dropna()

# === 2. Separate features and label ===
X = df.drop("label", axis=1)
y = df["label"]

# === 3. Split into training and testing sets ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# === 4. Train the model ===
model = RandomForestClassifier()
model.fit(X_train, y_train)
print("✅ Model training complete.")

# === 5. Evaluate the model ===
y_pred = model.predict(X_test)
print("\n📊 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📋 Classification Report:\n", classification_report(y_test, y_pred))

# === 6. Save the trained model ===
joblib.dump(model, "trained_model.pkl")
print("💾 Model saved to 'trained_model.pkl'")
