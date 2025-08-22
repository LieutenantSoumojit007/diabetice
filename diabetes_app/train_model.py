import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load dataset
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
df = pd.read_csv(url)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocessor
scaler = StandardScaler()
scaler.fit(X_train)

with open("preprocessor.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Train model
X_train_scaled = scaler.transform(X_train)
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

with open("best_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ best_model.pkl and preprocessor.pkl saved!")
