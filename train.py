import json
import pickle
import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error


# ----------------------------
# 1. Load Dataset
# ----------------------------
data = load_iris()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)


# ----------------------------
# 2. Introduce Missing Values (for demo)
# ----------------------------
np.random.seed(42)
mask = np.random.rand(*X.shape) < 0.1   # 10% missing
X = X.mask(mask)


# ----------------------------
# 3. Fill Missing Values using Mode
# ----------------------------
for col in X.columns:
    mode_value = X[col].mode()[0]
    X[col].fillna(mode_value, inplace=True)


# ----------------------------
# 4. Train-Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ----------------------------
# 5. Logistic Regression Model
# ----------------------------
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)


# ----------------------------
# 6. Predictions
# ----------------------------
y_pred = model.predict(X_test)


# ----------------------------
# 7. Compute MSE
# ----------------------------
mse = mean_squared_error(y_test, y_pred)


# ----------------------------
# 8. Save Outputs (MANDATORY)
# ----------------------------
with open("metrics.json", "w") as f:
    json.dump({"mse": float(mse)}, f)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)


# ----------------------------
# 9. Console Output
# ----------------------------
print(f"Logistic Regression Training Complete. MSE: {mse}")
