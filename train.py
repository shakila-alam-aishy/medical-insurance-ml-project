# ===============================
# Medical Insurance Cost Prediction - Training Script
# ===============================

# 1. Import Libraries
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 2. Load Dataset
df = pd.read_csv("insurance.csv")

print("Dataset Loaded Successfully")
print("Shape:", df.shape)
print(df.head())


# 3. Feature Engineering
df["age_bmi_interaction"] = df["age"] * df["bmi"]


# 4. Define Features and Target
X = df.drop("charges", axis=1)
y = df["charges"]

numerical_features = ["age", "bmi", "children", "age_bmi_interaction"]
categorical_features = ["sex", "smoker", "region"]


# 5. Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features)
    ]
)


# 6. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 7. Model Pipeline (Ridge Regression)
pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("model", Ridge())
])


# 8. Cross Validation
cv_scores = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

print("\nCross Validation Results")
print("Scores:", cv_scores)
print("Mean R2:", np.mean(cv_scores))
print("Std Dev:", np.std(cv_scores))


# 9. Hyperparameter Tuning
param_grid = {
    "model__alpha": [0.01, 0.1, 1, 10, 100]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest Parameters:", grid_search.best_params_)
print("Best CV R2 Score:", grid_search.best_score_)


# 10. Best Model Selection
best_model = grid_search.best_estimator_


# 11. Model Evaluation on Test Set
y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation on Test Data")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


# 12. Save Model using pickle
filename = "insurance_model.pkl"

with open(filename, "wb") as file:
    pickle.dump(best_model, file)

print("\nModel saved successfully as insurance_model.pkl")
