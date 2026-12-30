
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# Load the data
df = pd.read_csv("dataset/student_data.csv")

# Separate features and target
X = df.drop("final_marks", axis=1)
y = df["final_marks"]

# Define columns
categorical_features = ["extracurricular"]

numerical_features = [
    "student_id",
    "study_hours",
    "attendance",
    "previous_marks",
    "assignment_score",
    "sleep_hours"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

# Create ML pipeline
model = Pipeline(
    [
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Training Completed")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# Save model
os.makedirs("model", exist_ok=True)

joblib.dump(
    model,
    "model/student_performance_model.pkl"
)

print("Model Saved Successfully!")
