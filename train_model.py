import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = pd.read_csv("/Users/apple/Desktop/load_data.csv")

# Fill missing values
data = data.ffill()

# Convert categorical columns
label_encoder = LabelEncoder()

categorical_columns = [
    'Gender',
    'Married',
    'Dependents',
    'Education',
    'Self_Employed',
    'Property_Area',
    'Loan_Status'
]

for column in categorical_columns:
    data[column] = label_encoder.fit_transform(data[column])

# Drop Loan_ID column
data.drop('Loan_ID', axis=1, inplace=True)

# Features and target
X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save model
joblib.dump(model, "models/loan_model.pkl")

print("Model saved successfully!")