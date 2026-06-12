import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import pickle

np.random.seed(42)
n = 500

rainfall = np.random.uniform(300, 1200, n)       # mm/year
soil_ph = np.random.uniform(5.5, 7.5, n)         # optimal: ~6.5
fertilizer = np.random.uniform(50, 300, n)        # kg/hectare
planting_density = np.random.uniform(20, 80, n)   # plants/m²

# yield formula: domain-informed weights
yield_kg = (
    0.4 * rainfall +
    80 * soil_ph +
    1.2 * fertilizer +
    15 * planting_density +
    np.random.normal(0, 50, n)   # noise = real-world variability
)

X = np.column_stack([rainfall, soil_ph, fertilizer, planting_density])
y = yield_kg

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

score = r2_score(y_test, model.predict(X_test))
print(f"R² score: {score:.3f}")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved to model.pkl")