import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)

n_samples = 10000

hours_studied = np.random.uniform(1, 10, n_samples)
attendance = np.random.uniform(60, 100, n_samples)
prev_score = np.random.uniform(40, 100, n_samples)
sleep_hours = np.random.uniform(4, 10, n_samples)

noise = np.random.normal(0, 3, n_samples)
exam_score = (
    2.5 * hours_studied +
    0.3 * attendance +
    0.5 * prev_score +
    1.5 * sleep_hours +
    noise
)

exam_score = np.clip(exam_score, 0, 100)

X = np.column_stack([hours_studied, attendance, prev_score, sleep_hours])
y = exam_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    'Linear_Regression': LinearRegression(),
    'Decision_Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
    'Random_Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient_Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

model_metrics = {}
model_files = {}

base_dir = os.path.dirname(os.path.abspath(__file__))

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    model_metrics[name] = {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2
    }
    
    model_filename = f"{name.lower()}_model.pkl"
    model_path = os.path.join(base_dir, model_filename)
    joblib.dump(model, model_path)
    model_files[name] = model_filename
    
    print(f"  MAE: {mae:.4f}")
    print(f"  MSE: {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R2: {r2:.4f}")
    print(f"  Saved to: {model_filename}")
    print()

print("=" * 60)
print("Model Performance Comparison:")
print("=" * 60)
print(f"{'Model':<25} {'MAE':<12} {'MSE':<12} {'RMSE':<12} {'R2':<12}")
print("-" * 60)
for name, metrics in model_metrics.items():
    print(f"{name:<25} {metrics['MAE']:<12.4f} {metrics['MSE']:<12.4f} {metrics['RMSE']:<12.4f} {metrics['R2']:<12.4f}")

metrics_path = os.path.join(base_dir, 'model_metrics.pkl')
joblib.dump(model_metrics, metrics_path)
print(f"\nModel metrics saved to: model_metrics.pkl")

model_info = {
    'models': model_files,
    'metrics': model_metrics
}
model_info_path = os.path.join(base_dir, 'model_info.pkl')
joblib.dump(model_info, model_info_path)
print(f"Model info saved to: model_info.pkl")

print("\n" + "=" * 60)
print("Finding Best Model based on R2 Score...")
print("=" * 60)

best_model_name = max(model_metrics.items(), key=lambda x: x[1]['R2'])[0]
best_metrics = model_metrics[best_model_name]

print(f"Best Model: {best_model_name}")
print(f"  MAE: {best_metrics['MAE']:.4f}")
print(f"  MSE: {best_metrics['MSE']:.4f}")
print(f"  RMSE: {best_metrics['RMSE']:.4f}")
print(f"  R2: {best_metrics['R2']:.4f}")

best_model_info = {
    'name': best_model_name,
    'filename': model_files[best_model_name],
    'metrics': best_metrics
}
best_model_path = os.path.join(base_dir, 'best_model_info.pkl')
joblib.dump(best_model_info, best_model_path)
print(f"Best model info saved to: best_model_info.pkl")

print("\n" + "=" * 60)
print("Training Complete!")
print("=" * 60)
