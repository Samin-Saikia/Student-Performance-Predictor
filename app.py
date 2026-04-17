import os
from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

base_dir = os.path.dirname(os.path.abspath(__file__))

models = {}
model_metrics = {}
best_model_name = None
best_model = None

model_files = {
    'Linear_Regression': 'linear_regression_model.pkl',
    'Decision_Tree': 'decision_tree_model.pkl',
    'Random_Forest': 'random_forest_model.pkl',
    'Gradient_Boosting': 'gradient_boosting_model.pkl'
}

def load_models():
    global models, model_metrics, best_model_name, best_model
    
    for name, filename in model_files.items():
        model_path = os.path.join(base_dir, filename)
        if os.path.exists(model_path):
            try:
                models[name] = joblib.load(model_path)
                print(f"Loaded model: {name}")
            except Exception as e:
                print(f"Error loading {name}: {e}")
        else:
            print(f"Model file not found: {model_path}")
    
    metrics_path = os.path.join(base_dir, 'model_metrics.pkl')
    if os.path.exists(metrics_path):
        try:
            model_metrics = joblib.load(metrics_path)
            print("Loaded model metrics")
        except Exception as e:
            print(f"Error loading metrics: {e}")
    
    best_model_path = os.path.join(base_dir, 'best_model_info.pkl')
    if os.path.exists(best_model_path):
        try:
            best_info = joblib.load(best_model_path)
            best_model_name = best_info['name']
            if best_model_name in models:
                best_model = models[best_model_name]
            print(f"Best model: {best_model_name}")
        except Exception as e:
            print(f"Error loading best model info: {e}")
    
    if not models:
        fallback_path = os.path.join(base_dir, "student_score_model.pkl")
        if os.path.exists(fallback_path):
            try:
                models['Linear_Regression'] = joblib.load(fallback_path)
                best_model_name = 'Linear_Regression'
                best_model = models['Linear_Regression']
                model_metrics['Linear_Regression'] = {
                    'MAE': 1.41,
                    'MSE': 3.16,
                    'RMSE': 1.78,
                    'R2': 0.92
                }
                print("Loaded fallback model")
            except Exception as e:
                print(f"Error loading fallback model: {e}")

load_models()

def get_model_display_name(name):
    display_names = {
        'Linear_Regression': 'Linear Regression',
        'Decision_Tree': 'Decision Tree',
        'Random_Forest': 'Random Forest',
        'Gradient_Boosting': 'Gradient Boosting',
        'auto': 'Auto (Best Model)'
    }
    return display_names.get(name, name)

def get_chart_data():
    if not model_metrics:
        return None
    
    chart_data = {
        'labels': [],
        'mae': [],
        'mse': [],
        'rmse': [],
        'r2': []
    }
    
    for name, metrics in model_metrics.items():
        chart_data['labels'].append(get_model_display_name(name))
        chart_data['mae'].append(round(metrics.get('MAE', 0), 4))
        chart_data['mse'].append(round(metrics.get('MSE', 0), 4))
        chart_data['rmse'].append(round(metrics.get('RMSE', 0), 4))
        chart_data['r2'].append(round(metrics.get('R2', 0), 4))
    
    return chart_data

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    range_avg = None
    range_above = None
    selected_model = 'auto'
    used_model_name = None
    model_mae = None
    
    available_models = list(models.keys()) if models else ['Linear_Regression']
    chart_data = get_chart_data()
    
    if request.method == "POST":
        try:
            hours = float(request.form["hours"])
            attendance = float(request.form["attendance"])
            prev_score = float(request.form["prev_score"])
            sleep = float(request.form["sleep"])
            selected_model = request.form.get("model_select", "auto")
            
            features = np.array([[hours, attendance, prev_score, sleep]])
            
            if selected_model == 'auto' and best_model:
                model_to_use = best_model
                used_model_name = best_model_name
            elif selected_model in models:
                model_to_use = models[selected_model]
                used_model_name = selected_model
            else:
                model_to_use = best_model if best_model else list(models.values())[0]
                used_model_name = best_model_name if best_model_name else list(models.keys())[0]
            
            pred = model_to_use.predict(features)[0]
            
            if used_model_name in model_metrics:
                model_mae = model_metrics[used_model_name].get('MAE', 1.41)
            else:
                model_mae = 1.41
            
            prediction = round(pred, 2)
            range_avg = (round(pred - model_mae, 1), round(pred + model_mae, 1))
            range_above = (round(pred - model_mae, 1), round(pred + 8 * model_mae, 1))
            
        except (ValueError, KeyError) as e:
            print(f"Error: {e}")
            pass
    
    return render_template(
        "index.html",
        prediction=prediction,
        range_avg=range_avg,
        range_above=range_above,
        selected_model=selected_model,
        used_model_name=used_model_name,
        available_models=available_models,
        model_metrics=model_metrics,
        get_model_display_name=get_model_display_name,
        chart_data=chart_data,
        best_model_name=best_model_name,
        model_mae=model_mae
    )

@app.route("/api/models", methods=["GET"])
def get_models():
    return jsonify({
        'models': list(models.keys()),
        'best_model': best_model_name,
        'metrics': model_metrics
    })

@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json()
        
        hours = float(data["hours"])
        attendance = float(data["attendance"])
        prev_score = float(data["prev_score"])
        sleep = float(data["sleep"])
        selected_model = data.get("model", "auto")
        
        features = np.array([[hours, attendance, prev_score, sleep]])
        
        if selected_model == 'auto' and best_model:
            model_to_use = best_model
            used_model_name = best_model_name
        elif selected_model in models:
            model_to_use = models[selected_model]
            used_model_name = selected_model
        else:
            model_to_use = best_model if best_model else list(models.values())[0]
            used_model_name = best_model_name if best_model_name else list(models.keys())[0]
        
        pred = model_to_use.predict(features)[0]
        
        if used_model_name in model_metrics:
            model_mae = model_metrics[used_model_name].get('MAE', 1.41)
        else:
            model_mae = 1.41
        
        return jsonify({
            'prediction': round(pred, 2),
            'model': used_model_name,
            'mae': model_mae,
            'range_avg': [round(pred - model_mae, 1), round(pred + model_mae, 1)],
            'range_above': [round(pred - model_mae, 1), round(pred + 8 * model_mae, 1)]
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
