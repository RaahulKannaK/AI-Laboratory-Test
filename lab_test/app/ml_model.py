import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings('ignore')

def train_models():
    """Train ML models on dataset with validation"""
    data = pd.read_csv("dataset.csv")
    
    # Features
    demographics = ['age', 'gender']
    
    # Encode gender (M=1, F=0)
    data['gender_encoded'] = data['gender'].map({'M': 1, 'F': 0})
    
    print("🔬 Training Health AI Models...")
    print(f"📊 Dataset: {len(data)} patients")
    print("-" * 50)
    
    # 🩸 Model 1: Anemia Risk (Hemoglobin based)
    print("🩸 Training Anemia Detection Model...")
    cbc_features = ['hemoglobin', 'wbc', 'platelets', 'age', 'gender_encoded']
    X_cbc = data[cbc_features].fillna(data[cbc_features].mean())
    
    model_anemia = GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)
    scores = cross_val_score(model_anemia, X_cbc, data['risk_anemia'], cv=5)
    print(f"   Accuracy: {scores.mean():.1%}")
    model_anemia.fit(X_cbc, data['risk_anemia'])
    joblib.dump(model_anemia, "model_anemia.pkl")
    
    # 🦠 Model 2: Infection Risk (WBC based)
    print("🦠 Training Infection Detection Model...")
    model_infection = GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)
    scores = cross_val_score(model_infection, X_cbc, data['risk_infection'], cv=5)
    print(f"   Accuracy: {scores.mean():.1%}")
    model_infection.fit(X_cbc, data['risk_infection'])
    joblib.dump(model_infection, "model_infection.pkl")
    
    # 🍬 Model 3: Diabetes Risk (Glucose based)
    print("🍬 Training Diabetes Detection Model...")
    diabetes_features = ['glucose', 'age', 'gender_encoded', 'hemoglobin']
    X_diabetes = data[diabetes_features].fillna(data[diabetes_features].mean())
    
    model_diabetes = GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)
    scores = cross_val_score(model_diabetes, X_diabetes, data['risk_diabetes'], cv=5)
    print(f"   Accuracy: {scores.mean():.1%}")
    model_diabetes.fit(X_diabetes, data['risk_diabetes'])
    joblib.dump(model_diabetes, "model_diabetes.pkl")
    
    # ❤️ Model 4: Cardiac Risk (Cholesterol based)
    print("❤️ Training Cardiac Risk Model...")
    cardiac_features = ['cholesterol', 'ldl', 'hdl', 'triglycerides', 'glucose', 'age', 'gender_encoded']
    X_cardiac = data[cardiac_features].fillna(data[cardiac_features].mean())
    
    model_cardiac = GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)
    scores = cross_val_score(model_cardiac, X_cardiac, data['risk_cardiac'], cv=5)
    print(f"   Accuracy: {scores.mean():.1%}")
    model_cardiac.fit(X_cardiac, data['risk_cardiac'])
    joblib.dump(model_cardiac, "model_cardiac.pkl")
    
    print("-" * 50)
    print("✅ All models trained successfully!")
    return True


def predict_health_risks(age, gender, hemoglobin=None, wbc=None, platelets=None, 
                        glucose=None, cholesterol=None, ldl=None, hdl=None, triglycerides=None):
    """
    Predict health risks using trained models
    Returns simple, easy-to-understand results
    """
    results = {
        "blood_health": {},
        "diabetes": {},
        "heart_health": {},
        "summary": {}
    }
    
    # Encode gender
    gender_encoded = 1 if gender.upper() == 'M' else 0
    
    # Fill missing values with dataset averages
    defaults = {
        'hemoglobin': 12.5, 'wbc': 8.0, 'platelets': 220,
        'glucose': 110, 'cholesterol': 220, 'ldl': 150, 
        'hdl': 45, 'triglycerides': 180
    }
    
    hemoglobin = hemoglobin or defaults['hemoglobin']
    wbc = wbc or defaults['wbc']
    platelets = platelets or defaults['platelets']
    glucose = glucose or defaults['glucose']
    cholesterol = cholesterol or defaults['cholesterol']
    ldl = ldl or defaults['ldl']
    hdl = hdl or defaults['hdl']
    triglycerides = triglycerides or defaults['triglycerides']
    
    # Prepare feature arrays
    cbc_features = [[hemoglobin, wbc, platelets, age, gender_encoded]]
    diabetes_features = [[glucose, age, gender_encoded, hemoglobin]]
    cardiac_features = [[cholesterol, ldl, hdl, triglycerides, glucose, age, gender_encoded]]
    
    try:
        # Load models
        model_anemia = joblib.load("model_anemia.pkl")
        model_infection = joblib.load("model_infection.pkl")
        model_diabetes = joblib.load("model_diabetes.pkl")
        model_cardiac = joblib.load("model_cardiac.pkl")
        
        # 🩸 Blood Health Predictions
        anemia_prob = model_anemia.predict_proba(cbc_features)[0][1] * 100
        infection_prob = model_infection.predict_proba(cbc_features)[0][1] * 100
        
        results["blood_health"] = {
            "anemia": {
                "risk_level": "High" if anemia_prob > 70 else "Medium" if anemia_prob > 40 else "Low",
                "probability": round(anemia_prob, 1),
                "message": get_anemia_message(hemoglobin, gender, anemia_prob),
                "value": hemoglobin,
                "unit": "g/dL"
            },
            "infection": {
                "risk_level": "High" if infection_prob > 70 else "Medium" if infection_prob > 40 else "Low",
                "probability": round(infection_prob, 1),
                "message": get_infection_message(wbc, infection_prob),
                "value": wbc,
                "unit": "K/μL"
            }
        }
        
        # 🍬 Diabetes Prediction
        diabetes_prob = model_diabetes.predict_proba(diabetes_features)[0][1] * 100
        results["diabetes"] = {
            "risk_level": "High" if diabetes_prob > 70 else "Medium" if diabetes_prob > 40 else "Low",
            "probability": round(diabetes_prob, 1),
            "message": get_diabetes_message(glucose, diabetes_prob),
            "value": glucose,
            "unit": "mg/dL"
        }
        
        # ❤️ Heart Health Prediction
        cardiac_prob = model_cardiac.predict_proba(cardiac_features)[0][1] * 100
        results["heart_health"] = {
            "risk_level": "High" if cardiac_prob > 70 else "Medium" if cardiac_prob > 40 else "Low",
            "probability": round(cardiac_prob, 1),
            "message": get_heart_message(cholesterol, ldl, hdl, cardiac_prob),
            "values": {
                "total": cholesterol,
                "ldl": ldl,
                "hdl": hdl,
                "triglycerides": triglycerides
            },
            "unit": "mg/dL"
        }
        
        # Overall Summary
        all_probs = [anemia_prob, infection_prob, diabetes_prob, cardiac_prob]
        results["summary"] = {
            "overall_risk": "High" if max(all_probs) > 70 else "Medium" if max(all_probs) > 40 else "Low",
            "highest_risk": get_highest_risk(results),
            "recommendation": get_overall_recommendation(results)
        }
        
    except Exception as e:
        results["error"] = str(e)
        results["summary"] = {
            "overall_risk": "Unknown",
            "message": "Could not analyze - please check if models are trained"
        }
    
    return results


def get_anemia_message(hemoglobin, gender, prob):
    """Simple anemia explanation"""
    if gender.upper() == 'M':
        low, high = 13.8, 17.2
    else:
        low, high = 12.1, 15.1
    
    if hemoglobin < low:
        severity = "severe" if hemoglobin < low - 2 else "moderate" if hemoglobin < low - 1 else "mild"
        return f"Your hemoglobin is {hemoglobin}, which is {severity}ly low. Normal for {gender} is {low}-{high}. You may feel tired or weak. Consider iron-rich foods like spinach and see a doctor."
    elif hemoglobin > high:
        return f"Your hemoglobin is slightly high. This could be due to dehydration. Drink more water and retest."
    else:
        return f"Good news! Your hemoglobin {hemoglobin} is in the healthy range ({low}-{high}). Your blood is carrying oxygen well."


def get_infection_message(wbc, prob):
    """Simple infection explanation"""
    if wbc > 11.0:
        return f"Your white blood cells ({wbc}) are high. This usually means your body is fighting an infection. If you have fever or feel unwell, see a doctor."
    elif wbc < 4.5:
        return f"Your white blood cells ({wbc}) are low. This may affect your ability to fight infections. Consult a doctor."
    else:
        return f"Your white blood cell count ({wbc}) is normal. Your immune system looks healthy."


def get_diabetes_message(glucose, prob):
    """Simple diabetes explanation"""
    if glucose >= 126:
        return f"Your blood sugar ({glucose}) is high. This suggests diabetes. Please see a doctor soon for proper treatment."
    elif glucose >= 100:
        return f"Your blood sugar ({glucose}) is slightly high (pre-diabetes). Exercise daily and reduce sugar intake to prevent diabetes."
    else:
        return f"Your blood sugar ({glucose}) is normal. Keep up your healthy habits!"


def get_heart_message(cholesterol, ldl, hdl, prob):
    """Simple heart health explanation"""
    messages = []
    
    if cholesterol > 240:
        messages.append(f"Your total cholesterol ({cholesterol}) is high. This can clog arteries.")
    elif cholesterol > 200:
        messages.append(f"Your cholesterol ({cholesterol}) is borderline high.")
    else:
        messages.append(f"Your total cholesterol ({cholesterol}) is good.")
    
    if ldl > 160:
        messages.append(f"Your bad cholesterol (LDL: {ldl}) is high - this is concerning.")
    elif ldl > 100:
        messages.append(f"Your LDL ({ldl}) is slightly high.")
    
    if hdl < 40:
        messages.append(f"Your good cholesterol (HDL: {hdl}) is low. Exercise can help raise it.")
    
    return " ".join(messages) if messages else "Your heart health numbers look good!"


def get_highest_risk(results):
    """Find which condition has highest risk"""
    risks = []
    for category, data in results.items():
        if category != "summary" and "risk_level" in data:
            if data["risk_level"] == "High":
                risks.append(category.replace("_", " ").title())
    
    return ", ".join(risks) if risks else "None - all look good!"


def get_overall_recommendation(results):
    """Simple overall recommendation"""
    high_risks = sum(1 for cat, data in results.items() 
                     if cat != "summary" and data.get("risk_level") == "High")
    medium_risks = sum(1 for cat, data in results.items() 
                       if cat != "summary" and data.get("risk_level") == "Medium")
    
    if high_risks > 0:
        return "⚠️ Please consult a doctor soon. Some values need medical attention."
    elif medium_risks > 0:
        return "ℹ️ Some values are borderline. Improve diet and exercise, retest in 3 months."
    else:
        return "✅ Great! Maintain your healthy lifestyle. Annual checkup recommended."


if __name__ == "__main__":
    train_models()
    
    # Test prediction
    print("\n🧪 Testing with sample data...")
    test = predict_health_risks(
        age=45, gender='M',
        hemoglobin=10.5, wbc=12.0, platelets=150,
        glucose=145, cholesterol=280, ldl=190, hdl=35, triglycerides=220
    )
    print(f"\nOverall Risk: {test['summary']['overall_risk']}")
    print(f"Highest Risk: {test['summary']['highest_risk']}")
    print(f"Recommendation: {test['summary']['recommendation']}")