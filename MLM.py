import os
import time
import pickle
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Geopy imports
from geopy import Nominatim
from geopy.distance import geodesic

# ML imports
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import joblib

# Prophet for forecasting
from prophet import Prophet

# FastAPI imports
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict
import uvicorn

# ============================================================
# PART 1: Data Preparation and Model Training
# ============================================================

print("Initializing Agricultural Prediction API...")

# Original district data for crop suitability
original_data = {
    'District': ['Hassan', 'Mysore', 'Bagalkot', 'Bangalore Urban', 'Belgaum'],
    'N_min': [125, 125, 100, 100, 200],
    'N_max': [300, 600, 300, 400, 500],
    'P_min': [2, 2, 2, 20, 2],
    'P_max': [50, 40, 20, 400, 30],
    'K_min': [100, 28, 100, 50, 200],
    'K_max': [500, 350, 300, 500, 500],
    'Temp_min': [20, 24, 28, 20, 20],
    'Temp_max': [33, 36, 38, 36, 35],
    'Humidity_min': [60, 60, 20, 50, 50],
    'Humidity_max': [90, 95, 70, 80, 90],
    'pH_min': [5.5, 6.0, 7.5, 5.0, 5.5],
    'pH_max': [6.5, 7.0, 8.5, 8.0, 8.5],
    'Rainfall_min': [800, 700, 500, 850, 1000],
    'Rainfall_max': [1100, 850, 700, 950, 1500],
    'Crops': [
        ['Ginger', 'Betel Leaves', 'Coconut', 'Green Chilli', 'Pineapple', 'Brinjal'],
        ['Rice', 'Brinjal', 'Beans', 'Black Gram', 'Sesamum', 'Sweet Potato'],
        ['Grapes', 'Pomegranate', 'Onion', 'Groundnut', 'Arhar', 'Bengal Gram'],
        ['Capsicum', 'Cauliflower', 'Carrot', 'Beetroot', 'Bunch Beans', 'Radish'],
        ['Gur (Jaggery)', 'Rice', 'Onion', 'Groundnut', 'Bitter gourd', 'Maize']
    ]
}

df_original = pd.DataFrame(original_data)


# Generate synthetic training data
def create_synthetic_crop_data():
    expanded_rows = []
    samples_per_district = 50

    for _, row in df_original.iterrows():
        for _ in range(samples_per_district):
            new_row = {
                'N': np.random.uniform(row['N_min'], row['N_max']),
                'P': np.random.uniform(row['P_min'], row['P_max']),
                'K': np.random.uniform(row['K_min'], row['K_max']),
                'Temp': np.random.uniform(row['Temp_min'], row['Temp_max']),
                'Humidity': np.random.uniform(row['Humidity_min'], row['Humidity_max']),
                'pH': np.random.uniform(row['pH_min'], row['pH_max']),
                'Rainfall': np.random.uniform(row['Rainfall_min'], row['Rainfall_max']),
                'Crops': row['Crops'],
                'District': row['District']
            }
            expanded_rows.append(new_row)

    return pd.DataFrame(expanded_rows)


# Train crop recommendation model
print("Training crop recommendation model...")
df_synthetic = create_synthetic_crop_data()
feature_columns = ['N', 'P', 'K', 'Temp', 'Humidity', 'pH', 'Rainfall']
X = df_synthetic[feature_columns]

mlb = MultiLabelBinarizer()
y = mlb.fit_transform(df_synthetic['Crops'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

base_model = RandomForestClassifier(n_estimators=100, random_state=42)
crop_model = MultiOutputClassifier(base_model, n_jobs=-1)
crop_model.fit(X_train_scaled, y_train)
print("✓ Crop recommendation model trained successfully!")

# ============================================================
# PART 2: Demand Forecasting Data Generation
# ============================================================

all_crops = sorted(list(set([crop for sublist in original_data['Crops'] for crop in sublist])))
all_districts = df_original['District'].tolist()


def generate_demand_data(crops_list, districts_list, start_date='2022-01-01', periods=36):
    """Generate realistic synthetic demand data"""
    dates = pd.date_range(start=start_date, periods=periods, freq='M')
    records = []

    crop_categories = {
        'Cereals': ['Rice', 'Maize', 'Black Gram', 'Bengal Gram', 'Arhar', 'Sesamum'],
        'Vegetables': ['Brinjal', 'Beans', 'Sweet Potato', 'Capsicum', 'Cauliflower', 'Carrot',
                       'Beetroot', 'Radish', 'Onion', 'Bitter gourd', 'Green Chilli', 'Bunch Beans'],
        'Fruits': ['Grapes', 'Pomegranate', 'Pineapple', 'Coconut'],
        'Spices': ['Ginger', 'Betel Leaves'],
        'Commercial': ['Gur (Jaggery)', 'Groundnut']
    }

    base_demand_ranges = {
        'Cereals': (1000, 5000),
        'Vegetables': (500, 3000),
        'Fruits': (800, 4000),
        'Spices': (200, 1500),
        'Commercial': (1500, 6000)
    }

    district_multipliers = {
        'Bangalore Urban': 1.8,
        'Mysore': 1.4,
        'Hassan': 1.2,
        'Belgaum': 1.1,
        'Bagalkot': 1.0
    }

    for date in dates:
        for district in districts_list:
            for crop in crops_list:
                crop_category = next((cat for cat, crops in crop_categories.items() if crop in crops), None)
                if crop_category is None:
                    continue

                base_min, base_max = base_demand_ranges[crop_category]

                # Seasonal patterns
                seasonality_map = {
                    'Cereals': 0.3 * np.sin(2 * np.pi * (date.month - 10) / 12),
                    'Vegetables': 0.4 * np.sin(2 * np.pi * (date.month - 6) / 12),
                    'Fruits': 0.5 * np.sin(2 * np.pi * (date.month - 4) / 12)
                }
                seasonality = seasonality_map.get(crop_category, 0.2 * np.sin(2 * np.pi * date.month / 12))

                yearly_growth_rate = np.random.uniform(0.02, 0.08)
                trend = (date.year - 2022) * yearly_growth_rate
                noise = np.random.uniform(-0.2, 0.2)
                base_demand = np.random.uniform(base_min, base_max)
                district_factor = district_multipliers.get(district, 1.0)
                demand = base_demand * district_factor * (1 + seasonality) * (1 + trend) * (1 + noise)
                demand = max(100, demand)

                records.append({
                    'Date': date,
                    'District': district,
                    'Crop': crop,
                    'Demand_kg': round(demand, 2),
                    'Category': crop_category
                })

    return pd.DataFrame(records)


print("Generating synthetic demand data...")
df_demand = generate_demand_data(all_crops, all_districts)
print(f"✓ Generated {len(df_demand)} demand records")

# ============================================================
# PART 3: Soil Classification Setup
# ============================================================

print("Setting up soil classification...")
soil_data = {
    'color': ['Black', 'Black', 'Red', 'Red', 'Brown', 'Brown', 'Brown', 'Red', 'Red'],
    'texture': ['Sticky', 'Sticky', 'Gritty', 'Gritty', 'Smooth', 'Smooth', 'Gritty', 'Sticky', 'Smooth'],
    'drainage': ['Slow', 'Slow', 'Fast', 'Fast', 'Medium', 'Medium', 'Fast', 'Slow', 'Medium'],
    'soil_type': ['Black Soil', 'Black Soil', 'Red Sandy Soil', 'Red Sandy Soil', 'Loamy Soil', 'Loamy Soil',
                  'Sandy Loam', 'Red Clay', 'Laterite']
}

# New data structure to map districts to common soil types
district_to_soil_map = {
    'Hassan': 'Loamy Soil',
    'Mysore': 'Red Sandy Soil',
    'Bagalkot': 'Black Soil',
    'Bangalore Urban': 'Red Clay',
    'Belgaum': 'Laterite'
}

soil_df = pd.DataFrame(soil_data)
X_soil = pd.get_dummies(soil_df[['color', 'texture', 'drainage']])
y_soil = soil_df['soil_type']
soil_model = DecisionTreeClassifier(random_state=42)
soil_model.fit(X_soil, y_soil)
soil_columns = X_soil.columns.tolist()
print("✓ Soil classification model trained!")


# ============================================================
# PART 4: Helper Functions
# ============================================================

def predict_suitable_crops(n, p, k, temp, humidity, ph, rainfall, probability_threshold=0.3):
    """Predict suitable crops based on soil and climate conditions"""
    try:
        input_features = np.array([[n, p, k, temp, humidity, ph, rainfall]])
        input_features_scaled = scaler.transform(input_features)
        prediction_proba = crop_model.predict_proba(input_features_scaled)

        suitable_crops = []
        for i, crop_proba in enumerate(prediction_proba):
            if len(crop_proba[0]) > 1 and crop_proba[0][1] > probability_threshold:
                suitable_crops.append(mlb.classes_[i])

        # If no crops meet threshold, return top 3 by probability
        if not suitable_crops:
            crop_scores = []
            for i, crop_proba in enumerate(prediction_proba):
                if len(crop_proba[0]) > 1:
                    crop_scores.append((mlb.classes_[i], crop_proba[0][1]))

            crop_scores.sort(key=lambda x: x[1], reverse=True)
            suitable_crops = [crop for crop, _ in crop_scores[:3]]

        return suitable_crops
    except Exception as e:
        print(f"Error in predict_suitable_crops: {str(e)}")
        return []


def get_district_conditions(district_name):
    """Get average conditions for a district"""
    try:
        district_data = df_original[df_original['District'] == district_name].iloc[0]
        return {
            'n': (district_data['N_min'] + district_data['N_max']) / 2,
            'p': (district_data['P_min'] + district_data['P_max']) / 2,
            'k': (district_data['K_min'] + district_data['K_max']) / 2,
            'temp': (district_data['Temp_min'] + district_data['Temp_max']) / 2,
            'humidity': (district_data['Humidity_min'] + district_data['Humidity_max']) / 2,
            'ph': (district_data['pH_min'] + district_data['pH_max']) / 2,
            'rainfall': (district_data['Rainfall_min'] + district_data['Rainfall_max']) / 2
        }
    except Exception as e:
        print(f"Error in get_district_conditions: {str(e)}")
        return None


def forecast_demand_for_crop(district, crop, periods=6):
    """Forecast demand using Prophet"""
    try:
        ts_data = df_demand[(df_demand['District'] == district) &
                            (df_demand['Crop'] == crop)].copy()

        if len(ts_data) < 12:
            return None, None

        ts_data = ts_data[['Date', 'Demand_kg']].sort_values('Date')
        ts_data.columns = ['ds', 'y']

        # Initialize Prophet with suppressed logging
        import logging
        logging.getLogger('prophet').setLevel(logging.WARNING)

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10.0
        )

        model.fit(ts_data)

        future = model.make_future_dataframe(periods=periods, freq='M', include_history=False)
        forecast = model.predict(future)

        # Calculate MAPE
        historical_forecast = model.predict(ts_data[['ds']])
        mape = np.mean(np.abs((ts_data['y'] - historical_forecast['yhat']) / ts_data['y'])) * 100

        return forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']], mape

    except Exception as e:
        print(f"Error forecasting for {crop} in {district}: {str(e)}")
        return None, None


# ============================================================
# PART 5: FastAPI Setup
# ============================================================

app = FastAPI(
    title="Unified Agricultural Prediction API",
    description="API for crop recommendation, demand forecasting, and market analysis (supports multiple districts)",
    version="2.0.0"
)


# Request Models
class CropRecommendationRequest(BaseModel):
    N: float
    P: float
    K: float
    Temp: float
    Humidity: float
    pH: float
    Rainfall: float
    threshold: float = 0.3


class DistrictAnalysisRequest(BaseModel):
    district: str
    months_ahead: int = 6
    threshold: float = 0.3


class MultiDistrictAnalysisRequest(BaseModel):
    districts: List[str]
    months_ahead: int = 6
    threshold: float = 0.3


class DemandForecastRequest(BaseModel):
    district: str
    crop: str
    periods: int = 6


class SoilClassificationRequest(BaseModel):
    color: Optional[str] = None  # Make optional
    texture: Optional[str] = None  # Make optional
    drainage: Optional[str] = None  # Make optional
    district: Optional[str] = None  # Add optional district field


class MarketRecommendationRequest(BaseModel):
    districts: List[str]
    crops: List[str]
    radius_km: float = 100


# ============================================================
# PART 6: API Endpoints
# ============================================================

@app.get("/")
def root():
    return {
        "message": "Unified Agricultural Prediction API v2.0",
        "status": "online",
        "endpoints": {
            "single_district": "/analyze-district",
            "multiple_districts": "/analyze-districts",
            "crop_recommendation": "/recommend-crops",
            "demand_forecast": "/forecast-demand",
            "soil_classification": "/classify-soil",
            "market_recommendation": "/recommend-markets-multi",
            "available_data": {
                "districts": "/districts",
                "crops": "/crops"
            }
        }
    }


@app.get("/districts")
def get_districts():
    """Get list of available districts"""
    return {"districts": all_districts}


@app.get("/crops")
def get_crops():
    """Get list of available crops"""
    return {"crops": all_crops}


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "models_loaded": {
            "crop_recommendation": True,
            "demand_forecasting": True,
            "soil_classification": True,
        },
        "data_status": {
            "districts": len(all_districts),
            "crops": len(all_crops),
            "demand_records": len(df_demand)
        }
    }


@app.post("/recommend-crops")
def recommend_crops(request: CropRecommendationRequest):
    """Recommend suitable crops based on soil and climate conditions"""
    try:
        suitable_crops = predict_suitable_crops(
            request.N, request.P, request.K, request.Temp,
            request.Humidity, request.pH, request.Rainfall,
            request.threshold
        )

        return {
            "suitable_crops": suitable_crops,
            "input_conditions": request.dict(exclude={"threshold"}),
            "threshold_used": request.threshold
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error in crop recommendation: {str(e)}")


@app.post("/analyze-district")
def analyze_district(request: DistrictAnalysisRequest):
    """Complete analysis for a single district"""
    try:
        if request.district not in all_districts:
            raise HTTPException(status_code=400, detail=f"District {request.district} not available")

        conditions = get_district_conditions(request.district)
        if conditions is None:
            raise HTTPException(status_code=400, detail=f"Could not get conditions for {request.district}")

        suitable_crops = predict_suitable_crops(**conditions, probability_threshold=request.threshold)

        if not suitable_crops:
            return {
                "district": request.district,
                "suitable_crops": [],
                "message": "No suitable crops found for this district"
            }

        # Forecast demand for suitable crops
        demand_forecasts = {}
        for crop in suitable_crops[:5]:  # Limit to top 5 for performance
            forecast, mape = forecast_demand_for_crop(request.district, crop, request.months_ahead)
            if forecast is not None:
                avg_demand = forecast['yhat'].mean()
                trend = (forecast['yhat'].iloc[-1] - forecast['yhat'].iloc[0]) / forecast['yhat'].iloc[0] * 100

                demand_forecasts[crop] = {
                    "avg_demand_kg": round(avg_demand, 2),
                    "trend_percent": round(trend, 1),
                    "forecast_accuracy_mape": round(mape, 1) if not np.isnan(mape) else 0,
                    "forecast_data": forecast[['ds', 'yhat']].to_dict('records')
                }

        return {
            "district": request.district,
            "district_conditions": conditions,
            "suitable_crops": suitable_crops,
            "demand_forecasts": demand_forecasts,
            "forecast_horizon_months": request.months_ahead
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in district analysis: {str(e)}")


@app.post("/analyze-districts")
def analyze_districts(request: MultiDistrictAnalysisRequest):
    """Complete analysis for multiple districts"""
    try:
        result = {}

        for district in request.districts:
            if district not in all_districts:
                result[district] = {"error": f"District {district} not available"}
                continue

            try:
                conditions = get_district_conditions(district)
                if conditions is None:
                    result[district] = {"error": f"Could not get conditions for {district}"}
                    continue

                suitable_crops = predict_suitable_crops(**conditions, probability_threshold=request.threshold)

                demand_forecasts = {}
                for crop in suitable_crops[:5]:  # Limit to top 5 for performance
                    forecast, mape = forecast_demand_for_crop(district, crop, request.months_ahead)
                    if forecast is not None:
                        avg_demand = forecast['yhat'].mean()
                        trend = (forecast['yhat'].iloc[-1] - forecast['yhat'].iloc[0]) / forecast['yhat'].iloc[0] * 100
                        demand_forecasts[crop] = {
                            "avg_demand_kg": round(avg_demand, 2),
                            "trend_percent": round(trend, 1),
                            "forecast_accuracy_mape": round(mape, 1) if not np.isnan(mape) else 0,
                        }

                result[district] = {
                    "district_conditions": conditions,
                    "suitable_crops": suitable_crops,
                    "demand_forecasts": demand_forecasts,
                    "status": "success"
                }

            except Exception as e:
                result[district] = {"error": f"Error processing {district}: {str(e)}"}

        return {
            "results": result,
            "forecast_horizon_months": request.months_ahead,
            "threshold_used": request.threshold
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in multi-district analysis: {str(e)}")


@app.post("/classify-soil")
def classify_soil(request: SoilClassificationRequest):
    """Classify soil type based on physical characteristics or infer from district, and provide planting recommendations."""
    try:
        predicted_soil_type = None
        source = None

        if request.color and request.texture and request.drainage:
            # Case 1: All soil characteristics are provided
            input_df = pd.DataFrame([{
                'color': request.color,
                'texture': request.texture,
                'drainage': request.drainage
            }])
            input_encoded = pd.get_dummies(input_df).reindex(columns=soil_columns, fill_value=0)
            predicted_soil_type = soil_model.predict(input_encoded)[0]
            source = "predicted from characteristics"

        elif request.district:
            # Case 2: District is provided, but no soil characteristics
            if request.district not in district_to_soil_map:
                raise HTTPException(status_code=400, detail=f"District {request.district} not in soil mapping")
            predicted_soil_type = district_to_soil_map[request.district]
            source = "inferred from district"

        else:
            # Case 3: Neither soil characteristics nor district are provided
            raise HTTPException(
                status_code=400,
                detail="Please provide soil characteristics (color, texture, drainage) or a district name to classify soil."
            )

        # Soil recommendations based on the predicted or inferred type
        soil_recommendations_map = {
            'Black Soil': {
                'suitable_crops': ['Cotton', 'Sugarcane', 'Wheat', 'Rice'],
                'characteristics': 'Rich in calcium, iron, and moisture retentive',
                'ph_range': '6.5-8.0'
            },
            'Red Sandy Soil': {
                'suitable_crops': ['Groundnut', 'Millet', 'Cotton'],
                'characteristics': 'Well-drained, rich in iron oxide',
                'ph_range': '5.5-7.0'
            },
            'Loamy Soil': {
                'suitable_crops': ['Wheat', 'Rice', 'Vegetables'],
                'characteristics': 'Balanced mixture of sand, silt, and clay',
                'ph_range': '6.0-7.5'
            },
            'Sandy Loam': {
                'suitable_crops': ['Vegetables', 'Fruits', 'Pulses'],
                'characteristics': 'Good drainage and aeration',
                'ph_range': '6.0-7.0'
            },
            'Red Clay': {
                'suitable_crops': ['Rice', 'Sugarcane'],
                'characteristics': 'High water retention, needs good drainage',
                'ph_range': '5.0-7.0'
            },
            'Laterite': {
                'suitable_crops': ['Cashew', 'Coconut', 'Pepper'],
                'characteristics': 'Iron-rich, acidic soil',
                'ph_range': '4.5-6.5'
            }
        }

        soil_recommendations = soil_recommendations_map.get(predicted_soil_type, {})

        return {
            "input_characteristics": request.dict(exclude_none=True),
            "predicted_soil_type": predicted_soil_type,
            "suitable_crops": soil_recommendations.get('suitable_crops', []),
            "soil_characteristics": soil_recommendations.get('characteristics', ''),
            "ph_range": soil_recommendations.get('ph_range', ''),
            "source": source
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in soil classification: {str(e)}")


@app.post("/recommend-markets-multi")
def recommend_markets_multi(request: MarketRecommendationRequest):
    """Recommend markets for multiple districts and crops"""
    try:
        # Market mapping for districts
        district_markets = {
            'Hassan': ['Hassan Market', 'Arakalgud Market', 'Belur Market'],
            'Mysore': ['Mysore Bandipalya Market', 'Hunsur Market', 'Nanjangud Market'],
            'Bagalkot': ['Bagalkot Market', 'Badami Market', 'Hungund Market'],
            'Bangalore Urban': ['Bangalore Market', 'Binny Mill Market', 'Channapatana Market'],
            'Belgaum': ['Belgaum Market', 'Gokak Market', 'Athani Market']
        }

        result = {}
        for district in request.districts:
            if district not in all_districts:
                result[district] = {"error": f"District {district} not available"}
                continue

            recommended_markets = district_markets.get(district, [f"{district} Market"])
            market_info = []

            for market in recommended_markets:
                market_info.append({
                    "market_name": market,
                    "estimated_distance_km": np.random.randint(10, 50),  # Simplified for demo
                    "suitable_for_crops": request.crops,
                    "contact_info": f"Contact: {market} Office",
                    "operating_hours": "6:00 AM - 2:00 PM"
                })

            result[district] = {
                "markets": market_info,
                "total_markets": len(market_info)
            }

        return {
            "results": result,
            "requested_crops": request.crops,
            "search_radius_km": request.radius_km
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in market recommendation: {str(e)}")


# ============================================================
# PART 7: Application Startup
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🌾 UNIFIED AGRICULTURAL PREDICTION API v2.0")
    print("=" * 60)
    print(f"✓ Districts available: {len(all_districts)}")
    print(f"✓ Crops available: {len(all_crops)}")
    print(f"✓ Demand records: {len(df_demand)}")
    print(f"✓ All models trained successfully!")
    print("=" * 60)
    print("Starting server on http://localhost:8000")
    print("API Documentation: http://localhost:8000/docs")
    print("=" * 60)

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
