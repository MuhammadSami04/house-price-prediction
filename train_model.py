import pickle
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
import os

def train():
    """
    Train a machine learning model for Pakistan house price prediction.
    Uses GradientBoostingRegressor to predict property prices.
    """
    print("\n" + "="*60)
    print("🏠 Pakistan House Price Predictor - Model Training")
    print("="*60)
    
    # Load Pakistan housing dataset
    csv_path = "housing_data.csv"
    
    if not os.path.exists(csv_path):
        print(f"❌ Error: {csv_path} not found!")
        return
    
    print(f"\n📂 Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"✓ Dataset loaded: {len(df)} records, {len(df.columns)} features")
    
    # Prepare features and target
    X = df.drop(columns=['price'])
    y = df['price']
    
    print(f"\n📊 Data Statistics:")
    print(f"  - Features: {list(X.columns)}")
    print(f"  - Target (Price) range: Rs. {y.min():,.0f} to Rs. {y.max():,.0f}")
    print(f"  - Average price: Rs. {y.mean():,.0f}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\n✂️  Split data: {len(X_train)} training, {len(X_test)} testing")
    
    # Scale features
    print(f"\n🔧 Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"✓ Features scaled")
    
    # Train model
    print(f"\n🤖 Training GradientBoostingRegressor...")
    model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        verbose=0
    )
    model.fit(X_train_scaled, y_train)
    print(f"✓ Model training completed")
    
    # Evaluate model
    print(f"\n📈 Model Evaluation:")
    train_score = r2_score(y_train, model.predict(X_train_scaled))
    test_score = r2_score(y_test, model.predict(X_test_scaled))
    mae = mean_absolute_error(y_test, model.predict(X_test_scaled))
    
    print(f"  - R² Score (Training): {train_score:.4f}")
    print(f"  - R² Score (Testing): {test_score:.4f}")
    print(f"  - Mean Absolute Error: Rs. {mae:,.0f}")
    
    # Save model and scaler
    print(f"\n💾 Saving model files...")
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    print(f"✓ Model saved to model.pkl")
    
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print(f"✓ Scaler saved to scaler.pkl")
    
    print(f"\n" + "="*60)
    print("✅ Model trained and saved successfully!")
    print("="*60 + "\n")

if __name__ == "__main__":
    train()