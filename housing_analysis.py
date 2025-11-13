# Real Estate Price Prediction Data Analysis Project
# Author: Data Science Project
# Dataset: Real Estate Housing Data

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('default')
sns.set_palette("husl")

def load_data():
    """Load the real estate dataset"""
    try:
        df = pd.read_csv('housing_data.csv')
        print("Dataset loaded successfully from housing_data.csv")
        return df
    except:
        print("Creating synthetic dataset...")
        # Create synthetic real estate dataset
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'SquareFeet': np.clip(np.random.normal(2000, 600, n_samples), 800, 5000),
            'Bedrooms': np.random.randint(1, 6, n_samples),
            'Bathrooms': np.round(np.random.uniform(1, 4, n_samples), 1),
            'Age': np.random.randint(0, 50, n_samples),
            'GarageCars': np.random.randint(0, 4, n_samples),
            'Neighborhood_Score': np.random.uniform(1, 10, n_samples),
            'Distance_to_City': np.random.uniform(5, 50, n_samples),
            'Crime_Rate': np.random.uniform(0.1, 5.0, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Create realistic price based on features
        price = (
            df['SquareFeet'] * 120 +
            df['Bedrooms'] * 15000 +
            df['Bathrooms'] * 8000 +
            df['GarageCars'] * 5000 +
            df['Neighborhood_Score'] * 8000 +
            -df['Age'] * 500 +
            -df['Distance_to_City'] * 800 +
            -df['Crime_Rate'] * 10000 +
            np.random.normal(0, 25000, n_samples)
        )
        
        df['Price'] = np.clip(price, 50000, 800000)
        
        # Save dataset
        df.to_csv('housing_data.csv', index=False)
        print("Synthetic dataset created and saved as housing_data.csv")
        return df

def explore_data(df):
    """Perform exploratory data analysis"""
    print("="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    print(f"Dataset Shape: {df.shape}")
    print(f"Features: {list(df.columns[:-1])}")
    print(f"Target: {df.columns[-1]}")
    
    print("\nDataset Info:")
    print(df.info())
    
    print("\nBasic Statistics:")
    print(df.describe())
    
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    # Correlation analysis
    print("\nCorrelation with Price:")
    correlations = df.corr()['Price'].sort_values(ascending=False)
    print(correlations)
    
    return correlations

def create_visualizations(df):
    """Create data visualizations"""
    print("\nCreating visualizations...")
    
    # Set up the plotting area
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Real Estate Data Analysis - Key Visualizations', fontsize=16, fontweight='bold')
    
    # 1. Price Distribution
    axes[0, 0].hist(df['Price'], bins=30, edgecolor='black', alpha=0.7)
    axes[0, 0].set_title('Distribution of House Prices')
    axes[0, 0].set_xlabel('Price ($)')
    axes[0, 0].set_ylabel('Frequency')
    
    # 2. Price vs Square Feet
    axes[0, 1].scatter(df['SquareFeet'], df['Price'], alpha=0.6)
    axes[0, 1].set_title('Price vs Square Feet')
    axes[0, 1].set_xlabel('Square Feet')
    axes[0, 1].set_ylabel('Price ($)')
    
    # 3. Price vs Age
    axes[0, 2].scatter(df['Age'], df['Price'], alpha=0.6)
    axes[0, 2].set_title('Price vs Age of House')
    axes[0, 2].set_xlabel('Age (years)')
    axes[0, 2].set_ylabel('Price ($)')
    
    # 4. Price by Number of Bedrooms
    bedroom_prices = df.groupby('Bedrooms')['Price'].mean()
    axes[1, 0].bar(bedroom_prices.index, bedroom_prices.values)
    axes[1, 0].set_title('Average Price by Number of Bedrooms')
    axes[1, 0].set_xlabel('Number of Bedrooms')
    axes[1, 0].set_ylabel('Average Price ($)')
    
    # 5. Correlation Heatmap
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[1, 1])
    axes[1, 1].set_title('Feature Correlation Heatmap')
    
    # 6. Price vs Neighborhood Score
    axes[1, 2].scatter(df['Neighborhood_Score'], df['Price'], alpha=0.6)
    axes[1, 2].set_title('Price vs Neighborhood Score')
    axes[1, 2].set_xlabel('Neighborhood Score')
    axes[1, 2].set_ylabel('Price ($)')
    
    plt.tight_layout()
    plt.savefig('housing_analysis_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Additional box plot for price distribution by bedrooms
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Bedrooms', y='Price', data=df)
    plt.title('Price Distribution by Number of Bedrooms')
    plt.ylabel('Price ($)')
    plt.savefig('price_by_bedrooms_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

def build_models(df):
    """Build and evaluate machine learning models"""
    print("\n" + "="*60)
    print("MACHINE LEARNING MODELS")
    print("="*60)
    
    # Prepare features and target
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {}
    results = {}
    
    # 1. Linear Regression
    print("\n1. Linear Regression Model")
    lr_model = LinearRegression()
    lr_model.fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict(X_test_scaled)
    
    lr_mse = mean_squared_error(y_test, lr_pred)
    lr_rmse = np.sqrt(lr_mse)
    lr_mae = mean_absolute_error(y_test, lr_pred)
    lr_r2 = r2_score(y_test, lr_pred)
    
    print(f"Linear Regression Results:")
    print(f"  RMSE: ${lr_rmse:,.2f}")
    print(f"  MAE: ${lr_mae:,.2f}")
    print(f"  R² Score: {lr_r2:.4f}")
    
    models['Linear Regression'] = lr_model
    results['Linear Regression'] = {
        'RMSE': lr_rmse,
        'MAE': lr_mae,
        'R2': lr_r2,
        'predictions': lr_pred
    }
    
    # 2. Random Forest Regression
    print("\n2. Random Forest Model")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    
    rf_mse = mean_squared_error(y_test, rf_pred)
    rf_rmse = np.sqrt(rf_mse)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_r2 = r2_score(y_test, rf_pred)
    
    print(f"Random Forest Results:")
    print(f"  RMSE: ${rf_rmse:,.2f}")
    print(f"  MAE: ${rf_mae:,.2f}")
    print(f"  R² Score: {rf_r2:.4f}")
    
    models['Random Forest'] = rf_model
    results['Random Forest'] = {
        'RMSE': rf_rmse,
        'MAE': rf_mae,
        'R2': rf_r2,
        'predictions': rf_pred
    }
    
    # Feature importance from Random Forest
    print("\n3. Feature Importance Analysis")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("Top Features by Importance:")
    print(feature_importance)
    
    # Visualization of model performance
    plt.figure(figsize=(15, 5))
    
    # Actual vs Predicted for Linear Regression
    plt.subplot(1, 3, 1)
    plt.scatter(y_test, lr_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Linear Regression: Actual vs Predicted')
    
    # Actual vs Predicted for Random Forest
    plt.subplot(1, 3, 2)
    plt.scatter(y_test, rf_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Random Forest: Actual vs Predicted')
    
    # Feature Importance Plot
    plt.subplot(1, 3, 3)
    top_features = feature_importance.head(8)
    plt.barh(top_features['feature'], top_features['importance'])
    plt.xlabel('Importance')
    plt.title('Top 8 Feature Importances')
    plt.gca().invert_yaxis()
    
    plt.tight_layout()
    plt.savefig('model_performance_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return models, results, feature_importance

def generate_predictions(models, df):
    """Generate predictions for sample houses"""
    print("\n" + "="*60)
    print("SAMPLE PREDICTIONS")
    print("="*60)
    
    # Create sample houses for prediction
    sample_houses = pd.DataFrame({
        'SquareFeet': [1500, 2500, 3000],
        'Bedrooms': [3, 4, 5],
        'Bathrooms': [2.0, 3.0, 3.5],
        'Age': [5, 15, 25],
        'GarageCars': [2, 2, 3],
        'Neighborhood_Score': [8.0, 6.5, 9.0],
        'Distance_to_City': [10, 20, 15],
        'Crime_Rate': [1.5, 2.0, 1.0]
    })
    
    print("Sample Houses for Prediction:")
    print(sample_houses)
    
    # Get predictions from both models
    rf_model = models['Random Forest']
    lr_model = models['Linear Regression']
    
    # Scale features for linear regression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_original = df.drop('Price', axis=1)
    scaler.fit(X_original)
    sample_scaled = scaler.transform(sample_houses)
    
    rf_predictions = rf_model.predict(sample_houses)
    lr_predictions = lr_model.predict(sample_scaled)
    
    prediction_results = pd.DataFrame({
        'House': ['House 1', 'House 2', 'House 3'],
        'Random_Forest_Prediction': [f'${pred:,.0f}' for pred in rf_predictions],
        'Linear_Regression_Prediction': [f'${pred:,.0f}' for pred in lr_predictions]
    })
    
    print("\nPredictions:")
    print(prediction_results)
    
    return prediction_results

def main():
    """Main function to run the entire analysis"""
    print("REAL ESTATE PRICE PREDICTION DATA ANALYSIS PROJECT")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Explore data
    correlations = explore_data(df)
    
    # Create visualizations
    create_visualizations(df)
    
    # Build models
    models, results, feature_importance = build_models(df)
    
    # Generate sample predictions
    predictions = generate_predictions(models, df)
    
    # Save results summary
    summary_data = {
        'Dataset_Shape': str(df.shape),
        'Total_Features': len(df.columns) - 1,
        'Price_Range': f"${df['Price'].min():,.0f} - ${df['Price'].max():,.0f}",
        'Average_Price': f"${df['Price'].mean():,.0f}",
        'Linear_Regression_R2': results['Linear Regression']['R2'],
        'Random_Forest_R2': results['Random Forest']['R2'],
        'Best_Model': 'Random Forest' if results['Random Forest']['R2'] > results['Linear Regression']['R2'] else 'Linear Regression'
    }
    
    summary_df = pd.DataFrame([summary_data])
    summary_df.to_csv('analysis_summary.csv', index=False)
    
    # Save feature importance
    feature_importance.to_csv('feature_importance.csv', index=False)
    
    # Save predictions
    predictions.to_csv('sample_predictions.csv', index=False)
    
    print("\nAnalysis complete! Files generated:")
    print("- housing_data.csv (dataset)")
    print("- housing_analysis_plots.png (visualizations)")
    print("- price_by_bedrooms_boxplot.png (additional plot)")
    print("- model_performance_plots.png (model results)")
    print("- analysis_summary.csv (project summary)")
    print("- feature_importance.csv (feature rankings)")
    print("- sample_predictions.csv (prediction examples)")

if __name__ == "__main__":
    main()