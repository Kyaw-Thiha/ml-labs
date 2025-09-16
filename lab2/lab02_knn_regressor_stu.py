"""CSCC11 Lab02 KNN Regression - Starter Code"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Any

# Set random seed for reproducibility
np.random.seed(42)

# Configure plotting
plt.style.use('default')
sns.set_palette("husl")

# Task 1
def load_and_explore_data() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load the California housing dataset and perform exploratory data analysis.
    Print dataset information, statistics, and checks for missing values.
    
    Returns:
        Features matrix, target vector, and combined DataFrame for analysis.
    """
    print("Task 1: Data Loading and Exploration")
    print("-" * 40)
    
    # Load the California housing dataset
    california_data = fetch_california_housing()
    
    # Create pandas DataFrames for features and target
    X_df = pd.DataFrame(california_data.data, columns=california_data.feature_names)
    y_df = pd.DataFrame(california_data.target, columns=...) # <- TODO

    # Combine for analysis
    combined_df = pd.concat([X_df, y_df], axis=1)
    
    # Examine dataset structure
    print(f"Dataset shape: {}")
    print(f"Feature names: {}")
    print(f"Target name: {}")
    
    # Display basic statistics
    print("\nFeature statistics:")
    print(...) # <- TODO
    
    print("\nTarget statistics:")
    print(...) # <- TODO
    
    # Check for missing values
    print("\nMissing values:")
    print("Features:", ...) # <- TODO
    print("Target:", ...) # <- TODO
    
    # Display first few samples
    print("\nFirst 5 samples:")
    print(combined_df.head()) 
    
    return california_data.data, california_data.target, combined_df

# Task 2
def visualize_data(df: pd.DataFrame) -> None:
    """
    Generate the histograms of features and targets.
    Generate the heatmap of the pairwise correlation matrix of features.
    Generate 2D scatter plots of the key_features vs the target.
    Generates a 2D scatter plot of longitude vs. latitude, with point colors 
    representing the continuous target values using a colormap.
    """
    print("\nTask 2: Data Visualization")
    print("-" * 40)
    
    # Create histograms for all features and target
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle('Distribution of Features and Target Variable', fontsize=16)
    
    columns = df.columns
    
    for i, col in enumerate(columns):
        row, col_idx = i // 3, i % 3
        axes[row, col_idx].hist(...) # <- TODO
        axes[row, col_idx].set_title(f'{col}')
        axes[row, col_idx].set_xlabel(col)
        axes[row, col_idx].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.show()
    
    # Create correlation heatmap
    plt.figure(figsize=(10, 8))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=0.1)
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.show()
    
    # Create scatter plots for key features vs target
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Key Features vs Target Variable', fontsize=16)
    
    key_features = ['MedInc', 'HouseAge', 'AveRooms', 'Population']
    for i, feature in enumerate(key_features):
        row, col = i // 2, i % 2
        axes[row, col].scatter(...) # <- TODO
        axes[row, col].set_xlabel(...) # <- TODO
        axes[row, col].set_ylabel('Median House Value')
        axes[row, col].set_title(f'{feature} vs Median House Value')
    
    plt.tight_layout()
    plt.show()
    
    # Plot geographical distribution of median house values (longitude vs latitude)
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(df['Longitude'], df['Latitude'], 
                         c=df['MedHouseVal'], cmap='viridis', alpha=0.6)
    plt.title('Geographical Distribution of Median House Values')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.colorbar(scatter, label='Median House Value')
    plt.tight_layout()
    plt.show()

# Task 3
def process_data(
    X: np.ndarray, 
    y: np.ndarray, 
    test_size: float = 0.2,
    random_state: int | None = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split and scale the data for training.
    
    Args:
        X: Feature matrix
        y: Target vector  
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        
    Returns:
        Scaled training and test sets for features and target.
    """
    print("\nTask 3: Data Preprocessing")
    print("-" * 40)
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(...) # <- TODO
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")
    
    # Initialize and fit StandardScaler
    scaler = StandardScaler()
    # TODO, you may add new lines
    X_train_scaled = ... 
    X_test_scaled = ... 
    
    # Verify standardization
    print(f"\nBefore scaling - Training set mean: {X_train.mean(axis=0)[:3]}")
    print(f"Before scaling - Training set std: {X_train.std(axis=0)[:3]}")
    print(f"After scaling - Training set mean: {X_train_scaled.mean(axis=0)[:3]}")
    print(f"After scaling - Training set std: {X_train_scaled.std(axis=0)[:3]}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test

# Task 4
def train_knn_model(
    X_train: np.ndarray, 
    y_train: np.ndarray,
    k_values: list[int],
    cv_folds: int | KFold | None = 5 
) -> tuple[int, list[float], dict[str, Any]]:
    """
    Train KNN model with cross-validation to find optimal k.
    
    Args:
        X_train: Training features
        y_train: Training target
        k_values: List of k values to test
        cv_folds: Number of cross-validation folds of a KFold object
        
    Returns:
        Optimal k value, CV scores, and training results.
    """
    print("\nTask 4: Model Training and Hyperparameter Tuning")
    print("-" * 40)
    
    # Perform cross-validation for each k
    cv_scores = []
    cv_std = []
    
    print("Cross-validation results:")
    print("k\tMean Score\tStd Score")
    print("-" * 30)
    
    for k in k_values:
        # Create KNN regressor with current k
        knn = KNeighborsRegressor(..) # <- TODO
        
        # Perform cross-validation
        scores = cross_val_score(...) # <- TODO
        
        # Get RMSE scores
        rmse_scores = ... # <- TODO 
        
        cv_scores.append(rmse_scores.mean())
        cv_std.append(rmse_scores.std())
        
        print(f"{k}\t{rmse_scores.mean():.4f}\t\t{rmse_scores.std():.4f}")
    
    # TODO
    # Find optimal k
    optimal_k = ... # <- TODO 
    
    print(f"\nOptimal k: {optimal_k}")
    print(f"Best CV RMSE: {}") # <- TODO
    
    # Train final model with optimal k
    final_model = KNeighborsRegressor(...) # <- TODO
    final_model.fit(...) # <- TODO
    
    # Store training results
    training_results = {
        'final_model': final_model,
        'cv_std': cv_std,
        ... # <- TODO you may add any other information you like here
    }
    
    return optimal_k, cv_scores, training_results

# Task 5
def analyze_model_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "KNN",
    verbose: bool = True
) -> dict[str, float]:
    """
    Calculate and display model performance metrics.
    
    Computes RMSE, MAE, and R^2 score for regression model evaluation.
    Optionally prints detailed performance report.
    
    Args:
        y_true: Ground truth target values
        y_pred: Predicted target values
        model_name: Name of the model for reporting
        verbose: Whether to print detailed results
        
    Returns:
        Dictionary containing 'rmse', 'mae', and 'r2' metrics.
        
    Example:
        >>> metrics = analyze_model_performance(y_test, y_pred)
        >>> print(f"RMSE: {metrics['rmse']:.3f}")
    """
    
    # Calculate metrics
    rmse = ... # <- TODO 
    mae = ...  # <- TODO 
    r2 = ...   # <- TODO
    
    if verbose:
        print(f"\n{model_name} Performance:")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE:  {mae:.4f}")  
        print(f"r2:   {r2:.4f}")
    
    return {"rmse": rmse, "mae": mae, "r2": r2}

def visualize_cv_results(
    k_values: list[int],
    cv_scores: list[float], 
    cv_std: list[float],
    optimal_k: int
) -> None:
    """
    Create visualization of cross-validation results across k values.
    
    Plots CV scores with error bars and highlights the optimal k value.
    Adds annotations for overfitting and underfitting regions. 
    
    Args:
        k_values: List of k values tested
        cv_scores: Mean CV scores for each k
        cv_std: Standard deviation of CV scores  
        optimal_k: The k value with best CV performance
    """
    plt.figure(figsize=(10, 6))
    plt.errorbar(...) # <- TODO
    plt.axvline(x=..., color='red', linestyle='--', alpha=0.7,
                label=f'Optimal k={optimal_k}') # <- TODO
    plt.xlabel('Number of Neighbors (k)')
    plt.ylabel('Cross-validation RMSE')
    plt.title('Cross-validation Performance vs Number of Neighbors')
    
    # Add annotations for overfitting and underfitting regions
    plt.annotate('Overfitting', xy=..., # <- TODO
                 xytext=...,            # <- TODO
                 arrowprops=dict(arrowstyle='->', color='red'),
                 fontsize=10, ha='center', color='red')
    plt.annotate('Underfitting)', xy=..., # <- TODO
                 xytext=...,              # <- TODO
                 arrowprops=dict(arrowstyle='->', color='blue'),
                 fontsize=10, ha='center', color='blue')
    
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():

    print("KNN Regression Lab - California Housing Dataset")
    print("=" * 50)
    
    # Task 1: Load and explore data
    X, y, combined_df = load_and_explore_data()
    
    # Task 2: Visualize data
    visualize_data(combined_df)
    
    # Task 3: Process data
    X_train_scaled, X_test_scaled, y_train, y_test = process_data(X, y)
    
    # Keep unscaled data for comparison
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Task 4: Train model
    # Create consistent KFold for fair comparison
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    k_values = [1, 3, 5, 10, 15, 20, 30, 45, 65]
    optimal_k, cv_scores, training_results = train_knn_model(X_train_scaled, y_train, k_values, cv_folds=kfold)
    
    # Visualize CV results
    visualize_cv_results(k_values, cv_scores, training_results['cv_std'], optimal_k)
    
    # Task 5: Evaluate model
    print("\nTask 5: Model Evaluation and Analysis")
    print("-" * 40)
    
    # Make predictions on test set
    final_model = training_results['final_model']
    y_pred = final_model.predict(X_test_scaled)
    
    # Analyze performance
    metrics = analyze_model_performance(y_test, y_pred)
    
    # Task 6 Compare scaling impact
    print("\nTask 6: Feature Scaling Effect Comparison")
    print("-" * 40)
    optimal_k_unscaled, cv_scores_unscaled, training_results_unscaled = train_knn_model(X_train, y_train, k_values, cv_folds=kfold)
    final_model_unscaled = training_results_unscaled['final_model']
    y_pred_unscaled = final_model_unscaled.predict(X_test)
    
    # Analyze performance
    metrics_unscaled = analyze_model_performance(y_test, y_pred_unscaled)

    print("END")
if __name__ == "__main__":
    main()
