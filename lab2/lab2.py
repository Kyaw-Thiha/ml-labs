# |%%--%%| <TmtwMouyyK|EYHJMfZUjX>

from typing import Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import cross_val_score

from joblib.logger import pprint

# |%%--%%| <EYHJMfZUjX|WyWbS0ue5v>

# Task-1: Data Loading and Exploration
dataset = fetch_california_housing()
if dataset is not None:
    pprint.pprint(dataset)
    print("---------------------")
    print(f"Shape: {dataset['data'].shape}")
    print(f"Feature Names: {dataset.get('feature_names')}")
    print(f"Target: {dataset.get('target')}")
    print(f"Target Names: {dataset.get('target_names')}")

    X_df = pd.DataFrame(dataset["data"], columns=dataset["feature_names"])
    y_df = pd.DataFrame(dataset["target"], columns=dataset["target_names"])
    combined_df = pd.concat([X_df, y_df], axis=1)

    print("")
    print("Feature Statistics")
    print(X_df.describe())

    print("")
    print("Target Statistics")
    print(y_df.describe())

    print("")
    print(X_df.head())

# |%%--%%| <WyWbS0ue5v|Gw3KKORh1v>


# Task 2: Data Visualization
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
    fig.suptitle("Distribution of Features and Target Variable", fontsize=16)

    columns = df.columns

    for i, col in enumerate(columns):
        row, col_idx = i // 3, i % 3
        axes[row, col_idx].hist(df[col])
        axes[row, col_idx].set_title(f"{col}")
        axes[row, col_idx].set_xlabel(col)
        axes[row, col_idx].set_ylabel("Frequency")

    plt.tight_layout()
    plt.show()

    # Create correlation heatmap
    plt.figure(figsize=(10, 8))
    correlation_matrix = df.corr()
    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.1,
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    # Create scatter plots for key features vs target
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Key Features vs Target Variable", fontsize=16)

    key_features = ["MedInc", "HouseAge", "AveRooms", "Population"]
    for i, feature in enumerate(key_features):
        row, col = i // 2, i % 2
        axes[row, col].scatter(X_df[feature], y_df)
        axes[row, col].set_xlabel(feature)
        axes[row, col].set_ylabel("Median House Value")
        axes[row, col].set_title(f"{feature} vs Median House Value")

    plt.tight_layout()
    plt.show()

    # Plot geographical distribution of median house values (longitude vs latitude)
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        df["Longitude"], df["Latitude"], c=df["MedHouseVal"], cmap="viridis", alpha=0.6
    )
    plt.title("Geographical Distribution of Median House Values")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.colorbar(scatter, label="Median House Value")
    plt.tight_layout()
    plt.show()


if combined_df is not None:
    visualize_data(combined_df)


# |%%--%%| <Gw3KKORh1v|3vTITNGYfx>


def process_data(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, random_state: int | None = 42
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
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")

    # Initialize and fit StandardScaler
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Verify standardization
    print(f"\nBefore scaling - Training set mean: {X_train.mean(axis=0)[:3]}")
    print(f"Before scaling - Training set std: {X_train.std(axis=0)[:3]}")
    print(f"After scaling - Training set mean: {X_train_scaled.mean(axis=0)[:3]}")
    print(f"After scaling - Training set std: {X_train_scaled.std(axis=0)[:3]}")

    return X_train_scaled, X_test_scaled, y_train, y_test, X_train, X_test


X_train_scaled, X_test_scaled, y_train, y_test, X_train, X_test = process_data(
    X_df.to_numpy(), y_df.to_numpy()
)

# |%%--%%| <3vTITNGYfx|fDe6HRJceS>


# Task 4: Model Training and Hyperparameter Tuning
def train_knn_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k_values: list[int],
    cv_folds: int | KFold | None = 5,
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
        knn = KNeighborsRegressor(n_neighbors=k)

        # Perform cross-validation
        scores = cross_val_score(
            knn, X_train, y_train, cv=cv_folds, scoring="neg_root_mean_squared_error"
        )

        # Get RMSE scores
        rmse_scores = scores

        cv_scores.append(rmse_scores.mean())
        cv_std.append(rmse_scores.std())

        print(f"{k}\t{rmse_scores.mean():.4f}\t\t{rmse_scores.std():.4f}")

    # Find optimal k
    max_score_index = cv_scores.index(max(cv_scores))
    optimal_k = k_values[max_score_index]

    print(f"\nOptimal k: {optimal_k}")
    print(f"Best CV RMSE: {cv_scores[max_score_index]}")

    # Train final model with optimal k
    final_model = KNeighborsRegressor(optimal_k)  # <- TODO
    final_model.fit(X_train, y_train)

    # Store training results
    training_results = {
        "final_model": final_model,
        "cv_std": cv_std,
    }

    return optimal_k, cv_scores, training_results


k_values = list(range(1, 100))
optimal_k, cv_scores, training_results = train_knn_model(
    X_train=X_train_scaled,
    y_train=y_train,
    k_values=k_values,
)
cv_std = training_results["cv_std"]
final_model = training_results["final_model"]

# |%%--%%| <fDe6HRJceS|LsNvi51fB5>


# Task 5: Model Evaluation and Analysis
def analyze_model_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "KNN",
    verbose: bool = True,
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
    rmse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    if verbose:
        print(f"\n{model_name} Performance:")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE:  {mae:.4f}")
        print(f"r2:   {r2:.4f}")

    return {"rmse": rmse, "mae": mae, "r2": r2}


y_pred = final_model.predict(X_test_scaled)

analysis_results = analyze_model_performance(y_test, y_pred)

# |%%--%%| <LsNvi51fB5|0REZYFfOQE>


# Task-5
# Visualizing CV Scores
def visualize_cv_results(
    k_values: list[int], cv_scores: list[float], cv_std: list[float], optimal_k: int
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
    plt.errorbar(k_values, cv_scores)
    plt.axvline(
        x=optimal_k,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"Optimal k={optimal_k}",
    )
    plt.xlabel("Number of Neighbors (k)")
    plt.ylabel("Cross-validation RMSE")
    plt.title("Cross-validation Performance vs Number of Neighbors")

    # Add annotations for overfitting and underfitting regions
    optimal_cv = cv_scores[k_values.index(optimal_k)]
    plt.annotate(
        "Overfitting",
        xy=(optimal_k - 5, optimal_cv - 0.1),
        xytext=(optimal_k - 5, optimal_cv - 0.1),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=10,
        ha="center",
        color="red",
    )
    plt.annotate(
        "Underfitting",
        xy=(optimal_k + 5, optimal_cv - 0.1),
        xytext=(optimal_k + 5, optimal_cv - 0.1),
        arrowprops=dict(arrowstyle="->", color="blue"),
        fontsize=10,
        ha="center",
        color="blue",
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


visualize_cv_results(k_values, cv_scores, cv_std, optimal_k)

# |%%--%%| <0REZYFfOQE|FtzecWPv5v>

r"""°°°
Analysis

## 1. Why is standardization crucial for KNN? 
With standardization, our model achieve
RMSE: 0.4098
MAE:  0.4378
r2:   0.7002

Without standardization, the model achieve
RMSE: 1.1012
MAE:  0.8148
r2:   0.1571

It is also interesting to note that without standardization, 
the model had a lower optimal k value of 9 compared to
standardization model which had k value of 11.

Also, I noticed that fitting the model after standardization 
take considerably longer than without standardization - about 1 min extra.

## 2. How does the choice of 𝐾 affect underfitting and overfitting?
As per the plotted graph, the k values below the optimal k lead to overfitting,
while the k values after the optimal value lead to underfitting.

## 3. What patterns do you observe in the cross-validation curve?
From initial k=1, the graph quickly reduces the loss till it reach the optimal k.
Then, as k increase from k=optimal_k, the loss slowly increase again, but at a much lower rate.

## 4. How do geographical features (latitude/longitude) influence house prices?
As per the boxplot & scatter plot, we can see that there is 2 specific 'regions'
in terms of longitude & latitude where the house price is substantially higher.

In the correlation heat mp, we can see that it has low correlation with all other
features except to longitude / latitude.
Interestingly, latitude seems to have some negative correlation to house value with -0.14.

From these, we can conclude that there seem to be 2 regions where the rich people live.
But outside of those 2 regions, it does not really have strong correlation to price.

## 5. What are the limitations of KNN for this problem?
It seems linear regression might be better fit for MediumIncome feature since its linearity
is obvious in plots.
Clustering algorithm might better capture the geographical features of latitude & Longitude.


°°°"""

# |%%--%%| <FtzecWPv5v|1RdMHW14Uk>
