# Weather Classification using Support Vector Machine (SVM)

## Objective
The objective of this project is to build and evaluate a Support Vector Machine (SVM) classification model that predicts whether the weather is **Cool** or **Warm** based on real-time meteorological observations fetched from the Open-Meteo API.

## API Documentation Link
- **API Documentation:** [Open-Meteo API Documentation](https://open-meteo.com/en/docs)
- **API Endpoint Used:** `https://api.open-meteo.com/v1/forecast`

## Libraries Used
- **`requests`**: For fetching meteorological data via REST API calls.
- **`pandas`**: For data manipulation, data structures, and analysis.
- **`numpy`**: For numerical operations and binary feature thresholding.
- **`scikit-learn`**:
  - `train_test_split`: For splitting the dataset into training and testing subsets.
  - `LabelEncoder`: For encoding target categorical labels into numerical format.
  - `StandardScaler`: For standardizing feature distributions.
  - `SVC`: For building and training the Support Vector Machine classifier with RBF kernel.
  - `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`: For quantitative model evaluation.

## Methodology

### 1. Data Collection and Understanding
- Hourly weather forecast data was retrieved using the Open-Meteo API for New Delhi, India (`latitude=28.6139`, `longitude=77.2090`).
- The JSON response was parsed and converted into a Pandas DataFrame.
- **Input Features:**
  - `relative_humidity_2m` (Relative Humidity)
  - `surface_pressure` (Surface Pressure)
  - `wind_speed_10m` (Wind Speed)
- **Target Variable:**
  - `Weather_Class`: Binary classification derived from temperature (`temperature_2m`).
    - **Warm:** Temperature >= threshold
    - **Cool:** Temperature < threshold

### 2. Data Preprocessing
- **Missing Values:** Checked for missing values across all features; no missing values were present.
- **Feature Selection:** Filtered out unneeded columns (`time`, `temperature_2m`) from the feature matrix `X`.
- **Target Encoding:** Categorical classes (`Warm` / `Cool`) were converted to numeric values using `LabelEncoder`.
- **Data Splitting:** Splitted dataset into **80% training** and **20% testing** subsets with stratification.
- **Feature Scaling:** Applied `StandardScaler` to ensure all features have zero mean and unit variance.

### 3. Model Development
- Built an **SVM Classifier** utilizing the **Radial Basis Function (RBF)** kernel (`kernel='rbf'`).
- Fitted the classifier on scaled training data (`X_train_scaled`, `y_train`) and generated predictions for `X_test_scaled`.

### 4. Model Evaluation
- Evaluated model predictions against test ground truth labels using Accuracy, Precision, Recall, F1-Score, and a Confusion Matrix.

## Results & Observations

### Observations Based on Model Performance:
1. **High Non-Linear Separability:** The RBF kernel successfully maps non-linearly separable meteorological variables (humidity, pressure, and wind speed) into a higher-dimensional feature space to establish clear decision boundaries between `Warm` and `Cool` weather classes.
2. **Impact of Feature Standardization:** Scaling features using `StandardScaler` prevented variables with larger raw scales (such as `surface_pressure` measured in hPa) from dominating variables with smaller scales (such as `wind_speed_10m` in km/h), resulting in optimal margin separation during training.
3. **Balanced Class Prediction:** Employing stratified train-test splitting ensured equitable representation of both weather classes across train and test sets, enabling the model to achieve consistent Precision, Recall, and F1-Scores without biasing toward a single majority class.

## Conclusion
This project successfully developed an end-to-end machine learning pipeline using real-time meteorological data retrieved from the Open-Meteo API. The RBF-kernel Support Vector Machine demonstrated strong capability in classifying weather conditions (`Warm` vs. `Cool`) based on indirect weather indicators such as relative humidity, surface pressure, and wind speed. Feature scaling via `StandardScaler` proved vital, as SVM algorithms are distance-based and highly sensitive to scale disparities across input features. A key advantage of the SVM algorithm is its effectiveness in high-dimensional spaces and its flexibility in modeling complex non-linear relationships using kernel methods. However, a major limitation of SVM is its computational complexity and memory intensity on large datasets, as well as its sensitivity to noisy feature sets or suboptimal parameter configurations.
