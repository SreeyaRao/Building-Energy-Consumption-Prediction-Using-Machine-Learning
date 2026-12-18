# Building Energy Consumption Prediction Using Machine Learning

Predicting building energy consumption and evaluating energy efficiency across New York City using supervised Machine Learning regression algorithms, feature engineering, statistical analysis, and hyperparameter optimization.

## Overview

This project develops a machine learning pipeline to predict building energy consumption using the **NYC Building Energy and Water Benchmarking Dataset**.

The primary objective is to predict **Weather Normalized Site Energy Use Intensity (Site EUI)** using building characteristics, energy efficiency indicators, greenhouse gas emissions, and property information.

The workflow includes data cleaning, preprocessing, exploratory data analysis, feature selection, statistical analysis, regression modeling, hyperparameter tuning, and model evaluation to identify the factors influencing building energy consumption and develop accurate predictive models.

Three regression algorithms — Linear Regression, Random Forest, and Gradient Boosting — are implemented and compared to evaluate their ability to predict building energy consumption.

**Gradient Boosting Regressor** achieved the best overall performance, with an RMSE of **6.62 kBtu/ft²/year** and an R² score of **0.9139** after hyperparameter optimization.

---

## Highlights

- Analyzed **2,999 NYC building records** containing 265 original features
- Performed data cleaning, missing value analysis, and feature selection
- Conducted exploratory data analysis to identify building energy consumption patterns
- Selected 10 input features for machine learning prediction
- Analyzed energy consumption patterns across NYC boroughs and property types
- Implemented Linear Regression, Random Forest, and Gradient Boosting models
- Applied feature scaling and categorical variable encoding
- Implemented Stochastic Gradient Descent (SGD) to analyze model convergence
- Performed 5-fold cross-validation and hyperparameter tuning using GridSearchCV
- Achieved **6.62 RMSE** and **0.9139 R²** using the tuned Gradient Boosting model
- Identified important factors influencing building energy consumption

---

## Project Features

- Data cleaning and preprocessing
- Missing value analysis and treatment
- Exploratory Data Analysis (EDA)
- Building energy consumption distribution analysis
- Borough-level energy efficiency analysis
- Property-type energy consumption comparison
- Feature selection and engineering
- Categorical variable encoding
- Feature standardization
- Supervised machine learning regression
- Linear Regression modeling
- Random Forest Regression
- Gradient Boosting Regression
- Stochastic Gradient Descent optimization
- Model convergence analysis
- Feature importance analysis
- Learning curve visualization
- Residual analysis
- Hyperparameter optimization using GridSearchCV
- Cross-validation
- Model performance comparison
- Actual vs. predicted value visualization

---

## Dataset

The project uses the **NYC Building Energy and Water Benchmarking Dataset**, which contains building-level information about energy consumption, property characteristics, energy efficiency, and greenhouse gas emissions.

**Dataset Source:** [NYC Open Data – Building Energy and Water Data Disclosure](https://data.cityofnewyork.us/)

### Dataset Information

- **Original Records:** 2,999
- **Original Features:** 265
- **Final Records:** 2,418
- **Selected Input Features:** 10
- **Target Variable:** Weather Normalized Site EUI (kBtu/ft²/year)

### Target Variable

**Weather Normalized Site EUI (kBtu/ft²/year)**

Measures the amount of energy consumed per square foot of a building after adjusting for weather conditions.

It is used as the primary target variable for predicting building energy consumption and evaluating energy efficiency.

### Selected Features

**Numerical Features:**

- Year Built
- Number of Buildings
- Occupancy
- ENERGY STAR Score
- Property GFA - Self-Reported (ft²)
- Total (Location-Based) GHG Emissions Intensity (kgCO2e/ft²)
- Percent Electricity

**Categorical Features:**

- Primary Property Type - Self Selected
- Borough
- Construction Status

---

## Project Workflow

### 1. Data Preprocessing

- Loaded the NYC Building Energy and Water Benchmarking dataset.
- Examined dataset dimensions, structure, and data types.
- Identified missing values and incomplete columns.
- Replaced empty strings and unavailable values with NaN.
- Identified columns containing 100% missing values.
- Removed highly incomplete and irrelevant features.
- Converted numerical attributes into appropriate numeric formats.
- Identified the target variable, Weather Normalized Site EUI.
- Removed records with missing target values.
- Selected relevant numerical and categorical features.

### 2. Exploratory Data Analysis (EDA)

Performed statistical analysis and visualization to understand building energy consumption patterns.

The analysis included:

- Distribution analysis using histograms.
- Outlier detection using box plots.
- Cumulative distribution analysis.
- Statistical summaries of energy consumption.
- Median energy consumption comparison across NYC boroughs.
- Energy consumption analysis across different property types.
- Correlation heatmap to identify relationships between input features and Site EUI.

**Key observations:**

- Most buildings demonstrated Site EUI values between 50 and 90 kBtu/ft²/year.
- GHG Emissions Intensity showed a strong positive correlation with Site EUI (0.85).
- ENERGY STAR Score showed a strong negative correlation with Site EUI (-0.72).
- Laboratory buildings demonstrated particularly high median energy consumption compared with other property types.

### 3. Feature Engineering and Selection

Selected 10 input features based on building characteristics, energy efficiency indicators, and property information.

Applied the following preprocessing techniques:

- Converted numerical features into numeric format.
- Encoded categorical variables using Label Encoding.
- Removed records containing missing values in selected features.
- Removed extreme target-variable outliers using the 1st and 99th percentile thresholds.
- Standardized input features using StandardScaler.

After preprocessing:

- **Final Dataset:** 2,418 building records
- **Input Features:** 10
- **Training Set:** 1,934 records
- **Testing Set:** 484 records

### 4. Model Development

Implemented three supervised machine learning regression algorithms.

**Linear Regression**

- Developed a baseline regression model.
- Analyzed feature coefficients to understand relationships between building characteristics and energy consumption.
- Evaluated predictions using regression metrics.
- Visualized actual vs. predicted values and residuals.

**Stochastic Gradient Descent (SGD) Regressor**

- Implemented iterative regression optimization.
- Used partial_fit() to train the model across multiple epochs.
- Created a separate validation dataset.
- Monitored validation RMSE over 60 training epochs.
- Analyzed model convergence and learning behavior.

**Random Forest Regressor**

- Implemented an ensemble regression model using multiple decision trees.
- Evaluated model performance on unseen testing data.
- Analyzed feature importance.
- Generated learning curves to examine model generalization.
- Experimented with different tree configurations.

**Gradient Boosting Regressor**

- Implemented sequential ensemble learning.
- Used boosting trees to iteratively correct prediction errors.
- Analyzed training loss and convergence behavior.
- Evaluated predictive performance using regression metrics.

### 5. Hyperparameter Optimization

Applied **GridSearchCV** to optimize Random Forest and Gradient Boosting regression models.

Used 5-fold cross-validation with KFold to evaluate different hyperparameter configurations.

**Random Forest Parameters:**

- n_estimators
- max_depth
- min_samples_leaf

Best configuration:

- n_estimators = 200
- max_depth = 16
- min_samples_leaf = 3

**Gradient Boosting Parameters:**

- n_estimators
- max_depth
- learning_rate

Best configuration:

- n_estimators = 300
- max_depth = 3
- learning_rate = 0.1

Selected configurations based on the lowest cross-validation RMSE.

### 6. Model Evaluation

Evaluated regression model performance using:

- **Mean Absolute Error (MAE)**
- **Mean Squared Error (MSE)**
- **Root Mean Squared Error (RMSE)**
- **R² Score**
- **Adjusted R² Score**

Also performed:

- Actual vs. predicted value comparison.
- Residual analysis.
- Feature importance evaluation.
- Training and validation performance analysis.
- Learning curve visualization.
- Model performance comparison.

### 7. Model Comparison and Interpretation

Compared the performance of Linear Regression, Tuned Random Forest, and Tuned Gradient Boosting models.

The tuned Gradient Boosting model demonstrated the strongest overall predictive performance, achieving the lowest RMSE and highest R² score.

Feature importance analysis also highlighted the contribution of greenhouse gas emissions intensity, ENERGY STAR Score, and electricity consumption percentage to building energy consumption predictions.

---

## Results

The final evaluation identified the tuned Gradient Boosting model as the best-performing model based on RMSE, R², and Adjusted R².

### Model Performance Comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 5.0398 | 7.6318 | 0.8855 |
| Tuned Random Forest | **4.1168** | 7.4929 | 0.8896 |
| Tuned Gradient Boosting | 4.2627 | **6.6188** | **0.9139** |

### Best Model Performance

<badge color="success">Best Overall Model</badge>

**Tuned Gradient Boosting Regressor**

- **MAE:** 4.2627
- **RMSE:** 6.6188
- **R²:** 0.9139
- **Adjusted R²:** 0.9121

### Key Findings

- **Gradient Boosting:** Achieved the best overall performance, explaining approximately 91.4% of the variation in building energy consumption.
- **Random Forest:** Achieved the lowest MAE of 4.1168, indicating the smallest average absolute prediction error.
- **Linear Regression:** Established a strong baseline with an R² score of 0.8855.
- **Feature Importance:** GHG Emissions Intensity, ENERGY STAR Score, and Percent Electricity were among the most influential predictors.
- **Model Optimization:** GridSearchCV improved model performance by identifying more effective hyperparameter configurations.
- **Model Generalization:** Learning curves and validation analysis were used to examine model performance on unseen data.

---

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## Machine Learning & Statistical Techniques

- Supervised Machine Learning
- Regression Analysis
- Exploratory Data Analysis (EDA)
- Data Cleaning and Preprocessing
- Missing Value Treatment
- Feature Selection
- Label Encoding
- StandardScaler
- Linear Regression
- Stochastic Gradient Descent (SGD)
- Random Forest Regression
- Gradient Boosting Regression
- Ensemble Learning
- Feature Importance Analysis
- Residual Analysis
- Learning Curve Analysis
- Model Convergence Analysis
- GridSearchCV
- K-Fold Cross-Validation
- MAE, MSE, RMSE, and R² Evaluation
