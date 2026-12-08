
# PlacePredict AI

A machine learning-based student placement prediction and career readiness assessment system built using Python, Scikit-learn and Streamlit.

## Overview

PlacePredict AI analyzes academic performance, technical skills, communication skills, internships, projects and other student attributes to predict simulated placement outcomes and provide personalized career preparation recommendations.

## Key Features

- Interactive placement prediction dashboard
- Personalized student assessment
- Five machine learning classification algorithms
- Hyperparameter tuning using GridSearchCV
- Stratified 5-fold cross-validation
- ROC-AUC and confusion matrix analysis
- Feature importance visualization
- Career readiness scoring
- Personalized career recommendations
- Downloadable assessment reports
- Interactive dataset analytics
- Responsive interface with smooth animations

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Streamlit | Web Application |
| Scikit-learn | Machine Learning |
| Pandas | Data Processing |
| NumPy | Numerical Computing |
| Plotly | Interactive Visualization |
| Joblib | Model Serialization |

## Machine Learning Algorithms

- Logistic Regression
- Random Forest
- Support Vector Machine
- Decision Tree
- Gradient Boosting

## Machine Learning Workflow

1. Dataset generation and preprocessing
2. Stratified training and test split
3. Feature scaling
4. Model training
5. Hyperparameter optimization
6. Cross-validation
7. Best model selection using F1 score
8. Independent test-set evaluation
9. Model serialization
10. Real-time prediction

## Model Performance

Selected Model: Logistic Regression

| Evaluation Metric | Result |
|---|---|
| Test Accuracy | 74.25% |
| Recall | 73.44% |
| F1 Score | 64.60% |
| ROC-AUC | 83.03% |
| Cross-validation F1 | 68.47% |
| Dataset Size | 2,000 records |
| Input Features | 10 |

The model is selected based on cross-validation F1 score rather than test accuracy alone.

## Input Features

- CGPA
- Class 10 Percentage
- Class 12 Percentage
- Internships
- Projects
- Certifications
- Aptitude Score
- Communication Score
- Technical Score
- Active Backlogs

Student names are optional and used only to personalize assessment reports, not for machine learning predictions.

## Project Structure

```text
PlacePredict-AI/
├── .streamlit/
├── app.py
├── generate_dataset.py
├── train_model.py
├── placement_data.csv
├── model.pkl
├── model_results.json
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Generate Dataset

```bash
python generate_dataset.py
```

### Train Machine Learning Models

```bash
python train_model.py
```

### Run Application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Application Modules

- Overview Dashboard
- Placement Prediction
- Model Performance
- Dataset Analytics
- About Project

## Dataset and Limitations

The project uses 2,000 synthetically generated student records for educational and experimental purposes.

Model performance reflects patterns within the synthetic dataset and does not represent validated real-world recruitment accuracy.

Career readiness scores and recommendations are rule-based guidelines.

## Future Improvements

- Integration of real-world placement datasets
- External model validation
- Advanced model explainability
- Institution-specific placement analytics

## Author

**Arghyadip Roy**

B.Tech in Information Technology  
Haldia Institute of Technology

---

Developed as a machine learning and data analytics portfolio project.
