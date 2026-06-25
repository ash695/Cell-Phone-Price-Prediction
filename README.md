# Cellphone Price Range Prediction

**Author:** Ashish Abhishek  
**GitHub:** https://github.com/ash695  
**Project ID:** PRCP-1009

## Overview

A machine learning project that predicts the price range of mobile phones based on their technical specifications and features.

### Objective
To build an accurate machine learning model that can classify mobile phones into different price ranges (Low, Medium, High, Very High) based on their specifications.

### Domain
**E-commerce / Consumer Electronics**

---

## Dataset

**Source:** https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1009-CellphonePricePred.zip

**Size:** Comprehensive dataset with multiple features for prediction

**Target Variable:** Price Range (Classification: 0=Low, 1=Medium, 2=High, 3=Very High)

### Key Features

- RAM (Memory)
- Internal Storage
- Primary and Secondary Camera specs
- Battery Power
- Screen size and resolution
- Processor Speed
- Weight and dimensions
- Connectivity features (4G, 5G, etc.)
- And other technical specifications


---

## Project Structure

```
cellphone-price-prediction/
├── README.md                    # Project documentation
├── SETUP.md                     # Setup and installation guide
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore file
│
├── notebooks/
│   └── cellphone-price-prediction.ipynb    # Complete Jupyter notebook with analysis
│
├── src/
│   └── main.py                 # Clean Python code for the project
│
├── data/
│   ├── README.md               # Data documentation
│   └── [raw data files]        # Dataset files
│
└── results/
    ├── model_comparison.txt    # Model performance comparison
    ├── confusion_matrix.png    # Confusion matrix visualization
    ├── roc_curve.png          # ROC curve
    └── feature_importance.png # Feature importance plot
```

---

## Methodology

### 1. Exploratory Data Analysis (EDA)
- Statistical analysis of features
- Distribution analysis
- Correlation analysis
- Missing value handling
- Outlier detection

### 2. Data Preprocessing
- Feature scaling/normalization
- Encoding categorical variables
- Handling imbalanced data (if applicable)
- Feature engineering

### 3. Model Development
Multiple machine learning models were trained and evaluated:
- **Logistic Regression** - Baseline model
- **Random Forest Classifier** - Ensemble method
- **Gradient Boosting** - Advanced ensemble
- **Support Vector Machine (SVM)** - Non-linear classifier
- **[Other models tested]**

### 4. Model Evaluation
- Train-test split validation
- Cross-validation (k-fold)
- Performance metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
  - ROC-AUC
  - Confusion Matrix

### 5. Model Comparison
Detailed comparison of all models with recommendations for production deployment.

---

## Results Summary

### Best Performing Model
**[Model Name]** with the following metrics:
- **Accuracy:** [X]%
- **Precision:** [X]%
- **Recall:** [X]%
- **F1-Score:** [X]
- **ROC-AUC:** [X]

### Key Findings
1. [Finding 1]
2. [Finding 2]
3. [Finding 3]

---

## Challenges Faced and Solutions

### Challenge 1: [Challenge Name]
**Issue:** [Description]  
**Solution:** [Solution implemented]  
**Technique Used:** [ML/Data processing technique]

### Challenge 2: [Challenge Name]
**Issue:** [Description]  
**Solution:** [Solution implemented]  
**Technique Used:** [ML/Data processing technique]

### Challenge 3: Data Imbalance (if applicable)
**Technique Used:** Class weighting, SMOTE, or stratified sampling

---

## Installation and Setup

For detailed setup instructions, see [SETUP.md](SETUP.md)

### Quick Start
```bash
# Clone the repository
git clone https://github.com/ash695/cellphone-price-prediction

# Install dependencies
pip install -r requirements.txt

# Run the analysis
python src/main.py
```

### Using Jupyter Notebook
```bash
jupyter notebook notebooks/cellphone-price-prediction.ipynb
```

---

## Technologies Used

### Libraries
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning algorithms
- **Matplotlib & Seaborn** - Data visualization
- **Jupyter Notebook** - Interactive development

### Techniques
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Model Selection and Hyperparameter Tuning
- Cross-validation
- Performance Metrics and Evaluation

---

## Model Recommendations

### For Production Deployment
**Recommended Model:** [Model Name]

**Reasons:**
- Highest balanced accuracy
- Good generalization capability
- Reasonable inference time
- Interpretability

### Monitoring Metrics
- Track prediction accuracy over time
- Monitor feature distributions
- Implement retraining pipeline

---

## Future Improvements

1. **Advanced Feature Engineering** - Create domain-specific features
2. **Deep Learning** - Explore neural network approaches
3. **Ensemble Methods** - Stack multiple models for better predictions
4. **API Deployment** - Create REST API using Flask/FastAPI
5. **Real-time Predictions** - Implement streaming data pipeline
6. **Model Monitoring** - Set up production monitoring dashboard

---

## Key Learnings

- Importance of thorough EDA before modeling
- Impact of feature scaling on model performance
- Trade-offs between model complexity and interpretability
- Value of cross-validation for robust evaluation
- Real-world data challenges and practical solutions

---

## References

- Scikit-learn Documentation: https://scikit-learn.org/
- Machine Learning Best Practices: https://developers.google.com/machine-learning
- Kaggle ML Tutorials: https://www.kaggle.com/learn

---

## License

This project is open source and available under the MIT License.

---

## Contact

**Ashish Abhishek**
- GitHub: https://github.com/ash695
- LinkedIn: https://www.linkedin.com/in/ashish-abhishek-9128761b6
- Email: ashishabhishek569@gmail.com

---

**Last Updated:** June 2026
