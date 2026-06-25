# Cellphone Price Range Prediction

**Author:** Ashish Abhishek  
**GitHub:** https://github.com/ash695  

## Overview

A machine learning project that predicts the price range of mobile phones based on their technical specifications and features using advanced classification algorithms.

### Objective
To build an accurate machine learning model that can classify mobile phones into different price ranges (Low, Medium, High, Very High) based on their hardware and software specifications.

### Domain
**E-commerce / Consumer Electronics**

---

## Dataset

**Source:** Mobile phone specifications and price ranges dataset

**Size:** 2000 samples with 20 features

**Target Variable:** Price Range (Classification: 0=Low, 1=Medium, 2=High, 3=Very High)

### Key Features

- RAM (Memory) - in MB
- Internal Storage - in GB
- Primary Camera - in MP
- Secondary Camera - in MP
- Battery Power - in mAh
- Screen Size - in inches
- Screen Resolution - pixels
- Processor Speed - in GHz
- Weight - in grams
- 4G & 5G connectivity (binary)
- Dual SIM capability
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
│   └── CellphonePricePred.ipynb         # Complete Jupyter notebook with analysis
│
├── src/
│   └── main.py                 # Clean Python code for the project
│
├── data/
│   └── [dataset files]         # Dataset files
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
- Statistical analysis of 2000 phone specifications
- Distribution analysis of price ranges across features
- Correlation analysis to identify key price drivers
- Missing value handling (minimal missing data)
- Outlier detection and treatment

### 2. Data Preprocessing
- Feature scaling/normalization using StandardScaler
- No categorical encoding needed (all numerical features)
- Train-Test split: 80-20
- Balanced class distribution across price ranges

### 3. Model Development
Seven machine learning models were trained and evaluated:
- **Logistic Regression** - Linear baseline model
- **Decision Tree** - Non-linear tree-based model
- **Random Forest** - Ensemble of decision trees
- **Gradient Boosting** - Advanced ensemble method
- **KNN** - Distance-based classifier
- **Naive Bayes** - Probabilistic classifier
- **Support Vector Machine (SVM)** - Non-linear classifier

### 4. Model Evaluation
- Train-test split validation (80-20)
- Cross-validation for robust assessment
- Performance metrics evaluated:
  - Accuracy
  - Precision (per class)
  - Recall (per class)
  - F1-Score (per class)
  - Confusion Matrix
  - ROC curves

### 5. Model Comparison & Selection
Comprehensive comparison of all 7 models to identify the best performer.

---

## Results Summary

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| **Logistic Regression** | **96.50%** | **0.9650** | **0.9650** | **0.9650** |
| Gradient Boosting | 91.25% | 0.9124 | 0.9125 | 0.9123 |
| SVM | 89.50% | 0.9069 | 0.8950 | 0.8956 |
| Random Forest | 87.75% | 0.8776 | 0.8775 | 0.8774 |
| Decision Tree | 83.00% | 0.8319 | 0.8300 | 0.8302 |
| Naive Bayes | 81.00% | 0.8113 | 0.8100 | 0.8105 |
| KNN | 50.00% | 0.5211 | 0.5000 | 0.5054 |

### Best Performing Model: Logistic Regression

**Accuracy:** 96.50%  
**Precision:** 96.50%  
**Recall:** 96.50%  
**F1-Score:** 0.9650  

#### Per-Class Performance (Logistic Regression)

| Price Range | Precision | Recall | F1-Score | Support |
|------------|-----------|--------|----------|---------|
| Low (0) | 0.99 | 0.98 | 0.98 | 100 |
| Medium (1) | 0.96 | 0.96 | 0.96 | 100 |
| High (2) | 0.95 | 0.94 | 0.94 | 100 |
| Very High (3) | 0.96 | 0.98 | 0.97 | 100 |

**Macro Average:** 0.96 (97% Precision, 96% Recall)  
**Weighted Average:** 0.96 across all classes

### Key Findings

1. **Logistic Regression is the optimal model** - Despite its simplicity, it outperforms complex ensemble methods with 96.5% accuracy, demonstrating that the price range classification is inherently linear in this feature space.

2. **Strong performance across all price ranges** - The model maintains consistent precision and recall across all four price categories (94-99%), indicating balanced learning capability.

3. **Very High price range has highest recall (98%)** - The model is excellent at identifying premium phones (Very High price range) with minimal false negatives.

4. **Gradient Boosting as strong alternative** - At 91.25% accuracy, Gradient Boosting serves as a reliable backup model with good generalization.

5. **KNN performs poorly (50% accuracy)** - Distance-based methods are ineffective on this dataset, likely due to high-dimensional feature space, suggesting the data is not clustered by simple Euclidean distance.

---

## Challenges Faced and Solutions

### Challenge 1: Model Selection Among High Performers
**Issue:** Multiple models (LR, GB, SVM) showed good performance, making it difficult to choose the best one for production.  
**Solution:** Used comprehensive comparison metrics (Accuracy, Precision, Recall, F1-Score) and selected Logistic Regression for its:
- Highest overall accuracy (96.5%)
- Simplicity and interpretability
- Faster inference time
- Lower computational requirements for deployment

### Challenge 2: Handling All Numerical Features
**Issue:** Dataset consisted entirely of numerical features with different scales (RAM in MB vs Screen size in inches).  
**Solution:** Applied StandardScaler to normalize all features to mean=0, std=1, improving model convergence and performance significantly.

### Challenge 3: Balanced Multi-Class Classification
**Issue:** Needed equal performance across all 4 price categories without class imbalance issues.  
**Solution:** Dataset had naturally balanced classes (500 samples per category), and chose evaluation metrics that are class-aware (Precision, Recall, F1-Score for each class separately).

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
jupyter notebook notebooks/CellphonePricePred.ipynb
```

---

## Technologies Used

### Libraries
- **Pandas** (1.3.0+) - Data manipulation and analysis
- **NumPy** (1.21.0+) - Numerical computing
- **Scikit-learn** (0.24.0+) - Machine learning algorithms
  - LogisticRegression, DecisionTreeClassifier, RandomForestClassifier
  - GradientBoostingClassifier, KNeighborsClassifier, GaussianNB, SVC
  - train_test_split, StandardScaler, cross_val_score
- **Matplotlib** (3.3.0+) - Static visualizations
- **Seaborn** (0.11.0+) - Statistical data visualization
- **Jupyter Notebook** - Interactive development environment

### Techniques
- Exploratory Data Analysis (EDA) with statistical summaries
- Feature scaling using StandardScaler
- Train-test split (80-20) validation methodology
- Cross-validation for robustness assessment
- Multi-class classification evaluation
- Model comparison using multiple metrics

---

## Model Recommendations

### For Production Deployment
**Recommended Model:** Logistic Regression

**Reasons:**
1. **Highest accuracy (96.5%)** - Best overall performance on test data
2. **Fast inference** - Can classify phones in milliseconds
3. **Low memory footprint** - Suitable for edge devices and mobile apps
4. **Interpretability** - Can explain feature importance and decision boundaries
5. **Stability** - Consistent performance across all price categories
6. **Maintainability** - Simple to update and monitor in production

### Alternative Model
**Gradient Boosting** (91.25% accuracy) can serve as a backup with enhanced robustness for edge cases.

### Deployment Monitoring
- Track prediction accuracy monthly against new phone listings
- Monitor feature distributions for data drift
- Set up retraining pipeline if accuracy drops below 94%
- Implement feedback loop from actual market prices

---

## Future Improvements

1. **Deep Learning Approach** - Explore neural networks (3-4 hidden layers) to potentially improve beyond 96.5%
2. **Feature Engineering** - Create interaction features (RAM × Storage) and polynomial features
3. **Ensemble Stacking** - Combine Logistic Regression + Gradient Boosting predictions
4. **API Deployment** - Create REST API using Flask/FastAPI for real-time predictions
5. **Mobile App Integration** - Deploy model to mobile applications for on-device predictions
6. **Real-world Validation** - Test on current market data to ensure relevance
7. **Hyperparameter Optimization** - Use GridSearchCV to fine-tune LogisticRegression parameters

---

## Key Learnings

- Logistic Regression remains competitive with complex ensemble methods when data is inherently linear
- Proper feature scaling is critical for algorithms like Logistic Regression and SVM
- Per-class metrics (Precision, Recall, F1) are essential for multi-class problems beyond overall accuracy
- Model simplicity can be an advantage in production environments (faster, more interpretable, easier to maintain)
- Cross-validation provides confidence in model generalization capabilities

---

## References

- Scikit-learn Classification Metrics: https://scikit-learn.org/stable/modules/model_evaluation.html
- Multi-class Classification Best Practices: https://developers.google.com/machine-learning/guides/rules-of-ml
- Feature Scaling Importance: https://scikit-learn.org/stable/modules/preprocessing.html

---

## License

This project is open source and available under the MIT License.

---

## Contact

**Ashish Abhishek**
- GitHub: https://github.com/ash695
- LinkedIn: https://www.linkedin.com/in/ashish-abhishek-9128761b6
- Email: ash6ash9ash@gmail.com

---

**Last Updated:** June 2026  
**Status:** Complete & Production-Ready
