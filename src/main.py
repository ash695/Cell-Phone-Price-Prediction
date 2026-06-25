"""
CELLPHONE-PRICE-PREDICTION - Machine Learning Project
Author: Ashish Abhishek
GitHub: https://github.com/ash695

This module contains the complete ML pipeline for the project.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (12, 6)

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

df = pd.read_csv("datasets_11167_15520_train.csv")

df.head()

df.shape

df.info()

df.describe()

df.isnull().sum()

df.duplicated().sum()

plt.figure(figsize=(6,4))

sns.countplot(
    x='price_range',
    data=df
)

plt.title('Price Range Distribution')

plt.show()

df.hist(
    figsize=(18,15)
)

plt.tight_layout()

plt.show()

plt.figure(figsize=(14,10))

sns.heatmap(
    df.corr(),
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.show()

for col in df.columns[:-1]:

    plt.figure(figsize=(6,3))

    sns.boxplot(
        x=df[col]
    )

    plt.title(col)

    plt.show()

X = df.drop('price_range', axis=1)

y = df['price_range']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

lr = LogisticRegression()

lr.fit(X_train_scaled, y_train)

lr_pred = lr.predict(X_test_scaled)

print(classification_report(y_test, lr_pred))

dt = DecisionTreeClassifier(
    random_state=42
)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

print(classification_report(y_test, dt_pred))

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print(classification_report(y_test, rf_pred))

gb = GradientBoostingClassifier(
    random_state=42
)

gb.fit(X_train, y_train)

gb_pred = gb.predict(X_test)

print(classification_report(y_test, gb_pred))

knn = KNeighborsClassifier(
    n_neighbors=5
)

knn.fit(X_train_scaled, y_train)

knn_pred = knn.predict(X_test_scaled)

print(classification_report(y_test, knn_pred))

nb = GaussianNB()

nb.fit(X_train_scaled, y_train)

nb_pred = nb.predict(X_test_scaled)

print(classification_report(y_test, nb_pred))

svm = SVC()

svm.fit(X_train_scaled, y_train)

svm_pred = svm.predict(X_test_scaled)

print(classification_report(y_test, svm_pred))

comparison = pd.DataFrame({

    'Model':[
        'Logistic Regression',
        'Decision Tree',
        'Random Forest',
        'Gradient Boosting',
        'KNN',
        'Naive Bayes',
        'SVM'
    ],

    'Accuracy':[

        accuracy_score(y_test, lr_pred),
        accuracy_score(y_test, dt_pred),
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, gb_pred),
        accuracy_score(y_test, knn_pred),
        accuracy_score(y_test, nb_pred),
        accuracy_score(y_test, svm_pred)
    ],

    'Precision':[

        precision_score(y_test, lr_pred, average='weighted'),
        precision_score(y_test, dt_pred, average='weighted'),
        precision_score(y_test, rf_pred, average='weighted'),
        precision_score(y_test, gb_pred, average='weighted'),
        precision_score(y_test, knn_pred, average='weighted'),
        precision_score(y_test, nb_pred, average='weighted'),
        precision_score(y_test, svm_pred, average='weighted')
    ],

    'Recall':[

        recall_score(y_test, lr_pred, average='weighted'),
        recall_score(y_test, dt_pred, average='weighted'),
        recall_score(y_test, rf_pred, average='weighted'),
        recall_score(y_test, gb_pred, average='weighted'),
        recall_score(y_test, knn_pred, average='weighted'),
        recall_score(y_test, nb_pred, average='weighted'),
        recall_score(y_test, svm_pred, average='weighted')
    ],

    'F1 Score':[

        f1_score(y_test, lr_pred, average='weighted'),
        f1_score(y_test, dt_pred, average='weighted'),
        f1_score(y_test, rf_pred, average='weighted'),
        f1_score(y_test, gb_pred, average='weighted'),
        f1_score(y_test, knn_pred, average='weighted'),
        f1_score(y_test, nb_pred, average='weighted'),
        f1_score(y_test, svm_pred, average='weighted')
    ]
})

comparison.sort_values(
    by='F1 Score',
    ascending=False
)

metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']

ax = comparison.plot(
    x='Model',
    y=metrics,
    kind='bar',
    figsize=(12,6)
)

plt.title('Model Performance Comparison')
plt.ylabel('Score')
plt.xlabel('Models')
plt.ylim(0.0,1.05)

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

best_model = comparison.sort_values(
    by='Accuracy',
    ascending=False
)

best_model

print(classification_report(y_test, lr_pred))

cm = confusion_matrix(y_test, lr_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': np.mean(np.abs(lr.coef_), axis=0)
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print(feature_importance.head(10))

plt.figure(figsize=(10,6))
sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance.head(10)
)
plt.title('Top 10 Important Features')
plt.show()