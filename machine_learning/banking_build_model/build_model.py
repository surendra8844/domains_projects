print("step 1: importing the libraries")

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.svm import  SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


print("step 2: loading the dataset")

file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\banking\Churn_Modelling.csv"

df = pd.read_csv(file)

print("step 3: datapreption")
df.info()

# no missing values

print(df.dtypes)

label_encoder = LabelEncoder()

df['Surname'] = label_encoder.fit_transform(df[['Surname']])
df['Geography'] = df['Geography'].map({'France':1,'Germany':2,'Spain':3})
df['Gender'] = df['Gender'].map({'Female' : 0,'Male': 1})

print(df.corr()['Exited'].sort_values(ascending = False))


X = df.drop(['Exited'],axis= 1)
y = df['Exited']


print("step 4: splitting the dataset")
X_train,X_test,y_train,y_test=train_test_split(
    X.values,
    y.values,
    test_size = 0.2,
    random_state = 0
)

print("step 5: model creation")
log_cl = LogisticRegression(solver = 'lbfgs',max_iter = 5000)
tree = DecisionTreeClassifier()
rf = RandomForestClassifier()
svc = SVC()

classifiers = [log_cl,tree,rf,svc]

print("step 6: model training")

for classifier in classifiers:
    print("\n==============================")
    print(f"Model: {classifier.__class__.__name__}")

    # Fit the model
    classifier.fit(X_train, y_train)

    # Predictions
    y_pred = classifier.predict(X_test)

    # Accuracy
    print("Training Score:", classifier.score(X_train, y_train))
    print("Testing Score:", classifier.score(X_test, y_test))

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix: {classifier.__class__.__name__}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()


