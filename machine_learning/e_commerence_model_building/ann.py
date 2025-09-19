print("Step 1: Importing Libraries")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam, RMSprop
from scikeras.wrappers import KerasClassifier

print("Step 2: Loading Dataset")

df = pd.read_csv(r"C:\Users\HP\Desktop\projects_own_all_domains\data\e-commerence\cleaned_data\cleaned_data.csv")

print("Step 3: Data Preparation")

df['user_name'] = df['user_name'].astype('category').cat.codes

label_encoder = LabelEncoder()
df['country'] = label_encoder.fit_transform(df['country'])
df['product_category'] = label_encoder.fit_transform(df['product_category'])
df['payment_method'] = label_encoder.fit_transform(df['payment_method'])

scaler = StandardScaler()
df['age'] = scaler.fit_transform(df[['age']])
df['purchase_amount'] = scaler.fit_transform(df[['purchase_amount']])

df.drop(['hour', 'minute', 'seconds', 'transaction_id'], axis=1, inplace=True)

X = df.drop('product_category', axis=1)
y = df['product_category']
num_classes = len(np.unique(y))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=3)

print("Step 4: Building ANN Model Function")

def create_model(optimizer='adam', dropout_rate=0.3):
    model = Sequential()
    model.add(Dense(128, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(loss='sparse_categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])
    return model

# Wrap the model using KerasClassifier
model = KerasClassifier(model=create_model, verbose=1)

# Parameter grid for GridSearchCV
param_grid = {
    'optimizer': ['adam', 'rmsprop'],
    'dropout_rate': [0.2, 0.3, 0.4],
    'batch_size': [32, 64],
    'epochs': [50, 100]
}

# Step 5: Applying GridSearchCV
print("Step 5: Applying GridSearchCV")
grid = GridSearchCV(estimator=model, param_grid=param_grid, cv=3, scoring='accuracy')
grid.fit(X_train, y_train)

print("Best Params from GridSearchCV:", grid.best_params_)
print("Best Score from GridSearchCV:", grid.best_score_)

# Step 6: Applying RandomizedSearchCV
print("Step 6: Applying RandomizedSearchCV")
random_search = RandomizedSearchCV(estimator=model, param_distributions=param_grid, n_iter=5, cv=3, scoring='accuracy', random_state=42)
random_search.fit(X_train, y_train)

print("Best Params from RandomizedSearchCV:", random_search.best_params_)
print("Best Score from RandomizedSearchCV:", random_search.best_score_)

# Step 7: Final Evaluation with the best model from GridSearchCV
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)
print("Classification Report (GridSearchCV):\n", classification_report(y_test, y_pred))
