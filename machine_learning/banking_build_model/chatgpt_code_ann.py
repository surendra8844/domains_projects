print("Step 1: Importing libraries")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

print("Step 2: Loading dataset")
file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\banking\Churn_Modelling.csv"
df = pd.read_csv(file)

print("Step 3: Preprocessing")
df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, inplace=True)
df['Geography'] = df['Geography'].map({'France':1, 'Germany':2, 'Spain':3})
df['Gender'] = df['Gender'].map({'Female': 0, 'Male': 1})

X = df.drop('Exited', axis=1)
y = df['Exited']

print("Step 4: Splitting the data")
X_train, X_test, y_train, y_test = train_test_split(
    X.values, y.values, test_size=0.2, random_state=0
)

print("Step 5: Standardizing features")
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

print("Step 6: Building the Neural Network")
classifier = Sequential()
classifier.add(Dense(units=11, activation='relu', input_shape=(X_train.shape[1],)))
classifier.add(Dense(units=7, activation='relu'))
classifier.add(Dropout(0.2))
classifier.add(Dense(units=6, activation='relu'))
classifier.add(Dropout(0.3))
classifier.add(Dense(units=1, activation='sigmoid'))

classifier.summary()  # This will now work


print("Step 7: Compiling the model")
opt = tf.keras.optimizers.Adam(learning_rate=0.01)
classifier.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True
)

print("Step 8: Training the model")
model_history = classifier.fit(
    X_train, y_train,
    validation_split=0.33,
    batch_size=10,
    epochs=1000,
    callbacks=[early_stopping],
    verbose=1
)

# Plotting accuracy
plt.plot(model_history.history['accuracy'])
plt.plot(model_history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')
plt.show()

# Plotting loss
plt.plot(model_history.history['loss'])
plt.plot(model_history.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')
plt.show()

print("Step 9: Evaluation on Test Data")
y_pred = classifier.predict(X_test)
y_pred = (y_pred >= 0.5)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

score = accuracy_score(y_test, y_pred)
print("Test Accuracy Score:", score)
