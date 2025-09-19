from jax import print_environment_info

print("step 1: importing the libraires")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import tensorflow
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import LeakyReLU, PReLU, ELU, ReLU
from tensorflow.keras.layers import Dropout


print("step 2: loading the files")
file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\banking\Churn_Modelling.csv"

df = pd.read_csv(file)
print("step 3: data preption")
df.info()

# no missing values

print(df.dtypes)

label_encoder = LabelEncoder()

df['Surname'] = label_encoder.fit_transform(df[['Surname']])
df['Geography'] = df['Geography'].map({'France':1,'Germany':2,'Spain':3})
df['Gender'] = df['Gender'].map({'Female' : 0,'Male': 1})

X = df.drop(['Exited'],axis= 1)
y = df['Exited']


print("step 4: splittingt the data")
X_train,X_test,y_train,y_test=train_test_split(
    X.values,
    y.values,
    test_size=0.2,
    random_state=0
)

print("step spl apply standform")
sc = StandardScaler()

X_train=sc.fit_transform(X_train)
X_test=sc.transform(X_test)


print("step 5: nural network creation")
classifier = Sequential()

print("step 5.1: to add alyers to nural network")

classifier.add(Dense(units=11,activation='relu'))
classifier.add(Dense(units=7,activation='relu'))
classifier.add(Dropout(0.2))
classifier.add(Dense(units=6,activation='relu'))
classifier.add(Dropout(0.3))
classifier.add(Dense(1,activation='sigmoid'))


opt=tensorflow.keras.optimizers.Adam(learning_rate=0.01)

print("step 6: nural network compliation")
classifier.compile(
    optimizer = opt,
    loss = 'binary_crossentropy',
    metrics = ['accuracy']
)


import tensorflow as tf
early_stopping= tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    min_delta=0.0001,
    patience=20,
    verbose=1,
    mode="auto",
    baseline=None,
    restore_best_weights=False,
    start_from_epoch=0,
)



print("step 7: nural network training")
model_history = classifier.fit(
    X_train,
    y_train,
    validation_split=0.33,
    batch_size=10,
    epochs=1000,
    callbacks=early_stopping
)

model_history.history.keys()

print("vial the data ")
plt.plot(model_history.history['accuracy'])
plt.plot(model_history.history['val_accuracy'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend(['train', 'test'], loc='upper left')
plt.show()

plt.plot(model_history.history['loss'])
plt.plot(model_history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'test'], loc='upper left')
plt.show()



y_pred = classifier.predict(X_test)
y_pred = (y_pred >= 0.5)



from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,y_pred)
print(cm)


from sklearn.metrics import accuracy_score
score=accuracy_score(y_pred,y_test)

print(score)