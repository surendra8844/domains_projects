print("step 1: importing the libraries")
import warnings
warnings.filterwarnings('ignore')
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


print("step 2: loading the dataset")

file = r"C:\Users\HP\Desktop\projects_own_all_domains\data\airlines\Airlines Reviews and Rating.csv\Airlines Reviews and Rating.csv"

df = pd.read_csv(file)

print("step 3: data preaption")

df.info()
print(df.isna().sum())
print(df.dtypes)
print(df.head().T)
print(df.head())
print(df.describe())
print(df.describe().T)
print(df.nunique())

print(" Load data & basic cleaning (fill missing & encode target)")
# Fill missing numeric columns with median (or other strategy)
num_cols = ['Seat Comfort', 'Cabin Staff Service', 'Ground Service', 'Food & Beverages',
            'Wifi & Connectivity', 'Inflight Entertainment', 'Value For Money']
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Drop columns with too many nulls or less useful (optional)
df.drop(['Users Reviews', 'Date Flown', 'Route'], axis=1, inplace=True)

# Encode target column 'Recommended' (yes/no → 1/0)
df['Recommended'] = df['Recommended'].map({'yes': 1, 'no': 0})


print("Encode categorical variables")
cat_cols = ['Aircraft Type', 'Country', 'Type_of_Travellers', 'Seat_Types']

# Simple label encoding for ANN (or use OneHotEncoder if you prefer)
for col in cat_cols:
    df[col].fillna('Missing', inplace=True)
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])




print(df.isna().sum())

print("Prepare features & target")

X = df.drop('Recommended', axis=1)
y = df['Recommended']

print(" Train-test split and scale features")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Build ANN model")

model = Sequential()
model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(32, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(1, activation='sigmoid'))  # Binary classification output

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

print("Train the model")
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2)



print("Evaluate model performance")
# Predictions and metrics
y_pred_prob = model.predict(X_test).flatten()
y_pred = (y_pred_prob > 0.5).astype(int)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Confusion matrix
import seaborn as sns
import matplotlib.pyplot as plt
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
