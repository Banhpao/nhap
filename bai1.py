from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import pandas as pd

data = pd.read_csv('train.csv')

y = data['label']
X = data.drop('label', axis=1)

y = to_categorical(y, num_classes=10)

X_train, X_vali, y_train, y_vali = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Sequential()
model.add(Dense(600, activation='relu', input_dim=784))
model.add(Dense(400, activation='relu'))
model.add(Dense(200, activation='relu'))
model.add(Dense(10, activation='sigmoid'))

model.compile(
    loss='mean_squared_error',
    optimizer='sgd',
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=10, batch_size=10, verbose=1)

y_pred = model.predict(X_vali)

accuracy = accuracy_score(
    y_vali.argmax(axis=1),
    y_pred.argmax(axis=1)
)

print(f"D:\baitap\train.csv {accuracy:.2f}")
