import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# Load CSV data
df = pd.read_csv("data1.csv")

# Prepare data
labels = df['label'].values
X = df.drop(columns=['label']).values.astype('float32') / 255.0
X = X.reshape(-1, 64, 64, 1)

# Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(labels)
y = to_categorical(y)

# Save label encoder
joblib.dump(encoder, "label_encoder.pkl")

# Split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Define model
def build_model(input_shape=(64, 64, 1), num_classes=5):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Train
model = build_model(num_classes=y.shape[1])
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=15, batch_size=32)

# Save model
model.save("omr_cnn_model.h5")
