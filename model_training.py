import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
import pickle

# ====== Load dataset ======
df = pd.read_csv("child_data_rev.csv")

# Pastikan kolom Sex dalam format angka
df['Sex'] = df['Sex'].map({"Male": 1, "Female": 0})

# Fitur dan target
X = df[['Age', 'Height', 'Weight', 'Sex']]
y = df['Status']

# Encode class gizi
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# Train model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Simpan model (FORMAT BENAR)
with open("model.pkl", "wb") as f:
    pickle.dump({"model": model, "encoder": label_encoder}, f)

print("✅ MODEL TERSIMPAN! (model.pkl)")
