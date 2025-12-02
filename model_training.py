import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
import pickle

# 1. Load dataset
df = pd.read_csv("child_data_rev.csv")

# 2. Lihat kolom dan pilih fitur
print(df.head())

# Kolom fitur dan target
X = df[['Age', 'Height', 'Weight']]
y = df['Status']  # <- gunakan kolom yang benar

# Encoding label
le = LabelEncoder()
y = le.fit_transform(y)

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# 5. Simpan model
with open("model.pkl", "wb") as f:
    pickle.dump((model, le), f)

print("✅ Model berhasil disimpan")
