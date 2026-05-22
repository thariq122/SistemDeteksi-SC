import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

print("=== PROSES TRAINING AI ATENSI PENGENDARA (FIX) ===")

# 1. Baca data dari file CSV
print("🔄 Membaca file dataset_driver.csv...")
df = pd.read_csv("dataset_driver.csv")

# 2. Sinkronisasi Label
df['Label'] = df['Label'].replace('Normal', 'Fokus')

# 3. Ubah ke nilai array POLOS (Buang nama kolom x0, y0 biar gak eror lagi)
X = df.drop(columns=['Label']).values  # .values mengubahnya jadi angka polos
y = df['Label'].values

print(f"📊 Total baris data terkumpul: {len(df)}")

# 4. Membagi data untuk Belajar (80%) dan Ujian (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Latih AI
print("\n🤖 AI sedang mempelajari pola koordinat wajahmu...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Menguji kepintaran AI
y_pred = model.predict(X_test)
akurasi = accuracy_score(y_test, y_pred)
print(f"🎯 Akurasi Kepintaran AI Kamu: {akurasi * 100:.2f}%")

# 7. Simpan Otak AI
MODEL_FILE = "model_atensi_driver.pkl"
with open(MODEL_FILE, 'wb') as f:
    pickle.dump(model, f)

print(f"💾 SUKSES! Otak AI diperbarui tanpa nama kolom: {MODEL_FILE}")