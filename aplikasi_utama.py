import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
import os

# Matikan log warning pygame agar terminal bersih
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
from pygame import mixer

# 1. Inisialisasi Audio Mixer
mixer.init()

# 2. Load Otak AI (Posisi Kepala)
with open("model_atensi_driver.pkl", "rb") as f:
    model_ai = pickle.load(f)

mp_face_mesh = mp.solutions.face_mesh
cap = cv2.VideoCapture(0)

print("=== APLIKASI ATENSI PENGENDARA + DETEKSI MATA KANTUK AKTIF ===")
print("Tekan 'q' pada keyboard untuk mematikan sistem.")

# Variabel Timer Kelalaian Kepala
waktu_mulai_lalai = None
DURASI_TOLERANSI_KEPALA = 1.5 

# Variabel Timer Mengantuk (Mata Tertutup)
waktu_mulai_merem = None
DURASI_TOLERANSI_MEREM = 1.0 # Merem lebih dari 1 detik langsung dianggap mengantuk
AMBANG_BATAS_EAR = 0.21       # Jika nilai EAR di bawah ini, mata dianggap tertutup (bisa disesuaikan)

# Indeks Titik Kelopak Mata MediaPipe (Atas, Bawah, Kiri, Kanan)
MATA_KIRI = [159, 145, 33, 133]   # [Atas, Bawah, Pojok Kiri, Pojok Kanan]
MATA_KANAN = [386, 374, 362, 263] # [Atas, Bawah, Pojok Kiri, Pojok Kanan]

def hitung_ear(landmark, indeks_mata, w, h):
    # Ambil koordinat pixel asli
    p_atas = np.array([landmark[indeks_mata[0]].x * w, landmark[indeks_mata[0]].y * h])
    p_bawah = np.array([landmark[indeks_mata[1]].x * w, landmark[indeks_mata[1]].y * h])
    p_kiri = np.array([landmark[indeks_mata[2]].x * w, landmark[indeks_mata[2]].y * h])
    p_kanan = np.array([landmark[indeks_mata[3]].x * w, landmark[indeks_mata[3]].y * h])
    
    # Hitung Jarak Vertikal (Kelopak Atas ke Kelopak Bawah)
    jarak_vertikal = np.linalg.norm(p_atas - p_bawah)
    # Hitung Jarak Horizontal (Lebar Mata)
    jarak_horizontal = np.linalg.norm(p_kiri - p_kanan)
    
    # Rumus Eye Aspect Ratio
    ear = jarak_vertikal / (jarak_horizontal if jarak_horizontal != 0 else 1)
    return ear

with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh:
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        status_prediksi = "Wajah Tidak Terdeteksi"
        warna_teks = (255, 255, 255)

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            
            # --- DETEKSI 1: HITUNG KANTUK LEWAT MATA (EAR) ---
            ear_kiri = hitung_ear(face_landmarks.landmark, MATA_KIRI, w, h)
            ear_kanan = hitung_ear(face_landmarks.landmark, MATA_KANAN, w, h)
            rata_rata_ear = (ear_kiri + ear_kanan) / 2.0
            
            is_merem = rata_rata_ear < AMBANG_BATAS_EAR

            # --- DETEKSI 2: TEBAKAN AI UNTUK POSISI KEPALA ---
            list_x = [lm.x for lm in face_landmarks.landmark]
            list_y = [lm.y for lm in face_landmarks.landmark]
            koordinat_sekarang = list_x + list_y
            input_polos = np.array([koordinat_sekarang])
            status_kepala = model_ai.predict(input_polos)[0]

            # --- LOGIKA PRIORITAS ALARM SUARA ---
            if is_merem:
                status_prediksi = "Mengantuk (Merem)"
                warna_teks = (0, 0, 255) # Merah Bahaya
                
                # Jalankan timer merem
                if waktu_mulai_merem is None:
                    waktu_mulai_merem = time.time()
                
                durasi_merem = time.time() - waktu_mulai_merem
                if durasi_merem >= DURASI_TOLERANSI_MEREM and not mixer.music.get_busy():
                    mixer.music.load("mengantuk.mp3")
                    mixer.music.play()
                
                # Reset timer kepala karena prioritasnya sekarang adalah ngantuk
                waktu_mulai_lalai = None
                
            else:
                # Jika mata terbuka, reset timer merem
                waktu_mulai_merem = None
                status_prediksi = status_kepala
                
                # Jalankan logika timer kelalaian kepala (Melengos/Menunduk)
                if status_prediksi in ["Melengos", "Menunduk"]:
                    if waktu_mulai_lalai is None:
                        waktu_mulai_lalai = time.time()
                    
                    durasi_lalai = time.time() - waktu_mulai_lalai
                    if durasi_lalai >= DURASI_TOLERANSI_KEPALA and not mixer.music.get_busy():
                        if status_prediksi == "Melengos":
                            mixer.music.load("melengos.mp3")
                        elif status_prediksi == "Menunduk":
                            mixer.music.load("menunduk.mp3")
                        mixer.music.play()
                else:
                    waktu_mulai_lalai = None
                    # Jika kondisi Fokus dan tidak ada audio berputar, matikan suara
                    if not mixer.music.get_busy():
                        mixer.music.stop()

            # Atur warna tema visual teks di layar
            if status_prediksi == "Fokus":
                warna_teks = (0, 255, 0)      # Hijau
            elif status_prediksi == "Melengos":
                warna_teks = (0, 165, 255)    # Oranye
            elif status_prediksi in ["Menunduk", "Mengantuk (Merem)"]:
                warna_teks = (0, 0, 255)      # Merah

            # Gambar beberapa bintik pelacak wajah (termasuk area mata)
            for i in range(0, len(list_x), 30): 
                landmark = face_landmarks.landmark[i]
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 2, warna_teks, -1)
                
            # Gambar titik deteksi mata agar terlihat interaktif
            for idx in MATA_KIRI + MATA_KANAN:
                lm = face_landmarks.landmark[idx]
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, (255, 255, 0), -1)

        # 5. Tampilkan status dan nilai EAR di layar
        cv2.putText(frame, f"STATUS: {status_prediksi}", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1.1, warna_teks, 3)
        cv2.putText(frame, f"Mata (EAR): {rata_rata_ear:.2f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Sistem Cerdas - Atensi Pengendara', frame)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("\nSistem dinonaktifkan. Terima kasih!")