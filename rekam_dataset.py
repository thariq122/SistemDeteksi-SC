import cv2
import mediapipe as mp
import csv
import os

mp_face_mesh = mp.solutions.face_mesh
cap = cv2.VideoCapture(0)
CSV_FILE = "dataset_driver.csv"

print("=== MENU REKAM DATASET ATENSI PENGENDARA (478 TITIK) ===")
print("1. Fokus (Melihat ke Depan Jalan)")
print("2. Melengos (Nengok Kanan / Kiri)")
print("3. Menunduk (Melihat ke Bawah / Main HP)")
pilihan = input("Masukkan angka kondisi (1/2/3): ")

KONDISI = ""
if pilihan == "1": KONDISI = "Fokus"
elif pilihan == "2": KONDISI = "Melengos"
elif pilihan == "3": KONDISI = "Menunduk"
else:
    print("Pilihan tidak valid!")
    exit()

print(f"\nPosisikan wajahmu sesuai kondisi: [ {KONDISI} ]")
print("Tekan 's' untuk merekam | 'q' jika sudah selesai.")
input("Tekan ENTER jika sudah siap...")

with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh:
    jumlah_data = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        jumlah_titik = 0
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            jumlah_titik = len(face_landmarks.landmark) # Deteksi otomatis jumlah titik (478)
            for i in range(0, jumlah_titik, 30): 
                landmark = face_landmarks.landmark[i]
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 2, (0, 255, 0), -1)

        cv2.putText(frame, f"Kondisi: {KONDISI}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Data Tersimpan: {jumlah_data}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Rekam Dataset', frame)
        key = cv2.waitKey(5) & 0xFF
        
        if key == ord('s') and results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            
            list_x = [lm.x for lm in face_landmarks.landmark]
            list_y = [lm.y for lm in face_landmarks.landmark]
            baris_data = list_x + list_y + [KONDISI]
            
            file_baru = not os.path.exists(CSV_FILE)
            with open(CSV_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                if file_baru:
                    header = [f'x{i}' for i in range(jumlah_titik)] + [f'y{i}' for i in range(jumlah_titik)] + ['Label']
                    writer.writerow(header)
                writer.writerow(baris_data)
                
            jumlah_data += 1
            print(f"Berhasil merekam data ke-{jumlah_data}")
            
        elif key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()