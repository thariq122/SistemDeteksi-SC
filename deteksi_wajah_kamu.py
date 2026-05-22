import cv2
import mediapipe as mp

# Perbaikan di sini: panggil lewat sub-modul solutions yang benar
mp_face_mesh = mp.solutions.face_mesh
cap = cv2.VideoCapture(0)

# Jalankan pendeteksi dengan konfigurasi dasar
with mp_face_mesh.FaceMesh(
    max_num_faces=1, 
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:
    
    print("Aplikasi Berhasil Jalan! Tekan tombol 'q' pada keyboard untuk keluar.")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Kamera tidak merespon.")
            break

        # Ambil dimensi ukuran layar kamera
        h, w, _ = frame.shape
        
        # Konversi warna BGR ke RGB untuk MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        # Jika wajah kamu terdeteksi oleh sistem
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Kita gambar beberapa bintik hijau di wajah untuk tes koneksi
                for i in range(0, 468, 20): 
                    landmark = face_landmarks.landmark[i]
                    cx, cy = int(landmark.x * w), int(landmark.y * h)
                    cv2.circle(frame, (cx, cy), 2, (0, 255, 0), -1)

        # Tampilkan video hasil pelacakan
        cv2.imshow('Tes Kamera MediaPipe - Sukses', frame)
        
        # Tekan 'q' untuk keluar
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()