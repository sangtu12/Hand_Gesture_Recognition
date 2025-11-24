"""
Test 1: Akses Kamera
Tujuan: Memastikan kamera bisa diakses dan menampilkan video
"""

import cv2

def main():
    print("=== TEST KAMERA ===")
    print("Mencoba mengakses kamera...")
    
    # Buka kamera (0 = kamera default)
    cap = cv2.VideoCapture(0)
    
    # Cek apakah kamera berhasil dibuka
    if not cap.isOpened():
        print("❌ ERROR: Tidak dapat mengakses kamera!")
        print("Troubleshooting:")
        print("1. Pastikan kamera tidak digunakan aplikasi lain")
        print("2. Cek permission kamera di settings")
        print("3. Coba ganti 0 dengan 1 atau 2")
        return
    
    print("✅ Kamera berhasil diakses!")
    print("\nInstruksi:")
    print("- Tekan 'q' untuk keluar")
    print("- Tekan 's' untuk screenshot")
    
    screenshot_count = 0
    
    while True:
        # Baca frame dari kamera
        ret, frame = cap.read()
        
        # Jika gagal baca frame
        if not ret:
            print("❌ Gagal membaca frame!")
            break
        
        # Tambahkan text ke frame
        cv2.putText(frame, "Tekan 'q' untuk keluar, 's' untuk screenshot", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Tampilkan frame
        cv2.imshow('Test Kamera', frame)
        
        # Tunggu input keyboard
        key = cv2.waitKey(1) & 0xFF
        
        # Tekan 'q' untuk keluar
        if key == ord('q'):
            print("Keluar dari program...")
            break
        
        # Tekan 's' untuk screenshot
        elif key == ord('s'):
            screenshot_count += 1
            filename = f'screenshot_{screenshot_count}.jpg'
            cv2.imwrite(filename, frame)
            print(f"✅ Screenshot disimpan: {filename}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Program selesai!")

if __name__ == "__main__":
    main()