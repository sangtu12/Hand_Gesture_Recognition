"""
Test 2: Skin Detection
Tujuan: Mendeteksi warna kulit dari video kamera
Metode: YCrCb color space thresholding
"""

import cv2
import numpy as np

def detect_skin_ycrcb(frame):
    """
    Deteksi kulit menggunakan YCrCb color space
    
    Args:
        frame: Input frame dalam BGR format
    
    Returns:
        mask: Binary mask (255 = kulit, 0 = bukan kulit)
    """
    # Konversi BGR ke YCrCb
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    
    # Define range untuk warna kulit di YCrCb
    # Ini adalah range yang umum untuk berbagai warna kulit
    lower_skin = np.array([0, 133, 77], dtype=np.uint8)
    upper_skin = np.array([255, 173, 127], dtype=np.uint8)
    
    # Buat mask: pixel dalam range = 255 (putih), di luar = 0 (hitam)
    mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
    
    return mask

def detect_skin_hsv(frame):
    """
    Deteksi kulit menggunakan HSV color space (alternatif)
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Range untuk kulit di HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    return mask

def remove_noise(mask):
    """
    Hapus noise dari mask menggunakan morphological operations
    
    Args:
        mask: Binary mask
    
    Returns:
        cleaned_mask: Mask yang sudah dibersihkan
    """
    # Buat kernel untuk morphological operations
    # Bentuk ellipse lebih natural untuk tangan
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    # Opening: Erosion + Dilation
    # Menghilangkan noise kecil (titik-titik putih)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # Closing: Dilation + Erosion
    # Mengisi lubang kecil dalam objek
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Gaussian Blur untuk smoothing
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    
    return mask

def main():
    print("=== SKIN DETECTION ===")
    print("Mendeteksi warna kulit dari kamera")
    print("\nInstruksi:")
    print("- Tunjukkan tangan Anda ke kamera")
    print("- Coba gerakan tangan untuk melihat deteksi")
    print("- Tekan '1' untuk YCrCb mode")
    print("- Tekan '2' untuk HSV mode")
    print("- Tekan 'n' untuk toggle noise removal")
    print("- Tekan 'q' untuk keluar")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Tidak dapat mengakses kamera!")
        return
    
    # Settings
    use_ycrcb = True  # True = YCrCb, False = HSV
    use_noise_removal = True
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip horizontal agar seperti cermin
        frame = cv2.flip(frame, 1)
        
        # Deteksi kulit
        if use_ycrcb:
            mask = detect_skin_ycrcb(frame)
            method = "YCrCb"
        else:
            mask = detect_skin_hsv(frame)
            method = "HSV"
        
        # Hapus noise (opsional)
        if use_noise_removal:
            mask = remove_noise(mask)
        
        # Apply mask ke frame original untuk visualisasi
        result = cv2.bitwise_and(frame, frame, mask=mask)
        
        # Tambahkan text info
        info_text = f"Method: {method} | Noise Removal: {use_noise_removal}"
        cv2.putText(frame, info_text, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, "Press '1'=YCrCb, '2'=HSV, 'n'=Noise, 'q'=Quit", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Hitung persentase kulit terdeteksi
        skin_percentage = (np.sum(mask > 0) / mask.size) * 100
        cv2.putText(frame, f"Skin: {skin_percentage:.1f}%", (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Tampilkan
        cv2.imshow('Original', frame)
        cv2.imshow('Skin Mask', mask)
        cv2.imshow('Result', result)
        
        # Keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('1'):
            use_ycrcb = True
            print("✅ Switched to YCrCb method")
        elif key == ord('2'):
            use_ycrcb = False
            print("✅ Switched to HSV method")
        elif key == ord('n'):
            use_noise_removal = not use_noise_removal
            status = "ON" if use_noise_removal else "OFF"
            print(f"✅ Noise removal: {status}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Program selesai!")

if __name__ == "__main__":
    main()