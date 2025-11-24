"""
Test 3: Contour Detection & Hand Tracking
Tujuan: Menemukan kontur tangan dan menampilkan bounding box
"""

import cv2
import numpy as np

def detect_skin(frame):
    """Deteksi kulit (dari test sebelumnya)"""
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    lower_skin = np.array([0, 133, 77], dtype=np.uint8)
    upper_skin = np.array([255, 173, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
    
    # Noise removal
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    
    return mask

def find_hand_contour(mask, min_area=5000):
    """
    Temukan kontur tangan terbesar
    
    Args:
        mask: Binary mask
        min_area: Area minimum untuk dianggap tangan
    
    Returns:
        contour: Kontur tangan terbesar
        None: Jika tidak ada kontur yang memenuhi syarat
    """
    # Cari semua contour
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, 
                                           cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None
    
    # Cari contour dengan area terbesar
    max_contour = max(contours, key=cv2.contourArea)
    
    # Filter berdasarkan area minimum
    if cv2.contourArea(max_contour) < min_area:
        return None
    
    return max_contour

def get_contour_features(contour):
    """
    Ekstrak fitur dari kontur
    
    Returns:
        dict: Dictionary berisi berbagai fitur
    """
    # Area
    area = cv2.contourArea(contour)
    
    # Perimeter
    perimeter = cv2.arcLength(contour, True)
    
    # Bounding box
    x, y, w, h = cv2.boundingRect(contour)
    
    # Centroid menggunakan moments
    M = cv2.moments(contour)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        cx, cy = 0, 0
    
    # Aspect ratio
    aspect_ratio = float(w) / h if h != 0 else 0
    
    # Extent (ratio of contour area to bounding box area)
    rect_area = w * h
    extent = float(area) / rect_area if rect_area != 0 else 0
    
    # Convex hull
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    
    # Solidity (ratio of contour area to convex hull area)
    solidity = float(area) / hull_area if hull_area != 0 else 0
    
    return {
        'area': area,
        'perimeter': perimeter,
        'bounding_box': (x, y, w, h),
        'centroid': (cx, cy),
        'aspect_ratio': aspect_ratio,
        'extent': extent,
        'hull': hull,
        'solidity': solidity
    }

def draw_contour_info(frame, contour, features):
    """
    Gambar informasi kontur di frame
    """
    # Gambar contour
    cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)
    
    # Gambar convex hull
    cv2.drawContours(frame, [features['hull']], -1, (255, 0, 0), 2)
    
    # Gambar bounding box
    x, y, w, h = features['bounding_box']
    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)
    
    # Gambar centroid
    cx, cy = features['centroid']
    cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)
    cv2.circle(frame, (cx, cy), 12, (255, 0, 0), 2)
    
    # Tambahkan text info
    info_y = 30
    cv2.putText(frame, f"Area: {features['area']:.0f}", 
                (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    info_y += 30
    cv2.putText(frame, f"Perimeter: {features['perimeter']:.0f}", 
                (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    info_y += 30
    cv2.putText(frame, f"Aspect Ratio: {features['aspect_ratio']:.2f}", 
                (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    info_y += 30
    cv2.putText(frame, f"Solidity: {features['solidity']:.2f}", 
                (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    info_y += 30
    cv2.putText(frame, f"Centroid: ({cx}, {cy})", 
                (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Legend
    legend_y = frame.shape[0] - 90
    cv2.putText(frame, "Green = Contour", (10, legend_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    legend_y += 20
    cv2.putText(frame, "Blue = Convex Hull", (10, legend_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    legend_y += 20
    cv2.putText(frame, "Yellow = Bounding Box", (10, legend_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    legend_y += 20
    cv2.putText(frame, "Red = Centroid", (10, legend_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    return frame

def main():
    print("=== CONTOUR DETECTION ===")
    print("Mendeteksi dan tracking tangan")
    print("\nInstruksi:")
    print("- Tunjukkan tangan ke kamera")
    print("- Perhatikan contour (hijau), hull (biru), bbox (kuning)")
    print("- Tekan 'q' untuk keluar")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Tidak dapat mengakses kamera!")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip untuk efek cermin
        frame = cv2.flip(frame, 1)
        
        # Deteksi kulit
        mask = detect_skin(frame)
        
        # Temukan kontur tangan
        contour = find_hand_contour(mask, min_area=5000)
        
        if contour is not None:
            # Ekstrak fitur
            features = get_contour_features(contour)
            
            # Gambar info
            frame = draw_contour_info(frame, contour, features)
            
            status = "✅ HAND DETECTED"
            color = (0, 255, 0)
        else:
            status = "❌ NO HAND DETECTED"
            color = (0, 0, 255)
        
        # Status text
        cv2.putText(frame, status, (frame.shape[1] - 300, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Tampilkan
        cv2.imshow('Hand Detection', frame)
        cv2.imshow('Skin Mask', mask)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Program selesai!")

if __name__ == "__main__":
    main()