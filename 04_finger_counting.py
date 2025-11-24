"""
Test 4: Finger Counting
Tujuan: Menghitung jumlah jari yang terbuka
Metode: Convexity Defects
"""

import cv2
import numpy as np
import math

def detect_skin(frame):
    """Deteksi kulit"""
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    lower_skin = np.array([0, 133, 77], dtype=np.uint8)
    upper_skin = np.array([255, 173, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower_skin, upper_skin)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    return mask


def find_hand_contour(mask, min_area=5000):
    """Temukan kontur tangan terbesar"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    max_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(max_contour) < min_area:
        return None

    return max_contour


def count_fingers(contour):
    """Hitung jumlah jari menggunakan convexity defects"""
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 3:
        return 0, []

    try:
        defects = cv2.convexityDefects(contour, hull)
    except:
        return 0, []

    if defects is None:
        return 0, []

    M = cv2.moments(contour)
    if M["m00"] == 0:
        return 0, []
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    finger_count = 0
    defects_points = []

    for i in range(defects.shape[0]):
        s, e, f, depth = defects[i, 0]

        start = tuple(contour[s][0])
        end = tuple(contour[e][0])
        far = tuple(contour[f][0])

        a = math.dist(start, end)
        b = math.dist(start, far)
        c = math.dist(end, far)

        if b * c == 0:
            continue

        angle = math.acos((b*b + c*c - a*a) / (2 * b * c))
        angle_deg = math.degrees(angle)

        dist_center = math.dist(far, (cx, cy))

        # ======== FILTER KONDISI JARI ========
        if (
            angle_deg < 80 and         # sudut antar jari kecil
            dist_center > 40 and       # defect cukup jauh dari pusat telapak
            depth > 1500               # lekukan cukup dalam
        ):
            finger_count += 1
            defects_points.append((start, end, far))

    # Finger count = jumlah defect + 1
    finger_count = min(finger_count + 1, 5)

    return finger_count, defects_points


def main():
    print("=== FINGER COUNTING ===")
    print("- Tunjukkan tangan ke kamera")
    print("- Pastikan posisi terang & background tidak mengganggu")
    print("- Tekan 'q' untuk keluar")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Tidak dapat mengakses kamera!")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        mask = detect_skin(frame)

        contour = find_hand_contour(mask)
        if contour is not None:
            hull = cv2.convexHull(contour)
            cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)
            cv2.drawContours(frame, [hull], -1, (255, 0, 0), 2)

            fingers, defects_points = count_fingers(contour)

            # Tampilkan hasil
            cv2.putText(frame, f"Fingers: {fingers}",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 255, 0), 3)

            # Gambar titik defect
            for s, e, f in defects_points:
                cv2.circle(frame, f, 8, (0, 0, 255), -1)

        else:
            cv2.putText(frame, "Fingers: 0",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 0, 255), 3)

        cv2.imshow("Finger Counting", frame)
        cv2.imshow("Mask", mask)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
