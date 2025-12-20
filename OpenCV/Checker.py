import cv2
import numpy as np
import joblib

MODEL_PATH = "currency.pkl"
ml_model = joblib.load(MODEL_PATH)

ROI_SIZE = 120
FAKE_THRESHOLD = 0.7

def extract_features(avg_lab, avg_hsv, gray_roi):
    saturation = avg_hsv[1]
    texture = cv2.Laplacian(gray_roi, cv2.CV_64F).var()
    return np.array([
        avg_lab[0],
        avg_lab[1],
        avg_lab[2],
        saturation,
        texture
    ]).reshape(1, -1), texture

def ml_inference(features, texture, avg_lab):
    fake_prob = ml_model.predict_proba(features)[0][1]
    reasons = []

    if fake_prob > FAKE_THRESHOLD:
        reasons.append("ML model detected counterfeit-like ink/texture pattern")
    else:
        reasons.append("ML model matched genuine currency patterns")

    if avg_lab[0] < 120 or avg_lab[0] > 180:
        reasons.append("Abnormal lightness detected")

    if texture < 80:
        reasons.append("Low micro-texture detail")

    return fake_prob, reasons

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    x1 = w // 2 - ROI_SIZE // 2
    y1 = h // 2 - ROI_SIZE // 2
    x2 = x1 + ROI_SIZE
    y2 = y1 + ROI_SIZE

    roi = frame[y1:y2, x1:x2]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    avg_lab = np.mean(lab, axis=(0, 1)).astype(int)
    avg_hsv = np.mean(hsv, axis=(0, 1)).astype(int)

    features, texture = extract_features(avg_lab, avg_hsv, gray)
    fake_prob, reasons = ml_inference(features, texture, avg_lab)

    verdict = "SUSPECTED FAKE" if fake_prob > FAKE_THRESHOLD else "GENUINE"
    color = (0, 0, 255) if verdict == "SUSPECTED FAKE" else (0, 255, 0)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    cv2.putText(frame, f"Verdict: {verdict}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.putText(frame, f"ML Fake Probability: {fake_prob:.2f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.putText(frame, f"LAB: {avg_lab.tolist()}", (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    for i, reason in enumerate(reasons):
        cv2.putText(frame, f"- {reason}", (20, 150 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Currency Detection (OpenCV + ML)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
