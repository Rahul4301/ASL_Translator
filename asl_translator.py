import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
import mediapipe as mp
import numpy as np
import joblib
import platform

def check_camera_permissions():
    """Checks for camera permissions, especially important on macOS."""
    if platform.system() == 'Darwin':
        try:
            temp_cap = cv2.VideoCapture(0)
            if not temp_cap.isOpened():
                print("Error: Camera permission denied or camera not available.")
                return False
            temp_cap.release()
            return True
        except Exception as e:
            print(f"Error accessing camera: {str(e)}")
            return False
    return True

def load_feature_extractor():
    """Loads the pre-trained ResNet-18 model as a feature extractor."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity() # Remove the final classification layer
    model = model.to(device)
    model.eval()
    return model, device

def main():
    if not check_camera_permissions():
        return

    # --- Configuration ---
    KNN_MODEL_PATH = 'asl_knn.joblib'
    CLASSES_PATH = 'class_names.joblib'

    # --- Load Models and Classes ---
    try:
        knn_model = joblib.load(KNN_MODEL_PATH)
        CLASSES = joblib.load(CLASSES_PATH)
        print("KNN model and class names loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model or class file not found.")
        print(f"Please run model.py first to create '{KNN_MODEL_PATH}' and '{CLASSES_PATH}'.")
        return

    feature_extractor, device = load_feature_extractor()

    # --- Preprocessing Transform ---
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # --- MediaPipe and OpenCV Initialization ---
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    current_prediction = ""
    print("Camera opened successfully. Press 'q' to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # --- Bounding Box and ROI ---
                h, w, _ = frame.shape
                x_coords = [lm.x for lm in hand_landmarks.landmark]
                y_coords = [lm.y for lm in hand_landmarks.landmark]
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                
                padding = 30
                x1 = max(0, int(x_min * w) - padding)
                y1 = max(0, int(y_min * h) - padding)
                x2 = min(w, int(x_max * w) + padding)
                y2 = min(h, int(y_max * h) + padding)

                hand_roi = frame_rgb[y1:y2, x1:x2]

                # --- Prediction ---
                if hand_roi.size > 0:
                    img_tensor = transform(hand_roi).unsqueeze(0).to(device)
                    
                    with torch.no_grad():
                        features = feature_extractor(img_tensor)
                        features = features.cpu().numpy()
                        
                        prediction_idx = knn_model.predict(features)[0]
                        current_prediction = CLASSES[prediction_idx]

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        else:
            current_prediction = ""

        # --- Display Text ---
        cv2.putText(frame, f"Prediction: {current_prediction}", (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)

        cv2.imshow('ASL Translator', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == '__main__':
    main()
