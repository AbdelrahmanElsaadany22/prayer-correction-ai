import cv2
import mediapipe as mp
import pandas as pd
import time

time.sleep(5)

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("404")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

pTime = 0
Pos_estimation = []
frame_count = 0
MAX_FRAMES = 3000

while frame_count < MAX_FRAMES:
    ret, image = cap.read()
    
    if ret==False :
        break

    frame_count += 1

    image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
    results = pose.process(image)

    rows, cols, _ = image.shape
    swap = []

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(color=(202, 163, 22), thickness=1, circle_radius=2),
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(248, 214, 92), thickness=2))

        if len(results.pose_landmarks.landmark) == 33:
            for lm in results.pose_landmarks.landmark:
                if lm.visibility > 0.5:
                    cx, cy = int(lm.x * cols), int(lm.y * rows)
                    swap.append(cy)
            if swap:
                Pos_estimation.append(swap)

    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    print(f"Capturing frame {frame_count} at {int(fps)} FPS")

    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    cv2.imshow('Pose Estimation', image)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

if Pos_estimation:
    Pos_estimation1 = pd.DataFrame(Pos_estimation)
    Pos_estimation1['label'] = 1
    csv_path = "../data/output2.csv"
    Pos_estimation1.to_csv(csv_path, index=False)
    print(f"CSV path: {csv_path}")
    print(f"DataFrame Shape: {Pos_estimation1.shape}")
else:
    print("CSV not saved.")
