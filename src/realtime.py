import numpy as np
import cv2
import mediapipe as mp
import time
import pandas as pd
from joblib import load

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
pose = mp.solutions.pose.Pose()
classes=['qyaam','rukoo3', 'sujood']
DTC=load('../models/DTC.joblib')
minmax=load('../models/minmax.joblib')
cap=cv2.VideoCapture(0)
pTime=0
cap.set(3,1920)
cap.set(4,1080)
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

size = (frame_width, frame_height)
result = cv2.VideoWriter('../data/recording.mp4',cv2.VideoWriter_fourcc(*'MJPG'),10, size)
while True:
    ret,image=cap.read()
    if ret==False:
        break
        
    
    image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
    results = pose.process(image)
    rows, cols, _ = image.shape
    swap=[]
    Pos_estimation=[]
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(color=(202, 163, 22), thickness=1, circle_radius=2),
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(248, 214, 92), thickness=2))
        if len(results.pose_landmarks.landmark)  == 33 :
            for lm in enumerate(results.pose_landmarks.landmark):
                cy=int(lm.y * rows)
                swap.append(cy)
            Pos_estimation.append(swap)
            Pos_estimation=pd.DataFrame(Pos_estimation)
            Pos_estimation=minmax.transform(Pos_estimation)
            y_pred=DTC.predict(Pos_estimation)
            
            cv2.putText(image,str(classes[y_pred[0]]),(250,50),cv2.FONT_HERSHEY_PLAIN,3,(220, 180, 50),3)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cTime=time.time()
    fps=1/(cTime-pTime)
    pTime=cTime
    cv2.putText(image,str(int(fps)),(70,50),cv2.FONT_HERSHEY_PLAIN,3,(50, 180, 220),3)
    result.write(image)
    cv2.imshow('MediaPipe Hands', image)
    if cv2.waitKey(1) & 0xFF == 27:
        break

result.release()
cap.release()
cv2.destroyAllWindows()