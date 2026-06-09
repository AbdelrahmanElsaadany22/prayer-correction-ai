# دليل الدمج مع app.py

## الخطوات المقترحة

### 1. التحقق من الكشف المباشر

قبل دمج الكود، تأكد من أن الموديل يعمل بشكل صحيح:

```bash
# من مجلد المشروع الجذر
./run_live_detection.sh
```

أو:

```bash
cd src
python test_live_detection.py
```

### 2. الدمج مع app.py

بعد التأكد من أن الكشف يعمل بشكل صحيح، يمكنك استخدام module `pose_detector.py` في `app.py`:

#### طريقة أولى: استبدال كود الكشف الحالي

```python
# بدلاً من:
from joblib import load
DTC = load('../models/DTC.joblib')
minmax = load('../models/minmax.joblib')

# استخدم:
from pose_detector import create_detector
detector = create_detector()
```

#### طريقة ثانية: داخل VideoThread

في فئة `VideoThread`، استبدل كود التنبؤ:

```python
# الكود القديم:
if len(results.pose_landmarks.landmark) == 33:
    for lm in results.pose_landmarks.landmark:
        cy = int(lm.y * rows)
        swap.append(cy)
    Pos_estimation.append(swap)
    Pos_estimation = pd.DataFrame(Pos_estimation)
    Pos_estimation = minmax.transform(Pos_estimation)
    y_pred = DTC.predict(Pos_estimation)
    predicted_label = classes[y_pred[0]]

# الكود الجديد:
if results.pose_landmarks:
    predicted_label, confidence = detector.predict(results.pose_landmarks)
    if predicted_label:
        if not self.predicted_classes or self.predicted_classes[-1] != predicted_label:
            self.predicted_classes.append(predicted_label)
```

### 3. مثال كامل للدمج

```python
import sys
import cv2
import numpy as np
import mediapipe as mp
import time
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QThread, pyqtSignal, Qt

# استيراد كاشف الحركات
from pose_detector import create_detector

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose.Pose()

class VideoThread(QThread):
    updateFrame = pyqtSignal(QImage)
    updatePose = pyqtSignal(str, float)  # اسم الحركة وثقتها

    def __init__(self):
        super().__init__()
        self.running = True
        self.predicted_classes = []
        self.detector = create_detector()  # إنشاء كاشف الحركات

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(3, 1920)
        cap.set(4, 1080)
        pTime = time.time()

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
            results = mp_pose.process(frame)
            
            pose_class = None
            confidence = 0.0
            
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, 
                    mp.solutions.pose.POSE_CONNECTIONS
                )
                
                # استخدام الكاشف الجديد
                pose_class, confidence = self.detector.predict(results.pose_landmarks)
                
                if pose_class:
                    if not self.predicted_classes or self.predicted_classes[-1] != pose_class:
                        self.predicted_classes.append(pose_class)
                    
                    # إصدار إشارة بالحركة المكتشفة
                    self.updatePose.emit(pose_class, confidence)
                    
                    # رسم النتيجة
                    text = f"{self.detector.get_arabic_label(pose_class)} ({confidence:.1%})"
                    cv2.putText(frame, text, (250, 50), 
                               cv2.FONT_HERSHEY_PLAIN, 3, (220, 180, 50), 3)

            # حساب وعرض FPS
            cTime = time.time()
            fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
            pTime = cTime
            
            cv2.putText(frame, f"FPS: {int(fps)}", (70, 50), 
                       cv2.FONT_HERSHEY_PLAIN, 3, (220, 180, 50), 3)

            # تحويل الإطار لـ QImage
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame = cv2.resize(frame, (1920, 1080))
            h, w, ch = frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.updateFrame.emit(qt_image)

        cap.release()

    def stop(self):
        self.running = False
        self.wait()
```

### 4. المزايا

✅ كود أنظف وأسهل للصيانة  
✅ إعادة استخدام الكود في أماكن أخرى  
✅ سهولة إضافة وظائف جديدة  
✅ فصل منطق الكشف عن واجهة المستخدم  

### 5. الملفات المرتبطة

- `test_live_detection.py`: سكريبت التجربة المباشر
- `pose_detector.py`: وحدة الكشف القابلة لإعادة الاستخدام
- `run_live_detection.sh`: سكريبت bash لتسهيل التشغيل
- `TEST_LIVE_DETECTION_README.md`: دليل التجربة المباشرة

---

**ملاحظة**: بعد التأكد من أن الكشف يعمل بشكل صحيح، يمكنك البدء بخطوات الدمج المذكورة أعلاه.
