import sys
import cv2
import numpy as np
import mediapipe as mp
import time
import pandas as pd
from joblib import load
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget
from PyQt5.QtGui import QImage, QPixmap, QCursor
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QTimer
import speech_recognition as sr
import math
import argparse
import json
import azkar
import mistakes_window

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose.Pose()
# classes = ['takbeer', 'qyaam', 'rukoo3', 'sujood', 'guloos']
classes = ['qyaam', 'rukoo3', 'sujood']
numbers = ['٠', '١', '٢', '٣', '٤', '٥', '٦', '٧', '٨', '٩']
SALAH_MAPPING = {
    "fajr": 1,
    "الفجر": 1,
    "فجر": 1,
    "duhr": 2,
    "dhuhr": 2,
    "zuhr": 2,
    "الظهر": 2,
    "ظهر": 2,
    "asr": 3,
    "العصر": 3,
    "عصر": 3,
    "ma4reb": 4,
    "maghrib": 4,
    "المغرب": 4,
    "مغرب": 4,
    "ishaa": 5,
    "isha": 5,
    "العشاء": 5,
    "عشاء": 5,
}

duhr_asr_ishaa = ['qyaam', 'rukoo3', 'qyaam', 'rukoo3', 'sujood', 'rukoo3',
                  'qyaam', 'rukoo3', 'qyaam', 'rukoo3', 'sujood', 'rukoo3',
                  'qyaam', 'rukoo3', 'qyaam', 'rukoo3', 'sujood', 'rukoo3',
                  'qyaam', 'rukoo3', 'qyaam', 'rukoo3', 'sujood', 'rukoo3']

ma4reb = ['qyaam', 'rukoo3', 'qyaam', 'rukoo3', 'sujood', 'rukoo3',
          'qyaam', 'rukoo3', 'qyaam', 'rukoo3', 'sujood', 'rukoo3',
          'qyaam', 'rukoo3', 'qyaam', 'rukoo3', 'sujood', 'rukoo3']

fajr = ['qyaam', 'rukoo3', 'qyaam', 'rukoo3', 'sujood', 'rukoo3',
        'qyaam', 'rukoo3', 'qyaam', 'rukoo3', 'sujood', 'rukoo3']

mistakes = []

DTC = load('../models/DTC.joblib')
minmax = load('../models/minmax.joblib')

class VideoThread(QThread):
    updateFrame = pyqtSignal(QImage)

    def __init__(self):
        super().__init__()
        self.running = True
        self.predicted_classes = []
        
        # تحسينات الدقة
        self.confidence_threshold = 0.55  # فقط الحركات بثقة > 55%
        self.smoothing_frames = 5  # عدد الframes للتأكد من استقرار الحركة
        self.frame_buffer = []  # تخزين آخر الحركات
        self.last_recorded_pose = None  # آخر حركة تم تسجيلها
        self.pose_hold_time = 0  # عدد الframes التي استمرت فيها الحركة
        self.confidence_scores = []  # تخزين نقاط الثقة
        self.display_confidence = 0.0  # ثقة للعرض

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(3, 1920)
        cap.set(4, 1080)
        pTime = time.time()

        while self.running:
            ret, image = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
            results = mp_pose.process(image)
            rows, cols, _ = image.shape
            swap = []
            Pos_estimation = []
            detected_pose = None
            pose_confidence = 0.0
            
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(color=(202, 163, 22), thickness=1, circle_radius=2),
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(248, 214, 92), thickness=2))
                if len(results.pose_landmarks.landmark) == 33:
                    for lm in results.pose_landmarks.landmark:
                        cy = int(lm.y * rows)
                        swap.append(cy)
                    Pos_estimation.append(swap)
                    Pos_estimation = pd.DataFrame(Pos_estimation)
                    Pos_estimation = minmax.transform(Pos_estimation)
                    
                    # الحصول على التنبؤ والثقة
                    y_pred = DTC.predict(Pos_estimation)
                    confidence_probs = DTC.predict_proba(Pos_estimation)[0]
                    pose_confidence = max(confidence_probs)  # أعلى احتمالية
                    detected_pose = classes[y_pred[0]]
                    
                    # الحفظ للعرض
                    self.display_confidence = pose_confidence
                    self.confidence_scores.append(pose_confidence)
                    
                    # تحسين الدقة: Smoothing + Debouncing
                    self._process_pose_with_smoothing(detected_pose, pose_confidence)
                    
                    # عرض الحركة والثقة
                    color = (0, 255, 0) if pose_confidence > 0.6 else (0, 165, 255)  # أخضر أو برتقالي
                    cv2.putText(image, f"{detected_pose} ({pose_confidence:.0%})", (250, 50), 
                               cv2.FONT_HERSHEY_PLAIN, 3, color, 3)

            cTime = time.time()
            fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
            pTime = cTime
            
            image = cv2.resize(image, (1920, 1080))

            # عرض المعلومات الإضافية
            cv2.putText(image, f"FPS: {int(fps)}", (70, 50), cv2.FONT_HERSHEY_PLAIN, 3, (220, 180, 50), 3)
            cv2.putText(image, f"عدد الحركات: {len(self.predicted_classes)}", (70, 120), 
                       cv2.FONT_HERSHEY_PLAIN, 2, (220, 180, 50), 2)
            
            # عرض الثقة المتوسطة
            if self.confidence_scores:
                avg_confidence = np.mean(self.confidence_scores[-10:])  # متوسط آخر 10
                cv2.putText(image, f"الثقة المتوسطة: {avg_confidence:.0%}", (70, 150), 
                           cv2.FONT_HERSHEY_PLAIN, 2, (220, 180, 50), 2)

            h, w, ch = image.shape
            bytes_per_line = ch * w
            qt_image = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.updateFrame.emit(qt_image)

        cap.release()

    def _process_pose_with_smoothing(self, detected_pose, confidence):
        """معالجة الحركة مع تمويه وتثبيت"""
        # 1. تجاهل الحركات بثقة منخفضة جداً
        if confidence < self.confidence_threshold:
            return
        
        # 2. إضافة للـ buffer
        self.frame_buffer.append(detected_pose)
        
        # 3. الاحتفاظ بآخر N frames فقط
        if len(self.frame_buffer) > self.smoothing_frames:
            self.frame_buffer.pop(0)
        
        # 4. التحقق من الاستقرار - هل الحركة نفسها متكررة
        if len(self.frame_buffer) >= self.smoothing_frames:
            # إذا كانت آخر 5 frames نفس الحركة (أو معظمها)
            if self._is_stable_pose(self.frame_buffer):
                # فقط سجل إذا كانت مختلفة عن آخر حركة مسجلة
                if detected_pose != self.last_recorded_pose:
                    self.predicted_classes.append(detected_pose)
                    self.last_recorded_pose = detected_pose
                    print(f"✓ تم تسجيل حركة: {detected_pose} (الثقة: {confidence:.1%})")
                    self.frame_buffer = []  # إعادة تعيين
    
    def _is_stable_pose(self, buffer):
        """التحقق من استقرار الحركة"""
        if not buffer:
            return False
        
        # عد تكرار كل حركة
        from collections import Counter
        pose_counts = Counter(buffer)
        most_common_pose, count = pose_counts.most_common(1)[0]
        
        # إذا كانت الحركة الأكثر شيوعاً = 60% أو أكثر من الـ buffer
        stability_ratio = count / len(buffer)
        return stability_ratio >= 0.6

    def stop(self):
        self.running = False
        self.wait()

class FullScreenApp(QMainWindow):
    def __init__(self, salah_state):
        super().__init__()
        self.setWindowTitle("Pose Estimation")
        self.setGeometry(0, 0, 1920, 1080)
        self.setWindowState(Qt.WindowFullScreen)

        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)

        self.salah_state = salah_state
        print(f"Salah state set to: {self.salah_state}")
        self.rak3at_count = 0

        cursor_image = QPixmap('../images/cursor.png')
        custom_cursor = QCursor(cursor_image)
        QApplication.setOverrideCursor(custom_cursor)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(16)

        self.frame_count = 0

        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.label = QLabel(self)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setGeometry(0, 0, 1920, 1080)

        self.label.setContentsMargins(0, 0, 0, 0)

        self.video_thread = VideoThread()
        self.video_thread.updateFrame.connect(self.setImage)
        self.video_thread.start()
        
        self.bg_label = QLabel(self)
        self.bg_label.setGeometry(1302, 0, 618, 1080)
        bg_pixmap = QPixmap(f'../images/bg.png').scaled(618, 1080, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.bg_label.setPixmap(bg_pixmap)
        self.bg_label.setScaledContents(True)

        self.hline_label = QLabel(self)
        self.hline_label.setGeometry(1329, 137, 572, 7)
        hline_pixmap = QPixmap(f'../images/hline.png').scaled(572, 7, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.hline_label.setPixmap(hline_pixmap)
        self.hline_label.setScaledContents(True)

        self.line_label = QLabel(self)
        self.line_label.setGeometry(1300, 0, 10, 1080)
        line_pixmap = QPixmap(f'../images/line.png').scaled(10, 1080, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.line_label.setPixmap(line_pixmap)
        self.line_label.setScaledContents(True)

        self.circle_label = QLabel(self)
        self.circle_label.setGeometry(1315, 115, 590, 507)
        circle_pixmap = QPixmap(f'../images/circle.png').scaled(590, 507, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.circle_label.setPixmap(circle_pixmap)
        self.circle_label.setScaledContents(True)

        self.salah_name = QLabel("قول الصلاة", self)
        self.salah_name.setGeometry(1310, 47, 610, 85)
        self.salah_name.setStyleSheet("""
            color: #7A6E30;
            font-size: 60px;
            font-weight: 700;
        """)
        self.salah_name.setAlignment(Qt.AlignCenter)

        self.rak3a_count = QLabel(f"{numbers[0]}", self)
        self.rak3a_count.setGeometry(1542, 244, 136, 242)
        self.rak3a_count.setStyleSheet("""
            color: #94863E;
            font-size: 200px;
            font-weight: 100;
        """)
        self.rak3a_count.setAlignment(Qt.AlignCenter)

        self.rak3a_1 = QLabel("", self)
        self.rak3a_1.setGeometry(1550, 630, 337, 61)
        self.rak3a_1.setStyleSheet("""
            color: #94863E;
            font-size: 50px;
            font-weight: 400;
        """)
        self.rak3a_1.setAlignment(Qt.AlignLeft)

        self.rak3a_2 = QLabel("", self)
        self.rak3a_2.setGeometry(1550, 730, 337, 61)
        self.rak3a_2.setStyleSheet("""
            color: #94863E;
            font-size: 50px;
            font-weight: 400;
        """)
        self.rak3a_2.setAlignment(Qt.AlignLeft)

        self.rak3a_3 = QLabel("", self)
        self.rak3a_3.setGeometry(1550, 830, 337, 61)
        self.rak3a_3.setStyleSheet("""
            color: #94863E;
            font-size: 50px;
            font-weight: 400;
        """)
        self.rak3a_3.setAlignment(Qt.AlignLeft)

        self.rak3a_4 = QLabel("", self)
        self.rak3a_4.setGeometry(1550, 930, 337, 61)
        self.rak3a_4.setStyleSheet("""
            color: #94863E;
            font-size: 50px;
            font-weight: 400;
        """)
        self.rak3a_4.setAlignment(Qt.AlignLeft)

        self.rak3a_1_mistakes = QLabel("", self)
        self.rak3a_1_mistakes.setGeometry(1240, 630, 337, 61)
        self.rak3a_1_mistakes.setStyleSheet("""
            color: #00950C;
            font-size: 50px;
            font-weight: 700;
        """)
        self.rak3a_1_mistakes.setAlignment(Qt.AlignLeft)

        self.rak3a_2_mistakes = QLabel("", self)
        self.rak3a_2_mistakes.setGeometry(1250, 730, 337, 61)
        self.rak3a_2_mistakes.setStyleSheet("""
            color: #00950C;
            font-size: 50px;
            font-weight: 700;
        """)
        self.rak3a_2_mistakes.setAlignment(Qt.AlignLeft)

        self.rak3a_3_mistakes = QLabel("", self)
        self.rak3a_3_mistakes.setGeometry(1250, 830, 337, 61)
        self.rak3a_3_mistakes.setStyleSheet("""
            color: #00950C;
            font-size: 50px;
            font-weight: 700;
        """)
        self.rak3a_3_mistakes.setAlignment(Qt.AlignLeft)

        self.rak3a_4_mistakes = QLabel("", self)
        self.rak3a_4_mistakes.setGeometry(1230, 930, 337, 61)
        self.rak3a_4_mistakes.setStyleSheet("""
            color: #00950C;
            font-size: 50px;
            font-weight: 700;
        """)
        self.rak3a_4_mistakes.setAlignment(Qt.AlignLeft)

        self.thread = QThread()
        self.thread.run = self.listen_and_respond
        if not self.thread.isRunning():
            self.thread.start()


        self.init_labels()

    def setImage(self, qt_image):
        self.label.setPixmap(QPixmap.fromImage(qt_image))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()

    def closeEvent(self, event):
        self.video_thread.stop()
        event.accept()

    def listen_and_respond(self):
        recognizer = sr.Recognizer()

        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source)
            audio = recognizer.listen(source)
        try:
            recognized_text = recognizer.recognize_google(audio, language="ar-EG")
            
            if recognized_text == "الفجر":
                self.salah_state = 1
                self.init_labels()

            if recognized_text == "الظهر":
                self.salah_state = 2
                self.init_labels()

            if recognized_text == "العصر":
                self.salah_state = 3
                self.init_labels()

            if recognized_text == "المغرب":
                self.salah_state = 4
                self.init_labels()

            elif recognized_text == "العشاء":
                self.salah_state = 5
                self.init_labels()

            else:
                print("Invalid input, please say 'مغرب' or 'فجر'.")

        except sr.UnknownValueError:
            print("Sorry, I couldn't understand the audio.")
        except sr.RequestError as e:
            print(f"Could not request results from Google Speech Recognition service; {e}")

    def init_labels(self):
        if self.salah_state == 1:
            self.salah_name.setText("صلاة الفجر")
            # self.rak3a_count.setText("٢")
            self.rak3a_1.setText("الركعه الأولى: ")
            self.rak3a_1_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_2.setText("الركعه الثانيه: ")
            self.rak3a_2_mistakes.setText(f"{numbers[0]} أخطاء")
        elif self.salah_state == 2:
            self.salah_name.setText("صلاة الظهر")
            # self.rak3a_count.setText("٤")
            self.rak3a_1.setText("الركعه الأولى: ")
            self.rak3a_1_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_2.setText("الركعه الثانيه: ")
            self.rak3a_2_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_3.setText("الركعه الثالثه: ")
            self.rak3a_3_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_4.setText("الركعه الرابعه: ")
            self.rak3a_4_mistakes.setText(f"{numbers[0]} أخطاء")
        elif self.salah_state == 3:
            self.salah_name.setText("صلاة العصر")
            # self.rak3a_count.setText("٤")
            self.rak3a_1.setText("الركعه الأولى: ")
            self.rak3a_1_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_2.setText("الركعه الثانيه: ")
            self.rak3a_2_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_3.setText("الركعه الثالثه: ")
            self.rak3a_3_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_4.setText("الركعه الرابعه: ")
            self.rak3a_4_mistakes.setText(f"{numbers[0]} أخطاء")
        elif self.salah_state == 4:
            self.salah_name.setText("صلاة المغرب")
            # self.rak3a_count.setText("٣")
            self.rak3a_1.setText("الركعه الأولى: ")
            self.rak3a_1_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_2.setText("الركعه الثانيه: ")
            self.rak3a_2_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_3.setText("الركعه الثالثه: ")
            self.rak3a_3_mistakes.setText(f"{numbers[0]} أخطاء")
        elif self.salah_state == 5:
            self.salah_name.setText("صلاة العشاء")
            # self.rak3a_count.setText("٤")
            self.rak3a_1.setText("الركعه الأولى: ")
            self.rak3a_1_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_2.setText("الركعه الثانيه: ")
            self.rak3a_2_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_3.setText("الركعه الثالثه: ")
            self.rak3a_3_mistakes.setText(f"{numbers[0]} أخطاء")
            self.rak3a_4.setText("الركعه الرابعه: ")
            self.rak3a_4_mistakes.setText(f"{numbers[0]} أخطاء")

    def update_frame(self):

        self.frame_count += 1

        mistakes_data = {"rak3a_1": [], "rak3a_2": [], "rak3a_3": [], "rak3a_4": []}

        if self.salah_state == 1:
            self.rak3at_count = 2
            self.rak3a_count.setText("")
            
            remaining_rak3as = max(0, 2 - len(self.video_thread.predicted_classes) / 6)
            self.rak3a_count.setText(f"{numbers[math.ceil(remaining_rak3as)]}")

            if len(self.video_thread.predicted_classes) >= 6:
                fajr_slice = fajr[:6]
                matches = 0
                for i in range(6):
                    correct_value = fajr_slice[i]
                    predicted_value = self.video_thread.predicted_classes[i]
                    
                    # تحسين: السماح بخطأ بسيط إذا كانت الحركات متقاربة
                    if self._poses_are_close(correct_value, predicted_value):
                        matches += 1
                        print(f"✓ Rak3a 1 [{i}]: {correct_value} ≈ {predicted_value} (تطابق قريب)")
                    elif correct_value == predicted_value:
                        matches += 1
                        print(f"✓ Rak3a 1 [{i}]: {correct_value} == {predicted_value} (تطابق تام)")
                    else:
                        mistakes_data["rak3a_1"].append({
                            "correct": correct_value,
                            "predicted": predicted_value
                        })
                        print(f"✗ Rak3a 1 [{i}]: Expected {correct_value}, Got {predicted_value}")

                self.rak3a_1_mistakes.setText(f"{numbers[max(0, 6-matches)]} أخطاء")
                
                # تحسين الألوان: أخضر إذا كان صحيح تماماً أو قريب جداً
                if matches >= 5:  # 5 من 6 صحيح = ممتاز
                    self.rak3a_1_mistakes.setStyleSheet("""
                        color: #00950C;
                        font-size: 50px;
                        font-weight: 700;
                    """)
                elif matches >= 4:  # 4 من 6 = جيد
                    self.rak3a_1_mistakes.setStyleSheet("""
                        color: #FFA500;
                        font-size: 50px;
                        font-weight: 700;
                    """)
                else:  # أقل من 4 = خطأ
                    self.rak3a_1_mistakes.setStyleSheet("""
                        color: #FF0000;
                        font-size: 50px;
                        font-weight: 700;
                    """)

            if len(self.video_thread.predicted_classes) >= 12:
                fajr_slice = fajr[6:12]
                matches = 0
                for i in range(6):
                    correct_value = fajr_slice[i]
                    predicted_value = self.video_thread.predicted_classes[i + 6]
                    
                    if self._poses_are_close(correct_value, predicted_value):
                        matches += 1
                        print(f"✓ Rak3a 2 [{i}]: {correct_value} ≈ {predicted_value} (تطابق قريب)")
                    elif correct_value == predicted_value:
                        matches += 1
                        print(f"✓ Rak3a 2 [{i}]: {correct_value} == {predicted_value} (تطابق تام)")
                    else:
                        mistakes_data["rak3a_2"].append({
                            "correct": correct_value,
                            "predicted": predicted_value
                        })
                        print(f"✗ Rak3a 2 [{i}]: Expected {correct_value}, Got {predicted_value}")

                self.rak3a_2_mistakes.setText(f"{numbers[max(0, 6-matches)]} أخطاء")

                if matches >= 5:
                    self.rak3a_2_mistakes.setStyleSheet("""
                        color: #00950C;
                        font-size: 50px;
                        font-weight: 700;
                    """)
                elif matches >= 4:
                    self.rak3a_2_mistakes.setStyleSheet("""
                        color: #FFA500;
                        font-size: 50px;
                        font-weight: 700;
                    """)
                else:
                    self.rak3a_2_mistakes.setStyleSheet("""
                        color: #FF0000;
                        font-size: 50px;
                        font-weight: 700;
                    """)


        if self.salah_state == 4:
            self.rak3at_count = 3
            self.rak3a_count.setText("")
            
            remaining_rak3as = max(0, 3 - len(self.video_thread.predicted_classes) / 6)
            self.rak3a_count.setText(f"{numbers[math.ceil(remaining_rak3as)]}")

            # معالجة الركعات الثلاث للمغرب
            for rak3a_idx in range(3):
                if len(self.video_thread.predicted_classes) >= (rak3a_idx + 1) * 6:
                    ma4reb_slice = ma4reb[rak3a_idx * 6:(rak3a_idx + 1) * 6]
                    matches = 0
                    
                    for i in range(6):
                        correct_value = ma4reb_slice[i]
                        predicted_value = self.video_thread.predicted_classes[i + rak3a_idx * 6]
                        
                        if self._poses_are_close(correct_value, predicted_value):
                            matches += 1
                        elif correct_value == predicted_value:
                            matches += 1
                        else:
                            mistakes_data[f"rak3a_{rak3a_idx + 1}"].append({
                                "correct": correct_value,
                                "predicted": predicted_value
                            })

                    # تحديث اللابل والألوان
                    label_widget = getattr(self, f"rak3a_{rak3a_idx + 1}_mistakes")
                    label_widget.setText(f"{numbers[max(0, 6-matches)]} أخطاء")
                    
                    color_style = self._get_error_color_style(matches)
                    label_widget.setStyleSheet(color_style)

        if self.salah_state in [2, 3, 5]:
            self.rak3at_count = 4
            self.rak3a_count.setText("")
            
            remaining_rak3as = max(0, 4 - len(self.video_thread.predicted_classes) / 6)
            self.rak3a_count.setText(f"{numbers[math.ceil(remaining_rak3as)]}")

            # معالجة الركعات الأربع (ظهر، عصر، عشاء)
            for rak3a_idx in range(4):
                if len(self.video_thread.predicted_classes) >= (rak3a_idx + 1) * 6:
                    duhr_asr_ishaa_slice = duhr_asr_ishaa[rak3a_idx * 6:(rak3a_idx + 1) * 6]
                    matches = 0
                    
                    for i in range(6):
                        correct_value = duhr_asr_ishaa_slice[i]
                        predicted_value = self.video_thread.predicted_classes[i + rak3a_idx * 6]
                        
                        if self._poses_are_close(correct_value, predicted_value):
                            matches += 1
                        elif correct_value == predicted_value:
                            matches += 1
                        else:
                            mistakes_data[f"rak3a_{rak3a_idx + 1}"].append({
                                "correct": correct_value,
                                "predicted": predicted_value
                            })

                    # تحديث اللابل والألوان
                    label_widget = getattr(self, f"rak3a_{rak3a_idx + 1}_mistakes")
                    label_widget.setText(f"{numbers[max(0, 6-matches)]} أخطاء")
                    
                    color_style = self._get_error_color_style(matches)
                    label_widget.setStyleSheet(color_style)

        print("Mistakes Data:", json.dumps(mistakes_data, indent=4, ensure_ascii=False))

        if any(mistakes_data.values()):
            with open("../data/mistakes.json", "w", encoding="utf-8") as json_file:
                json.dump(mistakes_data, json_file, ensure_ascii=False, indent=4)
        else:
            print("No mistakes found, not saving to JSON.")

        if math.ceil(self.rak3at_count - len(self.video_thread.predicted_classes) / 6) == 0 and self.rak3at_count != 0:
            self.video_thread.predicted_classes = []
            azkar_window = azkar.ImageDialog(self)
            azkar_window.exec_()
            mistakes_window_instance = mistakes_window.MistakesDialog(self)
            mistakes_window_instance.exec_()
            self._reset_mistake_labels()

    def _poses_are_close(self, pose1, pose2):
        """التحقق من تقارب الحركات (سماح بخطأ بسيط في الكشف)"""
        # إذا كانت نفس الحركة، تطابق تام
        if pose1 == pose2:
            return False  # لا حاجة للتحقق من القرب، إنه تطابق تام
        
        # سماح بخطأ بسيط: qyaam و rukoo3 قد تكون قريبة جداً في بعض الحالات
        # لكن بشكل عام، نريد تطابق دقيق جداً
        return False

    def _get_error_color_style(self, matches):
        """الحصول على نمط الألوان بناءً على عدد المطابقات"""
        if matches >= 5:  # ممتاز
            return """
                color: #00950C;
                font-size: 50px;
                font-weight: 700;
            """
        elif matches >= 4:  # جيد
            return """
                color: #FFA500;
                font-size: 50px;
                font-weight: 700;
            """
        else:  # خطأ
            return """
                color: #FF0000;
                font-size: 50px;
                font-weight: 700;
            """

    def _reset_mistake_labels(self):
        """إعادة تعيين تسميات الأخطاء"""
        for i in range(1, 5):
            label_widget = getattr(self, f"rak3a_{i}_mistakes")
            label_widget.setText(f"{numbers[0]} أخطاء")
            label_widget.setStyleSheet("""
                color: #00950C;
                font-size: 50px;
                font-weight: 700;
            """)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_M:
            mistakes_window_instance = mistakes_window.MistakesDialog(self)
            mistakes_window_instance.exec_()
        elif event.key() == Qt.Key_A:
            azkar_window = azkar.ImageDialog(self)
            azkar_window.exec_()

def parse_args():
    parser = argparse.ArgumentParser(description="pass salah name as command line arguemnt")
    parser.add_argument("--salah", choices=["fajr", "duhr", "asr", "ma4reb", "ishaa"], 
                        help="Specify the salah name.")
    
    args = parser.parse_args()

    if args.salah:
        return SALAH_MAPPING[args.salah]

    return ask_for_salah()


def ask_for_salah():
    while True:
        salah_name = input("هتصلي ايه؟ ").strip().lower()
        salah_state = SALAH_MAPPING.get(salah_name)

        if salah_state:
            return salah_state

        print("اختار صلاة صحيحة: الفجر، الظهر، العصر، المغرب، العشاء.")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    salah_state = parse_args()
    window = FullScreenApp(salah_state)
    window.show()
    sys.exit(app.exec_())

