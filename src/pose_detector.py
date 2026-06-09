"""
Pose Detection Module
وحدة كشف الحركات - يمكن استخدامها في أي مكان في المشروع
"""

from pathlib import Path
import numpy as np
import pandas as pd
from joblib import load
from typing import Tuple, Optional


class PoseDetector:
    """كاشف الحركات الأساسي"""
    
    # الحركات المدعومة
    CLASSES = ['qyaam', 'rukoo3', 'sujood']
    CLASSES_AR = {
        'qyaam': 'قيام',
        'rukoo3': 'ركوع',
        'sujood': 'سجود'
    }
    
    def __init__(self, models_dir: str = '../models'):
        """
        تهيئة كاشف الحركات
        
        Args:
            models_dir: مسار مجلد الموديلات
        """
        self.models_path = Path(models_dir)
        self._model = None
        self._scaler = None
        self._load_models()
    
    def _load_models(self):
        """تحميل الموديل والمعالج"""
        try:
            self._model = load(self.models_path / 'DTC.joblib')
        except Exception as e:
            raise RuntimeError(f"خطأ في تحميل الموديل: {e}")
        
        try:
            self._scaler = load(self.models_path / 'minmax.joblib')
        except Exception as e:
            raise RuntimeError(f"خطأ في تحميل المعالج: {e}")
    
    def predict(self, landmarks) -> Tuple[Optional[str], float]:
        """
        التنبؤ بالحركة من landmarks
        
        Args:
            landmarks: MediaPipe landmarks object
        
        Returns:
            Tuple[Optional[str], float]: (اسم الحركة، ثقة التنبؤ)
        """
        if not landmarks or len(landmarks.landmark) != 33:
            return None, 0.0
        
        features = self._extract_features(landmarks)
        if features is None:
            return None, 0.0
        
        try:
            features_scaled = self._scaler.transform(features)
            prediction = self._model.predict(features_scaled)[0]
            probabilities = self._model.predict_proba(features_scaled)[0]
            confidence = probabilities[prediction]
            
            return self.CLASSES[prediction], float(confidence)
        except Exception as e:
            print(f"خطأ في التنبؤ: {e}")
            return None, 0.0
    
    def predict_with_y_coordinates(self, landmarks, height: int) -> Tuple[Optional[str], float]:
        """
        التنبؤ باستخدام إحداثيات Y فقط (متوافق مع app.py القديم)
        
        Args:
            landmarks: MediaPipe landmarks object
            height: ارتفاع الإطار
        
        Returns:
            Tuple[Optional[str], float]: (اسم الحركة، ثقة التنبؤ)
        """
        if not landmarks or len(landmarks.landmark) != 33:
            return None, 0.0
        
        # استخراج Y coordinates فقط (متوافق مع طريقة app.py)
        y_coords = []
        for lm in landmarks.landmark:
            y = int(lm.y * height)
            y_coords.append(y)
        
        # تحويل لـ DataFrame ثم تطبيع
        df = pd.DataFrame([y_coords])
        features_scaled = self._scaler.transform(df)
        
        try:
            prediction = self._model.predict(features_scaled)[0]
            probabilities = self._model.predict_proba(features_scaled)[0]
            confidence = probabilities[prediction]
            
            return self.CLASSES[prediction], float(confidence)
        except Exception as e:
            print(f"خطأ في التنبؤ: {e}")
            return None, 0.0
    
    @staticmethod
    def _extract_features(landmarks) -> Optional[np.ndarray]:
        """استخراج جميع الميزات من landmarks"""
        features = []
        for lm in landmarks.landmark:
            features.extend([lm.x, lm.y, lm.z, lm.visibility])
        
        return np.array(features).reshape(1, -1)
    
    @staticmethod
    def get_arabic_label(english_label: str) -> str:
        """تحويل اسم الحركة للعربية"""
        return PoseDetector.CLASSES_AR.get(english_label, english_label)
    
    def get_classes(self) -> list:
        """الحصول على قائمة الحركات"""
        return self.CLASSES.copy()
    
    def get_classes_ar(self) -> dict:
        """الحصول على قاموس الحركات بالعربية"""
        return self.CLASSES_AR.copy()


# دالات مساعدة للتوافق مع app.py
def create_detector(models_dir: str = '../models') -> PoseDetector:
    """إنشاء كاشف حركات جديد"""
    return PoseDetector(models_dir)


# مثال على الاستخدام
if __name__ == '__main__':
    import cv2
    import mediapipe as mp
    
    # إنشاء كاشف
    detector = create_detector()
    
    # إعداد MediaPipe
    mp_pose = mp.solutions.pose.Pose()
    cap = cv2.VideoCapture(0)
    
    print("اختبار الكاشف... (اضغط Q للخروج)")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_pose.process(frame_rgb)
        
        if results.pose_landmarks:
            pose_class, confidence = detector.predict(results.pose_landmarks)
            if pose_class:
                print(f"الحركة: {detector.get_arabic_label(pose_class)} ({confidence:.1%})")
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
