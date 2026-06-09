#!/usr/bin/env python3
"""
Live Prayer Pose Detection Script
يفتح الكاميرا ويعرض الحركات المكتشفة بوقت حقيقي
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from joblib import load

# MediaPipe setup
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Classes and labels
CLASSES = ['qyaam', 'rukoo3', 'sujood']
CLASSES_AR = {'qyaam': 'قيام', 'rukoo3': 'ركوع', 'sujood': 'سجود'}

# Arabic numbers
AR_NUMBERS = ['٠', '١', '٢', '٣', '٤', '٥', '٦', '٧', '٨', '٩']


def load_models(models_dir='../models'):
    """تحميل الموديل والمعالج"""
    models_path = Path(models_dir)
    
    try:
        model = load(models_path / 'DTC.joblib')
        print(f"✓ تم تحميل الموديل: {model}")
    except Exception as e:
        print(f"✗ خطأ في تحميل DTC: {e}")
        sys.exit(1)
    
    try:
        scaler = load(models_path / 'minmax.joblib')
        print(f"✓ تم تحميل المعالج")
    except Exception as e:
        print(f"✗ خطأ في تحميل minmax: {e}")
        sys.exit(1)
    
    return model, scaler


def extract_pose_features(landmarks):
    """استخراج ميزات الحركة من landmarks"""
    if not landmarks or len(landmarks.landmark) != 33:
        return None
    
    features = []
    for lm in landmarks.landmark:
        features.extend([lm.x, lm.y, lm.z, lm.visibility])
    
    return np.array(features).reshape(1, -1)


def predict_pose(model, scaler, landmarks):
    """التنبؤ بالحركة"""
    features = extract_pose_features(landmarks)
    if features is None:
        return None, 0.0
    
    try:
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        confidence = probabilities[prediction]
        
        return CLASSES[prediction], confidence
    except Exception as e:
        print(f"خطأ في التنبؤ: {e}")
        return None, 0.0


def format_number(num, arabic=True):
    """تحويل الأرقام للعربية"""
    if not arabic:
        return str(num)
    
    num_str = str(num)
    result = ''
    for digit in num_str:
        if digit.isdigit():
            result += AR_NUMBERS[int(digit)]
        else:
            result += digit
    return result


def draw_info(frame, pose_class, confidence, fps):
    """رسم المعلومات على الفيديو"""
    height, width = frame.shape[:2]
    
    # الحركة المكتشفة
    if pose_class:
        class_ar = CLASSES_AR.get(pose_class, pose_class)
        text = f"{class_ar} ({confidence:.1%})"
        color = (0, 200, 0) if confidence > 0.6 else (0, 165, 255)  # أخضر أو برتقالي
        cv2.putText(frame, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                   1.2, color, 2)
    
    # FPS
    fps_text = f"FPS: {int(fps)}"
    cv2.putText(frame, fps_text, (width - 200, 60), cv2.FONT_HERSHEY_SIMPLEX,
               1, (50, 180, 220), 2)
    
    # تعليمات
    info_text = "اضغط ESC للخروج | Press ESC to exit"
    cv2.putText(frame, info_text, (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX,
               0.6, (200, 200, 200), 1)


def main():
    parser = argparse.ArgumentParser(
        description="Live Prayer Pose Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
أمثلة:
  python test_live_detection.py                    # استخدام الكاميرا الافتراضية
  python test_live_detection.py --camera 1         # استخدام كاميرا أخرى
  python test_live_detection.py --no-draw          # بدون رسم landmarks
  python test_live_detection.py --confidence 0.7   # فقط التنبؤات الواثوقة
        """
    )
    parser.add_argument('--camera', type=int, default=0, help='Camera index (default: 0)')
    parser.add_argument('--models', default='../models', help='Path to models directory')
    parser.add_argument('--no-draw', action='store_true', help='Don\'t draw landmarks')
    parser.add_argument('--confidence', type=float, default=0.5, 
                       help='Minimum confidence threshold (default: 0.5)')
    parser.add_argument('--width', type=int, default=1280, help='Video width')
    parser.add_argument('--height', type=int, default=720, help='Video height')
    
    args = parser.parse_args()
    
    # تحميل الموديلات
    print("\n📦 جاري تحميل الموديلات...")
    model, scaler = load_models(args.models)
    
    # فتح الكاميرا
    print("\n📹 جاري فتح الكاميرا...")
    cap = cv2.VideoCapture(args.camera)
    
    if not cap.isOpened():
        print(f"✗ لم يتمكن من فتح الكاميرا {args.camera}")
        sys.exit(1)
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print(f"✓ تم فتح الكاميرا")
    print(f"✓ الدقة: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"\n🎬 جاري العرض... (اضغط ESC للخروج)\n")
    
    pTime = 0
    window_name = "Live Prayer Pose Detection | كشف حركات الصلاة المباشر"
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("✗ خطأ في قراءة الفيديو")
                break
            
            # معالجة الإطار
            frame = cv2.flip(frame, 1)  # عكس أفقي
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # كشف الحركات
            results = mp_pose.process(rgb_frame)
            
            pose_class = None
            confidence = 0.0
            
            # رسم landmarks ورسم التنبؤ
            if results.pose_landmarks:
                # رسم الـ landmarks
                if not args.no_draw:
                    mp_drawing.draw_landmarks(
                        frame, 
                        results.pose_landmarks,
                        mp.solutions.pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing.DrawingSpec(
                            color=(0, 255, 0), thickness=2, circle_radius=2),
                        connection_drawing_spec=mp_drawing.DrawingSpec(
                            color=(0, 255, 0), thickness=1)
                    )
                
                # التنبؤ بالحركة
                pose_class, confidence = predict_pose(model, scaler, results.pose_landmarks)
            
            # حساب FPS
            cTime = time.time()
            fps = 1 / (cTime - pTime) if pTime != 0 else 0
            pTime = cTime
            
            # رسم المعلومات
            draw_info(frame, pose_class, confidence, fps)
            
            # عرض الفيديو
            cv2.imshow(window_name, frame)
            
            # التعامل مع المفاتيح
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                print("\n✓ تم إيقاف البرنامج")
                break
            elif key == ord('s'):  # Save frame
                filename = f"pose_frame_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"✓ تم حفظ الصورة: {filename}")
    
    except KeyboardInterrupt:
        print("\n✓ تم إيقاف البرنامج")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        mp_pose.close()
        print("✓ تم إغلاق الموارد")


if __name__ == '__main__':
    main()
