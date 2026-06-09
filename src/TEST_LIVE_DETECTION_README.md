# Live Prayer Pose Detection Script

سكريبت تجربة مباشر لكشف حركات الصلاة باستخدام MediaPipe والموديل المدرب

## المتطلبات

تأكد من تثبيت المتطلبات:
```bash
pip install opencv-python mediapipe numpy pandas scikit-learn joblib
```

## الاستخدام الأساسي

شغل السكريبت ببساطة:
```bash
cd src
python test_live_detection.py
```

## الخيارات المتاحة

```bash
python test_live_detection.py --help
```

### الخيارات:
- `--camera` (int): رقم الكاميرا (الافتراضي: 0)
- `--models` (str): مسار مجلد الموديلات (الافتراضي: ../models)
- `--no-draw`: عدم رسم landmarks على الفيديو
- `--confidence` (float): الحد الأدنى للثقة (الافتراضي: 0.5)
- `--width` (int): عرض الفيديو (الافتراضي: 1280)
- `--height` (int): ارتفاع الفيديو (الافتراضي: 720)

## أمثلة الاستخدام

### تشغيل بسيط:
```bash
python test_live_detection.py
```

### استخدام كاميرا مختلفة:
```bash
python test_live_detection.py --camera 1
```

### زيادة دقة الكشف:
```bash
python test_live_detection.py --confidence 0.7
```

### بدون رسم الـ landmarks:
```bash
python test_live_detection.py --no-draw
```

### دقة أعلى (1080p):
```bash
python test_live_detection.py --width 1920 --height 1080
```

## التحكم أثناء التشغيل

- **ESC**: إيقاف البرنامج والخروج
- **S**: حفظ لقطة من الفيديو الحالي

## الحركات المكتشفة

- **قيام** (qyaam): الوقوف
- **ركوع** (rukoo3): الركوع
- **سجود** (sujood): السجود

## معلومات الشاشة

البرنامج يعرض:
- **الحركة المكتشفة** مع نسبة الثقة في الزاوية العلوية اليسرى
  - أخضر: ثقة > 60%
  - برتقالي: ثقة ≤ 60%
- **FPS**: عدد الإطارات في الثانية في الزاوية العلوية اليمنى
- **Landmarks**: نقاط الجسم المكتشفة (يمكن إخفاؤها بـ --no-draw)

## استكشاف الأخطاء

### لا تفتح الكاميرا
- تأكد من أن الكاميرا موصولة
- جرب كاميرا مختلفة: `--camera 1` أو `--camera 2`

### الكشف غير دقيق
- حاول في إضاءة أفضل
- تأكد من أن الجسم يظهر كاملاً في الكاميرا
- جرب خفض مستوى الثقة: `--confidence 0.4`

### أداء سيء (FPS منخفض)
- قلل دقة الفيديو: `--width 640 --height 480`
- استخدم `--no-draw` لعدم رسم landmarks

## الدمج مع app.py

سيتم لاحقاً دمج هذا السكريبت مع التطبيق الرئيسي (app.py)، سيتم استخراج وظائف الكشف في module منفصل لإعادة الاستخدام.

## الملفات المستخدمة

- `../models/DTC.joblib`: الموديل المدرب
- `../models/minmax.joblib`: معالج تطبيع البيانات
- `../data/`: مجلد البيانات (اختياري)

---

صُنع بـ ❤️ باستخدام MediaPipe وscikit-learn
