#!/bin/bash
# تشغيل تطبيق الصلاة الرئيسي

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# تفعيل البيئة الافتراضية
source "$SCRIPT_DIR/venv/bin/activate"

# إصلاح مشاكل Qt
export QT_QPA_PLATFORM=wayland
export QT_AUTO_SCREEN_SCALE_FACTOR=1
export QT_QPA_PLATFORMTHEME=qt5ct

# الانتقال لمجلد src (المهم جداً للمسارات النسبية)
cd "$SCRIPT_DIR/src"

# تشغيل التطبيق
python app.py "$@"
