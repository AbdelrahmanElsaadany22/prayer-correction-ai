#!/bin/bash
# Run Live Prayer Pose Detection
# تشغيل سكريبت كشف حركات الصلاة المباشر

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"

# تفعيل البيئة الافتراضية
source "$PROJECT_DIR/venv/bin/activate"

# الانتقال للمشروع
cd "$PROJECT_DIR"

# تشغيل السكريبت مع جميع الحجج
python "src/test_live_detection.py" "$@"
