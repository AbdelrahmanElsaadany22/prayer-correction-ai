import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp


POSE_LABELS = {
    "takbeer": "تكبير",
    "qyaam": "قيام",
    "rukoo3": "ركوع",
    "sujood": "سجود",
    "jalsa": "جلسة",
    "tashahhud": "تشهد",
}

LABEL_ALIASES = {
    "takbeer": "takbeer",
    "تكبير": "takbeer",
    "qyaam": "qyaam",
    "قيام": "qyaam",
    "rukoo3": "rukoo3",
    "rukoo": "rukoo3",
    "ركوع": "rukoo3",
    "sujood": "sujood",
    "سجود": "sujood",
    "jalsa": "jalsa",
    "جلسة": "jalsa",
    "جلسه": "jalsa",
    "tashahhud": "tashahhud",
    "تشهد": "tashahhud",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Collect prayer pose landmark data.")
    parser.add_argument(
        "--label",
        choices=sorted(POSE_LABELS),
        help="Pose label to collect.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=600,
        help="Number of valid pose frames to save.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index.",
    )
    parser.add_argument(
        "--output",
        default="../data/prayer_poses.csv",
        help="CSV path to append collected samples.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Seconds to wait before recording.",
    )
    parser.add_argument(
        "--session",
        default="default",
        help="Session name to help separate recording runs.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Record without opening a preview window.",
    )
    parser.add_argument(
        "--preview",
        choices=["qt", "opencv", "none"],
        default="qt",
        help="Preview window type.",
    )
    return parser.parse_args()


def ask_for_label():
    choices = "، ".join(f"{english}/{arabic}" for english, arabic in POSE_LABELS.items())

    while True:
        label = input(f"هتسجل حركة ايه؟ ({choices}) ").strip().lower()
        normalized_label = LABEL_ALIASES.get(label)

        if normalized_label:
            return normalized_label

        print("اختار حركة صحيحة من الحركات المعروضة.")


def build_header():
    header = ["label", "label_ar", "session", "timestamp"]

    for index in range(33):
        header.extend(
            [
                f"lm_{index}_x",
                f"lm_{index}_y",
                f"lm_{index}_z",
                f"lm_{index}_visibility",
            ]
        )

    return header


def build_row(label, session, landmarks):
    row = [label, POSE_LABELS[label], session, time.time()]

    for landmark in landmarks:
        row.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])

    return row


def prepare_output_file(output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    should_write_header = not output_path.exists() or output_path.stat().st_size == 0
    csv_file = output_path.open("a", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)

    if should_write_header:
        writer.writerow(build_header())

    return csv_file, writer


def draw_status(image, label, saved_frames, target_frames):
    cv2.putText(
        image,
        f"Label: {label}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 220, 255),
        2,
    )
    cv2.putText(
        image,
        f"Saved: {saved_frames}/{target_frames}",
        (30, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 220, 255),
        2,
    )


def create_qt_preview():
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication, QLabel

    app = QApplication.instance() or QApplication(sys.argv)
    window = QLabel()
    window.setWindowTitle("Collect Prayer Pose Data")
    window.setAlignment(Qt.AlignCenter)
    window.resize(960, 540)
    window.show()
    return app, window


def update_qt_preview(preview, image):
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QImage, QPixmap

    app, window = preview
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb_image.shape
    bytes_per_line = channels * width
    qt_image = QImage(
        rgb_image.data,
        width,
        height,
        bytes_per_line,
        QImage.Format_RGB888,
    ).copy()
    window.setPixmap(QPixmap.fromImage(qt_image).scaled(
        window.width(),
        window.height(),
        aspectRatioMode=Qt.KeepAspectRatio,
    ))
    app.processEvents()
    return window.isVisible()


def main():
    args = parse_args()
    label = args.label or ask_for_label()
    output_path = Path(args.output)

    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    print(f"استعد لحركة: {POSE_LABELS[label]} ({label})")
    print(f"التسجيل هيبدأ بعد {args.warmup} ثواني.")
    time.sleep(args.warmup)

    saved_frames = 0
    last_reported_frames = 0
    csv_file, writer = prepare_output_file(output_path)
    preview_mode = "none" if args.no_preview else args.preview
    qt_preview = None

    if preview_mode == "qt":
        try:
            qt_preview = create_qt_preview()
        except Exception as error:
            preview_mode = "none"
            print(f"Qt preview is not available. Continuing without preview: {error}")

    try:
        with mp_pose.Pose() as pose:
            while saved_frames < args.frames:
                ret, image = cap.read()

                if not ret:
                    break

                image = cv2.flip(image, 1)
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = pose.process(rgb_image)

                if results.pose_landmarks and len(results.pose_landmarks.landmark) == 33:
                    writer.writerow(
                        build_row(label, args.session, results.pose_landmarks.landmark)
                    )
                    saved_frames += 1

                    mp_drawing.draw_landmarks(
                        image,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                    )

                draw_status(image, label, saved_frames, args.frames)
                if saved_frames and saved_frames % 30 == 0 and saved_frames != last_reported_frames:
                    print(f"Saved {saved_frames}/{args.frames} frames")
                    last_reported_frames = saved_frames

                if preview_mode == "qt" and qt_preview:
                    if not update_qt_preview(qt_preview, image):
                        break
                elif preview_mode == "opencv":
                    try:
                        cv2.imshow("Collect Prayer Pose Data", image)
                    except cv2.error:
                        preview_mode = "none"
                        print("OpenCV preview is not available. Continuing without preview.")

                if preview_mode == "opencv" and cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        csv_file.close()
        cap.release()
        if preview_mode == "opencv":
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    print(f"تم حفظ {saved_frames} frame في: {output_path}")


if __name__ == "__main__":
    main()
