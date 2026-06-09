import json
from PyQt5.QtWidgets import QDialog, QLabel, QVBoxLayout, QHBoxLayout, QScrollArea, QWidget, QFrame, QApplication
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt

class MistakesDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Mistakes")
        self.setStyleSheet("background-color: white;")
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.WindowCloseButtonHint | Qt.Dialog | Qt.MSWindowsFixedSizeDialogHint)
        self.setFixedSize(1200, 750)

        with open("../data/mistakes.json", 'r') as file:
            self.data = json.load(file)

        self.image_map = {
            "sujood": "../images/sujood2.png",
            "rukoo3": "../images/rukoo32.png",
            "qyaam": "../images/qyaam2.png",
            "arrow": "../images/arrow.png"
        }

        self.initUI()

    def initUI(self):
        scroll_area = QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        scroll_content = QWidget()
        layout = QVBoxLayout(scroll_content)
        layout.setSpacing(15)
        layout.setAlignment(Qt.AlignCenter)
        
        for rak3a, mistakes in self.data.items():
            if mistakes:
                rak3a_label = QLabel(f"<b>{rak3a.replace('_', ' ').title()}</b>")
                rak3a_label.setAlignment(Qt.AlignCenter)
                layout.addWidget(rak3a_label)

                for mistake in mistakes:
                    correct_layout = self.get_labeled_image(mistake["predicted"])
                    arrow_img = self.get_image_label(self.image_map["arrow"])
                    predicted_layout = self.get_labeled_image(mistake["correct"])

                    row_layout = QHBoxLayout()
                    row_layout.setSpacing(20)
                    row_layout.setAlignment(Qt.AlignCenter)
                    row_layout.addLayout(correct_layout)
                    row_layout.addWidget(arrow_img)
                    row_layout.addLayout(predicted_layout)

                    layout.addLayout(row_layout)
        
        scroll_area.setWidget(scroll_content)
        main_layout = QVBoxLayout(self)
        main_layout.addWidget(scroll_area)
        self.setLayout(main_layout)
    
    def get_image_label(self, image_path):
        pixmap = QPixmap(image_path)
        label = QLabel()
        label.setPixmap(pixmap)
        label.setAlignment(Qt.AlignCenter)
        return label
    
    def get_labeled_image(self, image_key):
        image_path = self.image_map[image_key]
        pixmap = QPixmap(image_path)
        image_label = QLabel()
        image_label.setPixmap(pixmap)
        image_label.setAlignment(Qt.AlignCenter)
        
        text_label = QLabel(image_key.capitalize())
        text_label.setAlignment(Qt.AlignCenter)
        
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignCenter)
        layout.addWidget(image_label)
        layout.addWidget(text_label)

        return layout

if __name__ == "__main__":
    app = QApplication([])
    dialog = MistakesDialog()
    dialog.exec_()
