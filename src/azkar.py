from PyQt5.QtWidgets import QDialog, QLabel, QPushButton, QApplication
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt

class ImageDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Azkar")

        pixmap = QPixmap("../images/azkar.png")
        width, height = pixmap.width(), pixmap.height()
        self.setGeometry(0, 0, width, height)
        self.setFixedSize(width, height)

        label = QLabel(self)
        label.setPixmap(pixmap)
        label.setGeometry(0, 0, width, height)
        label.setAlignment(Qt.AlignCenter)

        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.WindowCloseButtonHint | Qt.Dialog)

        buttons = [
            (33, 978, 187, 18, 20),
            (33, 999, 187, 18, 20),
            (33, 1020, 187, 18, 20),
            (3, 978, 261, 60, 20),
            (10, 978, 473, 60, 20),
            (7, 978, 583, 60, 20)
        ]

        self.count_buttons = []
        for value, x, y, w, h in buttons:
            btn = QPushButton(str(value), self)
            btn.setGeometry(x, y, w, h)
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #FFFBE5;
                    border: 2px solid #CAA316;
                    border-radius: 0px;
                    color: #595024;
                    font-weight: bold;
                    font-size: 10px;
                }
                QPushButton:hover {
                    background-color: #E6E4B3;
                }
            """)
            btn.clicked.connect(lambda checked, b=btn: self.decrement_button(b))
            self.count_buttons.append(btn)
        
    def decrement_button(self, button):
        value = int(button.text())
        if value > 0:
            button.setText(str(value - 1))


# app = QApplication([])
# dialog = ImageDialog()
# dialog.exec_()
