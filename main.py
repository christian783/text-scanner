"""
OCR Text Scanner GUI Application
Week 13 - Assignment 2: AI Without ML
PyQt5 + PyTesseract Implementation
"""

import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QTextEdit,
                             QFileDialog, QGroupBox, QCheckBox, QSlider,
                             QComboBox, QMessageBox, QSplitter)
from PyQt5.QtCore import Qt, QTimer, QRect, QPoint
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor
import pytesseract


import utils.transport
import utils.session
# Configure Tesseract path if needed (uncomment and modify for Windows)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


class ImageLabel(QLabel):
    """Custom QLabel for ROI selection"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.roi_start = None
        self.roi_end = None
        self.selecting = False
        self.parent_window = parent

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.pixmap():
            self.roi_start = event.pos()
            self.selecting = True

    def mouseMoveEvent(self, event):
        if self.selecting and self.roi_start:
            self.roi_end = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.selecting:
            self.roi_end = event.pos()
            self.selecting = False
            if self.parent_window:
                self.parent_window.on_roi_selected()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.roi_start and self.roi_end:
            painter = QPainter(self)
            pen = QPen(QColor(0, 255, 0), 2, Qt.DashLine)
            painter.setPen(pen)
            rect = QRect(self.roi_start, self.roi_end)
            painter.drawRect(rect)

    def clear_roi(self):
        self.roi_start = None
        self.roi_end = None
        self.update()


class OCRScannerGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.current_image = None
        self.original_image = None
        self.camera_active = False
        self.camera = None
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle('OCR Text Scanner - AI Without ML')
        self.setGeometry(100, 100, 1400, 800)

        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Horizontal)

        # Left panel - Image display
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)

        # Right panel - Controls and text output
        right_panel = self.create_right_panel()
        splitter.addWidget(right_panel)

        splitter.setSizes([700, 700])
        main_layout.addWidget(splitter)

        # Timer for camera updates
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_camera)

    def create_left_panel(self):
        """Create left panel with image display"""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # Title
        title = QLabel('📷 Image Preview')
        title.setStyleSheet('font-size: 16px; font-weight: bold; padding: 10px;')
        layout.addWidget(title)

        # Image display with ROI selection
        self.image_label = ImageLabel(self)
        self.image_label.setStyleSheet('border: 2px solid #ccc; background-color: #f5f5f5;')
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(600, 400)
        self.image_label.setText('Load an image or start camera')
        layout.addWidget(self.image_label)

        # ROI info label
        self.roi_info_label = QLabel('Draw a rectangle to select ROI (Region of Interest)')
        self.roi_info_label.setStyleSheet('color: #666; font-style: italic; padding: 5px;')
        layout.addWidget(self.roi_info_label)

        return panel

    def create_right_panel(self):
        """Create right panel with controls and output"""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # Control buttons group
        control_group = QGroupBox('🎮 Controls')
        control_layout = QVBoxLayout()

        # File operations
        file_layout = QHBoxLayout()
        self.load_btn = QPushButton('📁 Load Image')
        self.load_btn.clicked.connect(self.load_image)
        self.load_btn.setStyleSheet('padding: 10px; font-size: 14px;')
        file_layout.addWidget(self.load_btn)

        self.camera_btn = QPushButton('📹 Start Camera')
        self.camera_btn.clicked.connect(self.toggle_camera)
        self.camera_btn.setStyleSheet('padding: 10px; font-size: 14px;')
        file_layout.addWidget(self.camera_btn)
        control_layout.addLayout(file_layout)

        # ROI controls
        roi_layout = QHBoxLayout()
        self.clear_roi_btn = QPushButton('Clear ROI')
        self.clear_roi_btn.clicked.connect(self.clear_roi)
        roi_layout.addWidget(self.clear_roi_btn)

        self.use_full_image_check = QCheckBox('Use Full Image')
        self.use_full_image_check.setChecked(True)
        roi_layout.addWidget(self.use_full_image_check)
        control_layout.addLayout(roi_layout)

        # Preprocessing options
        preprocess_layout = QVBoxLayout()
        self.preprocess_check = QCheckBox('Apply Preprocessing')
        self.preprocess_check.setChecked(True)
        preprocess_layout.addWidget(self.preprocess_check)

        threshold_layout = QHBoxLayout()
        threshold_layout.addWidget(QLabel('Threshold:'))
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setMinimum(0)
        self.threshold_slider.setMaximum(255)
        self.threshold_slider.setValue(127)
        threshold_layout.addWidget(self.threshold_slider)
        self.threshold_label = QLabel('127')
        self.threshold_slider.valueChanged.connect(
            lambda v: self.threshold_label.setText(str(v))
        )
        threshold_layout.addWidget(self.threshold_label)
        preprocess_layout.addLayout(threshold_layout)
        control_layout.addLayout(preprocess_layout)

        # OCR language selection
        lang_layout = QHBoxLayout()
        lang_layout.addWidget(QLabel('Language:'))
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(['eng', 'fra', 'deu', 'spa', 'ita'])
        lang_layout.addWidget(self.lang_combo)
        control_layout.addLayout(lang_layout)

        # OCR button
        self.ocr_btn = QPushButton('🔍 Run OCR')
        self.ocr_btn.clicked.connect(self.perform_ocr)
        self.ocr_btn.setStyleSheet('''
            QPushButton {
                background-color: #4CAF50;
                color: white;
                padding: 15px;
                font-size: 16px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        ''')
        control_layout.addWidget(self.ocr_btn)

        # Overlay option
        self.overlay_check = QCheckBox('Show Text Overlay on Image')
        self.overlay_check.setChecked(False)
        control_layout.addWidget(self.overlay_check)

        control_group.setLayout(control_layout)
        layout.addWidget(control_group)

        # Text output group
        output_group = QGroupBox('📝 Extracted Text')
        output_layout = QVBoxLayout()

        self.text_output = QTextEdit()
        self.text_output.setPlaceholderText('Extracted text will appear here...')
        self.text_output.setMinimumHeight(200)
        self.text_output.setStyleSheet('font-size: 13px; padding: 10px;')
        output_layout.addWidget(self.text_output)

        # Text operations
        text_ops_layout = QHBoxLayout()
        copy_btn = QPushButton('📋 Copy Text')
        copy_btn.clicked.connect(self.copy_text)
        text_ops_layout.addWidget(copy_btn)

        clear_btn = QPushButton('🗑️ Clear Text')
        clear_btn.clicked.connect(self.text_output.clear)
        text_ops_layout.addWidget(clear_btn)
        output_layout.addLayout(text_ops_layout)

        output_group.setLayout(output_layout)
        layout.addWidget(output_group)

        # Status label
        self.status_label = QLabel('Ready')
        self.status_label.setStyleSheet('''
            background-color: #e3f2fd;
            padding: 10px;
            border-radius: 5px;
            font-weight: bold;
        ''')
        layout.addWidget(self.status_label)

        return panel

    def load_image(self):
        """Load image from file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Open Image', '',
            'Image Files (*.png *.jpg *.jpeg *.bmp *.tiff)'
        )
        if file_path:
            self.original_image = cv2.imread(file_path)
            if self.original_image is not None:
                self.current_image = self.original_image.copy()
                self.display_image(self.current_image)
                self.status_label.setText(f'✅ Loaded: {file_path.split("/")[-1]}')
                self.image_label.clear_roi()
            else:
                QMessageBox.warning(self, 'Error', 'Failed to load image')

    def toggle_camera(self):
        """Toggle camera on/off"""
        if not self.camera_active:
            self.camera = cv2.VideoCapture(0)
            if self.camera.isOpened():
                self.camera_active = True
                self.camera_btn.setText('⏸️ Stop Camera')
                self.timer.start(30)
                self.status_label.setText('📹 Camera active')
            else:
                QMessageBox.warning(self, 'Error', 'Failed to open camera')
        else:
            self.stop_camera()

    def stop_camera(self):
        """Stop camera"""
        if self.camera_active:
            self.timer.stop()
            if self.camera:
                self.camera.release()
            self.camera_active = False
            self.camera_btn.setText('📹 Start Camera')
            self.status_label.setText('Camera stopped')

    def update_camera(self):
        """Update camera frame"""
        if self.camera and self.camera.isOpened():
            ret, frame = self.camera.read()
            if ret:
                self.current_image = frame
                self.original_image = frame.copy()
                self.display_image(frame)

    def display_image(self, cv_image):
        """Display OpenCV image in QLabel"""
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)

        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled_pixmap)

    def preprocess_image(self, image):
        """Apply preprocessing for better OCR"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply denoising
        denoised = cv2.fastNlMeansDenoising(gray)

        # Apply thresholding
        threshold_value = self.threshold_slider.value()
        _, thresh = cv2.threshold(
            denoised, threshold_value, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return thresh

    def get_roi_image(self):
        """Get ROI from image"""
        if self.use_full_image_check.isChecked() or not self.image_label.roi_start:
            return self.current_image

        # Calculate ROI coordinates
        start = self.image_label.roi_start
        end = self.image_label.roi_end

        if not start or not end:
            return self.current_image

        # Convert label coordinates to image coordinates
        pixmap = self.image_label.pixmap()
        if not pixmap:
            return self.current_image

        scale_x = self.current_image.shape[1] / pixmap.width()
        scale_y = self.current_image.shape[0] / pixmap.height()

        x1 = int(min(start.x(), end.x()) * scale_x)
        y1 = int(min(start.y(), end.y()) * scale_y)
        x2 = int(max(start.x(), end.x()) * scale_x)
        y2 = int(max(start.y(), end.y()) * scale_y)

        # Ensure coordinates are within image bounds
        x1 = max(0, min(x1, self.current_image.shape[1]))
        x2 = max(0, min(x2, self.current_image.shape[1]))
        y1 = max(0, min(y1, self.current_image.shape[0]))
        y2 = max(0, min(y2, self.current_image.shape[0]))

        return self.current_image[y1:y2, x1:x2]

    def perform_ocr(self):
        """Perform OCR on current image"""
        if self.current_image is None:
            QMessageBox.warning(self, 'Warning', 'Please load an image first')
            return

        self.status_label.setText('⏳ Processing...')
        QApplication.processEvents()

        try:
            # Get ROI
            roi_image = self.get_roi_image()

            if roi_image.size == 0:
                QMessageBox.warning(self, 'Warning', 'Invalid ROI selection')
                self.status_label.setText('❌ Invalid ROI')
                return

            # Preprocess if enabled
            if self.preprocess_check.isChecked():
                processed_image = self.preprocess_image(roi_image)
            else:
                processed_image = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)

            # Perform OCR
            lang = self.lang_combo.currentText()
            text = pytesseract.image_to_string(processed_image, lang=lang)

            # Display results
            self.text_output.setText(text)

            # Show overlay if enabled
            if self.overlay_check.isChecked():
                self.show_text_overlay(roi_image, lang)

            word_count = len(text.split())
            self.status_label.setText(f'✅ OCR Complete - {word_count} words extracted')

        except Exception as e:
            QMessageBox.critical(self, 'Error', f'OCR failed: {str(e)}')
            self.status_label.setText('❌ OCR failed')

    def show_text_overlay(self, image, lang):
        """Show detected text boxes overlaid on image"""
        try:
            # Get bounding boxes
            data = pytesseract.image_to_data(image, lang=lang, output_type=pytesseract.Output.DICT)

            overlay_image = image.copy()
            n_boxes = len(data['text'])

            for i in range(n_boxes):
                if int(data['conf'][i]) > 30:  # Confidence threshold
                    x, y, w, h = (data['left'][i], data['top'][i],
                                  data['width'][i], data['height'][i])
                    cv2.rectangle(overlay_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    text = data['text'][i]
                    if text.strip():
                        cv2.putText(overlay_image, text, (x, y - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            self.display_image(overlay_image)

        except Exception as e:
            print(f"Overlay error: {e}")

    def on_roi_selected(self):
        """Handle ROI selection"""
        if self.image_label.roi_start and self.image_label.roi_end:
            self.roi_info_label.setText('✅ ROI selected - Click "Run OCR" to extract text')
            self.use_full_image_check.setChecked(False)

    def clear_roi(self):
        """Clear ROI selection"""
        self.image_label.clear_roi()
        self.roi_info_label.setText('Draw a rectangle to select ROI')
        self.use_full_image_check.setChecked(True)

    def copy_text(self):
        """Copy extracted text to clipboard"""
        text = self.text_output.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self.status_label.setText('📋 Text copied to clipboard')

    def closeEvent(self, event):
        """Handle window close"""
        self.stop_camera()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Modern look
    window = OCRScannerGUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()