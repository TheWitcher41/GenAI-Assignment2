"""
PyQt5 GUI Application for CycleGAN Face-Sketch Translation
Modern, clean interface with automatic detection
"""

import sys
import os
import json
import torch
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
from safetensors.torch import load_file as load_safetensors

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QMessageBox, QFrame, QStatusBar,
    QProgressBar, QGroupBox, QSizePolicy, QGraphicsDropShadowEffect
)
from PyQt5.QtGui import QPixmap, QImage, QFont, QPalette, QColor, QLinearGradient, QPainter, QBrush
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread, QPropertyAnimation, QEasingCurve
from torchvision import transforms

from model import Generator
from classifier import SketchPhotoClassifier


class CycleGANApp(QMainWindow):
    """Main application window for CycleGAN Face-Sketch Translation"""
    
    def __init__(self):
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.current_image = None
        self.output_image = None
        self.is_sketch = False
        self.camera = None
        self.camera_timer = None
        
        self.init_models()
        self.init_ui()
    
    def init_models(self):
        """Load trained CycleGAN models using safetensors (CVE-2025-32434 secure)"""
        n_blocks = 9  # Default
        
        checkpoint_dir = Path(__file__).parent / 'checkpoints'
        safetensors_base = None
        
        # Find best safetensors checkpoint
        if checkpoint_dir.exists():
            for name in ['best_model', 'latest']:
                g_a2b_path = checkpoint_dir / f'{name}_G_A2B.safetensors'
                g_b2a_path = checkpoint_dir / f'{name}_G_B2A.safetensors'
                if g_a2b_path.exists() and g_b2a_path.exists():
                    safetensors_base = name
                    break
        
        # Auto-detect architecture from safetensors
        if safetensors_base:
            try:
                g_a2b_path = checkpoint_dir / f'{safetensors_base}_G_A2B.safetensors'
                state_dict = load_safetensors(str(g_a2b_path))
                res_keys = [k for k in state_dict.keys() if 'model.' in k and '.conv_block' in k]
                block_nums = set()
                for k in res_keys:
                    parts = k.split('.')
                    if len(parts) >= 2 and parts[1].isdigit():
                        block_nums.add(int(parts[1]))
                if block_nums:
                    max_block = max(block_nums)
                    n_blocks = 6 if max_block <= 10 else 9
                print(f"✓ Detected {n_blocks} residual blocks")
            except Exception as e:
                print(f"Using default {n_blocks} blocks: {e}")
        
        self.G_A2B = Generator(3, 3, n_residual_blocks=n_blocks).to(self.device)
        self.G_B2A = Generator(3, 3, n_residual_blocks=n_blocks).to(self.device)
        
        self.checkpoint_name = None
        self.model_info = "No model"
        
        if safetensors_base:
            try:
                g_a2b_path = checkpoint_dir / f'{safetensors_base}_G_A2B.safetensors'
                g_b2a_path = checkpoint_dir / f'{safetensors_base}_G_B2A.safetensors'
                
                self.G_A2B.load_state_dict(load_safetensors(str(g_a2b_path)))
                self.G_B2A.load_state_dict(load_safetensors(str(g_b2a_path)))
                
                self.checkpoint_name = f"{safetensors_base}.safetensors"
                self.model_info = f"{safetensors_base} (safetensors - secure)"
                print(f"✓ Loaded: {self.checkpoint_name}")
            except Exception as e:
                print(f"Failed to load safetensors: {e}")
        
        self.G_A2B.eval()
        self.G_B2A.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def init_ui(self):
        """Initialize modern UI"""
        self.setWindowTitle('🎨 CycleGAN - Face ↔ Sketch Converter')
        self.setGeometry(100, 100, 1100, 650)
        self.setMinimumSize(900, 550)
        
        # Central widget with gradient background
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        central_widget.setStyleSheet("""
            QWidget {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #1a1a2e, stop:0.5 #16213e, stop:1 #0f3460);
            }
        """)
        
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(25)
        main_layout.setContentsMargins(30, 30, 30, 30)
        
        # =================== Left Panel: Input ===================
        left_panel = self.create_panel("📥 INPUT")
        left_layout = left_panel.layout()
        
        # Input image display
        self.input_label = QLabel()
        self.input_label.setFixedSize(320, 320)
        self.input_label.setAlignment(Qt.AlignCenter)
        self.input_label.setStyleSheet("""
            QLabel {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #2d2d44, stop:1 #1a1a2e);
                border: 3px dashed #4a4a6a;
                border-radius: 15px;
                color: #8888aa;
                font-size: 14px;
            }
        """)
        self.input_label.setText("📷 Drop image here\nor click Upload")
        left_layout.addWidget(self.input_label, alignment=Qt.AlignCenter)
        
        # Buttons row
        btn_row = QHBoxLayout()
        
        # Upload button
        self.btn_upload = QPushButton("📁 Upload")
        self.btn_upload.setFixedHeight(50)
        self.btn_upload.setCursor(Qt.PointingHandCursor)
        self.btn_upload.setStyleSheet(self.get_button_style("#3498db", "#2980b9"))
        self.btn_upload.clicked.connect(self.upload_image)
        btn_row.addWidget(self.btn_upload)
        
        # Camera button
        self.btn_camera = QPushButton("📷 Camera")
        self.btn_camera.setFixedHeight(50)
        self.btn_camera.setCursor(Qt.PointingHandCursor)
        self.btn_camera.setStyleSheet(self.get_button_style("#1abc9c", "#16a085"))
        self.btn_camera.clicked.connect(self.toggle_camera)
        btn_row.addWidget(self.btn_camera)
        
        left_layout.addLayout(btn_row)
        
        # Detection display
        self.detection_frame = QFrame()
        self.detection_frame.setStyleSheet("""
            QFrame {
                background: rgba(255, 255, 255, 0.05);
                border-radius: 10px;
                padding: 10px;
            }
        """)
        detection_layout = QHBoxLayout(self.detection_frame)
        detection_layout.setContentsMargins(15, 10, 15, 10)
        
        self.detection_icon = QLabel("🔍")
        self.detection_icon.setFont(QFont('Segoe UI Emoji', 20))
        detection_layout.addWidget(self.detection_icon)
        
        self.detection_label = QLabel("Waiting for image...")
        self.detection_label.setFont(QFont('Segoe UI', 11))
        self.detection_label.setStyleSheet("color: #aaaacc;")
        detection_layout.addWidget(self.detection_label)
        detection_layout.addStretch()
        
        left_layout.addWidget(self.detection_frame)
        main_layout.addWidget(left_panel)
        
        # =================== Center Panel: Controls ===================
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setSpacing(15)
        center_layout.addStretch()
        
        # Animated arrow
        self.arrow_label = QLabel("⟶")
        self.arrow_label.setFont(QFont('Segoe UI', 50, QFont.Bold))
        self.arrow_label.setAlignment(Qt.AlignCenter)
        self.arrow_label.setStyleSheet("color: #00d4aa;")
        center_layout.addWidget(self.arrow_label)
        
        # AUTO CONVERT button (main action)
        self.auto_btn = QPushButton("🔄 AUTO CONVERT")
        self.auto_btn.setFixedSize(180, 70)
        self.auto_btn.setCursor(Qt.PointingHandCursor)
        self.auto_btn.setFont(QFont('Segoe UI', 12, QFont.Bold))
        self.auto_btn.setStyleSheet(self.get_gradient_button_style())
        self.auto_btn.setToolTip("Automatically detects image type and converts")
        self.auto_btn.clicked.connect(self.auto_convert)
        center_layout.addWidget(self.auto_btn, alignment=Qt.AlignCenter)
        
        # Manual buttons
        manual_frame = QFrame()
        manual_layout = QVBoxLayout(manual_frame)
        manual_layout.setSpacing(8)
        
        self.btn_p2s = QPushButton("📸 → ✏️ Photo to Sketch")
        self.btn_p2s.setFixedHeight(40)
        self.btn_p2s.setCursor(Qt.PointingHandCursor)
        self.btn_p2s.setStyleSheet(self.get_button_style("#9b59b6", "#8e44ad"))
        self.btn_p2s.clicked.connect(lambda: self.convert(force_mode='photo'))
        manual_layout.addWidget(self.btn_p2s)
        
        self.btn_s2p = QPushButton("✏️ → 📸 Sketch to Photo")
        self.btn_s2p.setFixedHeight(40)
        self.btn_s2p.setCursor(Qt.PointingHandCursor)
        self.btn_s2p.setStyleSheet(self.get_button_style("#e67e22", "#d35400"))
        self.btn_s2p.clicked.connect(lambda: self.convert(force_mode='sketch'))
        manual_layout.addWidget(self.btn_s2p)
        
        center_layout.addWidget(manual_frame)
        
        # Progress indicator
        self.progress_label = QLabel("")
        self.progress_label.setAlignment(Qt.AlignCenter)
        self.progress_label.setStyleSheet("color: #00d4aa; font-size: 12px;")
        center_layout.addWidget(self.progress_label)
        
        center_layout.addStretch()
        main_layout.addWidget(center_panel)
        
        # =================== Right Panel: Output ===================
        right_panel = self.create_panel("📤 OUTPUT")
        right_layout = right_panel.layout()
        
        # Output image display
        self.output_label = QLabel()
        self.output_label.setFixedSize(320, 320)
        self.output_label.setAlignment(Qt.AlignCenter)
        self.output_label.setStyleSheet("""
            QLabel {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #2d2d44, stop:1 #1a1a2e);
                border: 3px solid #00d4aa;
                border-radius: 15px;
                color: #8888aa;
                font-size: 14px;
            }
        """)
        self.output_label.setText("🖼️ Result will\nappear here")
        right_layout.addWidget(self.output_label, alignment=Qt.AlignCenter)
        
        # Output buttons
        btn_layout = QHBoxLayout()
        
        self.btn_save = QPushButton("💾 Save")
        self.btn_save.setFixedHeight(50)
        self.btn_save.setCursor(Qt.PointingHandCursor)
        self.btn_save.setStyleSheet(self.get_button_style("#27ae60", "#229954"))
        self.btn_save.clicked.connect(self.save_output)
        btn_layout.addWidget(self.btn_save)
        
        self.btn_clear = QPushButton("🗑️ Clear")
        self.btn_clear.setFixedHeight(50)
        self.btn_clear.setCursor(Qt.PointingHandCursor)
        self.btn_clear.setStyleSheet(self.get_button_style("#e74c3c", "#c0392b"))
        self.btn_clear.clicked.connect(self.clear_all)
        btn_layout.addWidget(self.btn_clear)
        
        right_layout.addLayout(btn_layout)
        
        # Conversion result label
        self.result_label = QLabel("")
        self.result_label.setFont(QFont('Segoe UI', 11, QFont.Bold))
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("color: #00d4aa;")
        right_layout.addWidget(self.result_label)
        
        main_layout.addWidget(right_panel)
        
        # =================== Status Bar ===================
        self.status_bar = QStatusBar()
        self.status_bar.setStyleSheet("""
            QStatusBar {
                background: rgba(0, 0, 0, 0.3);
                color: #aaaacc;
                font-size: 11px;
                padding: 5px;
            }
        """)
        self.setStatusBar(self.status_bar)
        
        device_str = "🟢 GPU (CUDA)" if torch.cuda.is_available() else "🟡 CPU"
        self.status_bar.showMessage(f"{device_str}  |  Model: {self.model_info}")
    
    def create_panel(self, title):
        """Create a styled panel with title"""
        panel = QFrame()
        panel.setStyleSheet("""
            QFrame {
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 20px;
            }
        """)
        
        layout = QVBoxLayout(panel)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # Title
        title_label = QLabel(title)
        title_label.setFont(QFont('Segoe UI', 14, QFont.Bold))
        title_label.setStyleSheet("color: #ffffff; border: none;")
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)
        
        return panel
    
    def get_button_style(self, color1, color2):
        """Generate button style with gradient"""
        return f"""
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 {color1}, stop:1 {color2});
                color: white;
                border: none;
                border-radius: 12px;
                font-size: 13px;
                font-weight: bold;
                padding: 10px 20px;
            }}
            QPushButton:hover {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 {color2}, stop:1 {color1});
            }}
            QPushButton:pressed {{
                background: {color2};
            }}
            QPushButton:disabled {{
                background: #555555;
                color: #888888;
            }}
        """
    
    def get_gradient_button_style(self):
        """Special gradient style for main action button"""
        return """
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #00d4aa, stop:0.5 #00b894, stop:1 #00cec9);
                color: #1a1a2e;
                border: none;
                border-radius: 15px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #00cec9, stop:0.5 #00b894, stop:1 #00d4aa);
            }
            QPushButton:pressed {
                background: #00b894;
            }
            QPushButton:disabled {
                background: #555555;
                color: #888888;
            }
        """
    
    def upload_image(self):
        """Upload image from file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Select Image', '',
            'Image Files (*.jpg *.jpeg *.png *.bmp *.gif *.webp)'
        )
        if file_path:
            self.load_image(file_path)
    
    def load_image(self, image_path):
        """Load and display image with type detection"""
        self.current_image = cv2.imread(image_path)
        if self.current_image is None:
            QMessageBox.warning(self, 'Error', 'Failed to load image')
            return
        
        # Detect image type
        img_type, confidence = SketchPhotoClassifier.get_confidence(image_path)
        self.is_sketch = (img_type == 'sketch')
        
        # Update detection display with animation
        if self.is_sketch:
            self.detection_icon.setText("✏️")
            self.detection_label.setText(f"SKETCH detected ({confidence*100:.0f}%)")
            self.detection_label.setStyleSheet("color: #e67e22; font-weight: bold;")
        else:
            self.detection_icon.setText("📸")
            self.detection_label.setText(f"PHOTO detected ({confidence*100:.0f}%)")
            self.detection_label.setStyleSheet("color: #3498db; font-weight: bold;")
        
        # Display image
        self.display_image(self.current_image, self.input_label)
        self.result_label.setText("")
    
    def auto_convert(self):
        """Auto-detect and convert"""
        if self.current_image is None:
            QMessageBox.warning(self, 'No Image', 'Please upload an image first!')
            return
        
        if self.checkpoint_name is None:
            QMessageBox.warning(self, 'No Model', 'No trained model found!\nPlease train the model first.')
            return
        
        # Re-detect to be sure
        img_type, confidence = SketchPhotoClassifier.get_confidence(self.current_image)
        self.is_sketch = (img_type == 'sketch')
        
        self.convert(force_mode=None)
    
    def convert(self, force_mode=None):
        """Convert image using CycleGAN"""
        if self.current_image is None:
            QMessageBox.warning(self, 'No Image', 'Please upload an image first!')
            return
        
        if self.checkpoint_name is None:
            QMessageBox.warning(self, 'No Model', 'No trained model found!')
            return
        
        try:
            # Disable buttons during processing
            self.auto_btn.setEnabled(False)
            self.btn_p2s.setEnabled(False)
            self.btn_s2p.setEnabled(False)
            self.progress_label.setText("⏳ Processing...")
            QApplication.processEvents()
            
            # Determine conversion direction
            if force_mode == 'photo':
                use_sketch_mode = False
            elif force_mode == 'sketch':
                use_sketch_mode = True
            else:
                use_sketch_mode = self.is_sketch
            
            # Prepare image
            pil_image = Image.fromarray(cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB))
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            # Run inference
            with torch.no_grad():
                if use_sketch_mode:
                    output = self.G_B2A(input_tensor)  # Sketch -> Photo
                    conversion_text = "✏️ → 📸 Sketch to Photo"
                else:
                    output = self.G_A2B(input_tensor)  # Photo -> Sketch
                    conversion_text = "📸 → ✏️ Photo to Sketch"
                
                # Denormalize
                output = (output + 1) / 2
                output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
                output = (output * 255).astype(np.uint8)
            
            # Store and display result
            self.output_image = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
            self.display_image(self.output_image, self.output_label)
            
            self.result_label.setText(f"✓ {conversion_text}")
            self.progress_label.setText("✅ Done!")
            
        except Exception as e:
            QMessageBox.critical(self, 'Error', f'Conversion failed:\n{str(e)}')
            self.progress_label.setText("❌ Error")
        
        finally:
            self.auto_btn.setEnabled(True)
            self.btn_p2s.setEnabled(True)
            self.btn_s2p.setEnabled(True)
            QTimer.singleShot(2000, lambda: self.progress_label.setText(""))
    
    def display_image(self, cv_image, label):
        """Display OpenCV image on QLabel"""
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        
        # Scale to fit label
        label_size = min(label.width(), label.height()) - 10
        scale = min(label_size / w, label_size / h)
        if scale < 1:
            new_w, new_h = int(w * scale), int(h * scale)
            rgb_image = cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        label.setPixmap(QPixmap.fromImage(qt_image))
    
    def save_output(self):
        """Save output image"""
        if self.output_image is None:
            QMessageBox.warning(self, 'No Output', 'No output image to save!')
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, 'Save Image', 'output.png',
            'PNG Files (*.png);;JPEG Files (*.jpg);;All Files (*)'
        )
        
        if file_path:
            cv2.imwrite(file_path, self.output_image)
            QMessageBox.information(self, 'Saved! ✓', f'Image saved to:\n{file_path}')
    
    def clear_all(self):
        """Clear all images"""
        self.stop_camera()
        self.current_image = None
        self.output_image = None
        
        self.input_label.clear()
        self.input_label.setText("📷 Drop image here\nor click Upload")
        
        self.output_label.clear()
        self.output_label.setText("🖼️ Result will\nappear here")
        
        self.detection_icon.setText("🔍")
        self.detection_label.setText("Waiting for image...")
        self.detection_label.setStyleSheet("color: #aaaacc;")
        
        self.result_label.setText("")
        self.progress_label.setText("")
    
    def toggle_camera(self):
        """Toggle camera on/off"""
        if self.camera is None:
            self.start_camera()
        else:
            self.capture_from_camera()
    
    def start_camera(self):
        """Start camera capture"""
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            QMessageBox.warning(self, 'Camera Error', 'Cannot access camera!\nMake sure camera is connected.')
            self.camera = None
            return
        
        # Update button style to indicate camera is active
        self.btn_camera.setText("📸 Capture")
        self.btn_camera.setStyleSheet(self.get_button_style("#e74c3c", "#c0392b"))
        
        # Start timer for camera updates
        self.camera_timer = QTimer()
        self.camera_timer.timeout.connect(self.update_camera_frame)
        self.camera_timer.start(33)  # ~30 FPS
        
        self.detection_icon.setText("🎥")
        self.detection_label.setText("Camera active - Click Capture")
        self.detection_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
    
    def update_camera_frame(self):
        """Update camera frame display"""
        if self.camera is None:
            return
        
        ret, frame = self.camera.read()
        if ret:
            self.current_frame = frame
            self.display_image(frame, self.input_label)
    
    def capture_from_camera(self):
        """Capture current frame and stop camera"""
        if hasattr(self, 'current_frame') and self.current_frame is not None:
            self.current_image = self.current_frame.copy()
            
            # Detect type
            img_type, confidence = SketchPhotoClassifier.get_confidence(self.current_image)
            self.is_sketch = (img_type == 'sketch')
            
            if self.is_sketch:
                self.detection_icon.setText("✏️")
                self.detection_label.setText(f"SKETCH detected ({confidence*100:.0f}%)")
                self.detection_label.setStyleSheet("color: #e67e22; font-weight: bold;")
            else:
                self.detection_icon.setText("📸")
                self.detection_label.setText(f"PHOTO detected ({confidence*100:.0f}%)")
                self.detection_label.setStyleSheet("color: #3498db; font-weight: bold;")
        
        self.stop_camera()
    
    def stop_camera(self):
        """Stop camera"""
        if self.camera_timer is not None:
            self.camera_timer.stop()
            self.camera_timer = None
        
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        
        # Reset button style
        self.btn_camera.setText("📷 Camera")
        self.btn_camera.setStyleSheet(self.get_button_style("#1abc9c", "#16a085"))
    
    def closeEvent(self, event):
        """Handle application close"""
        self.stop_camera()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Set dark palette
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(26, 26, 46))
    palette.setColor(QPalette.WindowText, QColor(255, 255, 255))
    palette.setColor(QPalette.Base, QColor(30, 30, 50))
    palette.setColor(QPalette.Text, QColor(255, 255, 255))
    palette.setColor(QPalette.Button, QColor(50, 50, 80))
    palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
    app.setPalette(palette)
    
    window = CycleGANApp()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
