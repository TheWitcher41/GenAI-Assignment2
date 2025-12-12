"""
PyQt5 GUI for English-to-Urdu Machine Translation
Modern dark theme interface with real-time translation
Supports: Custom Transformer and mBART-50 models
"""

import sys
import os
import json
import torch
from safetensors.torch import load_file as load_safetensors
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QTextEdit, QPushButton, QFrame, QSplitter, QStatusBar,
    QMessageBox, QProgressBar, QComboBox, QGroupBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QIcon, QPalette, QColor

# Import model components
try:
    from model import TransformerModel
    from tokenizers import Tokenizer
except ImportError as e:
    print(f"Import error: {e}")

# mBART imports are done lazily to avoid auto-download at startup
MBART_AVAILABLE = False
try:
    import transformers
    MBART_AVAILABLE = True
except ImportError:
    print("transformers not installed - mBART will not be available")


class TransformerWorker(QThread):
    """Background thread for custom Transformer translation"""
    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    
    def __init__(self, model, src_tokenizer, tgt_tokenizer, text, device, max_len=128):
        super().__init__()
        self.model = model
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.text = text
        self.device = device
        self.max_len = max_len
    
    def run(self):
        try:
            translation = self._translate(self.text)
            self.finished.emit(translation)
        except Exception as e:
            self.error.emit(str(e))
    
    def _translate(self, sentence):
        """Translate using greedy decoding"""
        bos_id = self.tgt_tokenizer.token_to_id("[CLS]")
        eos_id = self.tgt_tokenizer.token_to_id("[SEP]")
        
        src_encoded = self.src_tokenizer.encode(sentence.lower())
        src_ids = src_encoded.ids[:self.max_len]  # Truncate
        src_ids = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(self.device)
        
        tgt_ids = torch.tensor([[bos_id]], dtype=torch.long).to(self.device)
        
        with torch.no_grad():
            memory = self.model.encode(src_ids)
            
            for _ in range(self.max_len):
                output = self.model.decode(tgt_ids, memory)
                next_token = output[0, -1, :].argmax().item()
                
                if next_token == eos_id:
                    break
                
                tgt_ids = torch.cat([
                    tgt_ids,
                    torch.tensor([[next_token]], dtype=torch.long).to(self.device)
                ], dim=1)
        
        return self.tgt_tokenizer.decode(tgt_ids[0].tolist(), skip_special_tokens=True)


class MBartWorker(QThread):
    """Background thread for mBART-50 translation"""
    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)
    
    def __init__(self, model, tokenizer, text, device, max_len=128):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.text = text
        self.device = device
        self.max_len = max_len
    
    def run(self):
        try:
            translation = self._translate(self.text)
            self.finished.emit(translation)
        except Exception as e:
            self.error.emit(str(e))
    
    def _translate(self, sentence):
        """Translate using mBART-50"""
        inputs = self.tokenizer(
            sentence, 
            return_tensors="pt", 
            max_length=self.max_len, 
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                forced_bos_token_id=self.tokenizer.lang_code_to_id["ur_PK"],
                max_length=self.max_len,
                num_beams=5,
                early_stopping=True
            )
        
        return self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)


class ModernButton(QPushButton):
    """Custom styled button with gradient"""
    def __init__(self, text, color1="#667eea", color2="#764ba2"):
        super().__init__(text)
        self.color1 = color1
        self.color2 = color2
        self.setStyleSheet(f"""
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {color1}, stop:1 {color2});
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 24px;
                font-size: 14px;
                font-weight: bold;
                min-width: 120px;
            }}
            QPushButton:hover {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {color2}, stop:1 {color1});
            }}
            QPushButton:pressed {{
                background: {color1};
            }}
            QPushButton:disabled {{
                background: #555;
                color: #888;
            }}
        """)


class TranslatorGUI(QMainWindow):
    """Main Translation GUI Window"""
    
    def __init__(self):
        super().__init__()
        # Custom Transformer model
        self.transformer_model = None
        self.en_tokenizer = None
        self.ur_tokenizer = None
        
        # mBART model
        self.mbart_model = None
        self.mbart_tokenizer = None
        
        self.device = None
        self.worker = None
        self.current_model = "transformer"  # Default model
        
        self.init_ui()
        self.load_transformer_model()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("🌐 English to Urdu Translator - Transformer & mBART-50")
        self.setGeometry(100, 100, 1000, 750)
        self.setMinimumSize(800, 600)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(20, 20, 20, 20)
        
        # Title
        title_label = QLabel("🌐 English ↔ Urdu Translator")
        title_label.setStyleSheet("""
            font-size: 28px;
            font-weight: bold;
            color: #667eea;
            padding: 10px;
        """)
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        # Model selector section
        model_section = self._create_model_selector()
        main_layout.addWidget(model_section)
        
        # Create splitter for input/output
        splitter = QSplitter(Qt.Horizontal)
        
        # Input section
        input_group = self._create_input_section()
        splitter.addWidget(input_group)
        
        # Output section
        output_group = self._create_output_section()
        splitter.addWidget(output_group)
        
        splitter.setSizes([500, 500])
        main_layout.addWidget(splitter)
        
        # Button row
        button_layout = QHBoxLayout()
        
        self.translate_btn = ModernButton("🔄 Translate", "#667eea", "#764ba2")
        self.translate_btn.clicked.connect(self.translate)
        button_layout.addWidget(self.translate_btn)
        
        self.clear_btn = ModernButton("🗑️ Clear", "#e74c3c", "#c0392b")
        self.clear_btn.clicked.connect(self.clear_all)
        button_layout.addWidget(self.clear_btn)
        
        self.copy_btn = ModernButton("📋 Copy", "#27ae60", "#2ecc71")
        self.copy_btn.clicked.connect(self.copy_translation)
        button_layout.addWidget(self.copy_btn)
        
        self.swap_btn = ModernButton("⇄ Swap", "#f39c12", "#e67e22")
        self.swap_btn.clicked.connect(self.swap_text)
        button_layout.addWidget(self.swap_btn)
        
        button_layout.addStretch()
        main_layout.addLayout(button_layout)
        
        # Example sentences
        examples_group = self._create_examples_section()
        main_layout.addWidget(examples_group)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready - Select a model and start translating")
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximum(0)  # Indeterminate
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)
        
        # Apply dark theme
        self.apply_dark_theme()
    
    def _create_model_selector(self):
        """Create model selection section"""
        group = QGroupBox("Model Selection")
        group.setStyleSheet("""
            QGroupBox {
                font-size: 13px;
                font-weight: bold;
                border: 2px solid #444;
                border-radius: 10px;
                margin-top: 10px;
                padding: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 15px;
                padding: 0 5px;
                color: #f39c12;
            }
        """)
        
        layout = QHBoxLayout(group)
        
        # Model dropdown
        model_label = QLabel("Translation Model:")
        model_label.setStyleSheet("color: #e0e0e0; font-weight: normal;")
        layout.addWidget(model_label)
        
        self.model_combo = QComboBox()
        self.model_combo.addItem("🔧 Custom Transformer (Trained)", "transformer")
        self.model_combo.addItem("🤖 mBART-50 (Pre-trained)", "mbart")
        self.model_combo.setStyleSheet("""
            QComboBox {
                background-color: #3a3a4d;
                color: white;
                border: 1px solid #555;
                border-radius: 5px;
                padding: 8px 15px;
                min-width: 250px;
                font-size: 13px;
            }
            QComboBox:hover {
                border-color: #667eea;
            }
            QComboBox::drop-down {
                border: none;
                padding-right: 10px;
            }
            QComboBox QAbstractItemView {
                background-color: #3a3a4d;
                color: white;
                selection-background-color: #667eea;
            }
        """)
        self.model_combo.currentIndexChanged.connect(self.on_model_changed)
        layout.addWidget(self.model_combo)
        
        # Load mBART button
        self.load_mbart_btn = ModernButton("📥 Load mBART", "#9b59b6", "#8e44ad")
        self.load_mbart_btn.clicked.connect(self.load_mbart_model)
        layout.addWidget(self.load_mbart_btn)
        
        # Model status label
        self.model_status_label = QLabel("")
        self.model_status_label.setStyleSheet("color: #888; font-size: 11px; font-weight: normal;")
        layout.addWidget(self.model_status_label)
        
        layout.addStretch()
        
        return group
    
    def _create_input_section(self):
        """Create input text section"""
        group = QGroupBox("English Input")
        group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                border: 2px solid #444;
                border-radius: 10px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 15px;
                padding: 0 5px;
                color: #667eea;
            }
        """)
        
        layout = QVBoxLayout(group)
        
        self.input_text = QTextEdit()
        self.input_text.setPlaceholderText("Enter English text here...")
        self.input_text.setStyleSheet("""
            QTextEdit {
                background-color: #2a2a3d;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 15px;
                font-size: 16px;
                line-height: 1.5;
            }
        """)
        self.input_text.setFont(QFont("Segoe UI", 14))
        layout.addWidget(self.input_text)
        
        return group
    
    def _create_output_section(self):
        """Create output text section"""
        group = QGroupBox("Urdu Translation (اردو)")
        group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                border: 2px solid #444;
                border-radius: 10px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 15px;
                padding: 0 5px;
                color: #27ae60;
            }
        """)
        
        layout = QVBoxLayout(group)
        
        self.output_text = QTextEdit()
        self.output_text.setPlaceholderText("Translation will appear here...")
        self.output_text.setReadOnly(True)
        self.output_text.setStyleSheet("""
            QTextEdit {
                background-color: #2a2a3d;
                color: #e0e0e0;
                border: none;
                border-radius: 8px;
                padding: 15px;
                font-size: 18px;
                line-height: 1.8;
            }
        """)
        self.output_text.setFont(QFont("Segoe UI", 16))
        self.output_text.setLayoutDirection(Qt.RightToLeft)  # RTL for Urdu
        layout.addWidget(self.output_text)
        
        return group
    
    def _create_examples_section(self):
        """Create example sentences section"""
        group = QGroupBox("Example Sentences (Click to translate)")
        group.setStyleSheet("""
            QGroupBox {
                font-size: 12px;
                border: 1px solid #444;
                border-radius: 8px;
                margin-top: 8px;
                padding: 5px;
            }
            QGroupBox::title {
                color: #888;
            }
        """)
        
        layout = QHBoxLayout(group)
        
        examples = [
            "Hello, how are you?",
            "What is your name?",
            "Thank you very much",
            "Good morning",
            "I love you"
        ]
        
        for example in examples:
            btn = QPushButton(example)
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #3a3a4d;
                    color: #aaa;
                    border: 1px solid #555;
                    border-radius: 5px;
                    padding: 8px 12px;
                    font-size: 11px;
                }
                QPushButton:hover {
                    background-color: #4a4a5d;
                    color: white;
                    border-color: #667eea;
                }
            """)
            btn.clicked.connect(lambda checked, t=example: self.use_example(t))
            layout.addWidget(btn)
        
        return group
    
    def apply_dark_theme(self):
        """Apply dark theme to the application"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e2e;
            }
            QWidget {
                background-color: #1e1e2e;
                color: #e0e0e0;
            }
            QStatusBar {
                background-color: #2a2a3d;
                color: #888;
                border-top: 1px solid #444;
            }
        """)
    
    def on_model_changed(self, index):
        """Handle model selection change"""
        self.current_model = self.model_combo.currentData()
        
        if self.current_model == "transformer":
            if self.transformer_model is not None:
                self.status_bar.showMessage("✓ Using Custom Transformer model")
                self.model_status_label.setText("✓ Transformer loaded")
            else:
                self.status_bar.showMessage("⚠️ Transformer model not loaded")
                self.model_status_label.setText("⚠️ Not loaded")
        else:  # mbart
            if self.mbart_model is not None:
                self.status_bar.showMessage("✓ Using mBART-50 model")
                self.model_status_label.setText("✓ mBART-50 loaded")
            else:
                self.status_bar.showMessage("⚠️ mBART-50 not loaded - Click 'Load mBART' to download")
                self.model_status_label.setText("⚠️ Click 'Load mBART'")
    
    def load_transformer_model(self):
        """Load the custom trained Transformer model"""
        self.status_bar.showMessage("Loading Transformer model...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        try:
            # Load tokenizers
            en_path = os.path.join(os.path.dirname(__file__), 'en_tokenizer.json')
            ur_path = os.path.join(os.path.dirname(__file__), 'ur_tokenizer.json')
            
            if not os.path.exists(en_path) or not os.path.exists(ur_path):
                self.status_bar.showMessage("⚠️ Tokenizers not found. Train the model first.")
                self.model_status_label.setText("⚠️ Tokenizers missing")
                return
            
            self.en_tokenizer = Tokenizer.from_file(en_path)
            self.ur_tokenizer = Tokenizer.from_file(ur_path)
            
            # Load model using safetensors (CVE-2025-32434 secure)
            checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
            safetensors_path = os.path.join(checkpoint_dir, 'best_model.safetensors')
            config_path = os.path.join(checkpoint_dir, 'best_model_config.json')
            
            if not os.path.exists(safetensors_path):
                self.status_bar.showMessage("⚠️ Safetensors checkpoint not found. Run conversion first.")
                self.model_status_label.setText("⚠️ Checkpoint missing")
                return
            
            # Load config
            model_config = {
                'd_model': 256,
                'nhead': 8,
                'num_encoder_layers': 4,
                'num_decoder_layers': 4,
                'dim_feedforward': 1024,
                'dropout': 0.1,
                'max_len': 128
            }
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    model_config.update(json.load(f))
            
            self.transformer_model = TransformerModel(
                src_vocab_size=self.en_tokenizer.get_vocab_size(),
                tgt_vocab_size=self.ur_tokenizer.get_vocab_size(),
                d_model=model_config.get('d_model', 256),
                nhead=model_config.get('nhead', 8),
                num_encoder_layers=model_config.get('num_encoder_layers', 4),
                num_decoder_layers=model_config.get('num_decoder_layers', 4),
                dim_feedforward=model_config.get('dim_feedforward', 1024),
                dropout=model_config.get('dropout', 0.1),
                max_len=model_config.get('max_len', 128)
            ).to(self.device)
            
            # Load weights from safetensors
            state_dict = load_safetensors(safetensors_path)
            self.transformer_model.load_state_dict(state_dict)
            self.transformer_model.eval()
            
            self.status_bar.showMessage(
                f"✓ Transformer loaded (safetensors - secure) | Device: {self.device}"
            )
            self.model_status_label.setText(f"✓ Transformer (safetensors)")
            
        except Exception as e:
            self.status_bar.showMessage(f"Error loading Transformer: {str(e)}")
            self.model_status_label.setText("❌ Load failed")
    
    def load_mbart_model(self):
        """Load mBART-50 pre-trained model"""
        if not MBART_AVAILABLE:
            QMessageBox.warning(
                self, "mBART Not Available",
                "transformers library is not installed.\n\n"
                "Install it with: pip install transformers"
            )
            return
        
        # Check if already loaded
        if self.mbart_model is not None:
            self.status_bar.showMessage("✓ mBART-50 already loaded")
            self.model_combo.setCurrentIndex(1)  # Switch to mBART
            return
        
        self.status_bar.showMessage("Downloading mBART-50 model (this may take a while)...")
        self.progress_bar.setVisible(True)
        self.load_mbart_btn.setEnabled(False)
        
        # Load in background
        self.mbart_loader = MBartLoaderWorker(self.device)
        self.mbart_loader.finished.connect(self.on_mbart_loaded)
        self.mbart_loader.error.connect(self.on_mbart_error)
        self.mbart_loader.progress.connect(lambda msg: self.status_bar.showMessage(msg))
        self.mbart_loader.start()
    
    def on_mbart_loaded(self, model, tokenizer):
        """Handle mBART model loaded"""
        self.mbart_model = model
        self.mbart_tokenizer = tokenizer
        self.progress_bar.setVisible(False)
        self.load_mbart_btn.setEnabled(True)
        self.status_bar.showMessage("✓ mBART-50 loaded successfully!")
        self.model_status_label.setText("✓ mBART-50 ready")
        self.model_combo.setCurrentIndex(1)  # Switch to mBART
    
    def on_mbart_error(self, error):
        """Handle mBART loading error"""
        self.progress_bar.setVisible(False)
        self.load_mbart_btn.setEnabled(True)
        self.status_bar.showMessage(f"Error loading mBART: {error}")
        QMessageBox.critical(self, "mBART Loading Error", error)
    
    def translate(self):
        """Perform translation based on selected model"""
        text = self.input_text.toPlainText().strip()
        if not text:
            self.status_bar.showMessage("Please enter some text to translate")
            return
        
        if self.current_model == "transformer":
            self._translate_transformer(text)
        else:
            self._translate_mbart(text)
    
    def _translate_transformer(self, text):
        """Translate using custom Transformer"""
        if self.transformer_model is None:
            QMessageBox.warning(
                self, "Model Not Loaded",
                "Custom Transformer model is not loaded.\n"
                "Please train the model first using train.py"
            )
            return
        
        self.progress_bar.setVisible(True)
        self.translate_btn.setEnabled(False)
        self.status_bar.showMessage("Translating with Transformer...")
        
        self.worker = TransformerWorker(
            self.transformer_model, self.en_tokenizer, self.ur_tokenizer,
            text, self.device
        )
        self.worker.finished.connect(self.on_translation_complete)
        self.worker.error.connect(self.on_translation_error)
        self.worker.start()
    
    def _translate_mbart(self, text):
        """Translate using mBART-50"""
        if self.mbart_model is None:
            QMessageBox.warning(
                self, "mBART Not Loaded",
                "mBART-50 model is not loaded.\n"
                "Click 'Load mBART' button to download and load it."
            )
            return
        
        self.progress_bar.setVisible(True)
        self.translate_btn.setEnabled(False)
        self.status_bar.showMessage("Translating with mBART-50...")
        
        self.worker = MBartWorker(
            self.mbart_model, self.mbart_tokenizer,
            text, self.device
        )
        self.worker.finished.connect(self.on_translation_complete)
        self.worker.error.connect(self.on_translation_error)
        self.worker.start()
    
    def on_translation_complete(self, translation):
        """Handle translation completion"""
        self.output_text.setPlainText(translation)
        self.progress_bar.setVisible(False)
        self.translate_btn.setEnabled(True)
        model_name = "Transformer" if self.current_model == "transformer" else "mBART-50"
        self.status_bar.showMessage(f"✓ Translation complete ({model_name})")
    
    def on_translation_error(self, error):
        """Handle translation error"""
        self.progress_bar.setVisible(False)
        self.translate_btn.setEnabled(True)
        self.status_bar.showMessage(f"Error: {error}")
        QMessageBox.critical(self, "Translation Error", error)
    
    def clear_all(self):
        """Clear input and output"""
        self.input_text.clear()
        self.output_text.clear()
        self.status_bar.showMessage("Cleared")
    
    def copy_translation(self):
        """Copy translation to clipboard"""
        translation = self.output_text.toPlainText()
        if translation:
            QApplication.clipboard().setText(translation)
            self.status_bar.showMessage("✓ Copied to clipboard")
        else:
            self.status_bar.showMessage("Nothing to copy")
    
    def swap_text(self):
        """Swap input and output text"""
        input_text = self.input_text.toPlainText()
        output_text = self.output_text.toPlainText()
        self.input_text.setPlainText(output_text)
        self.output_text.setPlainText(input_text)
        self.status_bar.showMessage("Swapped input/output")
    
    def use_example(self, text):
        """Use example sentence"""
        self.input_text.setPlainText(text)
        self.translate()


class MBartLoaderWorker(QThread):
    """Background thread to load mBART model"""
    finished = pyqtSignal(object, object)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)
    
    def __init__(self, device):
        super().__init__()
        self.device = device
    
    def run(self):
        try:
            # Lazy import to avoid auto-download at startup
            from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
            
            self.progress.emit("Downloading mBART-50 tokenizer...")
            tokenizer = MBart50TokenizerFast.from_pretrained(
                "facebook/mbart-large-50-many-to-many-mmt",
                src_lang="en_XX",
                tgt_lang="ur_PK"
            )
            
            self.progress.emit("Downloading mBART-50 model (~2.4GB)...")
            model = MBartForConditionalGeneration.from_pretrained(
                "facebook/mbart-large-50-many-to-many-mmt"
            )
            model.to(self.device)
            model.eval()
            
            self.finished.emit(model, tokenizer)
        except Exception as e:
            self.error.emit(str(e))


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Set application-wide dark palette
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(30, 30, 46))
    palette.setColor(QPalette.WindowText, QColor(224, 224, 224))
    palette.setColor(QPalette.Base, QColor(42, 42, 61))
    palette.setColor(QPalette.AlternateBase, QColor(58, 58, 77))
    palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 255))
    palette.setColor(QPalette.ToolTipText, QColor(255, 255, 255))
    palette.setColor(QPalette.Text, QColor(224, 224, 224))
    palette.setColor(QPalette.Button, QColor(58, 58, 77))
    palette.setColor(QPalette.ButtonText, QColor(224, 224, 224))
    palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.Highlight, QColor(102, 126, 234))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)
    
    window = TranslatorGUI()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
