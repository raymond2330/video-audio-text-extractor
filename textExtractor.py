"""
Video/Audio to Text Extractor (Speech-to-Text)
Extracts text from video/audio files using OpenAI's Whisper model.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

# Get ffmpeg path from imageio-ffmpeg
def get_ffmpeg_path():
    """Get ffmpeg executable path from imageio-ffmpeg package."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        print(f"Error: Could not find ffmpeg: {e}")
        print("Please install: pip install imageio-ffmpeg")
        sys.exit(1)

# Get ffmpeg path at module load
FFMPEG_PATH = get_ffmpeg_path()


def extract_audio_from_video(video_path: str, output_audio_path: str = None) -> str:
    """
    Extract audio from a video file using ffmpeg directly.
    
    Args:
        video_path: Path to the video file
        output_audio_path: Optional path for the extracted audio file
        
    Returns:
        Path to the extracted audio file
    """
    video_path = Path(video_path)
    
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Generate output path if not provided
    if output_audio_path is None:
        output_audio_path = video_path.with_suffix('.wav')
    
    output_audio_path = Path(output_audio_path)
    
    print(f"Extracting audio from: {video_path}")
    
    # Use ffmpeg to extract audio
    cmd = [
        FFMPEG_PATH,
        '-i', str(video_path),
        '-vn',  # No video
        '-acodec', 'pcm_s16le',  # PCM 16-bit
        '-ar', '16000',  # 16kHz sample rate (optimal for Whisper)
        '-ac', '1',  # Mono
        '-y',  # Overwrite output
        str(output_audio_path)
    ]
    
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        print(f"Error extracting audio: {e.stderr.decode()}")
        raise
    
    print(f"Audio extracted to: {output_audio_path}")
    return str(output_audio_path)


def transcribe_audio(audio_path: str, model_name: str = "base", language: str = None) -> dict:
    """
    Transcribe audio file to text using Whisper.
    
    Args:
        audio_path: Path to the audio file
        model_name: Whisper model to use (tiny, base, small, medium, large)
        language: Optional language code (e.g., 'en', 'es', 'fr')
        
    Returns:
        Dictionary containing transcription results
    """
    import whisper
    import numpy as np
    
    # Monkey-patch whisper to use our ffmpeg
    original_load_audio = whisper.audio.load_audio
    
    def patched_load_audio(file, sr=16000):
        """Load audio using our bundled ffmpeg."""
        cmd = [
            FFMPEG_PATH,
            "-nostdin",
            "-threads", "0",
            "-i", file,
            "-f", "s16le",
            "-ac", "1",
            "-acodec", "pcm_s16le",
            "-ar", str(sr),
            "-"
        ]
        try:
            out = subprocess.run(cmd, capture_output=True, check=True).stdout
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to load audio: {e.stderr.decode()}") from e
        
        return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0
    
    # Apply the patch
    whisper.audio.load_audio = patched_load_audio
    
    print(f"Loading Whisper model: {model_name}")
    model = whisper.load_model(model_name)
    
    print(f"Transcribing audio: {audio_path}")
    print("This may take a while depending on the audio length...")
    
    # Transcribe options
    options = {}
    if language:
        options["language"] = language
    
    result = model.transcribe(str(audio_path), **options)
    
    # Restore original function
    whisper.audio.load_audio = original_load_audio
    
    return result


def format_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def save_transcription(result: dict, output_path: str, include_timestamps: bool = True):
    """
    Save transcription to a text file.
    
    Args:
        result: Transcription result from Whisper
        output_path: Path to save the transcription
        include_timestamps: Whether to include timestamps for each segment
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        if include_timestamps:
            f.write("=== Transcription with Timestamps ===\n\n")
            for segment in result.get('segments', []):
                start = format_timestamp(segment['start'])
                end = format_timestamp(segment['end'])
                text = segment['text'].strip()
                f.write(f"[{start} - {end}] {text}\n")
            
            f.write("\n\n=== Full Transcription ===\n\n")
        
        f.write(result.get('text', '').strip())
    
    print(f"Transcription saved to: {output_path}")


def extract_text_from_media(
    media_path: str,
    output_text_path: str = None,
    model_name: str = "base",
    language: str = None,
    keep_audio: bool = False,
    include_timestamps: bool = True
) -> str:
    """
    Main function to extract text from video or audio files.
    
    Args:
        media_path: Path to the video or audio file
        output_text_path: Optional path for the output text file
        model_name: Whisper model to use (tiny, base, small, medium, large)
        language: Optional language code
        keep_audio: Whether to keep the extracted audio file (for video only)
        include_timestamps: Whether to include timestamps in output
        
    Returns:
        The transcribed text
    """
    media_path = Path(media_path)
    
    # Check if it's an audio file
    audio_extensions = {'.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac', '.wma'}
    is_audio = media_path.suffix.lower() in audio_extensions
    
    # Generate output text path if not provided
    if output_text_path is None:
        output_text_path = media_path.with_suffix('.txt')
    
    # For audio files, transcribe directly; for video, extract audio first
    if is_audio:
        audio_path = str(media_path)
        temp_audio = False
    else:
        # Temporary audio file path for video
        audio_path = media_path.with_suffix('.wav')
        temp_audio = True
    
    try:
        if not is_audio:
            # Step 1: Extract audio from video
            print(f"Video detected - extracting audio first...")
            audio_path = extract_audio_from_video(media_path, audio_path)
        else:
            print(f"Audio file detected - transcribing directly (no conversion needed)")
        
        # Step 2: Transcribe audio to text
        result = transcribe_audio(audio_path, model_name, language)
        
        # Step 3: Save transcription
        save_transcription(result, output_text_path, include_timestamps)
        
        # Get the full text
        text = result.get('text', '').strip()
        
        print("\n" + "="*50)
        print("TRANSCRIPTION COMPLETE")
        print("="*50)
        print(f"\nDetected language: {result.get('language', 'unknown')}")
        print(f"Output saved to: {output_text_path}")
        print(f"\nPreview (first 500 chars):\n{text[:500]}...")
        
        return text
        
    finally:
        # Clean up temporary audio file if not keeping it (only for video files)
        if temp_audio and not keep_audio and Path(audio_path).exists():
            os.remove(audio_path)
            print(f"\nTemporary audio file removed: {audio_path}")


# Keep backward compatibility
def extract_text_from_video(*args, **kwargs):
    """Backward compatible wrapper for extract_text_from_media."""
    return extract_text_from_media(*args, **kwargs)


def main():
    """Main entry point with command line argument parsing."""
    parser = argparse.ArgumentParser(
        description="Extract text from video audio using Speech-to-Text (Whisper)"
    )
    
    parser.add_argument(
        "video_path",
        help="Path to the video file"
    )
    
    parser.add_argument(
        "-o", "--output",
        help="Output text file path (default: same as video with .txt extension)"
    )
    
    parser.add_argument(
        "-m", "--model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model to use (default: base). Larger models are more accurate but slower."
    )
    
    parser.add_argument(
        "-l", "--language",
        help="Language code (e.g., 'en', 'es', 'fr'). Auto-detected if not specified."
    )
    
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep the extracted audio file"
    )
    
    parser.add_argument(
        "--no-timestamps",
        action="store_true",
        help="Don't include timestamps in the output"
    )
    
    args = parser.parse_args()
    
    # Run extraction
    extract_text_from_video(
        video_path=args.video_path,
        output_text_path=args.output,
        model_name=args.model,
        language=args.language,
        keep_audio=args.keep_audio,
        include_timestamps=not args.no_timestamps
    )


class TextExtractorGUI:
    """Simple GUI for the Video Audio to Text Extractor using PySide6."""
    
    def __init__(self):
        from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                                        QHBoxLayout, QLabel, QLineEdit, QPushButton, 
                                        QRadioButton, QButtonGroup, QGroupBox, QProgressBar,
                                        QFileDialog, QMessageBox, QComboBox)
        from PySide6.QtCore import Qt, QThread, Signal
        from PySide6.QtGui import QFont
        
        self.QApplication = QApplication
        self.QMainWindow = QMainWindow
        self.QWidget = QWidget
        self.QVBoxLayout = QVBoxLayout
        self.QHBoxLayout = QHBoxLayout
        self.QLabel = QLabel
        self.QLineEdit = QLineEdit
        self.QPushButton = QPushButton
        self.QRadioButton = QRadioButton
        self.QButtonGroup = QButtonGroup
        self.QGroupBox = QGroupBox
        self.QComboBox = QComboBox
        self.QProgressBar = QProgressBar
        self.QFileDialog = QFileDialog
        self.QMessageBox = QMessageBox
        self.Qt = Qt
        self.QThread = QThread
        self.Signal = Signal
        self.QFont = QFont
        
        self.app = QApplication(sys.argv)
        self.window = QMainWindow()
        self.window.setWindowTitle("Video/Audio to Text Extractor")
        self.window.setMinimumSize(750, 600)
        self.window.resize(800, 650)
        
        # Center window on screen
        screen = self.app.primaryScreen().geometry()
        x = (screen.width() - 800) // 2
        y = (screen.height() - 650) // 2
        self.window.move(x, y)
        
        self.is_processing = False
        self.worker = None
        
        self.setup_ui()
        
    def setup_ui(self):
        """Set up the GUI components."""
        central_widget = self.QWidget()
        self.window.setCentralWidget(central_widget)
        
        layout = self.QVBoxLayout(central_widget)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)
        
        # Title
        title = self.QLabel("Video/Audio to Text Extractor")
        title_font = self.QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setAlignment(self.Qt.AlignCenter)
        layout.addWidget(title)
        
        # Subtitle
        subtitle = self.QLabel("Extract text from video or audio files using AI")
        subtitle.setAlignment(self.Qt.AlignCenter)
        subtitle.setStyleSheet("color: gray; font-size: 12px;")
        layout.addWidget(subtitle)
        
        # === Media File Selection ===
        video_group = self.QGroupBox("Media File (Video or Audio)")
        video_layout = self.QHBoxLayout(video_group)
        
        self.video_input = self.QLineEdit()
        self.video_input.setPlaceholderText("Select a video or audio file...")
        self.video_input.setMinimumHeight(30)
        video_layout.addWidget(self.video_input)
        
        browse_btn = self.QPushButton("Browse...")
        browse_btn.clicked.connect(self.browse_video)
        video_layout.addWidget(browse_btn)
        
        layout.addWidget(video_group)
        
        # === Output File ===
        output_group = self.QGroupBox("Output File")
        output_layout = self.QHBoxLayout(output_group)
        
        self.output_input = self.QLineEdit()
        self.output_input.setPlaceholderText("Output will be saved here (auto-generated)")
        self.output_input.setMinimumHeight(30)
        output_layout.addWidget(self.output_input)
        
        output_browse_btn = self.QPushButton("Browse...")
        output_browse_btn.clicked.connect(self.browse_output)
        output_layout.addWidget(output_browse_btn)
        
        layout.addWidget(output_group)
        
        # === Model Selection ===
        model_group = self.QGroupBox("Model Selection")
        model_layout = self.QVBoxLayout(model_group)
        
        self.model_button_group = self.QButtonGroup()
        
        models = [
            ("tiny - Fastest, least accurate", "tiny"),
            ("base - Good balance (recommended)", "base"),
            ("small - Better accuracy", "small"),
            ("medium - High accuracy", "medium"),
            ("large - Best accuracy, slowest", "large")
        ]
        
        self.model_radios = {}
        for i, (text, value) in enumerate(models):
            radio = self.QRadioButton(text)
            self.model_radios[value] = radio
            self.model_button_group.addButton(radio, i)
            model_layout.addWidget(radio)
            if value == "base":
                radio.setChecked(True)
        
        layout.addWidget(model_group)
        
        # === Language Selection ===
        lang_group = self.QGroupBox("Language")
        lang_layout = self.QHBoxLayout(lang_group)
        lang_layout.setContentsMargins(10, 10, 10, 10)
        
        lang_label = self.QLabel("Select language:")
        lang_layout.addWidget(lang_label)
        
        self.lang_combo = self.QComboBox()
        self.lang_combo.setMinimumHeight(32)
        self.lang_combo.setFixedWidth(250)
        # Fix for dropdown not closing on WSL/Linux
        self.lang_combo.activated.connect(lambda: self.lang_combo.hidePopup())
        
        # Language options - Auto-detect first, then common languages alphabetically
        languages = [
            ("Auto-detect", None),
            ("Arabic", "ar"),
            ("Chinese", "zh"),
            ("Dutch", "nl"),
            ("English", "en"),
            ("Filipino/Tagalog", "tl"),
            ("French", "fr"),
            ("German", "de"),
            ("Hindi", "hi"),
            ("Indonesian", "id"),
            ("Italian", "it"),
            ("Japanese", "ja"),
            ("Korean", "ko"),
            ("Polish", "pl"),
            ("Portuguese", "pt"),
            ("Russian", "ru"),
            ("Spanish", "es"),
            ("Thai", "th"),
            ("Turkish", "tr"),
            ("Ukrainian", "uk"),
            ("Vietnamese", "vi"),
        ]
        
        for display_name, code in languages:
            self.lang_combo.addItem(display_name, code)
        
        lang_layout.addWidget(self.lang_combo)
        lang_layout.addStretch(1)
        
        layout.addWidget(lang_group)
        
        # === Status ===
        self.status_label = self.QLabel("Ready")
        self.status_label.setAlignment(self.Qt.AlignCenter)
        self.status_label.setStyleSheet("color: gray;")
        layout.addWidget(self.status_label)
        
        # === Progress Bar ===
        self.progress = self.QProgressBar()
        self.progress.setRange(0, 0)  # Indeterminate
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        
        # === Buttons ===
        button_layout = self.QHBoxLayout()
        button_layout.addStretch()
        
        self.extract_btn = self.QPushButton("Extract Text")
        self.extract_btn.setMinimumWidth(180)
        self.extract_btn.setMinimumHeight(40)
        self.extract_btn.clicked.connect(self.start_extraction)
        button_layout.addWidget(self.extract_btn)
        
        quit_btn = self.QPushButton("Quit")
        quit_btn.setMinimumWidth(100)
        quit_btn.setMinimumHeight(40)
        quit_btn.clicked.connect(self.app.quit)
        button_layout.addWidget(quit_btn)
        
        button_layout.addStretch()
        layout.addLayout(button_layout)
        
    def browse_video(self):
        """Open file dialog to select video or audio file."""
        filename, _ = self.QFileDialog.getOpenFileName(
            self.window,
            "Select Video or Audio File",
            "",
            "Media files (*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.webm *.mp3 *.wav *.flac *.ogg *.m4a *.aac *.wma);;Video files (*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.webm);;Audio files (*.mp3 *.wav *.flac *.ogg *.m4a *.aac *.wma);;All files (*.*)"
        )
        if filename:
            self.video_input.setText(filename)
            # Auto-set output path
            default_output = Path(filename).with_suffix('.txt')
            self.output_input.setText(str(default_output))
    
    def browse_output(self):
        """Open file dialog to select output file location."""
        filename, _ = self.QFileDialog.getSaveFileName(
            self.window,
            "Save Transcript As",
            "",
            "Text files (*.txt);;All files (*.*)"
        )
        if filename:
            self.output_input.setText(filename)
    
    def get_selected_model(self):
        """Get the selected model name."""
        for value, radio in self.model_radios.items():
            if radio.isChecked():
                return value
        return "base"
    
    def get_selected_language(self):
        """Get the selected language code."""
        return self.lang_combo.currentData()
    
    def update_status(self, message, color="black"):
        """Update status label."""
        self.status_label.setText(message)
        self.status_label.setStyleSheet(f"color: {color};")
    
    def start_extraction(self):
        """Start the extraction process in a separate thread."""
        if self.is_processing:
            return
        
        video = self.video_input.text().strip()
        output = self.output_input.text().strip()
        model = self.get_selected_model()
        language = self.get_selected_language()
        
        if not video:
            self.QMessageBox.critical(self.window, "Error", "Please select a media file.")
            return
        
        if not Path(video).exists():
            self.QMessageBox.critical(self.window, "Error", f"Video file not found:\n{video}")
            return
        
        if not output:
            output = str(Path(video).with_suffix('.txt'))
            self.output_input.setText(output)
        
        # Start processing in a separate thread
        self.is_processing = True
        self.extract_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.update_status("Processing... This may take a while.", "blue")
        
        # Create worker thread
        from PySide6.QtCore import QThread, Signal, QObject
        
        class Worker(QObject):
            finished = Signal(str)
            error = Signal(str)
            
            def __init__(self, video_path, output_path, model_name, language):
                super().__init__()
                self.video_path = video_path
                self.output_path = output_path
                self.model_name = model_name
                self.language = language
            
            def run(self):
                try:
                    extract_text_from_media(
                        media_path=self.video_path,
                        output_text_path=self.output_path,
                        model_name=self.model_name,
                        language=self.language,
                        keep_audio=False,
                        include_timestamps=True
                    )
                    self.finished.emit(self.output_path)
                except Exception as e:
                    self.error.emit(str(e))
        
        self.thread = QThread()
        self.worker = Worker(video, output, model, language)
        self.worker.moveToThread(self.thread)
        
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.extraction_complete)
        self.worker.error.connect(self.extraction_error)
        self.worker.finished.connect(self.thread.quit)
        self.worker.error.connect(self.thread.quit)
        
        self.thread.start()
    
    def extraction_complete(self, output_path):
        """Handle successful extraction."""
        self.is_processing = False
        self.extract_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.update_status("Extraction complete!", "green")
        self.QMessageBox.information(self.window, "Success", f"Transcription saved to:\n{output_path}")
    
    def extraction_error(self, error_message):
        """Handle extraction error."""
        self.is_processing = False
        self.extract_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.update_status("Error occurred", "red")
        self.QMessageBox.critical(self.window, "Error", f"Extraction failed:\n{error_message}")
    
    def run(self):
        """Start the GUI main loop."""
        self.window.show()
        sys.exit(self.app.exec())


def run_gui():
    """Launch the GUI application."""
    app = TextExtractorGUI()
    app.run()


if __name__ == "__main__":
    # If no arguments provided, launch GUI
    if len(sys.argv) == 1:
        run_gui()
    else:
        main()
