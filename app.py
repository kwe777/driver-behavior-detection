import argparse
import sys
import cv2
import os
import threading
import pyttsx3
from datetime import datetime
from pathlib import Path
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = PROJECT_DIR / 'models' / 'driver_behavior.pt'


class DetectionApp(QMainWindow):
    def __init__(self, weights=DEFAULT_WEIGHTS):
        super().__init__()
        self.model = YOLO(weights, task='detect')
        self.cap = None
        self.timer = QTimer()
        self.save_path = PROJECT_DIR / "results"
        self.current_source = None
        self.source_path = None
        self.raw_frame = None
        self.last_warning = ""
        self.current_frame = None

        # 语音引擎初始化
        self.engine = None
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            engine.setProperty('volume', 0.9)
            self.engine = engine
        except Exception as error:
            print(f"语音播报不可用：{error}", file=sys.stderr)
        self.voice_lock = threading.Lock()
        self.last_announce = ""

        self.initUI()
        self.setup_styles()

    def initUI(self):
        self.setWindowTitle('驾驶员状态检测系统')
        self.setGeometry(100, 100, 1400, 800)
        self.setMinimumSize(1200, 700)

        # 主布局
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # 左侧控制面板
        left_panel = self.create_left_panel()
        right_panel = self.create_right_panel()

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, 1)

        # 信号连接
        self.connect_signals()

    def setup_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #F5F7FA;
            }
            QWidget {
                font-family: 'Segoe UI', '微软雅黑';
            }
        """)

    def create_left_panel(self):
        panel = QFrame()
        panel.setFrameShape(QFrame.StyledPanel)
        panel.setStyleSheet("""
            QFrame {
                background: white;
                border-radius: 8px;
                border: 1px solid #E4E7ED;
            }
        """)
        panel.setFixedWidth(380)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # 控制按钮
        buttons = [
            ('加载图片', 'image-icon.png', '#2196F3'),
            ('加载视频', 'video-icon.png', '#4CAF50'),
            ('开启摄像头', 'camera-icon.png', '#FF9800'),
            ('开始识别', 'start-icon.png', '#2196F3'),
            ('停止识别', 'stop-icon.png', '#F44336'),
            ('保存结果', 'save-icon.png', '#9C27B0'),
            ('清空日志', 'clear-icon.png', '#607D8B')
        ]

        for text, icon, color in buttons:
            btn = QPushButton(text)
            self.style_button(btn, icon, color)
            layout.addWidget(btn)

        # 保存按钮引用
        self.btn_image = layout.itemAt(0).widget()
        self.btn_video = layout.itemAt(1).widget()
        self.btn_camera = layout.itemAt(2).widget()
        self.btn_start = layout.itemAt(3).widget()
        self.btn_stop = layout.itemAt(4).widget()
        self.btn_save = layout.itemAt(5).widget()
        self.btn_clear_log = layout.itemAt(6).widget()

        # 状态显示
        self.status_label = QLabel("状态：等待输入")
        self.status_label.setStyleSheet("""
            background: white;
            border: 1px solid #E4E7ED;
            border-radius: 6px;
            padding: 12px;
            color: #606266;
            font-weight: 500;
        """)
        layout.addWidget(self.status_label)

        # 日志表格
        layout.addWidget(QLabel("<b style='color: #303133; font-size: 14px;'>操作日志</b>"))
        self.log_table = QTableWidget()
        self.log_table.setColumnCount(3)
        self.log_table.setHorizontalHeaderLabels(['时间', '检测结果', '保存路径'])
        self.log_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.log_table.verticalHeader().setVisible(False)
        self.log_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.log_table.setStyleSheet("""
            QTableWidget {
                background: white;
                border: 1px solid #EBEEF5;
                border-radius: 6px;
                alternate-background-color: #F5F7FA;
            }
            QHeaderView::section {
                background: #2196F3;
                color: white;
                padding: 8px;
            }
        """)
        layout.addWidget(self.log_table)

        return panel

    def style_button(self, button, icon_name, color):
        button.setStyleSheet(f"""
            QPushButton {{
                background-color: {color};
                color: white;
                border: none;
                padding: 12px 20px;
                border-radius: 6px;
                text-align: left;
                font-size: 14px;
                min-height: 40px;
            }}
            QPushButton:hover {{ background-color: {self.darken_color(color, 15)}; }}
            QPushButton:pressed {{ background-color: {self.darken_color(color, 25)}; }}
        """)
        icon_path = PROJECT_DIR / "assets" / icon_name
        if icon_path.is_file():
            button.setIcon(QIcon(str(icon_path)))
            button.setIconSize(QSize(24, 24))

    def darken_color(self, hex_color, percent):
        """颜色加深算法"""
        rgb = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
        return "#" + "".join(f"{int(c * (100 - percent) / 100):02x}" for c in rgb)

    def create_right_panel(self):
        panel = QFrame()
        panel.setStyleSheet("""
            QFrame {{
                background: white;
                border-radius: 8px;
                border: 1px solid #E4E7ED;
            }}
        """)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        # 标题
        title = QLabel("<h3 style='margin:8px; color:#303133;'>实时检测画面</h3>")
        layout.addWidget(title)

        # 图像显示区域
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("""
            QLabel {{
                background: #FAFBFC;
                border: 2px dashed #E4E7ED;
                border-radius: 8px;
            }}
        """)
        self.set_default_image()
        layout.addWidget(self.image_label, 1)

        # 状态提示（修改后的样式）
        self.status_text = QLabel("当前行为状态：等待检测")
        self.status_text.setAlignment(Qt.AlignCenter)
        self.status_text.setStyleSheet("""
            QLabel {{
                font-size: 18px;
                padding: 16px;
                margin: 8px 0;
                border-radius: 8px;
                font-weight: 600;
                border: 2px solid;
            }}
            .warning {{
                background-color: #FFEBEE;
                border-color: #EF9A9A;
                color: #D32F2F;
            }}
            .normal {{
                background-color: #E8F5E9;
                border-color: #A5D6A7;
                color: #2E7D32;
            }}
            .default {{
                background-color: #F5F7FA;
                border-color: #E4E7ED;
                color: #909399;
            }}
        """)
        self.status_text.setProperty("class", "default")
        layout.addWidget(self.status_text)

        return panel

    def set_default_image(self):
        pixmap = QPixmap(800, 600)
        pixmap.fill(QColor(250, 251, 252))

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)

        logo_path = PROJECT_DIR / "assets" / "app.png"
        if logo_path.is_file():
            icon = QIcon(str(logo_path)).pixmap(64, 64)
            painter.drawPixmap(
                pixmap.rect().center() - QPoint(32, 50),
                icon
            )
        else:
            painter.setPen(QColor(144, 147, 153))
            painter.drawEllipse(pixmap.rect().center(), 32, 32)

        painter.setFont(QFont("微软雅黑", 14))
        painter.setPen(QColor(144, 147, 153))
        painter.drawText(pixmap.rect().adjusted(0, 40, 0, 0),
                         Qt.AlignCenter, "请选择输入源开始检测")
        painter.end()

        self.image_label.setPixmap(pixmap)

    def connect_signals(self):
        self.btn_image.clicked.connect(self.load_image)
        self.btn_video.clicked.connect(self.load_video)
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_start.clicked.connect(self.start_detection)
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_save.clicked.connect(self.save_result)
        self.btn_clear_log.clicked.connect(self.clear_log)
        self.timer.timeout.connect(self.update_frame)

    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "图片文件 (*.jpg *.png)")
        if file_path:
            self.stop_detection()
            self.current_source = "image"
            self.source_path = file_path
            self.raw_frame = cv2.imread(file_path)
            self.display_image(cv2.cvtColor(self.raw_frame, cv2.COLOR_BGR2RGB))
            self.update_status("图片已加载")

    def load_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频文件 (*.mp4 *.avi)")
        if file_path:
            self.stop_detection()
            self.current_source = "video"
            self.source_path = file_path
            self.cap = cv2.VideoCapture(file_path)
            self.preview_source()
            self.update_status("视频已加载 - 预览模式")

    def open_camera(self):
        self.stop_detection()
        self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            self.current_source = "camera"
            self.preview_source()
            self.update_status("摄像头已开启 - 预览模式")
        else:
            QMessageBox.warning(self, "错误", "无法访问摄像头")
            self.update_status("摄像头连接失败")

    def preview_source(self):
        self.timer = QTimer()
        self.timer.timeout.connect(self.show_preview)
        self.timer.start(30)

    def show_preview(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.display_image(frame)

    def start_detection(self):
        if not self.current_source:
            QMessageBox.warning(self, "警告", "请先选择输入源")
            return

        self.update_status("检测进行中...")
        if self.current_source == "image":
            processed = self.process_frame(self.raw_frame)
            self.display_image(processed)
        else:
            if self.current_source == "video":
                self.cap = cv2.VideoCapture(self.source_path)
            self.timer.timeout.disconnect()
            self.timer.timeout.connect(self.update_frame)
            self.timer.start(30)

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            processed = self.process_frame(frame)
            self.display_image(processed)
        else:
            self.stop_detection()

    def process_frame(self, frame):
        results = self.model(frame)
        self.update_behavior_status(results)
        processed = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)
        self.current_frame = processed
        return processed

    def update_behavior_status(self, results):
        detected_classes = []
        for box in results[0].boxes:
            class_id = int(box.cls)
            class_name = results[0].names[class_id]
            detected_classes.append(class_name)

        warning_messages = []
        safe_messages = []

        if "cigarette" in detected_classes:
            warning_messages.append("警告，正在吸烟！")
        if "phone" in detected_classes:
            warning_messages.append("警告，正在使用手机！")
        if "seatbelt" in detected_classes:
            safe_messages.append("正常，安全带已佩戴")

        # 优先显示警告信息
        if warning_messages:
            message = "⚠️ " + " | ".join(warning_messages)
            style_class = "warning"
        elif safe_messages:
            message = "✅ " + " | ".join(safe_messages)
            style_class = "normal"
        else:
            message = "未检测到相关行为"
            style_class = "default"

        if message != self.last_warning:
            self.last_warning = message
            self.status_text.setText(f"当前行为状态：{message}")
            self.status_text.setProperty("class", style_class)
            self.status_text.style().unpolish(self.status_text)
            self.status_text.style().polish(self.status_text)
            self.speak_message(message)

    def speak_message(self, message):
        if self.engine is None or "未检测到" in message or "等待检测" in message:
            return

        clean_msg = message.replace("当前行为状态：", "").split(" | ")[0]
        if clean_msg == self.last_announce:
            return

        def _speak():
            with self.voice_lock:
                try:
                    self.engine.say(clean_msg)
                    self.engine.runAndWait()
                    self.last_announce = clean_msg
                except Exception as e:
                    print("语音播报失败:", str(e))

        threading.Thread(target=_speak, daemon=True).start()

    def display_image(self, frame):
        self.image_label.clear()
        h, w, ch = frame.shape
        bytes_line = ch * w
        q_img = QImage(frame.data, w, h, bytes_line, QImage.Format_RGB888)
        self.image_label.setPixmap(
            QPixmap.fromImage(q_img).scaled(
                self.image_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    def save_result(self):
        if self.current_frame is not None:
            os.makedirs(self.save_path, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(self.save_path, f"result_{timestamp}.jpg")
            cv2.imwrite(save_path, cv2.cvtColor(self.current_frame, cv2.COLOR_RGB2BGR))

            self.add_log_entry(
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                detection_result=self.status_text.text().replace("当前行为状态：", ""),
                save_path=save_path
            )

            QMessageBox.information(self, "保存成功", f"结果已保存至：\n{save_path}")
        else:
            QMessageBox.warning(self, "警告", "没有可保存的结果")

    def add_log_entry(self, timestamp, detection_result, save_path):
        row_position = self.log_table.rowCount()
        self.log_table.insertRow(row_position)
        self.log_table.setItem(row_position, 0, QTableWidgetItem(timestamp))
        self.log_table.setItem(row_position, 1, QTableWidgetItem(detection_result))
        self.log_table.setItem(row_position, 2, QTableWidgetItem(save_path))
        self.log_table.scrollToBottom()

    def clear_log(self):
        self.log_table.setRowCount(0)

    def stop_detection(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
        self.current_source = None
        self.source_path = None
        self.raw_frame = None
        self.current_frame = None
        self.set_default_image()
        self.status_text.setText("当前行为状态：检测已停止")
        self.status_text.setProperty("class", "default")
        self.status_text.style().unpolish(self.status_text)
        self.status_text.style().polish(self.status_text)
        self.update_status("检测已停止")

    def update_status(self, text):
        self.status_label.setText(f"状态：{text}")

    def closeEvent(self, event):
        self.stop_detection()
        if self.engine is not None:
            self.engine.stop()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description="驾驶员行为检测")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"未找到模型权重：{args.weights}，请查看 models/README.md")

    app = QApplication([sys.argv[0]])
    app.setStyle('Fusion')
    window = DetectionApp(args.weights)
    window.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
