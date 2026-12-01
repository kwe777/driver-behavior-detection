import sys
import cv2
import os
from datetime import datetime
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from torch._dynamo.variables import torch
from ultralytics import YOLO


class DetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        # 模型加载（根据实际路径调整）
        self.model = YOLO('runs/detect/driver_behavior_v1/weights/best.pt', task='detect')
        self.cap = None
        self.timer = QTimer()
        self.save_path = "results"
        self.current_source = None
        self.source_path = None
        self.raw_frame = None
        self.last_warning = ""
        self.current_frame = None
        self.frame_count = 0  # 新增帧计数器
        self.initUI()

    def initUI(self):
        self.setWindowTitle('驾驶员状态检测系统')
        self.setGeometry(100, 100, 1400, 800)

        # 主布局
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        # 左侧控制面板
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setAlignment(Qt.AlignTop)
        left_panel.setFixedWidth(400)

        # 功能按钮
        self.btn_image = QPushButton('加载图片')
        self.btn_video = QPushButton('加载视频')
        self.btn_camera = QPushButton('开启摄像头')
        self.btn_start = QPushButton('开始识别')
        self.btn_stop = QPushButton('停止识别')
        self.btn_save = QPushButton('保存结果')
        self.btn_clear_log = QPushButton('清空日志')

        # 按钮样式
        button_style = """
               QPushButton {
                   background-color: #2196F3;
                   border: none;
                   color: white;
                   padding: 12px;
                   font-size: 14px;
                   margin: 6px;
                   border-radius: 5px;
               }
               QPushButton:hover {background-color: #1976D2;}
               QPushButton:disabled {background-color: #BBDEFB;}
           """
        for btn in [self.btn_image, self.btn_video, self.btn_camera,
                    self.btn_start, self.btn_stop, self.btn_save, self.btn_clear_log]:
            btn.setStyleSheet(button_style)
            btn.setFixedHeight(45)

        # 状态显示
        self.status_label = QLabel("状态：等待输入")
        self.status_label.setStyleSheet("background-color: #F5F5F5; padding: 8px;")

        # 日志表格
        self.log_table = QTableWidget()
        self.log_table.setColumnCount(3)
        self.log_table.setHorizontalHeaderLabels(['时间', '检测结果', '保存路径'])
        self.log_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.log_table.verticalHeader().setVisible(False)
        self.log_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.log_table.setStyleSheet("""
               QTableWidget {
                   font-size: 12px;
                   selection-background-color: #BBDEFB;
               }
               QHeaderView::section {
                   background-color: #2196F3;
                   color: white;
                   padding: 4px;
               }
           """)

        # 布局组装
        left_layout.addWidget(QLabel("<b>操作面板</b>"))
        left_layout.addWidget(self.btn_image)
        left_layout.addWidget(self.btn_video)
        left_layout.addWidget(self.btn_camera)
        left_layout.addWidget(self.btn_start)
        left_layout.addWidget(self.btn_stop)
        left_layout.addWidget(self.btn_save)
        left_layout.addWidget(self.btn_clear_log)
        left_layout.addWidget(self.status_label)
        left_layout.addWidget(QLabel("<b>操作日志</b>"))
        left_layout.addWidget(self.log_table)

        # 右侧显示区域
        right_panel = QFrame()
        right_panel.setFrameShape(QFrame.StyledPanel)
        right_layout = QVBoxLayout(right_panel)

        # 图像显示区域（修改背景色）
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: #E6F3FF;")  # 浅蓝色背景
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.set_default_image()

        # 行为状态提示
        self.status_text = QLabel("当前行为状态：等待检测")
        self.status_text.setAlignment(Qt.AlignCenter)
        self.status_text.setStyleSheet("""
               QLabel {
                   font-size: 18px;
                   padding: 15px;
                   margin: 10px;
                   border-radius: 8px;
               }
               .warning { background-color: #FFCDD2; color: #B71C1C; }
               .normal { background-color: #C8E6C9; color: #1B5E20; }
               .default { background-color: #E3F2FD; color: #0D47A1; }
           """)

        # 右侧布局
        right_layout.addWidget(QLabel("<b>实时检测画面</b>"))
        right_layout.addWidget(self.image_label)
        right_layout.addWidget(self.status_text)

        # 主布局分配
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, 1)

        # 信号连接
        self.btn_image.clicked.connect(self.load_image)
        self.btn_video.clicked.connect(self.load_video)
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_start.clicked.connect(self.start_detection)
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_save.clicked.connect(self.save_result)
        self.btn_clear_log.clicked.connect(self.clear_log)
        self.timer.timeout.connect(self.update_frame)

    def set_default_image(self):
        """设置默认占位图片"""
        try:
            default_path = os.path.join("assets", "识别.png")
            default_img = QPixmap(default_path)
            if default_img.isNull():
                raise FileNotFoundError
            default_img = default_img.scaled(800, 600, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(default_img)
        except Exception as e:
            # 备用方案：浅蓝色背景+深蓝色文字
            pixmap = QPixmap(800, 600)
            pixmap.fill(QColor(230, 243, 255))  # 浅蓝色背景 #E6F3FF
            painter = QPainter(pixmap)
            painter.setPen(QColor(15, 82, 186))  # 深蓝色文字
            painter.setFont(QFont("微软雅黑", 24))
            painter.drawText(pixmap.rect(), Qt.AlignCenter, "请选择输入源")
            painter.end()
            self.image_label.setPixmap(pixmap)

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
            self.update_status("视频已加载 - 预览模式")
            # 立即初始化视频捕获对象
            self.cap = cv2.VideoCapture(self.source_path)
            if not self.cap.isOpened():
                QMessageBox.critical(self, "错误", "无法打开视频文件")
                return
            self.preview_source()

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
        if self.cap:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.display_image(frame)
            else:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def start_detection(self):
        if not self.current_source:
            QMessageBox.warning(self, "警告", "请先选择输入源")
            return

        # 针对视频源的重新初始化
        if self.current_source == "video":
            if self.cap:
                self.cap.release()
            self.cap = cv2.VideoCapture(self.source_path)
            if not self.cap.isOpened():
                QMessageBox.critical(self, "错误", "无法打开视频文件")
                return
            self.frame_count = 0  # 重置帧计数器

        self.update_status("检测进行中...")
        if self.current_source == "image":
            processed = self.process_frame(self.raw_frame)
            self.display_image(processed)
        else:
            self.timer.timeout.disconnect()
            self.timer.timeout.connect(self.update_frame)
            self.timer.start(50)  # 调整为20FPS

    def update_frame(self):
        try:
            if not self.cap:
                return

            ret, frame = self.cap.read()
            self.frame_count += 1

            if not ret:
                if self.current_source == "video":
                    # 视频播放完毕自动重置
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.frame_count = 0
                return

            # 视频抽帧处理（每2帧处理1次）
            if self.frame_count % 2 == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                processed = self.process_frame(frame_rgb)
                self.display_image(processed)

        except Exception as e:
            print(f"帧处理错误: {str(e)}")
            self.stop_detection()

    def process_frame(self, frame):
        try:
            # 调整输入尺寸并保持宽高比
            h, w = frame.shape[:2]
            new_w = 640
            new_h = int(h * (new_w / w))
            resized_frame = cv2.resize(frame, (new_w, new_h))

            # 模型推理（添加加速参数）
            results = self.model(
                resized_frame,
                imgsz=640,
                conf=0.6,
                device='0' if torch.cuda.is_available() else 'cpu'
            )

            # 还原到原始尺寸
            results[0] = results[0].cpu().numpy()
            results[0][:, :4] *= [w / new_w, h / new_h, w / new_w, h / new_h]

            self.update_behavior_status(results)
            processed = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)
            self.current_frame = processed
            return processed
        except Exception as e:
            print(f"处理帧时出错: {str(e)}")
            return frame

    def update_behavior_status(self, results):
        detected_classes = []
        for box in results[0].boxes:
            class_id = int(box.cls)
            class_name = results[0].names[class_id]
            detected_classes.append(class_name)

        status_messages = []
        if "cigarette" in detected_classes:
            status_messages.append("警告！正在吸烟")
        if "phone" in detected_classes:
            status_messages.append("警告！正在使用手机")
        if "seatbelt" in detected_classes:
            status_messages.append("正常，安全佩戴安全带")

        if status_messages:
            message = " | ".join(status_messages)
            style_class = "warning" if any(m.startswith("警告") for m in status_messages) else "normal"
        else:
            message = "未检测到相关行为"
            style_class = "default"

        if message != self.last_warning:
            self.last_warning = message
            self.status_text.setText(f"当前行为状态：{message}")
            self.status_text.setProperty("class", style_class)
            self.status_text.style().unpolish(self.status_text)
            self.status_text.style().polish(self.status_text)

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
    # [保持原有代码不变]

    def save_result(self):
        if self.current_frame is not None:
            os.makedirs(self.save_path, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(self.save_path, f"result_{timestamp}.jpg")
            cv2.imwrite(save_path, cv2.cvtColor(self.current_frame, cv2.COLOR_RGB2BGR))

            # 添加日志记录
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

        # 自动滚动到最后一行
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
        self.set_default_image()  # 恢复默认界面
        self.status_text.setText("当前行为状态：检测已停止")
        self.status_text.setProperty("class", "default")
        self.status_text.style().unpolish(self.status_text)
        self.status_text.style().polish(self.status_text)
        self.update_status("检测已停止")
        self.frame_count = 0  # 重置帧计数器



    def update_status(self, text):
        self.status_label.setText(f"状态：{text}")

    def closeEvent(self, event):
        self.stop_detection()
        super().closeEvent(event)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = DetectionApp()
    window.show()
    sys.exit(app.exec_())
