import sys
import os
from PyQt6.QtWidgets import QApplication

# 将当前目录添加到sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

# 导入查询UI
from indices_indicator_query import IndexIndicatorsQueryUI

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # 根据工作目录查找数据目录
    data_dir = "../csi_data"  # 默认相对路径
    
    # 检查数据目录是否存在，如果不存在则尝试查找其他可能的位置
    if not os.path.exists(data_dir):
        # 尝试查找其他可能的位置
        possible_dirs = [
            "csi_data",  # 相对于启动脚本的位置
            os.path.join(parent_dir, "csi_data"),  # 相对于父目录
            os.path.join(os.getcwd(), "csi_data"),  # 相对于当前工作目录
        ]
        
        for dir_path in possible_dirs:
            if os.path.exists(dir_path):
                data_dir = dir_path
                break
    
    # 创建并显示UI
    window = IndexIndicatorsQueryUI(data_dir=data_dir)
    window.show()
    
    # 确保应用程序退出前正确清理资源
    app.aboutToQuit.connect(window.close)
    
    sys.exit(app.exec()) 