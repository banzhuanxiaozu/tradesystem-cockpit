"""
实时性能监控工具
用于诊断和监控大规模回测的性能问题
"""

import time
import psutil
import threading
import gc
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import logging

logger = logging.getLogger(__name__)

class RealTimePerformanceMonitor:
    """实时性能监控器"""
    
    def __init__(self, max_history: int = 300):
        self.max_history = max_history
        self.start_time = None
        self.monitoring = False
        self.monitor_thread = None
        
        # 性能数据历史
        self.timestamps = []
        self.memory_usage = []
        self.cpu_usage = []
        self.completed_tasks = []
        self.processing_speed = []  # 任务/秒
        
        # 实时统计
        self.stats = {
            'total_tasks': 0,
            'completed_tasks': 0,
            'start_time': None,
            'current_memory_mb': 0,
            'peak_memory_mb': 0,
            'average_cpu': 0,
            'estimated_remaining_time': None,
            'current_speed': 0,  # 任务/秒
            'average_speed': 0
        }
        
        # 性能警告阈值
        self.thresholds = {
            'memory_warning_mb': 6144,  # 6GB
            'memory_critical_mb': 8192,  # 8GB
            'cpu_warning_percent': 90,
            'speed_degradation_threshold': 0.3  # 速度下降30%触发警告
        }
        
    def start_monitoring(self, total_tasks: int):
        """开始监控"""
        self.stats['total_tasks'] = total_tasks
        self.stats['start_time'] = datetime.now()
        self.start_time = time.time()
        self.monitoring = True
        
        # 启动监控线程
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        
        logger.info(f"开始性能监控，总任务数: {total_tasks}")
        
    def stop_monitoring(self):
        """停止监控"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1)
        
        logger.info("性能监控已停止")
        
    def update_progress(self, completed_tasks: int):
        """更新进度"""
        self.stats['completed_tasks'] = completed_tasks
        
    def _monitor_loop(self):
        """监控循环"""
        last_completed = 0
        speed_history = []
        
        while self.monitoring:
            try:
                current_time = time.time()
                timestamp = current_time - self.start_time
                
                # 获取系统指标 - 增强错误处理
                try:
                    memory_mb = psutil.virtual_memory().used / 1024 / 1024
                except Exception as e:
                    logger.debug(f"内存监控失败，使用默认值: {e}")
                    memory_mb = 0
                
                try:
                    cpu_percent = psutil.cpu_percent(interval=0.1)  # 减少interval避免阻塞
                except Exception as e:
                    logger.debug(f"CPU监控失败，使用默认值: {e}")
                    cpu_percent = 0
                
                # 计算处理速度
                current_completed = self.stats.get('completed_tasks', 0)
                speed = (current_completed - last_completed) if timestamp > 1 else 0
                last_completed = current_completed
                
                # 更新历史数据
                self.timestamps.append(timestamp)
                self.memory_usage.append(memory_mb)
                self.cpu_usage.append(cpu_percent)
                self.completed_tasks.append(current_completed)
                self.processing_speed.append(speed)
                
                # 保持历史数据在限制范围内
                if len(self.timestamps) > self.max_history:
                    self.timestamps.pop(0)
                    self.memory_usage.pop(0)
                    self.cpu_usage.pop(0)
                    self.completed_tasks.pop(0)
                    self.processing_speed.pop(0)
                
                # 更新统计信息 - 增强字段安全性
                self.stats['current_memory_mb'] = memory_mb
                self.stats['peak_memory_mb'] = max(self.stats.get('peak_memory_mb', 0), memory_mb)
                self.stats['average_cpu'] = sum(self.cpu_usage) / len(self.cpu_usage) if self.cpu_usage else 0
                self.stats['current_speed'] = speed
                
                # 计算平均速度和预估剩余时间
                if timestamp > 10:  # 至少运行10秒后才计算
                    avg_speed = current_completed / timestamp * 60  # 任务/分钟
                    self.stats['average_speed'] = avg_speed
                    
                    remaining_tasks = self.stats.get('total_tasks', 0) - current_completed
                    if avg_speed > 0:
                        remaining_minutes = remaining_tasks / avg_speed
                        self.stats['estimated_remaining_time'] = timedelta(minutes=remaining_minutes)
                
                # 速度退化检测 - 增强安全性
                speed_history.append(speed)
                if len(speed_history) > 60:  # 保持1分钟的历史
                    speed_history.pop(0)
                    
                    if len(speed_history) >= 30:
                        recent_avg = sum(speed_history[-15:]) / 15
                        early_avg = sum(speed_history[:15]) / 15
                        
                        degradation_threshold = self.thresholds.get('speed_degradation_threshold', 0.3)
                        if early_avg > 0 and recent_avg / early_avg < (1 - degradation_threshold):
                            self._trigger_warning('speed_degradation', {
                                'early_speed': early_avg,
                                'recent_speed': recent_avg,
                                'degradation': (1 - recent_avg / early_avg) * 100
                            })
                
                # 内存和CPU警告检测 - 增强字段安全性
                memory_critical_mb = self.thresholds.get('memory_critical_mb', 8192)
                memory_warning_mb = self.thresholds.get('memory_warning_mb', 6144)
                cpu_warning_percent = self.thresholds.get('cpu_warning_percent', 90)
                
                if memory_mb > memory_critical_mb:
                    self._trigger_warning('memory_critical', {'memory_mb': memory_mb})
                elif memory_mb > memory_warning_mb:
                    self._trigger_warning('memory_warning', {'memory_mb': memory_mb})
                
                if cpu_percent > cpu_warning_percent:
                    self._trigger_warning('cpu_high', {'cpu_percent': cpu_percent})
                
            except Exception as e:
                logger.error(f"监控循环出错: {e}")
                # 在错误情况下继续监控，避免监控线程崩溃
                try:
                    # 确保基本数据结构完整性
                    if not hasattr(self, 'stats') or not isinstance(self.stats, dict):
                        self.stats = {}
                    
                    # 设置默认统计值
                    self.stats.setdefault('completed_tasks', 0)
                    self.stats.setdefault('current_memory_mb', 0)
                    self.stats.setdefault('peak_memory_mb', 0)
                    self.stats.setdefault('average_cpu', 0)
                    self.stats.setdefault('current_speed', 0)
                except Exception as recovery_error:
                    logger.error(f"监控循环恢复失败: {recovery_error}")
                
            time.sleep(1)  # 每秒监控一次
    
    def _trigger_warning(self, warning_type: str, data: Dict):
        """触发性能警告"""
        try:
            warnings = {
                'memory_warning': f"内存使用量较高: {data.get('memory_mb', 0):.0f}MB",
                'memory_critical': f"内存使用量危险: {data.get('memory_mb', 0):.0f}MB，建议立即清理",
                'cpu_high': f"CPU使用率过高: {data.get('cpu_percent', 0):.1f}%",
                'speed_degradation': f"处理速度下降 {data.get('degradation', 0):.1f}%，从 {data.get('early_speed', 0):.1f} 降至 {data.get('recent_speed', 0):.1f} 任务/秒"
            }
            
            if warning_type in warnings:
                logger.warning(f"性能警告: {warnings[warning_type]}")
        except Exception as e:
            logger.error(f"触发性能警告时出错: {e}, warning_type={warning_type}, data={data}")
            # 降级处理：输出基本警告信息
            logger.warning(f"性能警告 ({warning_type}): 详细信息获取失败")
    
    def get_performance_summary(self) -> Dict:
        """获取性能摘要"""
        if not self.stats.get('start_time'):
            return {
                'avg_processing_speed': 0,
                'total_duration': 0,
                'max_memory_mb': 0,
                'avg_cpu_usage': 0,
                'completion_rate': 0
            }
        
        elapsed = datetime.now() - self.stats['start_time']
        elapsed_seconds = elapsed.total_seconds()
        completion_rate = (self.stats['completed_tasks'] / self.stats['total_tasks'] * 100) if self.stats['total_tasks'] > 0 else 0
        
        # 计算平均处理速度 (任务/秒)
        avg_processing_speed = (self.stats['completed_tasks'] / elapsed_seconds) if elapsed_seconds > 0 else 0
        
        summary = {
            # 英文字段名 (用于程序访问)
            'avg_processing_speed': avg_processing_speed,
            'total_duration': elapsed_seconds,
            'max_memory_mb': self.stats.get('peak_memory_mb', 0),
            'avg_cpu_usage': self.stats.get('average_cpu', 0),
            'completion_rate': completion_rate,
            'current_memory_mb': self.stats.get('current_memory_mb', 0),
            'current_speed': self.stats.get('current_speed', 0),
            'completed_tasks': self.stats.get('completed_tasks', 0),
            'total_tasks': self.stats.get('total_tasks', 0),
            
            # 中文字段名 (用于显示)
            '运行时间': str(elapsed).split('.')[0],
            '完成进度': f"{completion_rate:.1f}% ({self.stats['completed_tasks']}/{self.stats['total_tasks']})",
            '当前内存': f"{self.stats.get('current_memory_mb', 0):.0f}MB",
            '峰值内存': f"{self.stats.get('peak_memory_mb', 0):.0f}MB",
            '平均CPU': f"{self.stats.get('average_cpu', 0):.1f}%",
            '当前速度': f"{self.stats.get('current_speed', 0):.1f} 任务/秒",
            '平均速度': f"{avg_processing_speed * 60:.1f} 任务/分钟",
            '预估剩余时间': str(self.stats.get('estimated_remaining_time', "计算中...")).split('.')[0] if self.stats.get('estimated_remaining_time') else "计算中...",
        }
        
        return summary
    
    def print_status(self):
        """打印当前状态"""
        summary = self.get_performance_summary()
        print("\n" + "="*50)
        print("实时性能监控")
        print("="*50)
        for key, value in summary.items():
            print(f"{key:12}: {value}")
        print("="*50)
    
    def save_performance_report(self, filename: str = None):
        """保存性能报告"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"performance_report_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("大规模回测性能报告\n")
            f.write("="*50 + "\n\n")
            
            summary = self.get_performance_summary()
            for key, value in summary.items():
                f.write(f"{key}: {value}\n")
            
            f.write("\n详细性能数据:\n")
            f.write("-"*30 + "\n")
            
            if self.timestamps:
                f.write("时间(秒), 内存(MB), CPU(%), 已完成任务, 处理速度(任务/秒)\n")
                for i in range(len(self.timestamps)):
                    f.write(f"{self.timestamps[i]:.1f}, {self.memory_usage[i]:.0f}, "
                           f"{self.cpu_usage[i]:.1f}, {self.completed_tasks[i]}, "
                           f"{self.processing_speed[i]:.1f}\n")
        
        logger.info(f"性能报告已保存到: {filename}")
        return filename
    
    def plot_performance_chart(self, save_path: str = None):
        """绘制性能图表"""
        if not self.timestamps:
            print("没有足够的数据绘制图表")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 内存使用图
        ax1.plot(self.timestamps, self.memory_usage, 'b-', linewidth=2)
        ax1.set_title('内存使用量')
        ax1.set_xlabel('时间 (秒)')
        ax1.set_ylabel('内存 (MB)')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=self.thresholds.get('memory_warning_mb', 6144), color='orange', linestyle='--', alpha=0.7, label='警告线')
        ax1.axhline(y=self.thresholds.get('memory_critical_mb', 8192), color='red', linestyle='--', alpha=0.7, label='危险线')
        ax1.legend()
        
        # CPU使用图
        ax2.plot(self.timestamps, self.cpu_usage, 'r-', linewidth=2)
        ax2.set_title('CPU使用率')
        ax2.set_xlabel('时间 (秒)')
        ax2.set_ylabel('CPU (%)')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=self.thresholds.get('cpu_warning_percent', 90), color='red', linestyle='--', alpha=0.7, label='警告线')
        ax2.legend()
        
        # 任务完成进度
        ax3.plot(self.timestamps, self.completed_tasks, 'g-', linewidth=2)
        ax3.set_title('任务完成进度')
        ax3.set_xlabel('时间 (秒)')
        ax3.set_ylabel('已完成任务数')
        ax3.grid(True, alpha=0.3)
        
        # 处理速度
        ax4.plot(self.timestamps, self.processing_speed, 'm-', linewidth=2)
        ax4.set_title('处理速度')
        ax4.set_xlabel('时间 (秒)')
        ax4.set_ylabel('任务/秒')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"性能图表已保存到: {save_path}")
        else:
            plt.show()
        
        return fig


class PerformanceDiagnostics:
    """性能诊断工具"""
    
    @staticmethod
    def diagnose_slow_performance(monitor: RealTimePerformanceMonitor) -> List[str]:
        """诊断性能慢的原因"""
        issues = []
        stats = monitor.stats
        
        # 内存问题
        if stats['current_memory_mb'] > 6144:
            issues.append(f"内存使用量过高 ({stats['current_memory_mb']:.0f}MB)，建议降低batch_size或max_chart_curves")
        
        # CPU问题
        if stats['average_cpu'] > 85:
            issues.append(f"CPU使用率过高 ({stats['average_cpu']:.1f}%)，建议减少工作进程数")
        
        # 速度下降问题
        if len(monitor.processing_speed) > 60:
            recent_speed = sum(monitor.processing_speed[-30:]) / 30
            early_speed = sum(monitor.processing_speed[:30]) / 30
            if early_speed > 0 and recent_speed / early_speed < 0.7:
                issues.append(f"处理速度显著下降，从 {early_speed:.1f} 降至 {recent_speed:.1f} 任务/秒")
        
        # 系统资源问题
        system_memory = psutil.virtual_memory()
        if system_memory.percent > 90:
            issues.append(f"系统内存不足 ({system_memory.percent:.1f}% 已使用)")
        
        cpu_count = psutil.cpu_count()
        if cpu_count and stats['average_cpu'] / cpu_count > 90:
            issues.append("CPU核心数可能不足，考虑减少并行度")
        
        return issues
    
    @staticmethod
    def suggest_optimizations(monitor: RealTimePerformanceMonitor) -> List[str]:
        """建议优化措施"""
        suggestions = []
        stats = monitor.stats
        
        # 内存优化建议
        if stats['peak_memory_mb'] > 8192:
            suggestions.append("降低 max_memory_mb 设置到 6144MB")
            suggestions.append("减少 max_chart_curves 到 30")
            suggestions.append("启用更频繁的垃圾回收")
        
        # 进程数优化
        cpu_count = psutil.cpu_count()
        if cpu_count and stats['average_cpu'] > 90:
            suggested_workers = max(2, cpu_count - 2)
            suggestions.append(f"减少工作进程数到 {suggested_workers}")
        
        # UI更新频率优化
        if stats['current_speed'] < 1:
            suggestions.append("增加 ui_update_interval 到 3-5秒")
            suggestions.append("减少 QApplication.processEvents() 调用频率")
        
        # 批处理优化
        if stats['total_tasks'] > 1000:
            suggestions.append("启用分批处理模式，每批处理500只股票")
            suggestions.append("使用中间结果保存机制")
        
        return suggestions


# 使用示例
def create_performance_monitor_for_backtest():
    """为回测创建性能监控器"""
    monitor = RealTimePerformanceMonitor()
    
    # 自定义警告阈值
    monitor.thresholds.update({
        'memory_warning_mb': 6144,   # 6GB 警告
        'memory_critical_mb': 8192,  # 8GB 危险
        'cpu_warning_percent': 85,   # 85% CPU警告
        'speed_degradation_threshold': 0.3  # 速度下降30%警告
    })
    
    return monitor


# 集成到主程序的示例
def integrate_performance_monitoring(backtest_function):
    """装饰器：为回测函数集成性能监控"""
    def wrapper(*args, **kwargs):
        monitor = create_performance_monitor_for_backtest()
        
        try:
            # 从参数中获取股票数量
            total_stocks = len(kwargs.get('selected_stocks', []))
            monitor.start_monitoring(total_stocks)
            
            # 执行回测
            result = backtest_function(*args, **kwargs)
            
            # 保存性能报告
            monitor.save_performance_report()
            
            return result
            
        except Exception as e:
            logger.error(f"回测执行出错: {e}")
            raise
        finally:
            monitor.stop_monitoring()
            
            # 诊断性能问题
            issues = PerformanceDiagnostics.diagnose_slow_performance(monitor)
            suggestions = PerformanceDiagnostics.suggest_optimizations(monitor)
            
            if issues:
                print("\n发现的性能问题:")
                for i, issue in enumerate(issues, 1):
                    print(f"{i}. {issue}")
            
            if suggestions:
                print("\n优化建议:")
                for i, suggestion in enumerate(suggestions, 1):
                    print(f"{i}. {suggestion}")
    
    return wrapper 