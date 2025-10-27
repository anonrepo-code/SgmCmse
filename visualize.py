#!/usr/bin/env python3
"""
CMSE Multi-Agent System Visualization
云制造服务生态系统可视化工具
"""

import json
import logging
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path
from datetime import datetime
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
import warnings

warnings.filterwarnings('ignore')

# 设置字体配置，支持中文显示
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial Unicode MS', 'WenQuanYi Micro Hei', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 10

# 确保中文字体可用
try:
    import matplotlib.font_manager as fm
    font_list = [f.name for f in fm.fontManager.ttflist]
    chinese_fonts = ['DejaVu Sans', 'SimHei', 'WenQuanYi Micro Hei', 'Microsoft YaHei', 'PingFang SC']
    available_font = None

    for font in chinese_fonts:
        if font in font_list:
            available_font = font
            break

    if available_font:
        plt.rcParams['font.sans-serif'] = [available_font] + plt.rcParams['font.sans-serif']
        print(f"使用字体: {available_font}")
    else:
        print("未找到中文字体，将使用英文标题")
except Exception as e:
    print(f"字体设置警告: {e}")


class CMSEVisualizer:
    """
    CMSE可视化器 - 专门针对云制造服务生态系统的可视化
    """

    def __init__(self, data_file=None, output_base_dir="figures"):
        """
        初始化可视化器

        Args:
            data_file: JSON结果文件路径，如果为None则自动查找最新文件
            output_base_dir: 输出目录
        """
        self.output_base_dir = Path(output_base_dir)

        # 设置日志
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)

        # 自动查找最新的结果文件
        if data_file is None:
            data_file = self.find_latest_result_file()

        self.data_file = data_file

        # 创建输出目录结构
        self.create_directory_structure()

        # 加载数据
        self.data = self.load_data()

        # 配色方案 - CMSE特定配色
        self.colors = {
            'retailer': '#3498db',      # 蓝色 - 销售商
            'manufacturer': '#e74c3c',  # 红色 - 制造商
            'supplier': '#2ecc71',      # 绿色 - 供应商
            'platform': '#f39c12',      # 橙色 - 平台
            'order_pending': '#95a5a6',     # 灰色 - 待处理订单
            'order_completed': '#27ae60',   # 深绿 - 完成订单
            'cooperation': '#9b59b6',       # 紫色 - 协作
            'background': '#f8f9fa',
            'text': '#2D3748'
        }

    def find_latest_result_file(self):
        """自动查找最新的结果文件"""
        results_dir = Path("results/multi_agent")
        if not results_dir.exists():
            self.logger.warning("results/multi_agent目录不存在，尝试其他位置")
            results_dir = Path("results")

        if results_dir.exists():
            json_files = list(results_dir.glob("*.json"))
            if json_files:
                latest_file = max(json_files, key=lambda p: p.stat().st_mtime)
                self.logger.info(f"自动选择最新结果文件: {latest_file}")
                return str(latest_file)

        self.logger.error("未找到结果文件")
        return None

    def create_directory_structure(self):
        """创建输出目录结构"""
        directories = [
            'enterprise_evolution',    # 企业演化
            'order_analysis',          # 订单分析
            'cooperation_network',     # 协作网络
            'multi_agent',             # Multi-Agent优化
            'comprehensive',           # 综合分析
            'network_dynamics'         # 网络动态演化
        ]

        for dir_name in directories:
            dir_path = self.output_base_dir / dir_name
            dir_path.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"创建了输出目录结构: {self.output_base_dir}")

    def load_data(self):
        """加载数据"""
        if self.data_file is None:
            self.logger.error("没有指定数据文件")
            return None

        try:
            self.logger.info(f"加载数据文件: {self.data_file}")
            with open(self.data_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.logger.info("数据加载成功")
            return data
        except Exception as e:
            self.logger.error(f"数据加载失败: {str(e)}")
            return None

    def generate_enterprise_evolution_plots(self):
        """生成企业演化分析图"""
        if not self.data:
            return []

        generated_plots = []

        try:
            self.logger.info("生成企业演化分析图...")

            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('CMSE Enterprise Evolution Analysis', fontsize=16, fontweight='bold')

            # 提取每次迭代的指标
            iterations_data = []
            for iteration in self.data.get('iterations', []):
                metrics = iteration.get('simulation_result', {}).get('metrics', {})
                iterations_data.append({
                    'iteration': iteration.get('iteration', 0),
                    'survival_rate': metrics.get('survival_rate', 0),
                    'final_count': metrics.get('final_enterprise_count', 0),
                    'cooperation_count': metrics.get('cooperation_count', 0),
                    'order_completion_rate': metrics.get('order_completion_rate', 0)
                })

            # 1. 企业存活率演化
            self.plot_survival_rate_evolution(axes[0, 0], iterations_data)

            # 2. 企业数量变化
            self.plot_enterprise_count_evolution(axes[0, 1], iterations_data)

            # 3. 协作次数演化
            self.plot_cooperation_evolution(axes[1, 0], iterations_data)

            # 4. 订单完成率演化
            self.plot_order_completion_evolution(axes[1, 1], iterations_data)

            plt.tight_layout()
            output_path = self.output_base_dir / "enterprise_evolution" / "enterprise_evolution.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            generated_plots.append(("企业演化分析", str(output_path)))

        except Exception as e:
            self.logger.error(f"生成企业演化图时出错: {str(e)}")

        return generated_plots

    def generate_multi_agent_optimization_plots(self):
        """生成Multi-Agent优化分析图"""
        if not self.data:
            return []

        generated_plots = []

        try:
            self.logger.info("生成Multi-Agent优化分析图...")

            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('CMSE Multi-Agent Optimization Analysis', fontsize=16, fontweight='bold')

            # 提取优化数据
            iterations_data = []
            for iteration in self.data.get('iterations', []):
                feedback = iteration.get('feedback', {})
                iterations_data.append({
                    'iteration': iteration.get('iteration', 0),
                    'overall_score': feedback.get('overall_score', 0),
                    'sensitivity': feedback.get('sensitivity', 0),
                    'robustness': feedback.get('robustness', 0),
                    'sensitivity_detail': feedback.get('sensitivity_detail', {})
                })

            # 1. 综合得分演化
            self.plot_score_evolution(axes[0, 0], iterations_data)

            # 2. 敏感度和鲁棒性演化
            self.plot_sensitivity_robustness(axes[0, 1], iterations_data)

            # 3. 参数敏感度分析
            self.plot_parameter_sensitivity(axes[1, 0], iterations_data)

            # 4. 策略学习曲线
            self.plot_policy_learning_curve(axes[1, 1], iterations_data)

            plt.tight_layout()
            output_path = self.output_base_dir / "multi_agent" / "optimization_analysis.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            generated_plots.append(("Multi-Agent优化分析", str(output_path)))

        except Exception as e:
            self.logger.error(f"生成Multi-Agent优化图时出错: {str(e)}")

        return generated_plots

    def generate_order_analysis_plots(self):
        """生成订单分析图"""
        if not self.data:
            return []

        generated_plots = []

        try:
            self.logger.info("生成订单分析图...")

            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('CMSE Order Processing Analysis', fontsize=16, fontweight='bold')

            # 提取订单数据
            iterations_data = []
            for iteration in self.data.get('iterations', []):
                metrics = iteration.get('simulation_result', {}).get('metrics', {})
                iterations_data.append({
                    'iteration': iteration.get('iteration', 0),
                    'total_orders': metrics.get('total_orders', 0),
                    'completed_orders': metrics.get('completed_orders', 0),
                    'order_completion_rate': metrics.get('order_completion_rate', 0)
                })

            # 1. 订单总量和完成量对比
            self.plot_order_volume_comparison(axes[0, 0], iterations_data)

            # 2. 订单完成率趋势
            self.plot_order_completion_trend(axes[0, 1], iterations_data)

            # 3. 订单处理效率分析
            self.plot_order_efficiency(axes[1, 0], iterations_data)

            # 4. 订单完成率分布
            self.plot_completion_rate_distribution(axes[1, 1], iterations_data)

            plt.tight_layout()
            output_path = self.output_base_dir / "order_analysis" / "order_analysis.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            generated_plots.append(("订单分析", str(output_path)))

        except Exception as e:
            self.logger.error(f"生成订单分析图时出错: {str(e)}")

        return generated_plots

    def generate_cooperation_network_plots(self):
        """生成协作网络图"""
        if not self.data:
            return []

        generated_plots = []

        try:
            self.logger.info("生成协作网络图...")

            # 为每次迭代生成一个协作网络图
            for iteration in self.data.get('iterations', []):
                iter_num = iteration.get('iteration', 0)

                fig, ax = plt.subplots(1, 1, figsize=(12, 12))
                fig.suptitle(f'CMSE Cooperation Network - Iteration {iter_num}',
                           fontsize=16, fontweight='bold')

                # 构建网络图
                self.plot_cooperation_network(ax, iteration)

                plt.tight_layout()
                output_path = self.output_base_dir / "cooperation_network" / f"network_iter_{iter_num}.png"
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
                plt.close()

                generated_plots.append((f"协作网络_迭代{iter_num}", str(output_path)))

        except Exception as e:
            self.logger.error(f"生成协作网络图时出错: {str(e)}")

        return generated_plots

    def generate_comprehensive_dashboard(self):
        """生成综合仪表板"""
        if not self.data:
            return []

        generated_plots = []

        try:
            self.logger.info("生成综合仪表板...")

            fig = plt.figure(figsize=(20, 12))
            gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

            # 创建子图
            ax1 = fig.add_subplot(gs[0, :2])  # 上部大图
            ax2 = fig.add_subplot(gs[0, 2])   # 右上
            ax3 = fig.add_subplot(gs[1, 0])   # 中左
            ax4 = fig.add_subplot(gs[1, 1])   # 中中
            ax5 = fig.add_subplot(gs[1, 2])   # 中右
            ax6 = fig.add_subplot(gs[2, :])   # 下部大图

            fig.suptitle('CMSE Multi-Agent System - Comprehensive Dashboard',
                        fontsize=18, fontweight='bold')

            # 提取数据
            iterations_data = []
            for iteration in self.data.get('iterations', []):
                metrics = iteration.get('simulation_result', {}).get('metrics', {})
                feedback = iteration.get('feedback', {})
                iterations_data.append({
                    'iteration': iteration.get('iteration', 0),
                    'metrics': metrics,
                    'feedback': feedback
                })

            # 1. 优化得分演化（大图）
            self.plot_score_evolution(ax1, iterations_data)

            # 2. 最终状态饼图
            self.plot_final_state_pie(ax2, iterations_data[-1] if iterations_data else None)

            # 3. 企业存活率
            self.plot_survival_rate_evolution(ax3, iterations_data)

            # 4. 协作次数
            self.plot_cooperation_evolution(ax4, iterations_data)

            # 5. 订单完成率
            self.plot_order_completion_evolution(ax5, iterations_data)

            # 6. 参数敏感度雷达图（大图）
            self.plot_parameter_sensitivity_radar(ax6, iterations_data)

            plt.tight_layout()
            output_path = self.output_base_dir / "comprehensive" / "dashboard.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            generated_plots.append(("综合仪表板", str(output_path)))

        except Exception as e:
            self.logger.error(f"生成综合仪表板时出错: {str(e)}")

        return generated_plots

    # ============ 绘图辅助方法 ============

    def plot_survival_rate_evolution(self, ax, iterations_data):
        """绘制企业存活率演化"""
        iterations = [d['iteration'] for d in iterations_data]
        survival_rates = [d.get('survival_rate', 0) * 100 for d in iterations_data]

        ax.plot(iterations, survival_rates, marker='o', linewidth=2,
               markersize=8, color=self.colors['manufacturer'])
        ax.fill_between(iterations, survival_rates, alpha=0.3, color=self.colors['manufacturer'])
        ax.set_title('Enterprise Survival Rate Evolution', fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Survival Rate (%)')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 105)

    def plot_enterprise_count_evolution(self, ax, iterations_data):
        """绘制企业数量演化"""
        iterations = [d['iteration'] for d in iterations_data]
        counts = [d.get('final_count', 0) for d in iterations_data]

        ax.bar(iterations, counts, alpha=0.7, color=self.colors['retailer'])
        ax.set_title('Enterprise Count Evolution', fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Enterprise Count')
        ax.grid(True, alpha=0.3, axis='y')

        # 添加数值标签
        for i, count in zip(iterations, counts):
            ax.text(i, count + 1, str(count), ha='center', va='bottom')

    def plot_cooperation_evolution(self, ax, iterations_data):
        """绘制协作次数演化"""
        iterations = [d['iteration'] for d in iterations_data]
        coop_counts = [d.get('cooperation_count', 0) for d in iterations_data]

        ax.plot(iterations, coop_counts, marker='s', linewidth=2,
               markersize=8, color=self.colors['cooperation'])
        ax.set_title('Cooperation Count Evolution', fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Cooperation Count')
        ax.grid(True, alpha=0.3)

    def plot_order_completion_evolution(self, ax, iterations_data):
        """绘制订单完成率演化"""
        iterations = [d['iteration'] for d in iterations_data]
        completion_rates = [d.get('order_completion_rate', 0) * 100 for d in iterations_data]

        ax.plot(iterations, completion_rates, marker='d', linewidth=2,
               markersize=8, color=self.colors['order_completed'])
        ax.set_title('Order Completion Rate Evolution', fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Completion Rate (%)')
        ax.grid(True, alpha=0.3)

    def plot_score_evolution(self, ax, iterations_data):
        """绘制综合得分演化"""
        iterations = [d['iteration'] for d in iterations_data]
        scores = [d.get('feedback', {}).get('overall_score', 0) for d in iterations_data]

        ax.plot(iterations, scores, marker='o', linewidth=3,
               markersize=10, color='#e74c3c', label='Overall Score')
        ax.fill_between(iterations, scores, alpha=0.2, color='#e74c3c')
        ax.set_title('Optimization Score Evolution', fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Score')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim(0, 1)

    def plot_sensitivity_robustness(self, ax, iterations_data):
        """绘制敏感度和鲁棒性演化"""
        iterations = [d['iteration'] for d in iterations_data]
        sensitivity = [d.get('feedback', {}).get('sensitivity', 0) for d in iterations_data]
        robustness = [d.get('feedback', {}).get('robustness', 0) for d in iterations_data]

        ax.plot(iterations, sensitivity, marker='o', linewidth=2,
               markersize=8, label='Sensitivity', color='#3498db')
        ax.plot(iterations, robustness, marker='s', linewidth=2,
               markersize=8, label='Robustness', color='#2ecc71')
        ax.set_title('Sensitivity & Robustness Evolution', fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
        ax.legend()

    def plot_parameter_sensitivity(self, ax, iterations_data):
        """绘制参数敏感度分析"""
        # 获取最后一次迭代的敏感度详情
        if not iterations_data:
            return

        last_iter = iterations_data[-1]
        sensitivity_detail = last_iter.get('feedback', {}).get('sensitivity_detail', {})

        if not sensitivity_detail:
            ax.text(0.5, 0.5, 'No sensitivity data', ha='center', va='center',
                   transform=ax.transAxes)
            return

        params = list(sensitivity_detail.keys())
        values = list(sensitivity_detail.values())

        colors_list = ['#3498db', '#e74c3c', '#2ecc71']
        bars = ax.barh(params, values, color=colors_list[:len(params)])
        ax.set_title('Parameter Sensitivity Analysis', fontsize=12, fontweight='bold')
        ax.set_xlabel('Sensitivity')
        ax.set_xlim(0, 1)

        # 添加数值标签
        for bar, val in zip(bars, values):
            ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                   f'{val:.3f}', ha='left', va='center')

    def plot_policy_learning_curve(self, ax, iterations_data):
        """绘制策略学习曲线"""
        iterations = [d['iteration'] for d in iterations_data]
        scores = [d.get('feedback', {}).get('overall_score', 0) for d in iterations_data]

        # 计算移动平均
        window = 2
        if len(scores) >= window:
            moving_avg = [np.mean(scores[max(0, i-window+1):i+1]) for i in range(len(scores))]
            ax.plot(iterations, scores, 'o-', alpha=0.5, label='Actual Score', color='#95a5a6')
            ax.plot(iterations, moving_avg, 's-', linewidth=2, label='Moving Average', color='#e74c3c')
        else:
            ax.plot(iterations, scores, 'o-', color='#e74c3c')

        ax.set_title('Policy Learning Curve', fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Score')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim(0, 1)

    def plot_order_volume_comparison(self, ax, iterations_data):
        """绘制订单总量和完成量对比"""
        iterations = [d['iteration'] for d in iterations_data]
        total_orders = [d.get('total_orders', 0) for d in iterations_data]
        completed_orders = [d.get('completed_orders', 0) for d in iterations_data]

        x = np.arange(len(iterations))
        width = 0.35

        ax.bar(x - width/2, total_orders, width, label='Total Orders',
              alpha=0.7, color=self.colors['order_pending'])
        ax.bar(x + width/2, completed_orders, width, label='Completed Orders',
              alpha=0.7, color=self.colors['order_completed'])

        ax.set_title('Order Volume Comparison', fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Order Count')
        ax.set_xticks(x)
        ax.set_xticklabels(iterations)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    def plot_order_completion_trend(self, ax, iterations_data):
        """绘制订单完成率趋势"""
        iterations = [d['iteration'] for d in iterations_data]
        completion_rates = [d.get('order_completion_rate', 0) * 100 for d in iterations_data]

        ax.plot(iterations, completion_rates, marker='o', linewidth=2,
               markersize=8, color=self.colors['order_completed'])
        ax.fill_between(iterations, completion_rates, alpha=0.3,
                       color=self.colors['order_completed'])
        ax.set_title('Order Completion Rate Trend', fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Completion Rate (%)')
        ax.grid(True, alpha=0.3)

    def plot_order_efficiency(self, ax, iterations_data):
        """绘制订单处理效率"""
        iterations = [d['iteration'] for d in iterations_data]
        total_orders = [d.get('total_orders', 0) for d in iterations_data]
        completed_orders = [d.get('completed_orders', 0) for d in iterations_data]

        # 计算每个迭代的处理效率（完成订单数/总订单数）
        efficiency = [c / t * 100 if t > 0 else 0 for c, t in zip(completed_orders, total_orders)]

        ax.bar(iterations, efficiency, alpha=0.7, color=self.colors['manufacturer'])
        ax.set_title('Order Processing Efficiency', fontsize=12, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Efficiency (%)')
        ax.grid(True, alpha=0.3, axis='y')

        # 添加数值标签
        for i, eff in zip(iterations, efficiency):
            ax.text(i, eff + 0.05, f'{eff:.2f}%', ha='center', va='bottom')

    def plot_completion_rate_distribution(self, ax, iterations_data):
        """绘制完成率分布"""
        completion_rates = [d.get('order_completion_rate', 0) * 100 for d in iterations_data]

        if len(completion_rates) > 1:
            ax.hist(completion_rates, bins=min(10, len(completion_rates)),
                   alpha=0.7, color=self.colors['order_completed'], edgecolor='black')
            ax.set_title('Completion Rate Distribution', fontsize=12, fontweight='bold')
            ax.set_xlabel('Completion Rate (%)')
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3, axis='y')
        else:
            ax.text(0.5, 0.5, 'Insufficient data for distribution',
                   ha='center', va='center', transform=ax.transAxes)

    def plot_cooperation_network(self, ax, iteration_data):
        """绘制协作网络"""
        # 尝试从network_sequence获取真实网络数据
        network_seq = iteration_data.get('simulation_result', {}).get('network_sequence', {})

        if not network_seq or 'snapshots' not in network_seq:
            ax.text(0.5, 0.5, 'No network data available', ha='center', va='center',
                   transform=ax.transAxes)
            return

        # 使用最后一个时间快照（最终状态）
        snapshots = network_seq['snapshots']
        if not snapshots:
            ax.text(0.5, 0.5, 'No network snapshots', ha='center', va='center',
                   transform=ax.transAxes)
            return

        # 获取最后一个快照
        last_snapshot_key = sorted(snapshots.keys(), key=lambda x: int(x.split('_')[1]))[-1]
        snapshot = snapshots[last_snapshot_key]

        nodes = snapshot.get('nodes', [])
        edges = snapshot.get('edges', [])

        if len(nodes) == 0:
            ax.text(0.5, 0.5, 'No nodes in network', ha='center', va='center',
                   transform=ax.transAxes)
            return

        # 创建NetworkX图
        G = nx.Graph()

        # 添加节点（只添加企业节点，排除工厂和订单节点）
        node_types = {}
        node_attributes = {}
        for node in nodes:
            node_id = node['id']
            node_type = node['type']

            if node_type in ['Retailer', 'Manufacturer']:
                G.add_node(node_id)
                node_types[node_id] = node_type
                node_attributes[node_id] = node.get('attributes', {})

        # 添加边并统计权重
        edge_weights = {}
        for edge in edges:
            source = edge['source']
            target = edge['target']
            relation = edge['relation']

            if relation in ['COOPERATES', 'COLLABORATES_WITH', 'SUPPLIES_TO', 'OWNS']:
                if source in G.nodes() and target in G.nodes():
                    edge_key = tuple(sorted([source, target]))
                    edge_weights[edge_key] = edge_weights.get(edge_key, 0) + 1

                    if G.has_edge(source, target):
                        G[source][target]['weight'] = edge_weights[edge_key]
                    else:
                        G.add_edge(source, target, weight=edge_weights[edge_key])

        if len(G.nodes()) == 0:
            ax.text(0.5, 0.5, 'No enterprise nodes to display', ha='center', va='center',
                   transform=ax.transAxes)
            return

        # 移除孤立节点（度为0的节点）以使图更清晰
        isolated_nodes = list(nx.isolates(G))
        G.remove_nodes_from(isolated_nodes)

        if len(G.nodes()) == 0:
            ax.text(0.5, 0.5, 'No connected nodes to display', ha='center', va='center',
                   transform=ax.transAxes)
            return

        # 使用优化的布局算法
        node_count = len(G.nodes())

        if node_count <= 10:
            import math
            grid_size = math.ceil(math.sqrt(node_count))
            pos = {}
            nodes_list = list(G.nodes())

            for i, node in enumerate(nodes_list):
                row = i // grid_size
                col = i % grid_size
                x = col - grid_size/2
                y = row - grid_size/2
                x += np.random.normal(0, 0.4)
                y += np.random.normal(0, 0.4)
                pos[node] = (x, y)

        elif node_count <= 100:
            try:
                pos = nx.fruchterman_reingold_layout(G, k=3.0/np.sqrt(node_count),
                                                   iterations=100, threshold=1e-6, seed=42)
            except:
                try:
                    pos = nx.kamada_kawai_layout(G, scale=2.0)
                except:
                    pos = nx.spring_layout(G, k=4.0/np.sqrt(node_count), iterations=150,
                                         weight=None, threshold=1e-6, seed=42)
        else:
            try:
                pos = nx.kamada_kawai_layout(G, scale=2.5)
            except:
                try:
                    pos = nx.fruchterman_reingold_layout(G, k=4.0/np.sqrt(node_count),
                                                       iterations=120, seed=42)
                except:
                    pos = nx.spring_layout(G, k=5.0/np.sqrt(node_count), iterations=200,
                                         weight=None, threshold=1e-6, seed=42)

        # 后处理：防止节点重叠
        if len(pos) > 1:
            nodes_list = list(pos.keys())
            min_distance = 0.15

            for i, node1 in enumerate(nodes_list):
                for j, node2 in enumerate(nodes_list[i+1:], i+1):
                    x1, y1 = pos[node1]
                    x2, y2 = pos[node2]
                    distance = np.sqrt((x2-x1)**2 + (y2-y1)**2)

                    if distance < min_distance and distance > 0:
                        angle = np.arctan2(y2-y1, x2-x1)
                        adjust = (min_distance - distance) / 2
                        pos[node1] = (x1 - adjust * np.cos(angle), y1 - adjust * np.sin(angle))
                        pos[node2] = (x2 + adjust * np.cos(angle), y2 + adjust * np.sin(angle))

        # 计算节点度中心性，用于确定核心节点
        centrality = nx.degree_centrality(G)
        centrality_values = sorted(centrality.values(), reverse=True)
        n_nodes = len(centrality_values)
        core_threshold = centrality_values[int(n_nodes * 0.2)] if n_nodes > 5 else max(centrality_values) * 0.8

        # 根据节点类型和资产设置颜色和大小
        node_colors = []
        node_sizes = []
        for node_id in G.nodes():
            node_type = node_types.get(node_id, 'UNKNOWN')

            # 颜色
            if node_type == 'Retailer':
                node_colors.append('#3498db')  # 更鲜艳的蓝色
            elif node_type == 'Manufacturer':
                node_colors.append('#e74c3c')  # 更鲜艳的红色
            else:
                node_colors.append('#95a5a6')

            # 大小（基于资产和中心性）
            attrs = node_attributes.get(node_id, {})
            capital = attrs.get('capital', 100)
            cent = centrality.get(node_id, 0)

            # 核心节点更大
            if cent >= core_threshold:
                base_size = 800
            else:
                base_size = 400

            # 根据资产调整
            node_size = min(max(base_size + capital * 1.5, 200), 1200)
            node_sizes.append(node_size)

        # 绘制节点
        nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                             node_size=node_sizes, alpha=0.85, ax=ax,
                             edgecolors='white', linewidths=2.5)

        # 只显示重要的边（避免过于密集）
        if len(G.edges()) > 0:
            edge_weights_list = [G[u][v].get('weight', 1) for u, v in G.edges()]
            max_weight = max(edge_weights_list)
            min_weight = min(edge_weights_list)

            # 只显示权重较高的边（前50%）或连接核心节点的边
            important_edges = []
            core_nodes = set(n for n, c in centrality.items() if c >= core_threshold)

            for u, v in G.edges():
                weight = G[u][v].get('weight', 1)
                # 显示：1) 高权重边，或 2) 连接核心节点的边
                if weight >= (max_weight + min_weight) / 2 or u in core_nodes or v in core_nodes:
                    important_edges.append((u, v))

            # 绘制边
            for u, v in important_edges:
                weight = G[u][v].get('weight', 1)

                # 宽度
                if max_weight > min_weight:
                    width = 0.5 + 3.0 * (weight - min_weight) / (max_weight - min_weight)
                else:
                    width = 1.5

                # 透明度
                if max_weight > min_weight:
                    alpha = 0.25 + 0.4 * (weight - min_weight) / (max_weight - min_weight)
                else:
                    alpha = 0.5

                # 使用灰色边，更专业
                nx.draw_networkx_edges(G, pos, edgelist=[(u, v)],
                                     alpha=alpha, width=width,
                                     edge_color='#7f8c8d', ax=ax)

        # 绘制标签（只显示核心节点的标签）
        core_nodes_list = [n for n, c in centrality.items() if c >= core_threshold]
        labels = {node_id: node_id[-4:] if len(node_id) > 4 else node_id
                 for node_id in core_nodes_list}
        nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold', ax=ax)

        ax.set_title(f'Enterprise Collaboration Network (Nodes: {len(G.nodes())}, Edges: {len(important_edges)})',
                    fontsize=12, fontweight='bold', pad=15)
        ax.axis('off')

        # 简化图例
        from matplotlib.lines import Line2D

        legend_elements = [
            Patch(facecolor='#3498db', label='Retailer', edgecolor='white', linewidth=2),
            Patch(facecolor='#e74c3c', label='Manufacturer', edgecolor='white', linewidth=2),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
                   markersize=14, label='Core Node', markeredgecolor='white', markeredgewidth=2),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
                   markersize=9, label='Regular Node', markeredgecolor='white', markeredgewidth=2),
            Line2D([0], [0], color='#7f8c8d', linewidth=3, alpha=0.7,
                   label='Strong Collaboration'),
            Line2D([0], [0], color='#7f8c8d', linewidth=1, alpha=0.3,
                   label='Weak Collaboration')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=8,
                 framealpha=0.9, edgecolor='gray')

    def plot_final_state_pie(self, ax, iteration_data):
        """绘制最终状态饼图"""
        if iteration_data is None:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            return

        metrics = iteration_data.get('metrics', {})
        total_orders = metrics.get('total_orders', 0)
        completed_orders = metrics.get('completed_orders', 0)
        pending_orders = total_orders - completed_orders

        sizes = [completed_orders, pending_orders]
        labels = ['Completed', 'Pending']
        colors = [self.colors['order_completed'], self.colors['order_pending']]

        wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors,
                                          autopct='%1.1f%%', startangle=90)
        ax.set_title('Final Order Status', fontsize=12, fontweight='bold')

    def plot_parameter_sensitivity_radar(self, ax, iterations_data):
        """绘制参数敏感度雷达图"""
        if not iterations_data:
            return

        # 收集所有迭代的敏感度数据
        all_params = set()
        for iter_data in iterations_data:
            sensitivity_detail = iter_data.get('feedback', {}).get('sensitivity_detail', {})
            all_params.update(sensitivity_detail.keys())

        if not all_params:
            ax.text(0.5, 0.5, 'No sensitivity data', ha='center', va='center',
                   transform=ax.transAxes)
            return

        categories = list(all_params)
        N = len(categories)

        # 计算角度
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
        angles += angles[:1]

        # 为每个迭代绘制雷达图
        colors_list = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']

        for i, iter_data in enumerate(iterations_data):
            sensitivity_detail = iter_data.get('feedback', {}).get('sensitivity_detail', {})
            values = [sensitivity_detail.get(cat, 0) for cat in categories]
            values += values[:1]

            color = colors_list[i % len(colors_list)]
            ax.plot(angles, values, 'o-', linewidth=2,
                   label=f'Iteration {iter_data["iteration"]}', color=color)
            ax.fill(angles, values, alpha=0.15, color=color)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('Parameter Sensitivity Comparison', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)

    def generate_all_plots(self):
        """生成所有可视化图表"""
        if not self.data:
            self.logger.error("数据未加载，无法生成图表")
            return []

        generated_plots = []

        self.logger.info("开始生成CMSE可视化图表系列...")

        # 1. 企业演化分析
        plots = self.generate_enterprise_evolution_plots()
        generated_plots.extend(plots)

        # 2. Multi-Agent优化分析
        plots = self.generate_multi_agent_optimization_plots()
        generated_plots.extend(plots)

        # 3. 订单分析
        plots = self.generate_order_analysis_plots()
        generated_plots.extend(plots)

        # 4. 协作网络
        plots = self.generate_cooperation_network_plots()
        generated_plots.extend(plots)

        # 5. 综合仪表板
        plots = self.generate_comprehensive_dashboard()
        generated_plots.extend(plots)

        return generated_plots


def main():
    """主函数"""
    import sys

    print("🚀 开始生成CMSE可视化图表")
    print("="*70)

    # 检查是否指定了数据文件
    data_file = None
    if len(sys.argv) > 1:
        data_file = sys.argv[1]
        print(f"📁 使用指定的数据文件: {data_file}")
    else:
        print("📁 未指定数据文件，将自动查找最新文件")

    # 创建可视化器
    visualizer = CMSEVisualizer(data_file=data_file)

    if not visualizer.data:
        print("❌ 数据加载失败，请检查数据文件")
        return

    # 生成所有图表
    generated_plots = visualizer.generate_all_plots()

    # 输出结果
    print(f"\n📊 CMSE可视化图表生成完成")
    print("="*70)

    if generated_plots:
        print("✅ 成功生成的图表:")
        for plot_name, plot_path in generated_plots:
            print(f"   • {plot_name}: {plot_path}")

        print(f"\n🎉 总共生成了 {len(generated_plots)} 个图表!")
        print(f"📁 输出目录: {visualizer.output_base_dir}")

        print(f"\n📂 目录结构说明:")
        print("   • /enterprise_evolution/ - 企业演化分析")
        print("   • /order_analysis/ - 订单处理分析")
        print("   • /cooperation_network/ - 协作网络可视化")
        print("   • /multi_agent/ - Multi-Agent优化分析")
        print("   • /comprehensive/ - 综合仪表板")

        print(f"\n💡 使用说明:")
        print("   • 默认自动查找最新的结果文件")
        print("   • 可指定文件: python visualize.py <data_file.json>")
    else:
        print("❌ 没有成功生成任何图表")


if __name__ == "__main__":
    main()
