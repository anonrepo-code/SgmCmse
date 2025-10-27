"""
CMSE Multi-Agent Collaboration System
完整的Multi-Agent协作系统（5步闭环 + 多轮迭代）
"""
import os
import sys
import argparse
import json
import logging
from typing import Dict, List, Any, Optional
import numpy as np
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 配置日志 - 简洁格式
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',  # 简洁格式，只显示消息
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# 屏蔽httpx和httpcore的日志（减少HTTP请求输出）
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('httpcore').setLevel(logging.WARNING)

from src.tools.io_utils import IOUtils
from src.tools.seed import SeedManager
# PortDataMapper已废弃 - 使用真实企业节点数据代替
# from src.mapper.port_data_mapper import PortDataMapper
from src.utils.config_loader import load_config
from src.utils.api_config_loader import APIConfigLoader

# Multi-Agent System
from src.agents.agent_planner import PlannerAgent
from src.agents.agent_social import SocialAgent
from src.agents.agent_observer import ObserverAgent
from src.agents.agent_environment import EnvironmentAgent
from src.agents.agent_scenario import ScenarioAgent
from src.entity.platform import PlatformAgent
from src.entity.enterprise_factory import EnterpriseFactory
from src.entity.order import OrderStatus, OrderType
from src.entity.base_enterprise import EnterpriseCategory


class MultiAgentCMSE:
    """
    Multi-Agent CMSE协作系统
    实现完整的5步闭环：Planner → Social → Planner(优化) → Observer → Planner(学习)
    """

    def __init__(self, config_dir: str = "configs", enable_llm: bool = True):
        """初始化Multi-Agent系统

        Args:
            config_dir: 配置目录
            enable_llm: 是否启用LLM
        """
        print("\n" + "="*80)
        print(f"{'CMSE Multi-Agent 协作系统':^80}")
        print("="*80 + "\n")

        # 加载配置
        start_time = datetime.now()
        self.agent_config = load_config('agent')
        self.env_config = load_config('environment')
        self.platform_config = load_config('platform')

        # 设置随机种子
        seed = self.env_config.get('seed', 42)
        SeedManager.set_seed(seed)

        # 检查LLM配置
        self.enable_llm = enable_llm and APIConfigLoader.is_available()

        # 初始化Agents
        self.planner = PlannerAgent(self.agent_config, enable_llm=self.enable_llm, env_config=self.env_config)
        self.social = SocialAgent(self.agent_config)
        self.observer = ObserverAgent(self.agent_config)
        self.scenario = ScenarioAgent(self.agent_config)

        # 环境和平台（每次仿真重新创建）
        self.env_agent = None
        self.platform_agent = None
        self.factory = None

        # 迭代历史
        self.iteration_history = []

        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"✓ 系统初始化完成 | LLM:{'启用' if self.enable_llm else '禁用'} | 耗时:{elapsed:.2f}s\n")

    def _initialize_simulation_components(self):
        """初始化仿真组件（每轮迭代重新创建）"""
        # 创建环境Agent
        # v2.0: 使用真实企业节点数据
        self.env_agent = EnvironmentAgent(
            config=self.env_config,
            enable_llm=self.enable_llm,
            api_key=APIConfigLoader.get_api_key() if self.enable_llm else None
        )

        # 将大背景传递给EnvironmentAgent（如果已生成）
        if self.planner.current_macro_context is not None:
            self.env_agent.set_macro_context(self.planner.current_macro_context)

        # 创建平台Agent
        self.platform_agent = PlatformAgent(self.platform_config)

        # 创建企业工厂
        self.factory = EnterpriseFactory(
            self.agent_config,
            [],  # v2.0使用真实企业节点数据，不需要港口位置
            use_real_data=True  # 使用真实数据初始化
        )

    def run_single_iteration(
        self,
        iteration: int,
        goal: str,
        constraints: Dict[str, Any]
    ) -> Dict[str, Any]:
        """运行单次迭代（完整5步Multi-Agent协作闭环 + 候选池机制）

        这是CMSE Multi-Agent系统的核心方法,实现了完整的5步闭环:

        【Step 1】 PlannerAgent选择任务
        - 输入: 候选池 (首轮为空，后续轮次从候选池选Top1)
        - 输出: 任务task（包含parameters参数配置）
        - 逻辑: 优先从候选池选Top1方案，候选池为空时生成新任务

        【Step 2】 执行仿真
        - 输入: 任务task（参数配置）
        - 输出: simulation_result（真实性能指标）
        - 说明: 运行完整21个月仿真，获得订单完成率、存活率等

        【Step 3】 ObserverAgent评估当前方案
        - 输入: task + simulation_result
        - 输出: feedback（真实质量评分）
        - 说明: 评估Step 1方案的实际表现，如果来自候选池则更新真实得分

        【Step 4】 PlannerAgent接收反馈并学习
        - 输入: feedback
        - 输出: 更新后的策略policy
        - 说明: 基于反馈更新策略参数（贝叶斯REINFORCE + λ调整）

        【Step 5】 PlannerAgent生成候选方案
        - 输入: 更新后的策略
        - 输出: 新候选方案列表 → 加入候选池
        - 说明: 从新策略采样，生成5个多样化候选方案供下轮选择

        ══════════════════════════════════════════════════════════
        核心改进（相比旧版本）:
        1. 候选池机制: 维护优质方案池，避免重复探索
        2. 探索-利用平衡: 每轮执行1个最优方案(利用) + 生成5个新方案(探索)
        3. 真实得分追踪: 预估得分 → 真实得分的反馈闭环
        4. 持续优化: 策略基于真实反馈不断迭代改进
        ══════════════════════════════════════════════════════════

        Args:
            iteration: 当前迭代次数（从0开始）
            goal: 研究目标字符串
            constraints: 约束条件字典

        Returns:
            本次迭代的完整结果字典,包含:
            - task: 执行的任务
            - simulation_result: 仿真结果
            - feedback: 评估反馈
            - policy_update: 策略更新信息
            - new_candidates: 新生成的候选方案数量
            - candidate_pool_stats: 候选池统计信息
        """
        logger.info("")
        logger.info("="*80)
        logger.info(f"迭代 {iteration + 1}")
        logger.info("="*80)

        iteration_start = datetime.now()
        iteration_result = {
            'iteration': iteration + 1,
            'goal': goal,
            'constraints': constraints,
            'timestamp': iteration_start.isoformat()
        }

        # ==================== Step 0: 生成大背景（首轮迭代） ====================
        if iteration == 0:
            print(f"\n{'【Step 0】生成大背景':-^80}")
            step_start = datetime.now()

            # 获取网络结构信息（用于LLM推荐）
            network_structure = {
                'node_count': 150,  # 企业数量
                'edge_count': 'TBD',  # 实际网络边数待构建后确定
                'density': 'medium'
            }

            # 生成21个月的大背景
            macro_context = self.planner.generate_macro_context(
                goal=goal,
                network_structure=network_structure,
                context_type=None  # None表示让LLM推荐
            )

            elapsed = (datetime.now() - step_start).total_seconds()
            print(f"✓ 大背景生成完成 | 耗时:{elapsed:.2f}s")

            # 保存大背景信息
            iteration_result['macro_context'] = macro_context.to_dict()

        # ==================== Step 1: Planner选择任务 ====================
        print(f"\n{'【Step 1/5】选择任务':-^80}")
        step_start = datetime.now()

        # 优先从候选池选择Top1，首轮候选池为空会自动生成新任务
        task = self.planner.generate_task(goal=goal, constraints=constraints, use_candidate_pool=True)
        elapsed = (datetime.now()-step_start).total_seconds()

        params = task.get('parameters', task)
        source = task.get('source', 'unknown')
        print(f"✓ 任务选择 | ID:{task['task_id'][:8]} | 来源:{'候选池' if source == 'candidate_pool' else '新生成'} | 耗时:{elapsed:.2f}s")

        # 显示目标和参数
        if 'original_goal' in task:
            print(f"  研究目标: {task['original_goal']}")
            print(f"  具体任务: {task['objective']}")
        else:
            print(f"  目标: {task['objective']}")

        capital = params.get('initial_capital_range', 'N/A')
        coop_threshold = params.get('cooperation_threshold', 0.0)
        vision = params.get('vision_range', 'N/A')
        print(f"  参数: 资本{capital} | 协作阈值{coop_threshold:.2f} | 视野{vision}")

        iteration_result['task'] = task

        # ==================== Step 2: 执行仿真 ====================
        print(f"\n{'【Step 2/5】执行仿真':-^80}")
        step_start = datetime.now()

        # 重新初始化仿真组件
        self._initialize_simulation_components()

        # 构建场景
        scenario = self.scenario.build_scenario_with_network(self.factory, task)
        enterprises = scenario['enterprises']

        # 运行仿真
        simulation_result = self._run_simulation(enterprises)
        elapsed = (datetime.now()-step_start).total_seconds()

        from collections import Counter
        type_dist = Counter(e.category.name for e in enterprises)
        metrics = simulation_result['metrics']
        print(f"\n✓ 仿真完成 | 耗时:{elapsed:.2f}s")
        print(f"  企业: {len(enterprises)}家 (销售{type_dist['RETAILER']}|制造{type_dist['MANUFACTURER']})")
        print(f"  订单: 总{metrics['total_orders']} (L1:{metrics['level1_total']}|L2:{metrics['level2_total']}) 完成{metrics['completed_orders']} 完成率{metrics['order_completion_rate']:.1%}")
        print(f"    └─ L1完成率:{metrics['level1_completion_rate']:.1%} ({metrics['level1_completed']}/{metrics['level1_active']}) | L2完成率:{metrics['level2_completion_rate']:.1%} ({metrics['level2_completed']}/{metrics['level2_active']})")
        print(f"  存活: {metrics['final_enterprise_count']}/{metrics.get('initial_enterprise_count', len(enterprises))}家 ({metrics['survival_rate']:.1%}) | 协作{metrics['cooperation_count']}次")

        iteration_result['simulation_result'] = simulation_result
        iteration_result['scenario'] = {
            'scenario_id': scenario['scenario_id'],
            'parameters': scenario['parameters']
        }

        # ==================== Step 3: Observer评估当前方案 ====================
        print(f"\n{'【Step 3/5】评估方案':-^80}")
        step_start = datetime.now()

        # 配置：是否启用深度评估（多次运行）
        enable_deep_evaluation = self.agent_config.get('observer', {}).get('enable_deep_evaluation', False)
        n_robustness_runs = self.agent_config.get('observer', {}).get('n_robustness_runs', 5)
        enable_sensitivity_test = self.agent_config.get('observer', {}).get('enable_sensitivity_test', False)

        # 计算总运行次数（用于用户提示）
        total_runs = 0
        if enable_deep_evaluation:
            if n_robustness_runs > 1:
                total_runs += n_robustness_runs
            if enable_sensitivity_test:
                # 敏感性测试: 1次基准 + 3个参数×2次扰动 = 7次
                total_runs += 7

        # 显示评估模式
        if total_runs > 0:
            print(f"  评估模式: 深度评估 (共{total_runs}次仿真运行)")

        # 构建基础评估场景
        eval_scenario = {
            "scenario_id": scenario['scenario_id'],
            "parameters": scenario['parameters'],
            "metrics": simulation_result['metrics']
        }

        # ===== 可选：深度评估 =====
        if enable_deep_evaluation:
            # 3.1 鲁棒性测试（多次运行）
            if n_robustness_runs > 1:
                runs_results = self._run_robustness_test(
                    scenario={'parameters': scenario['parameters']},
                    n_runs=n_robustness_runs
                )
                eval_scenario['runs'] = runs_results

            # 3.2 敏感性测试（参数扰动）
            if enable_sensitivity_test:
                sensitivity_test_results = self._run_sensitivity_test(
                    scenario={'parameters': scenario['parameters']},
                    perturbation_ratio=0.1
                )
                eval_scenario['sensitivity_test_results'] = sensitivity_test_results

        # ===== Observer评估 =====
        feedback = self.observer.evaluate_single_scenario(eval_scenario)
        real_score = feedback.get('overall_score', 0.0)
        elapsed = (datetime.now()-step_start).total_seconds()

        # 显示评估结果（简洁版）
        mode_info = ""
        if enable_deep_evaluation:
            if n_robustness_runs > 1 and enable_sensitivity_test:
                mode_info = f" (完整评估: {n_robustness_runs}×鲁棒+敏感性)"
            elif n_robustness_runs > 1:
                mode_info = f" (鲁棒性: {n_robustness_runs}次运行)"
            elif enable_sensitivity_test:
                mode_info = " (敏感性测试)"

        print(f"\n✓ 方案评估 | 得分:{real_score:.3f} | "
              f"敏感性:{feedback.get('sensitivity', 0):.3f} | "
              f"鲁棒性:{feedback.get('robustness', 0):.3f}{mode_info} | "
              f"耗时:{elapsed:.2f}s")

        # 如果任务来自候选池，标记已执行并更新真实得分
        if source == 'candidate_pool' and 'candidate_id' in task:
            self.planner.candidate_pool.mark_executed(task['candidate_id'], real_score)

        iteration_result['feedback'] = feedback

        # ==================== Step 4: Planner学习策略 ====================
        print(f"\n{'【Step 4/5】策略学习':-^80}")
        step_start = datetime.now()

        old_policy = self.planner.get_current_policy()
        self.planner.receive_feedback(feedback)
        new_policy = self.planner.get_current_policy()
        lambda_change = new_policy['lambda_redundancy'] - old_policy['lambda_redundancy']
        elapsed = (datetime.now()-step_start).total_seconds()

        print(f"✓ 策略更新 | λ:{old_policy['lambda_redundancy']:.3f}→{new_policy['lambda_redundancy']:.3f} ({lambda_change:+.3f}) | 耗时:{elapsed:.2f}s")

        iteration_result['policy_update'] = {
            'old_lambda': old_policy['lambda_redundancy'],
            'new_lambda': new_policy['lambda_redundancy']
        }

        # ==================== Step 5: Planner生成候选方案 ====================
        print(f"\n{'【Step 5/5】生成候选':-^80}")
        step_start = datetime.now()

        # 基于更新后的策略生成新候选方案
        new_candidates = self.planner.generate_candidates(n_candidates=5)
        elapsed = (datetime.now()-step_start).total_seconds()

        pool_stats = self.planner.candidate_pool.get_statistics()
        print(f"✓ 候选生成 | 新增{len(new_candidates)}个 | 候选池:{pool_stats['total_candidates']}个({pool_stats['pending_count']}待执行) | 耗时:{elapsed:.2f}s")

        iteration_result['new_candidates'] = len(new_candidates)
        iteration_result['candidate_pool_stats'] = pool_stats

        # ==================== Step 5.5: 候选池质量验证（可选） ====================
        # 验证候选池的离散度和整体质量
        enable_pool_validation = self.agent_config.get('observer', {}).get('enable_pool_validation', False)

        if enable_pool_validation and pool_stats['total_candidates'] >= 2:
            validation_start = datetime.now()

            # 收集候选池中所有方案的参数
            pool_scenarios = []
            for candidate in self.planner.candidate_pool.candidates:
                # candidate本身就是参数字典，不需要访问['parameters']
                pool_scenarios.append({
                    'plan_id': candidate.get('candidate_id', 'unknown'),
                    'parameters': candidate,  # candidate本身就是参数
                    'metrics': {}  # 候选池验证不需要metrics
                })

            # Observer验证候选池质量
            if len(pool_scenarios) >= 2:
                pool_feedback = self.observer.validate_scenarios(pool_scenarios)
                validation_elapsed = (datetime.now() - validation_start).total_seconds()

                # 简洁输出
                warnings = []
                if pool_feedback['overlap'] > 0.5:
                    warnings.append(f"高重叠{pool_feedback['overlap']:.2f}")
                if pool_feedback['dispersion'] < 0.2:
                    warnings.append(f"低离散{pool_feedback['dispersion']:.2f}")

                warning_str = f" ⚠️ {', '.join(warnings)}" if warnings else ""
                print(f"  候选池: 离散度{pool_feedback['dispersion']:.3f} | "
                      f"重叠度{pool_feedback['overlap']:.3f}{warning_str}")

                # 保存验证结果
                iteration_result['pool_validation'] = pool_feedback

        # 迭代总结
        iteration_elapsed = (datetime.now() - iteration_start).total_seconds()
        print(f"\n{'='*80}")
        print(f"✓ 迭代 {iteration + 1} 完成 | 总耗时:{iteration_elapsed:.2f}s")
        print(f"{'='*80}\n")

        return iteration_result

    # ==================== 三层网络辅助方法 ====================

    def _load_historical_collaborations(self) -> Optional[Dict[str, Any]]:
        """加载历史协作数据

        Returns:
            历史协作数据字典，如果文件不存在则返回None
        """
        import os

        collab_file = "data/processed/collaboration_network.json"
        if not os.path.exists(collab_file):
            return None

        try:
            collaboration_data = IOUtils.read_json(collab_file)
            return collaboration_data
        except Exception as e:
            print(f"⚠️  无法加载历史协作数据: {e}")
            return None

    def _load_enterprise_name_mapping(self) -> Optional[Dict[str, Any]]:
        """加载企业名称映射数据

        Returns:
            企业名称映射字典，如果文件不存在则返回None
        """
        import os

        initial_state_file = "data/processed/initial_state.json"
        if not os.path.exists(initial_state_file):
            return None

        try:
            initial_state = IOUtils.read_json(initial_state_file)
            return initial_state.get('enterprises', {})
        except Exception as e:
            print(f"⚠️  无法加载企业名称映射: {e}")
            return None

    def _build_knowledge_base_from_real_data(self, enterprises: List) -> Dict[str, Any]:
        """从真实企业数据构建知识库

        Args:
            enterprises: 企业列表

        Returns:
            知识库字典
        """
        from src.entity.base_enterprise import EnterpriseCategory

        knowledge_base = {
            'enterprise_entities': {},
            'factory_entities': {},
            'collaboration_network': {}
        }

        # 提取企业实体
        for e in enterprises:
            knowledge_base['enterprise_entities'][e.enterprise_id] = {
                'id': e.enterprise_id,
                'category': e.category.value,
                'capital': e.capital,
                'position': e.position,
                'vision': e.vision if hasattr(e, 'vision') else 0
            }

            # 提取工厂实体（制造商）
            if e.category == EnterpriseCategory.MANUFACTURER and hasattr(e, 'factories'):
                for factory_id, factory in e.factories.items():
                    knowledge_base['factory_entities'][factory_id] = {
                        'id': factory_id,
                        'owner_id': e.enterprise_id,
                        'position': factory.position,
                        'production_capacity': factory.production_capacity,
                        'operating_cost': factory.operating_cost
                    }

        return knowledge_base

    def _build_initial_network(self, enterprises: List, order_pool, verbose: bool = True) -> Dict[str, Any]:
        """从真实数据构建初始网络 (t=0)

        Args:
            enterprises: 初始企业列表
            order_pool: 订单池
            verbose: 是否输出详细信息（默认True）

        Returns:
            初始网络字典，包含:
            - network: MultiLayerNetwork对象
            - nodes_count: 节点数
            - edges_count: 边数
            - metadata: 元数据
        """
        from src.network.multilayer_network import MultiLayerNetwork, NodeType, RelationType, LayerType, NetworkNode, NetworkEdge
        from src.entity.base_enterprise import EnterpriseCategory

        network = MultiLayerNetwork()
        nodes_count = 0
        edges_count = 0

        # ===== Service Layer =====
        # 添加工厂节点和OWNS边
        for enterprise in enterprises:
            if enterprise.category == EnterpriseCategory.MANUFACTURER and hasattr(enterprise, 'factories'):
                for factory_id, factory in enterprise.factories.items():
                    # 创建Factory节点
                    factory_node = NetworkNode(
                        node_id=factory_id,
                        node_type=NodeType.FACTORY,
                        layer=LayerType.SERVICE,
                        label=f"Factory_{factory_id}",
                        attributes={
                            'owner_id': enterprise.enterprise_id,
                            'position': factory.position,
                            'production_capacity': factory.production_capacity,
                            'operating_cost': factory.operating_cost,
                            'time': 0
                        }
                    )
                    network.add_node_to_layer(factory_node)
                    nodes_count += 1

                    # 注意：OWNS关系是跨层的（Interaction Layer的Enterprise → Service Layer的Factory）
                    # 但边必须在同一层中，所以我们暂不添加OWNS边
                    # 跨层关系将在后续的网络融合步骤中处理

        # ===== Interaction Layer =====
        # 添加企业节点
        for enterprise in enterprises:
            node_type = NodeType.RETAILER if enterprise.category == EnterpriseCategory.RETAILER else NodeType.MANUFACTURER
            enterprise_node = NetworkNode(
                node_id=enterprise.enterprise_id,
                node_type=node_type,
                layer=LayerType.INTERACTION,
                label=f"{enterprise.category.name}_{enterprise.enterprise_id}",
                attributes={
                    'category': enterprise.category.value,
                    'capital': enterprise.capital,
                    'position': enterprise.position,
                    'vision': enterprise.vision if hasattr(enterprise, 'vision') else 0,
                    'time': 0
                }
            )
            network.add_node_to_layer(enterprise_node)
            nodes_count += 1

        # 添加初始订单节点
        for order in order_pool.orders.values():
            order_node = NetworkNode(
                node_id=order.order_id,
                node_type=NodeType.ORDER,
                layer=LayerType.INTERACTION,
                label=f"Order_{order.order_id}",
                attributes={
                    'order_type': order.order_type.value,
                    'cost': order.cost,
                    'profit': order.profit,
                    'size': order.size,
                    'position': order.position,
                    'status': order.status.value,
                    'time': 0
                }
            )
            network.add_node_to_layer(order_node)
            nodes_count += 1

        # 添加历史协作边（从真实数据加载）
        collaboration_data = self._load_historical_collaborations()
        if collaboration_data:
            # 从initial_state.json加载企业名称映射
            enterprise_name_mapping = self._load_enterprise_name_mapping()

            # 创建企业名称到ID的映射
            enterprise_name_to_id = {}

            # 调试：检查企业是否有name属性
            debug_enterprises_with_name = 0
            debug_sample_names = []

            for e in enterprises:
                # 检查企业是否有name属性
                if hasattr(e, 'name') and e.name:
                    enterprise_name_to_id[e.name] = e.enterprise_id
                    debug_enterprises_with_name += 1
                    if len(debug_sample_names) < 5:
                        debug_sample_names.append(e.name)
                elif hasattr(e, 'real_name') and e.real_name:
                    enterprise_name_to_id[e.real_name] = e.enterprise_id
                    debug_enterprises_with_name += 1
                    if len(debug_sample_names) < 5:
                        debug_sample_names.append(e.real_name)

            # 简洁输出（仅在调试模式下显示详细信息）
            # print(f"  调试: {debug_enterprises_with_name}/{len(enterprises)}个企业有name属性")
            # if debug_sample_names:
            #     print(f"  示例: {', '.join(debug_sample_names[:3])}")

            added_edges = set()  # 避免重复添加边
            matched_count = 0
            unmatched_count = 0

            for collab_key, collab_info in collaboration_data['network'].items():
                downstream_name = collab_info['downstream']
                upstream_name = collab_info['upstream']

                # 查找对应的企业ID
                downstream_id = enterprise_name_to_id.get(downstream_name)
                upstream_id = enterprise_name_to_id.get(upstream_name)

                if downstream_id and upstream_id:
                    # 避免重复边（使用排序后的节点对作为key）
                    edge_key = tuple(sorted([downstream_id, upstream_id]))
                    if edge_key not in added_edges:
                        # 计算边权重（基于交易频率和金额）
                        transaction_count = collab_info['transaction_count']
                        total_amount = collab_info['total_amount']
                        # 归一化权重: transaction_count / max(21) * 0.5 + total_amount / max * 0.5
                        # 简化为基于transaction_count，范围[0.1, 1.0]
                        weight = min(1.0, max(0.1, transaction_count / 21.0))

                        # 添加COOPERATES边
                        collab_edge = NetworkEdge(
                            source=downstream_id,
                            target=upstream_id,
                            relation=RelationType.COOPERATES,
                            weight=weight,
                            layer=LayerType.INTERACTION,
                            attributes={
                                'time': 0,
                                'is_historical': True,
                                'transaction_count': transaction_count,
                                'total_amount': total_amount,
                                'duration_months': collab_info['duration_months'],
                                'collaboration_probability': collab_info['collaboration_probability']
                            },
                            created_at=0
                        )
                        network.add_edge_to_layer(collab_edge)
                        edges_count += 1
                        added_edges.add(edge_key)
                        matched_count += 1
                else:
                    unmatched_count += 1

            if verbose:
                if matched_count > 0:
                    print(f"  ✓ 历史协作边: 成功添加{matched_count}条（未匹配{unmatched_count}条）")
                elif unmatched_count > 0:
                    print(f"  ⚠️  历史协作边: 未能匹配任何企业（总计{unmatched_count}对）")
        elif verbose:
            print(f"  ⚠️  未找到历史协作数据文件")

        # ===== Governance Layer =====
        # 添加平台节点
        platform_node = NetworkNode(
            node_id='Platform',
            node_type=NodeType.PLATFORM,
            layer=LayerType.GOVERNANCE,
            label='CMSE Platform',
            attributes={
                'name': 'CMSE Platform',
                'time': 0
            }
        )
        network.add_node_to_layer(platform_node)
        nodes_count += 1

        return {
            'network': network,
            'nodes_count': nodes_count,
            'edges_count': edges_count,
            'metadata': {
                'timestamp': 0,
                'enterprise_count': len(enterprises),
                'factory_count': sum(len(e.factories) if hasattr(e, 'factories') else 0 for e in enterprises),
                'order_count': len(order_pool.orders)
            }
        }

    def _update_network_incremental(
        self,
        prev_network_data: Dict[str, Any],
        timestep: int,
        step_events: List[Dict[str, Any]],
        enterprises: List,
        order_pool
    ) -> Dict[str, Any]:
        """增量更新网络

        Args:
            prev_network_data: 上一步的网络数据
            timestep: 当前时间步
            step_events: 本步的事件列表
            enterprises: 当前企业列表
            order_pool: 当前订单池

        Returns:
            更新后的网络数据
        """
        from src.network.multilayer_network import NodeType, RelationType, LayerType, NetworkNode, NetworkEdge
        from src.entity.base_enterprise import EnterpriseCategory
        import copy

        # 深拷贝上一步的网络
        network = copy.deepcopy(prev_network_data['network'])
        nodes_count = prev_network_data['nodes_count']
        edges_count = prev_network_data['edges_count']

        # 处理每个事件
        for event in step_events:
            event_type = event.get('type')

            if event_type == 'OrderGenerated':
                # 添加新订单节点
                order_node = NetworkNode(
                    node_id=event['order_id'],
                    node_type=NodeType.ORDER,
                    layer=LayerType.INTERACTION,
                    label=f"Order_{event['order_id']}",
                    attributes={
                        'order_type': event['order_type'],
                        'cost': event['cost'],
                        'profit': event['profit'],
                        'size': event['size'],
                        'position': event['position'],
                        'status': 'PENDING',
                        'time': timestep
                    }
                )
                network.add_node_to_layer(order_node)
                nodes_count += 1

            elif event_type == 'OrderMatched':
                # 添加订单-企业分配边 (ASSIGNED_TO)
                edge = NetworkEdge(
                    source=event['order_id'],
                    target=event['enterprise_id'],
                    relation=RelationType.ASSIGNED_TO,
                    weight=1.0,
                    layer=LayerType.INTERACTION,
                    attributes={'time': timestep},
                    created_at=timestep
                )
                network.add_edge_to_layer(edge)
                edges_count += 1

            elif event_type == 'OrderCompleted':
                # 添加订单-企业处理边 (PROCESSED_BY)
                edge = NetworkEdge(
                    source=event['order_id'],
                    target=event['enterprise_id'],
                    relation=RelationType.PROCESSED_BY,
                    weight=1.0,
                    layer=LayerType.INTERACTION,
                    attributes={
                        'time': timestep,
                        'cost': event['cost'],
                        'profit': event['profit']
                    },
                    created_at=timestep
                )
                network.add_edge_to_layer(edge)
                edges_count += 1

            elif event_type == 'CooperationStarted':
                # 添加企业间协作边 (COOPERATES)
                edge = NetworkEdge(
                    source=event['initiator_id'],
                    target=event['partner_id'],
                    relation=RelationType.COOPERATES,
                    weight=1.0,
                    layer=LayerType.INTERACTION,
                    attributes={
                        'time': timestep,
                        'order_id': event.get('order_id')
                    },
                    created_at=timestep
                )
                network.add_edge_to_layer(edge)
                edges_count += 1

            elif event_type == 'FactoryBuilt':
                # 添加新工厂节点
                factory_node = NetworkNode(
                    node_id=event['factory_id'],
                    node_type=NodeType.FACTORY,
                    layer=LayerType.SERVICE,
                    label=f"Factory_{event['factory_id']}",
                    attributes={
                        'owner_id': event['parent_id'],
                        'position': event['position'],
                        'production_capacity': event['production_capacity'],
                        'trigger_reason': event.get('trigger_reason'),
                        'time': timestep
                    }
                )
                network.add_node_to_layer(factory_node)
                nodes_count += 1

            elif event_type == 'EnterpriseReproduced':
                # 添加新企业节点
                category = event['child_category']
                node_type = NodeType.RETAILER if category == 'RETAILER' else NodeType.MANUFACTURER
                enterprise_node = NetworkNode(
                    node_id=event['child_id'],
                    node_type=node_type,
                    layer=LayerType.INTERACTION,
                    label=f"{category}_{event['child_id']}",
                    attributes={
                        'category': category,
                        'parent_id': event['parent_id'],
                        'capital': event['initial_capital'],
                        'position': event['position'],
                        'time': timestep
                    }
                )
                network.add_node_to_layer(enterprise_node)
                nodes_count += 1

            elif event_type == 'TaxationApplied':
                # 添加税收边 (Platform → Enterprises)
                # 简化：只记录一次总体税收事件，不为每个企业单独创建边
                pass

        # 注意：网络本身不直接支持时间衰减
        # 时间衰减应该在角色推断或聚合步骤中考虑
        # 这里我们暂时跳过，保持网络的原始状态

        return {
            'network': network,
            'nodes_count': nodes_count,
            'edges_count': edges_count,
            'metadata': {
                'timestamp': timestep,
                'events_count': len(step_events),
                'enterprise_count': len(enterprises),
                'order_count': len(order_pool.orders)
            }
        }

    # ==================== 仿真主方法 ====================

    def _run_simulation(self, enterprises: List, verbose: bool = True) -> Dict[str, Any]:
        """运行完整仿真（21个月CMSE系统仿真循环）

        这个方法实现了完整的云制造服务生态系统仿真流程,包括:
        - 订单生成与生命周期管理
        - 平台智能匹配
        - 企业感知-决策-行动-协作
        - 企业繁殖与死亡（生命周期管理）
        - LLM极端情景生成（10%概率触发）

        仿真循环的执行顺序（每个时间步）:
        0. 极端情景生成（由10%概率触发，在大背景生成时已标记）
        1. 环境Agent生成新订单
        2. 订单生命周期更新（老化、过期检查）
        3. 平台补贴即将过期的订单
        4. 平台匹配订单到企业
        5. 企业感知环境
        6. 企业决策
        7. 企业协作评估
        8. 企业处理订单
        9. 企业繁殖（资产>300）
        10. 企业生命周期管理（死亡、清理）

        Args:
            enterprises: 初始企业列表（由EnterpriseFactory创建）
            verbose: 是否输出详细信息（默认True）

        Returns:
            仿真结果字典,包含:
            - duration: 仿真时长
            - metrics: 关键指标（订单完成率、存活率、协作次数等）
        """
        # 导入必要的类型（修复局部变量访问问题）
        from src.entity.base_enterprise import EnterpriseCategory, IntelligenceLevel

        # ===== 初始化阶段 =====
        # 1. 生成初始订单
        self.env_agent.initialize(verbose=verbose)
        # 2. 构建企业ID字典（快速查找）
        enterprise_dict = {e.enterprise_id: e for e in enterprises}

        # 配置参数
        duration = self.env_config.get('simulation_steps', 21)  # 仿真时长（默认21个月）
        cooperation_count = 0  # 协作计数器
        initial_enterprise_count = len(enterprises)  # 初始企业数

        # ===== 三层网络初始化（如果启用） =====
        network_sequence = {}  # 存储每个时间步的网络快照
        if self.social.enable_multilayer_network:
            if verbose:
                print("\n" + "="*80)
                print(f"{'三层网络初始化 (t=0)':^80}")
                print("="*80)

            # 构建初始网络 (t=0)
            initial_network = self._build_initial_network(enterprises, self.env_agent.order_pool, verbose=verbose)
            network_sequence['t_0'] = initial_network

            if verbose:
                print(f"✓ 初始网络构建完成")
                print(f"  节点数: {initial_network['nodes_count']}")
                print(f"  边数: {initial_network['edges_count']}")
                print(f"  企业: {initial_network['metadata']['enterprise_count']}")
                print(f"  工厂: {initial_network['metadata']['factory_count']}")
                print(f"  订单: {initial_network['metadata']['order_count']}")
                print("="*80 + "\n")

        # ===== 主循环阶段 =====
        # 输出仿真进度表头
        if verbose:
            print("\n  ┌" + "─"*62 + "┐")
            print(f"  │ {'月份':^6} │ {'新订单':^6} │ {'完成':^6} │ {'协作':^6} │ {'存活':^8} │")
            print("  ├" + "─"*62 + "┤")

        for timestep in range(duration):
            # ===== 事件收集器（用于网络更新） =====
            step_events = []  # 收集本时间步的所有事件

            # ===== 0. 极端情景通知（由概率触发机制生成） =====
            # 极端场景在大背景生成时已由10%概率标记（market_context.py）
            # EnvironmentAgent.step()会检查当前月的标记并用LLM生成具体场景
            # 这里仅负责显示通知（如果该月触发了极端场景）
            # 注：已移除"每10个月强制触发"机制，改为完全由概率控制

            # 环境更新
            new_orders = self.env_agent.step(timestep)

            # 记录订单生成事件
            if new_orders:
                for order in new_orders:
                    step_events.append({
                        'type': 'OrderGenerated',
                        'order_id': order.order_id,
                        'order_type': order.order_type.value,
                        'cost': order.cost,
                        'profit': order.profit,
                        'size': order.size,
                        'position': order.position
                    })

            # 订单生命周期
            for order in self.env_agent.order_pool.orders.values():
                if order.status == OrderStatus.PENDING:
                    order.age(1)
                    if order.is_expired():
                        order.status = OrderStatus.EXPIRED

            # 平台操作：仅补贴即将过期的订单（无人接单的订单）
            self.platform_agent.subsidize_expiring_orders(
                list(self.env_agent.order_pool.orders.values()),
                timestep
            )

            # ===== 5-8. 企业行为循环（感知-决策-协作-行动） =====
            # 注: 订单由企业自主选择，不再使用平台匹配

            # 🔍 调试统计
            debug_stats = {
                'enterprises_with_perception': 0,
                'total_orders_perceived': 0,
                'enterprises_made_decision': 0,
                'enterprises_selected_order': 0,
                'orders_matched_this_step': 0
            }

            for enterprise in enterprises:
                # --- 5. 企业感知环境 ---
                # 感知所有订单和其他企业
                enterprise.percept(
                    list(self.env_agent.order_pool.orders.values()),
                    enterprises
                )

                # 🔍 统计感知情况
                if enterprise.perception and enterprise.perception.orders_in_view:
                    debug_stats['enterprises_with_perception'] += 1
                    debug_stats['total_orders_perceived'] += len(enterprise.perception.orders_in_view)

                    # 🔍 前2个月输出制造商感知Level 2订单的情况
                    if timestep <= 1 and enterprise.category == EnterpriseCategory.MANUFACTURER:
                        level2_orders = [o for o in enterprise.perception.orders_in_view if o.order_type == OrderType.LEVEL_2]
                        if level2_orders:
                            print(f"     [制造商 {enterprise.enterprise_id[:8]}] 感知到{len(level2_orders)}个Level 2订单")

                # --- 6. 企业决策并批量接单 ---
                # ⭐ 修复：让企业在一个时间步内可以接多个订单（直到达到process_limit）
                # 根据智能等级（低/中/高）决定接哪些订单
                # 低智能: 随机选择
                # 中智能: 贪心策略（利润最大化）
                # 高智能: 强化学习

                orders_taken_this_step = 0
                max_orders_per_step = enterprise.process_limit - len(enterprise.current_orders)

                while orders_taken_this_step < max_orders_per_step:
                    # 企业决策
                    decision = enterprise.decide()

                    # 🔍 统计决策情况
                    if decision:
                        debug_stats['enterprises_made_decision'] += 1
                        if decision.get('target_order'):
                            debug_stats['enterprises_selected_order'] += 1

                    # --- 6.1 执行决策：企业自主接单 ---
                    if decision and decision.get('target_order'):
                        target_order = decision['target_order']
                        # 检查订单是否仍然可用（PENDING状态）
                        if target_order.status == OrderStatus.PENDING:
                            # 企业接单
                            target_order.status = OrderStatus.MATCHED
                            target_order.assigned_to = enterprise.enterprise_id
                            enterprise.current_orders.append(target_order.order_id)
                            orders_taken_this_step += 1

                            # 🔍 统计接单情况
                            debug_stats['orders_matched_this_step'] += 1

                            # 记录订单匹配事件
                            step_events.append({
                                'type': 'OrderMatched',
                                'order_id': target_order.order_id,
                                'enterprise_id': enterprise.enterprise_id
                            })
                        else:
                            # 订单已被其他企业接走，跳出循环
                            break
                    else:
                        # 没有更多订单可选，跳出循环
                        break

                # --- 7. 协作评估（企业间协作） ---
                # 注意：v2.0架构中，同类企业协作已被禁用（改用工厂间协作）
                # 此代码块保留但默认不执行，可通过配置启用
                enable_same_type_coop = self.agent_config.get('cooperation', {}).get('same_type_cooperation', {}).get('enabled', False)

                if enable_same_type_coop and enterprise.current_orders:
                    order_id = enterprise.current_orders[0]
                    order = self.env_agent.order_pool.get_order(order_id)
                    if order:
                        # 查找潜在合作伙伴（同类型企业，视野范围内）
                        potential_partners = self.social.find_potential_partners(
                            enterprise, enterprises, same_category_only=True
                        )
                        # 评估协作收益 vs 独立收益
                        if potential_partners and self.social.should_cooperate(
                            enterprise, order, potential_partners
                        ):
                            cooperation_count += 1

                            # 记录协作事件
                            for partner in potential_partners[:1]:  # 记录第一个合作伙伴
                                step_events.append({
                                    'type': 'CooperationStarted',
                                    'initiator_id': enterprise.enterprise_id,
                                    'partner_id': partner.enterprise_id,
                                    'order_id': order.order_id
                                })

                            # 🔥 记录协作关系（使用真实企业名称）
                            # 记录主企业与所有合作伙伴的协作
                            for partner in potential_partners[:1]:  # 只记录第一个伙伴（实际协作的）
                                # 获取企业的真实名称（优先使用name属性，否则使用ID）
                                enterprise_name = getattr(enterprise, 'name', enterprise.enterprise_id)
                                partner_name = getattr(partner, 'name', partner.enterprise_id)

                                # 双向记录协作
                                enterprise.record_collaboration(partner_name)
                                partner.record_collaboration(enterprise_name)

                # --- 8. 处理订单 ---
                # 完成订单，扣除成本，获得利润
                # [架构v2.0] 制造商使用多工厂分配订单
                from src.entity.base_enterprise import IntelligenceLevel, EnterpriseCategory
                for order_id in list(enterprise.current_orders):
                    order = self.env_agent.order_pool.get_order(order_id)
                    if order:
                        # 保存订单利润（在移除订单前）
                        order_profit = order.profit

                        # 根据企业类型使用不同的处理方式
                        if enterprise.category == EnterpriseCategory.MANUFACTURER and len(enterprise.factories) > 0:
                            # 制造商：使用多工厂分配机制
                            factory_allocation = enterprise.assign_order_to_factories(order)

                            if factory_allocation:
                                # 多工厂协作成功，计算总成本
                                total_cost = 0
                                for factory_id, allocated_size in factory_allocation.items():
                                    factory = enterprise.factories[factory_id]
                                    # 成本 = 运营成本 × 分配的订单规模比例
                                    factory_cost = factory.operating_cost * (allocated_size / order.size)
                                    total_cost += factory_cost

                                # 统计工厂间协作（如果使用了多个工厂）
                                if len(factory_allocation) > 1:
                                    cooperation_count += 1  # 工厂间协作

                                enterprise.capital -= total_cost  # 扣除处理成本
                                enterprise.capital += order_profit  # 获得利润
                                order.status = OrderStatus.COMPLETED  # 标记订单完成
                                order.completed_at = timestep  # 记录完成时间
                                enterprise.current_orders.remove(order_id)  # 从当前订单列表移除

                                # ⭐ 修复：订单完成后释放工厂产能
                                for factory_id, allocated_size in factory_allocation.items():
                                    factory = enterprise.factories[factory_id]
                                    factory.release_capacity(allocated_size)

                                # 记录订单完成事件（制造商）
                                step_events.append({
                                    'type': 'OrderCompleted',
                                    'order_id': order_id,
                                    'enterprise_id': enterprise.enterprise_id,
                                    'cost': total_cost,
                                    'profit': order_profit
                                })
                            else:
                                # 工厂分配失败（产能不足），订单继续等待或过期
                                pass
                        else:
                            # 销售商：使用传统处理方式
                            cost = enterprise.calculate_processing_cost(order)
                            enterprise.capital -= cost  # 扣除处理成本
                            enterprise.capital += order_profit  # 获得利润
                            order.status = OrderStatus.COMPLETED  # 标记订单完成
                            order.completed_at = timestep  # 记录完成时间
                            enterprise.current_orders.remove(order_id)  # 从当前订单列表移除

                            # 记录订单完成事件（销售商）
                            step_events.append({
                                'type': 'OrderCompleted',
                                'order_id': order_id,
                                'enterprise_id': enterprise.enterprise_id,
                                'cost': cost,
                                'profit': order_profit
                            })

                            # 🔥 新增：销售商完成Level 1订单后，生成Level 2次级订单给制造商
                            if order.order_type == OrderType.LEVEL_1:
                                try:
                                    level2_order = self.env_agent.generate_secondary_order(
                                        parent_order=order,
                                        order_type=OrderType.LEVEL_2,
                                        value_ratio=0.7  # 次级订单价值为父订单的70%
                                    )
                                    # 记录订单生成事件（包含完整信息，匹配网络更新所需字段）
                                    step_events.append({
                                        'type': 'OrderGenerated',
                                        'order_id': level2_order.order_id,
                                        'order_type': 'level_2',
                                        'parent_order_id': order.order_id,
                                        'enterprise_id': enterprise.enterprise_id,
                                        'cost': level2_order.cost,
                                        'profit': level2_order.profit,
                                        'size': level2_order.size,  # 添加size字段
                                        'position': level2_order.position
                                    })
                                    if timestep <= 1:  # 前两个月输出调试信息
                                        print(f"     ✓ 生成Level 2订单: {level2_order.order_id[:8]} (父订单: {order.order_id[:8]})")
                                except Exception as e:
                                    # 如果生成失败，输出错误信息
                                    if timestep <= 1:
                                        print(f"     ❌ Level 2订单生成失败: {str(e)}")

                        # 🔴 暂时关闭RL经验记录
                        # # [新增] RL训练：高智能企业记录经验
                        # if enterprise.intelligence_level == IntelligenceLevel.HIGH:
                        #     # 计算系统指标（用于社会奖励）
                        #     all_orders_count = len([o for o in self.env_agent.order_pool.orders.values()
                        #                             if o.status != OrderStatus.PENDING])
                        #     completed_count = len([o for o in self.env_agent.order_pool.orders.values()
                        #                            if o.status == OrderStatus.COMPLETED])
                        #     order_completion_rate = completed_count / all_orders_count if all_orders_count > 0 else 0.0
                        #
                        #     capitals = [e.capital for e in enterprises if not e.is_dead()]
                        #     if len(capitals) > 1:
                        #         sorted_capitals = sorted(capitals)
                        #         n = len(sorted_capitals)
                        #         gini = sum((2 * i - n - 1) * c for i, c in enumerate(sorted_capitals, 1)) / (n * sum(sorted_capitals))
                        #     else:
                        #         gini = 0.0
                        #
                        #     system_metrics = {
                        #         'order_completion_rate': order_completion_rate,
                        #         'gini_coefficient': gini,
                        #         'order_profit': order_profit  # 传递订单利润
                        #     }
                        #
                        #     # 记录转换
                        #     is_terminal = (timestep == duration - 1)
                        #     enterprise.store_rl_transition(
                        #         reward=0.0,  # 会自动计算
                        #         is_terminal=is_terminal,
                        #         system_metrics=system_metrics
                        #     )

            # ===== 9. 订单历史更新（用于订单激增检测） =====
            # 制造商需要追踪订单历史来检测订单激增
            from src.entity.base_enterprise import EnterpriseCategory
            for enterprise in enterprises:
                if enterprise.category == EnterpriseCategory.MANUFACTURER:
                    enterprise.update_order_history(timestep)

            # ===== 10. 企业繁殖（新机制v2.0） =====
            # 制造商繁殖机制（v2.0）:
            # - 触发条件: (订单激增 OR 精英区域形成) AND 资产>300
            # - 繁殖方式: 建立新工厂（而非复制企业）
            # - 位置策略: 订单激增→远距离(100-300), 精英区域→近距离(50-150)
            #
            # 其他企业（销售商）繁殖机制（旧机制）:
            # - 触发条件: 资产>300
            # - 繁殖方式: 复制企业
            new_enterprises = []
            new_factories_count = 0
            reproduction_triggers = {"order_surge": 0, "elite_area": 0, "old_mechanism": 0}

            for enterprise in enterprises:
                if enterprise.category == EnterpriseCategory.MANUFACTURER:
                    # 制造商使用新繁殖机制
                    should_reproduce, trigger_reason = enterprise.should_reproduce_new_factory(
                        all_enterprises=enterprises,
                        current_month=timestep,
                        update_history=False  # 已在步骤9更新
                    )
                    if should_reproduce:
                        new_factory = enterprise.reproduce_by_building_factory(
                            current_month=timestep,
                            trigger_reason=trigger_reason
                        )
                        if new_factory:
                            new_factories_count += 1
                            reproduction_triggers[trigger_reason] += 1

                            # 记录工厂建立事件
                            step_events.append({
                                'type': 'FactoryBuilt',
                                'factory_id': new_factory.factory_id,
                                'parent_id': enterprise.enterprise_id,
                                'position': new_factory.position,
                                'production_capacity': new_factory.production_capacity,
                                'trigger_reason': trigger_reason
                            })
                else:
                    # 其他企业（销售商）使用旧繁殖机制
                    if enterprise.can_reproduce():
                        child = enterprise.reproduce()
                        if child:
                            new_enterprises.append(child)
                            reproduction_triggers["old_mechanism"] += 1

                            # 记录企业繁殖事件
                            step_events.append({
                                'type': 'EnterpriseReproduced',
                                'parent_id': enterprise.enterprise_id,
                                'child_id': child.enterprise_id,
                                'child_category': child.category.value,
                                'initial_capital': child.capital,
                                'position': child.position
                            })

            # 将新生成的企业添加到企业列表
            if new_enterprises:
                enterprises.extend(new_enterprises)

            # ===== 11. 企业生命周期管理（死亡） =====
            # 当企业资产 <= 0时，企业破产死亡
            # process_lifecycle会:
            # 1. 检查每个企业的资产状态
            # 2. 移除破产企业（资产<=0）
            # 3. 返回存活企业列表
            enterprises = self.factory.process_lifecycle(enterprises, timestep)
            # 更新企业字典（用于快速查找）
            enterprise_dict = {e.enterprise_id: e for e in enterprises}

            # ===== 12. 税收征收与再分配 =====
            # 平台按配置间隔征税并进行再分配
            tax_record = self.platform_agent.collect_and_redistribute_tax(
                timestep,
                enterprises
            )

            # ===== 13. RL策略更新（每5个月） =====
            # 高智能企业进行策略训练
            rl_trained_count = 0
            tax_rl_trained = False
            # 🔴 暂时关闭强化学习模块
            # if (timestep + 1) % 5 == 0:  # 每5个月训练一次
            #     from src.entity.base_enterprise import IntelligenceLevel
            #     for enterprise in enterprises:
            #         if enterprise.intelligence_level == IntelligenceLevel.HIGH:
            #             enterprise.update_rl_policy(batch_size_threshold=32)
            #             rl_trained_count += 1
            #
            #     # 税收RL训练（如果启用）
            #     if self.platform_agent.tax_rl_agent:
            #         self.platform_agent.train_tax_rl_agent()
            #         tax_rl_trained = True

            # 统计本月数据
            month_orders = len(new_orders) if new_orders else 0
            month_completed = len([o for o in self.env_agent.order_pool.orders.values()
                                   if o.status == OrderStatus.COMPLETED and hasattr(o, 'completed_at') and o.completed_at == timestep])
            current_enterprises = len(enterprises)

            # 🔍 Debug: 输出前2个月的详细统计
            if timestep <= 1:
                pending_orders_count = len([o for o in self.env_agent.order_pool.orders.values() if o.status == OrderStatus.PENDING])
                level1_orders_count = len([o for o in self.env_agent.order_pool.orders.values() if o.order_type == OrderType.LEVEL_1])
                level2_orders_count = len([o for o in self.env_agent.order_pool.orders.values() if o.order_type == OrderType.LEVEL_2])
                print(f"\n  🔍 [调试] 月{timestep}:")
                print(f"     订单池: PENDING={pending_orders_count}, L1={level1_orders_count}, L2={level2_orders_count}")
                print(f"     企业感知: {debug_stats['enterprises_with_perception']}/{len(enterprises)}家企业看到订单")
                print(f"     感知总数: {debug_stats['total_orders_perceived']}次")
                print(f"     决策选订单: {debug_stats['enterprises_selected_order']}家")
                print(f"     成功接单: {debug_stats['orders_matched_this_step']}个")

            # 每隔3个月输出一次详细信息，否则只显示进度
            if timestep % 3 == 0 or timestep == duration - 1:
                note = ""
                if rl_trained_count > 0:
                    note = f"  [RL训练×{rl_trained_count}]"

                # 繁殖信息（区分新旧机制）
                if new_factories_count > 0 or new_enterprises:
                    repro_info = []
                    if new_factories_count > 0:
                        repro_info.append(f"建厂×{new_factories_count}")
                        # 显示触发原因
                        if reproduction_triggers["order_surge"] > 0:
                            repro_info.append(f"订单激增×{reproduction_triggers['order_surge']}")
                        if reproduction_triggers["elite_area"] > 0:
                            repro_info.append(f"精英区域×{reproduction_triggers['elite_area']}")
                    if new_enterprises:
                        repro_info.append(f"新企业×{len(new_enterprises)}")
                    note += f"  [繁殖: {', '.join(repro_info)}]"

                if tax_record:
                    note += f"  [税收 {tax_record.tax_rate:.1%}]"
                if tax_rl_trained:
                    note += f"  [税收RL训练]"

                print(f"  │  {timestep:^4}  │  {month_orders:^6}  │  {month_completed:^6}  │  {cooperation_count:^6}  │  {current_enterprises:^8}  │{note}")

            # ===== 网络增量更新（每个时间步） =====
            if self.social.enable_multilayer_network:
                # 基于上一个时间步的网络进行增量更新
                # timestep=0时，基于t_0更新得到t_1
                # timestep=1时，基于t_1更新得到t_2，以此类推
                prev_network_key = f't_{timestep}'
                current_time = timestep + 1  # 当前时间步+1（因为t_0已经存在）

                updated_network = self._update_network_incremental(
                    network_sequence[prev_network_key],
                    current_time,
                    step_events,
                    enterprises,
                    self.env_agent.order_pool
                )
                network_sequence[f't_{current_time}'] = updated_network

        print("  └" + "─"*62 + "┘")

        # 保存税收RL模型（如果启用）
        if self.platform_agent.tax_rl_agent:
            model_path = self.platform_config.get('platform', {}).get('taxation', {}).get('rl_config', {}).get('model_save_path', 'src/models/checkpoints/tax_rl_model.pth')
            self.platform_agent.save_tax_rl_model(model_path)
            print(f"\n✓ 税收RL模型已保存: {model_path}")

        # 计算最终指标（分别统计Level 1和Level 2订单）
        all_orders = list(self.env_agent.order_pool.orders.values())

        # 按订单类型分类
        level1_orders = [o for o in all_orders if o.order_type == OrderType.LEVEL_1]
        level2_orders = [o for o in all_orders if o.order_type == OrderType.LEVEL_2]

        # 统计完成情况
        level1_completed = [o for o in level1_orders if o.status == OrderStatus.COMPLETED]
        level2_completed = [o for o in level2_orders if o.status == OrderStatus.COMPLETED]
        all_completed = level1_completed + level2_completed

        # 统计"已进入系统"的订单（非PENDING订单）
        # ⚠️ 注意：这里的"active"实际指"已进入系统的订单"，包括：
        # - MATCHED（已匹配）
        # - IN_PROGRESS（处理中）
        # - COMPLETED（已完成）
        # - EXPIRED（已过期）
        level1_active = [o for o in level1_orders if o.status != OrderStatus.PENDING]
        level2_active = [o for o in level2_orders if o.status != OrderStatus.PENDING]

        # 计算完成率
        # ⚠️ 修正：主要完成率应该只看Level 1（客户订单），不包含内部订单Level 2
        level1_completion_rate = len(level1_completed) / len(level1_active) if len(level1_active) > 0 else 0.0
        level2_completion_rate = len(level2_completed) / len(level2_active) if len(level2_active) > 0 else 0.0

        # 系统整体完成率使用Level 1（客户视角的订单完成率）
        overall_completion_rate = level1_completion_rate

        return {
            'duration': duration,
            'metrics': {
                # 整体指标
                'order_completion_rate': overall_completion_rate,
                # ⚠️ 注意：survival_rate实际是"企业数量变化率"，可能>100%（因为包含繁殖）
                # 计算公式：最终企业数 / 初始企业数
                # 如需纯存活率（不含繁殖），应单独追踪初始企业的死亡情况
                'survival_rate': len(enterprises) / initial_enterprise_count if initial_enterprise_count > 0 else 0.0,
                'cooperation_count': cooperation_count,
                'final_enterprise_count': len(enterprises),
                'initial_enterprise_count': initial_enterprise_count,  # 添加初始企业数
                'total_orders': len(all_orders),
                'completed_orders': len(all_completed),

                # Level 1订单指标（客户→销售商）
                'level1_total': len(level1_orders),
                'level1_active': len(level1_active),
                'level1_completed': len(level1_completed),
                'level1_completion_rate': level1_completion_rate,

                # Level 2订单指标（销售商→制造商→工厂）
                'level2_total': len(level2_orders),
                'level2_active': len(level2_active),
                'level2_completed': len(level2_completed),
                'level2_completion_rate': level2_completion_rate
            },
            'network_sequence': network_sequence if self.social.enable_multilayer_network else None
        }

    def _run_robustness_test(self, scenario: Dict, n_runs: int = 5) -> List[Dict]:
        """运行鲁棒性测试（相同参数，不同随机种子，多次运行）

        Args:
            scenario: 场景配置（包含parameters）
            n_runs: 运行次数，默认5次

        Returns:
            多次运行的结果列表，每个元素包含metrics
        """
        print(f"    鲁棒性测试: 0/{n_runs}", end="", flush=True)
        runs_results = []
        base_seed = self.env_config.get('seed', 42)

        # 临时禁用标准输出以隐藏初始化信息
        import sys
        import io

        for i in range(n_runs):
            # 设置不同的随机种子
            current_seed = base_seed + i + 1
            SeedManager.set_seed(current_seed)

            # 重定向stdout（禁用详细输出）
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()

            try:
                # 重新初始化仿真组件
                self._initialize_simulation_components()

                # 设置静默模式（禁用警告输出）
                self.env_agent.set_verbose(False)

                # 使用相同参数构建场景
                test_scenario = self.scenario.build_scenario_with_network(self.factory, scenario['parameters'])
                enterprises = test_scenario['enterprises']

                # 运行仿真（静默模式）
                simulation_result = self._run_simulation(enterprises, verbose=False)
            finally:
                # 恢复stdout
                sys.stdout = old_stdout

            # 保存结果
            runs_results.append(simulation_result['metrics'])

            # 更新进度
            print(f"\r    鲁棒性测试: {i+1}/{n_runs}", end="", flush=True)

        print()  # 换行

        # 恢复原始种子
        SeedManager.set_seed(base_seed)

        return runs_results

    def _run_sensitivity_test(self, scenario: Dict, perturbation_ratio: float = 0.1) -> Dict[str, Dict]:
        """运行敏感性测试（对每个参数施加扰动）

        Args:
            scenario: 场景配置（包含parameters）
            perturbation_ratio: 扰动比例，默认±10%

        Returns:
            敏感性测试结果，格式: {
                'param_name': {
                    'baseline': 基准值,
                    'perturbed_positive': 正扰动值,
                    'perturbed_negative': 负扰动值,
                    'result_baseline': 基准结果,
                    'result_positive': 正扰动结果,
                    'result_negative': 负扰动结果,
                    'sensitivity': 敏感性得分
                }
            }
        """
        sensitivity_results = {}
        params = scenario['parameters']

        # 临时禁用标准输出
        import sys
        import io

        # 对每个参数进行扰动测试
        testable_params = ['initial_capital_range', 'cooperation_threshold', 'vision_range']
        total_tests = 1 + len([p for p in testable_params if p in params]) * 2  # 1基准 + N参数×2扰动
        current_test = 0

        print(f"    敏感性测试: {current_test}/{total_tests} (基准)", end="", flush=True)

        # 重定向stdout
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()

        try:
            # 首先运行基准（baseline）
            self._initialize_simulation_components()
            # 设置静默模式
            self.env_agent.set_verbose(False)
            baseline_scenario = self.scenario.build_scenario_with_network(self.factory, params)
        finally:
            sys.stdout = old_stdout

        baseline_result = self._run_simulation(baseline_scenario['enterprises'], verbose=False)
        baseline_metric = baseline_result['metrics']['order_completion_rate']
        current_test += 1

        for param_name in testable_params:
            if param_name not in params:
                continue

            param_value = params[param_name]
            sensitivity_results[param_name] = {
                'baseline': param_value
            }

            # 正扰动 (+δ)
            print(f"\r    敏感性测试: {current_test}/{total_tests} ({param_name}+)", end="", flush=True)
            perturbed_params_pos = params.copy()
            if isinstance(param_value, list):
                # 范围参数 [min, max]
                perturbed_params_pos[param_name] = [
                    param_value[0] * (1 + perturbation_ratio),
                    param_value[1] * (1 + perturbation_ratio)
                ]
            else:
                # 单值参数
                perturbed_params_pos[param_name] = param_value * (1 + perturbation_ratio)

            # 重定向stdout
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            try:
                self._initialize_simulation_components()
                # 设置静默模式
                self.env_agent.set_verbose(False)
                pos_scenario = self.scenario.build_scenario_with_network(self.factory, perturbed_params_pos)
            finally:
                sys.stdout = old_stdout

            pos_result = self._run_simulation(pos_scenario['enterprises'], verbose=False)
            pos_metric = pos_result['metrics']['order_completion_rate']

            sensitivity_results[param_name]['perturbed_positive'] = perturbed_params_pos[param_name]
            sensitivity_results[param_name]['result_positive'] = pos_metric
            current_test += 1

            # 负扰动 (-δ)
            print(f"\r    敏感性测试: {current_test}/{total_tests} ({param_name}-)", end="", flush=True)
            perturbed_params_neg = params.copy()
            if isinstance(param_value, list):
                perturbed_params_neg[param_name] = [
                    param_value[0] * (1 - perturbation_ratio),
                    param_value[1] * (1 - perturbation_ratio)
                ]
            else:
                perturbed_params_neg[param_name] = param_value * (1 - perturbation_ratio)

            # 重定向stdout
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            try:
                self._initialize_simulation_components()
                # 设置静默模式
                self.env_agent.set_verbose(False)
                neg_scenario = self.scenario.build_scenario_with_network(self.factory, perturbed_params_neg)
            finally:
                sys.stdout = old_stdout

            neg_result = self._run_simulation(neg_scenario['enterprises'], verbose=False)
            neg_metric = neg_result['metrics']['order_completion_rate']

            sensitivity_results[param_name]['perturbed_negative'] = perturbed_params_neg[param_name]
            sensitivity_results[param_name]['result_negative'] = neg_metric
            current_test += 1

            # 计算敏感性: |Δ结果| / |Δ参数|
            # 使用平均变化率
            avg_result_change = (abs(pos_metric - baseline_metric) + abs(neg_metric - baseline_metric)) / 2
            sensitivity_score = avg_result_change / perturbation_ratio

            sensitivity_results[param_name]['result_baseline'] = baseline_metric
            sensitivity_results[param_name]['sensitivity'] = sensitivity_score

        print()  # 换行
        return sensitivity_results

    def run_multi_iteration(
        self,
        goal: str,
        constraints: Optional[Dict] = None,
        max_iterations: int = 3,
        convergence_enabled: bool = True,
        convergence_threshold: float = 0.01,
        convergence_window: int = 3
    ):
        """运行多轮迭代优化（支持收敛检测）

        Args:
            goal: 研究目标
            constraints: 约束条件
            max_iterations: 最大迭代次数（收敛前的上限）
            convergence_enabled: 是否启用收敛检测
            convergence_threshold: 收敛阈值（得分变化<此值时判定收敛）
            convergence_window: 收敛窗口（连续N次满足阈值才算收敛）
        """
        print("\n[6/8] 开始Multi-Agent协作...")
        print(f"  目标: {goal}")
        print(f"  最大迭代次数: {max_iterations}")
        if convergence_enabled:
            print(f"  收敛检测: 启用 (阈值={convergence_threshold}, 窗口={convergence_window})")
        else:
            print(f"  收敛检测: 禁用")

        if constraints is None:
            constraints = {
                'total_enterprises': 150,
                'simulation_duration': 21
            }

        # 运行多轮迭代
        converged = False
        convergence_count = 0

        for iteration in range(max_iterations):
            print(f"{'迭代 ' + str(iteration + 1):^20}")

            result = self.run_single_iteration(iteration, goal, constraints)
            self.iteration_history.append(result)

            # 检查收敛条件（需要至少2次迭代）
            if convergence_enabled and len(self.iteration_history) >= 2:
                converged, convergence_count = self._check_convergence(
                    convergence_threshold,
                    convergence_window,
                    convergence_count
                )

                if converged:
                    print(f"\n🎯 系统已收敛！连续{convergence_window}次迭代得分变化<{convergence_threshold}")
                    print(f"   提前停止于第{iteration + 1}次迭代（共{max_iterations}次）")
                    break

        if not converged and convergence_enabled:
            print(f"\n⚠️  达到最大迭代次数({max_iterations})，系统未完全收敛")
            print(f"   当前收敛进度: {convergence_count}/{convergence_window}次")

        print("\n[7/8] Multi-Agent协作完成！")

    def _check_convergence(
        self,
        threshold: float,
        window: int,
        current_count: int
    ) -> tuple[bool, int]:
        """检查系统是否收敛

        收敛标准：
        1. 综合得分变化率 < threshold
        2. 订单完成率变化 < threshold
        3. 企业存活率变化 < threshold/10
        4. 连续window次迭代满足上述条件

        Args:
            threshold: 收敛阈值
            window: 收敛窗口（连续N次满足条件）
            current_count: 当前已连续满足条件的次数

        Returns:
            (是否收敛, 更新后的连续次数)
        """
        if len(self.iteration_history) < 2:
            return False, 0

        # 获取最近两次迭代的结果
        prev_iter = self.iteration_history[-2]
        curr_iter = self.iteration_history[-1]

        prev_metrics = prev_iter['simulation_result']['metrics']
        curr_metrics = curr_iter['simulation_result']['metrics']
        prev_feedback = prev_iter['feedback']
        curr_feedback = curr_iter['feedback']

        # 计算各项指标的变化
        score_change = abs(curr_feedback['overall_score'] - prev_feedback['overall_score'])
        completion_change = abs(curr_metrics['order_completion_rate'] - prev_metrics['order_completion_rate'])
        survival_change = abs(curr_metrics['survival_rate'] - prev_metrics['survival_rate'])

        # 判断是否满足收敛条件
        score_converged = score_change < threshold
        completion_converged = completion_change < threshold
        survival_converged = survival_change < threshold / 10  # 存活率要求更严格

        all_converged = score_converged and completion_converged and survival_converged

        # 打印收敛进度
        print(f"\n  📈 收敛检测:")
        print(f"     综合得分变化: {score_change:.4f} {'✓' if score_converged else '✗'} (阈值: {threshold})")
        print(f"     订单完成率变化: {completion_change:.4f} {'✓' if completion_converged else '✗'} (阈值: {threshold})")
        print(f"     存活率变化: {survival_change:.4f} {'✓' if survival_converged else '✗'} (阈值: {threshold/10:.4f})")

        if all_converged:
            new_count = current_count + 1
            print(f"     ✓ 本次满足收敛条件 (连续: {new_count}/{window})")
            return new_count >= window, new_count
        else:
            print(f"     ✗ 本次未满足收敛条件 (重置计数)")
            return False, 0

    def generate_final_report(self):
        """生成最终报告"""
        print("\n[8/8] 生成最终报告...")

        # 清理iteration_history中的MultiLayerNetwork对象
        serializable_history = []
        for iteration in self.iteration_history:
            iter_copy = iteration.copy()

            # 如果有network_sequence，转换为可序列化格式
            if 'simulation_result' in iter_copy and 'network_sequence' in iter_copy['simulation_result']:
                network_seq = iter_copy['simulation_result']['network_sequence']
                if network_seq is not None:
                    # 使用新的序列化方法，保存完整的节点和边数据
                    iter_copy['simulation_result']['network_sequence'] = self._serialize_network_sequence(network_seq)

            serializable_history.append(iter_copy)

        report = {
            'system': 'CMSE Multi-Agent Collaboration',
            'timestamp': datetime.now().isoformat(),
            'total_iterations': len(serializable_history),
            'llm_enabled': self.enable_llm,
            'iterations': serializable_history,
            'summary': {
                'best_iteration': None,
                'best_score': 0.0,
                'improvement': 0.0
            }
        }

        # 找出最佳迭代
        if self.iteration_history:
            best_idx = 0
            best_score = self.iteration_history[0]['feedback']['overall_score']

            for i, iter_result in enumerate(self.iteration_history):
                score = iter_result['feedback']['overall_score']
                if score > best_score:
                    best_score = score
                    best_idx = i

            report['summary']['best_iteration'] = best_idx + 1
            report['summary']['best_score'] = best_score
            report['summary']['improvement'] = (
                best_score - self.iteration_history[0]['feedback']['overall_score']
            )

        # 保存报告
        results_dir = "results/multi_agent"
        os.makedirs(results_dir, exist_ok=True)
        output_file = os.path.join(results_dir, f"multi_agent_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        IOUtils.write_json(report, output_file)

        # 输出摘要
        print("\n" + "=" * 80)
        print(f"{'Multi-Agent 协作总结':^80}")
        print("=" * 80)
        print(f"\n总迭代: {report['total_iterations']}次 | 最佳: 第{report['summary']['best_iteration']}次 | 得分: {report['summary']['best_score']:.3f} | 提升: {report['summary']['improvement']:+.3f}")

        print(f"\n各迭代对比:")
        # 更新表头：包含候选池指标
        print(f"{'迭代':^6} {'订单完成率':^12} {'存活率':^10} {'协作':^8} {'企业数':^8} "
              f"{'综合得分':^10} {'敏感度':^10} {'鲁棒性':^10} {'离散度':^10} {'重叠度':^10} {'λ':^8}")
        print("-" * 120)

        for i, iter_result in enumerate(self.iteration_history):
            metrics = iter_result['simulation_result']['metrics']
            feedback = iter_result['feedback']
            score = feedback['overall_score']

            # 计算平均敏感度（从sensitivity字典中）
            sensitivity_dict = feedback.get('sensitivity', {})
            if isinstance(sensitivity_dict, dict) and sensitivity_dict:
                avg_sensitivity = np.mean(list(sensitivity_dict.values()))
            else:
                avg_sensitivity = feedback.get('sensitivity', 0.0)

            robustness = feedback.get('robustness', 0.0)
            lambda_val = iter_result['policy_update']['new_lambda']

            # 获取候选池验证数据
            pool_validation = iter_result.get('pool_validation', {})
            dispersion = pool_validation.get('dispersion', 0.0)
            overlap = pool_validation.get('overlap', 0.0)

            # 格式化输出，确保对齐
            print(f"{i+1:^6} "
                  f"{metrics['order_completion_rate']:^12.2%} "
                  f"{metrics['survival_rate']:^10.2%} "
                  f"{metrics['cooperation_count']:^8} "
                  f"{metrics['final_enterprise_count']:^8} "
                  f"{score:^10.3f} "
                  f"{avg_sensitivity:^10.3f} "
                  f"{robustness:^10.3f} "
                  f"{dispersion:^10.3f} "
                  f"{overlap:^10.3f} "
                  f"{lambda_val:^8.3f}")

        print("\n说明:")
        print("  • 敏感度: 参数对系统的影响程度（单方案）")
        print("  • 鲁棒性: 系统抗干扰能力（单方案）")
        print("  • 离散度: 候选方案多样性（候选池，越高越好）")
        print("  • 重叠度: 候选方案冗余度（候选池，越低越好）")
        print("  • λ: 策略学习率（逐渐衰减）")

        # 添加综合得分计算说明
        print(f"\n📊 综合质量得分计算公式:")
        print(f"   quality_score = 0.3×敏感性得分 + 0.4×鲁棒性得分 + 0.3×一致性得分")
        print(f"   其中:")
        print(f"   - 敏感性得分 = 1 - |敏感性 - 0.3| / 0.5  (适中为好)")
        print(f"   - 鲁棒性得分 = (订单完成率 + 存活率) / 2  (越高越好)")
        print(f"   - 一致性得分 = 1 - 离散度  (越高越好)")
        print(f"\n   三大质量指标:")
        print(f"   - 敏感性: 衡量系统对参数变化的响应程度")
        print(f"   - 鲁棒性: 衡量系统抗干扰能力")
        print(f"   - 离散度: 衡量结果一致性（越低越好）")

        # 显示最佳和最差迭代的得分分解
        if len(self.iteration_history) >= 2:
            best_idx = report['summary']['best_iteration'] - 1
            best_iter = self.iteration_history[best_idx]
            print(f"\n🏆 最佳迭代（第{best_idx+1}次）得分分解:")
            self._print_score_breakdown(best_iter)

            # 找出性能最差的迭代（订单完成率最低）
            worst_idx = min(range(len(self.iteration_history)),
                          key=lambda i: self.iteration_history[i]['simulation_result']['metrics']['order_completion_rate'])
            if worst_idx != best_idx:
                worst_iter = self.iteration_history[worst_idx]
                print(f"\n📉 性能最差迭代（第{worst_idx+1}次）得分分解:")
                self._print_score_breakdown(worst_iter)

        print(f"\n详细报告已保存到: {output_file}")
        print("\n" + "=" * 80)

        return report

    def _serialize_network_sequence(self, network_sequence):
        """将网络序列序列化为JSON可存储的格式

        Args:
            network_sequence: 网络序列字典 {time_key: network_data}

        Returns:
            可序列化的网络数据字典，包含：
            - total_snapshots: 快照总数
            - snapshots: {time_key: {nodes: [], edges: [], metadata: {}}}
        """
        if not network_sequence or not isinstance(network_sequence, dict):
            return None

        serialized = {
            'total_snapshots': len(network_sequence),
            'snapshots': {}
        }

        for time_key, network_data in network_sequence.items():
            if not network_data or 'network' not in network_data:
                continue

            network = network_data['network']

            # 序列化节点
            nodes = []
            if hasattr(network, 'layers'):
                # network.layers 是 Dict[LayerType, NetworkLayer]
                for layer_type, layer_obj in network.layers.items():
                    # layer_obj 是 NetworkLayer 对象，有 .nodes 属性
                    if hasattr(layer_obj, 'nodes'):
                        for node_id, node in layer_obj.nodes.items():
                            nodes.append({
                                'id': node_id,
                                'type': node.node_type.value if hasattr(node.node_type, 'value') else str(node.node_type),
                                'layer': node.layer.value if hasattr(node.layer, 'value') else str(node.layer),
                                'label': node.label,
                                'attributes': node.attributes
                            })

            # 序列化边
            edges = []
            if hasattr(network, 'layers'):
                # network.layers 是 Dict[LayerType, NetworkLayer]
                for layer_type, layer_obj in network.layers.items():
                    # layer_obj 是 NetworkLayer 对象，有 .edges 属性（列表）
                    if hasattr(layer_obj, 'edges'):
                        for edge in layer_obj.edges:
                            edges.append({
                                'source': edge.source,
                                'target': edge.target,
                                'relation': edge.relation.value if hasattr(edge.relation, 'value') else str(edge.relation),
                                'layer': edge.layer.value if hasattr(edge.layer, 'value') else str(edge.layer),
                                'weight': edge.weight,
                                'created_at': edge.created_at
                            })

            serialized['snapshots'][time_key] = {
                'nodes': nodes,
                'edges': edges,
                'metadata': network_data.get('metadata', {}),
                'num_nodes': len(nodes),
                'num_edges': len(edges)
            }

        return serialized

    def _extract_network_stats(self, network_sequence):
        """从网络序列中提取统计信息（用于JSON序列化）

        Args:
            network_sequence: 网络序列字典 {time_key: network_data}

        Returns:
            简化的统计信息字典
        """
        if not network_sequence or not isinstance(network_sequence, dict):
            return None

        stats = {}
        for time_key, network_data in network_sequence.items():
            if network_data and 'network' in network_data:
                network = network_data['network']
                # 提取基础统计（避免序列化整个NetworkX图）
                stats[time_key] = {
                    'num_nodes': network.number_of_nodes() if hasattr(network, 'number_of_nodes') else 0,
                    'num_edges': network.number_of_edges() if hasattr(network, 'number_of_edges') else 0,
                    'timestamp': network_data.get('timestamp', None),
                    'events_count': len(network_data.get('events', []))
                }

        return stats

    def _print_score_breakdown(self, iter_result: Dict):
        """打印得分分解（基于三大质量指标）

        Args:
            iter_result: 迭代结果字典
        """
        metrics = iter_result['simulation_result']['metrics']
        feedback = iter_result['feedback']

        # 三大质量指标（使用.get()提供默认值，避免KeyError）
        sensitivity = feedback.get('sensitivity', 0.0)
        robustness = feedback.get('robustness', 0.0)
        dispersion = feedback.get('dispersion', 0.0)

        # 归一化得分
        sensitivity_score = feedback.get('sensitivity_score', 1.0 - abs(sensitivity - 0.3) / 0.5)
        robustness_score = feedback.get('robustness_score', robustness)
        consistency_score = feedback.get('consistency_score', 1.0 - min(dispersion, 1.0))

        # 综合得分
        quality_score = feedback.get('quality_score', 0.0)

        print(f"   订单完成率: {metrics['order_completion_rate']:.2%}")
        print(f"   企业存活率: {metrics['survival_rate']:.2%}")
        print(f"   最终企业数: {metrics['final_enterprise_count']}/150")
        print(f"\n   三大质量指标:")
        print(f"   - 敏感性 = {sensitivity:.3f} → 得分 = {sensitivity_score:.3f}")
        print(f"   - 鲁棒性 = {robustness:.3f} → 得分 = {robustness_score:.3f}")
        print(f"   - 离散度 = {dispersion:.3f} → 一致性得分 = {consistency_score:.3f}")
        print(f"\n   综合质量得分:")
        print(f"   = 0.3×{sensitivity_score:.3f} + 0.4×{robustness_score:.3f} + 0.3×{consistency_score:.3f}")
        print(f"   = {quality_score:.3f}")
        print(f"\n   协作次数: {metrics['cooperation_count']}")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='CMSE Multi-Agent Collaboration System')
    parser.add_argument(
        '--goal',
        type=str,
        default='在不同市场环境下 采用不同的策略 有什么影响',
        help='研究目标 (default: 在不同市场环境下 采用不同的策略 有什么影响)'
    )
    parser.add_argument(
        '--iterations',
        type=int,
        default=10,
        help='最大迭代次数 (default: 10)'
    )
    parser.add_argument(
        '--no-llm',
        action='store_true',
        help='禁用LLM（使用随机模式）'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子 (default: 42)'
    )
    parser.add_argument(
        '--no-convergence',
        action='store_true',
        help='禁用收敛检测（运行完整的迭代次数）'
    )
    parser.add_argument(
        '--convergence-threshold',
        type=float,
        default=0.01,
        help='收敛阈值 (default: 0.01)'
    )
    parser.add_argument(
        '--convergence-window',
        type=int,
        default=3,
        help='收敛窗口：连续N次满足阈值才算收敛 (default: 3)'
    )

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    try:
        # 创建Multi-Agent系统
        system = MultiAgentCMSE(
            config_dir='configs',
            enable_llm=not args.no_llm
        )

        # 运行多轮迭代（支持收敛检测）
        system.run_multi_iteration(
            goal=args.goal,
            constraints={
                'total_enterprises': 150,
                'simulation_duration': 21
            },
            max_iterations=args.iterations,
            convergence_enabled=not args.no_convergence,
            convergence_threshold=args.convergence_threshold,
            convergence_window=args.convergence_window
        )

        # 生成最终报告
        system.generate_final_report()

        print("\n✓ Multi-Agent协作系统运行完成！")

    except KeyboardInterrupt:
        print("\n\n用户中断运行")
        sys.exit(0)

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
