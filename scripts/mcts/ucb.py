# -*- coding: utf-8 -*-
# @Date    : 2026-02-09
# @Author  : AFlow-Improved
# @Desc    : Enhanced UCB with LLM prior

import math
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

from .node import MCTSNode
from scripts.async_llm import AsyncLLM
from scripts.logs import logger


@dataclass
class UCBConfig:
    """UCB配置"""
    c: float = 1.414  # 探索系数
    prior_weight: float = 0.3  # LLM先验权重
    use_prior: bool = True  # 是否使用LLM先验
    prior_cache_size: int = 100  # 先验缓存大小


class EnhancedUCB:
    """
    增强的UCB选择策略
    
    改进点：
    1. 支持LLM先验评估
    2. 缓存先验结果避免重复调用
    3. 支持多种选择策略
    """
    
    def __init__(self, llm: Optional[AsyncLLM] = None, config: Optional[UCBConfig] = None):
        """
        初始化
        
        Args:
            llm: LLM实例，用于计算先验
            config: UCB配置
        """
        self.llm = llm
        self.config = config or UCBConfig()
        self.prior_cache: Dict[str, float] = {}
    
    async def compute_prior(self, node: MCTSNode, 
                           experience_summary: str = "") -> float:
        """
        用LLM评估节点的改进潜力
        
        Args:
            node: 要评估的节点
            experience_summary: 历史经验摘要
        
        Returns:
            先验分数 (0-1)
        """
        if not self.config.use_prior or self.llm is None:
            return 0.5
        
        # 检查缓存
        if node.hash in self.prior_cache:
            return self.prior_cache[node.hash]
        
        # 构建评估Prompt
        workflow_preview = node.workflow_code[:800] if len(node.workflow_code) > 800 else node.workflow_code
        
        prompt = f"""你是一个工作流优化专家。请评估以下工作流的改进潜力。

## 工作流代码
```python
{workflow_preview}
```

## 当前状态
- 访问次数: {node.visits}
- 平均得分: {node.q_value:.4f}
- 修改路径: {' -> '.join(node.modification_path[-3:]) if node.modification_path else '初始版本'}

## 历史经验
{experience_summary if experience_summary else '暂无历史经验'}

## 评估标准
- 10分: 结构简单清晰，有明显的改进空间（如缺少Review/Revise等关键步骤）
- 7分: 结构合理，但可以尝试添加Ensemble或优化Prompt
- 5分: 结构较完整，改进空间有限
- 3分: 结构复杂，可能过度设计
- 0分: 已知效果差或结构有问题

请只输出一个0-10的整数分数："""

        try:
            response = await self.llm(prompt)
            score = float(response.strip()) / 10.0
            score = max(0.0, min(1.0, score))  # 限制在0-1之间
        except Exception as e:
            logger.warning(f"Failed to compute prior: {e}")
            score = 0.5
        
        # 更新缓存
        self.prior_cache[node.hash] = score
        
        # 限制缓存大小
        if len(self.prior_cache) > self.config.prior_cache_size:
            # 删除最旧的一半
            keys = list(self.prior_cache.keys())
            for key in keys[:len(keys)//2]:
                del self.prior_cache[key]
        
        return score
    
    def compute_ucb(self, node: MCTSNode, parent_visits: int,
                    prior: float = 0.5) -> float:
        """
        计算带先验的UCB值
        
        Args:
            node: 节点
            parent_visits: 父节点访问次数
            prior: LLM先验分数
        
        Returns:
            UCB值
        """
        if node.visits == 0:
            return float('inf')
        
        c = self.config.c
        w = self.config.prior_weight if self.config.use_prior else 0
        
        # Q值（exploitation）
        q = node.q_value
        
        # 探索项（exploration）
        if parent_visits > 0:
            exploration = c * math.sqrt(math.log(parent_visits) / node.visits)
        else:
            exploration = 0
        
        # 先验项
        prior_term = w * prior
        
        return q + exploration + prior_term
    
    async def select_best(self, nodes: List[MCTSNode], 
                         parent_visits: int,
                         experience_summary: str = "") -> MCTSNode:
        """
        选择UCB值最高的节点
        
        Args:
            nodes: 候选节点列表
            parent_visits: 父节点访问次数
            experience_summary: 历史经验摘要
        
        Returns:
            选中的节点
        """
        if not nodes:
            raise ValueError("Empty node list")
        
        if len(nodes) == 1:
            return nodes[0]
        
        best_node = None
        best_ucb = -float('inf')
        
        for node in nodes:
            # 计算先验
            if self.config.use_prior:
                prior = await self.compute_prior(node, experience_summary)
            else:
                prior = 0.5
            
            # 计算UCB
            ucb = self.compute_ucb(node, parent_visits, prior)
            
            if ucb > best_ucb:
                best_ucb = ucb
                best_node = node
        
        return best_node
    
    def select_best_sync(self, nodes: List[MCTSNode],
                        parent_visits: int,
                        priors: Optional[Dict[str, float]] = None) -> MCTSNode:
        """
        同步版本的选择（使用预计算的先验）
        
        Args:
            nodes: 候选节点列表
            parent_visits: 父节点访问次数
            priors: 预计算的先验分数
        
        Returns:
            选中的节点
        """
        if not nodes:
            raise ValueError("Empty node list")
        
        priors = priors or {}
        
        best_node = None
        best_ucb = -float('inf')
        
        for node in nodes:
            prior = priors.get(node.hash, 0.5)
            ucb = self.compute_ucb(node, parent_visits, prior)
            
            if ucb > best_ucb:
                best_ucb = ucb
                best_node = node
        
        return best_node
    
    def select_probabilistic(self, nodes: List[MCTSNode],
                            parent_visits: int,
                            temperature: float = 1.0,
                            priors: Optional[Dict[str, float]] = None) -> MCTSNode:
        """
        概率选择（UCB值转换为概率）
        
        Args:
            nodes: 候选节点列表
            parent_visits: 父节点访问次数
            temperature: 温度参数，越高越随机
            priors: 预计算的先验分数
        
        Returns:
            选中的节点
        """
        import random
        
        if not nodes:
            raise ValueError("Empty node list")
        
        priors = priors or {}
        
        # 计算UCB值
        ucb_values = []
        for node in nodes:
            prior = priors.get(node.hash, 0.5)
            ucb = self.compute_ucb(node, parent_visits, prior)
            # 处理inf
            if ucb == float('inf'):
                ucb = 1000.0  # 大值但不是inf
            ucb_values.append(ucb)
        
        # 转换为概率（softmax）
        max_ucb = max(ucb_values)
        exp_values = [math.exp((u - max_ucb) / temperature) for u in ucb_values]
        sum_exp = sum(exp_values)
        probs = [e / sum_exp for e in exp_values]
        
        # 采样
        r = random.random()
        cumsum = 0
        for node, p in zip(nodes, probs):
            cumsum += p
            if r <= cumsum:
                return node
        
        return nodes[-1]
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'cache_size': len(self.prior_cache),
            'config': {
                'c': self.config.c,
                'prior_weight': self.config.prior_weight,
                'use_prior': self.config.use_prior
            }
        }
