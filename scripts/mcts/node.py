# -*- coding: utf-8 -*-
# @Date    : 2026-02-09
# @Author  : AFlow-Improved
# @Desc    : MCTS Node implementation

import math
import hashlib
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field


@dataclass
class MCTSNode:
    """
    MCTS节点，表示搜索树中的一个工作流状态
    
    改进点：
    1. 实现真正的树结构（原AFlow只是扁平的轮次列表）
    2. 支持UCB计算和回溯更新
    3. 记录完整的修改路径
    """
    workflow_code: str
    prompt_code: str = ""
    parent: Optional['MCTSNode'] = None
    children: List['MCTSNode'] = field(default_factory=list)
    
    # 统计信息
    visits: int = 0
    total_score: float = 0.0
    scores: List[float] = field(default_factory=list)  # 所有评估分数
    
    # 元信息
    round_id: int = 0
    modification: str = ""  # 从父节点到此节点的修改描述
    modification_path: List[str] = field(default_factory=list)  # 完整修改路径
    
    # 缓存
    _hash: Optional[str] = None
    
    def __post_init__(self):
        if self.parent and self.modification:
            self.modification_path = self.parent.modification_path + [self.modification]
    
    @property
    def q_value(self) -> float:
        """平均得分（exploitation项）"""
        if self.visits == 0:
            return 0.0
        return self.total_score / self.visits
    
    @property
    def score_std(self) -> float:
        """得分标准差，用于评估稳定性"""
        if len(self.scores) < 2:
            return 0.0
        mean = sum(self.scores) / len(self.scores)
        variance = sum((s - mean) ** 2 for s in self.scores) / len(self.scores)
        return math.sqrt(variance)
    
    @property
    def hash(self) -> str:
        """工作流代码的哈希值，用于去重"""
        if self._hash is None:
            content = self.workflow_code + self.prompt_code
            self._hash = hashlib.md5(content.encode()).hexdigest()
        return self._hash
    
    def ucb(self, c: float = 1.414, parent_visits: Optional[int] = None) -> float:
        """
        计算UCB值
        
        UCB = Q + c * sqrt(ln(N) / n)
        
        Args:
            c: 探索系数，默认sqrt(2)
            parent_visits: 父节点访问次数，如果为None则从parent获取
        
        Returns:
            UCB值
        """
        if self.visits == 0:
            return float('inf')  # 未访问节点优先探索
        
        if parent_visits is None:
            parent_visits = self.parent.visits if self.parent else self.visits
        
        if parent_visits == 0:
            return self.q_value
        
        exploitation = self.q_value
        exploration = c * math.sqrt(math.log(parent_visits) / self.visits)
        
        return exploitation + exploration
    
    def ucb_with_prior(self, c: float = 1.414, prior: float = 0.0, 
                       prior_weight: float = 0.3) -> float:
        """
        带先验的UCB值
        
        UCB = Q + c * sqrt(ln(N) / n) + w * prior
        
        Args:
            c: 探索系数
            prior: LLM评估的先验分数（0-1）
            prior_weight: 先验权重
        
        Returns:
            增强的UCB值
        """
        base_ucb = self.ucb(c)
        if base_ucb == float('inf'):
            return float('inf')
        return base_ucb + prior_weight * prior
    
    def update(self, score: float):
        """
        更新节点统计信息
        
        Args:
            score: 评估得分
        """
        self.visits += 1
        self.total_score += score
        self.scores.append(score)
    
    def add_child(self, workflow_code: str, prompt_code: str = "",
                  modification: str = "", round_id: int = 0) -> 'MCTSNode':
        """
        添加子节点
        
        Args:
            workflow_code: 工作流代码
            prompt_code: Prompt代码
            modification: 修改描述
            round_id: 轮次ID
        
        Returns:
            新创建的子节点
        """
        child = MCTSNode(
            workflow_code=workflow_code,
            prompt_code=prompt_code,
            parent=self,
            round_id=round_id,
            modification=modification
        )
        self.children.append(child)
        return child
    
    def get_best_child(self, c: float = 1.414) -> Optional['MCTSNode']:
        """获取UCB值最高的子节点"""
        if not self.children:
            return None
        return max(self.children, key=lambda n: n.ucb(c))
    
    def get_most_visited_child(self) -> Optional['MCTSNode']:
        """获取访问次数最多的子节点（用于最终选择）"""
        if not self.children:
            return None
        return max(self.children, key=lambda n: n.visits)
    
    def is_leaf(self) -> bool:
        """是否为叶节点"""
        return len(self.children) == 0
    
    def is_root(self) -> bool:
        """是否为根节点"""
        return self.parent is None
    
    def depth(self) -> int:
        """节点深度"""
        return len(self.modification_path)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典，用于序列化"""
        return {
            'round_id': self.round_id,
            'visits': self.visits,
            'total_score': self.total_score,
            'q_value': self.q_value,
            'modification': self.modification,
            'modification_path': self.modification_path,
            'num_children': len(self.children),
            'hash': self.hash
        }
    
    def __repr__(self) -> str:
        return (f"MCTSNode(round={self.round_id}, visits={self.visits}, "
                f"q={self.q_value:.4f}, children={len(self.children)})")
