# -*- coding: utf-8 -*-
# @Date    : 2026-02-09
# @Author  : AFlow-Improved
# @Desc    : MCTS Tree implementation

import json
import os
from typing import List, Optional, Dict, Any, Tuple
from collections import defaultdict

from .node import MCTSNode
from scripts.logs import logger


class MCTSTree:
    """
    MCTS搜索树
    
    改进点：
    1. 维护完整的树结构，而不是扁平的轮次列表
    2. 支持标准的Select-Expand-Evaluate-Backpropagate流程
    3. 记录所有节点，支持去重和历史查询
    """
    
    def __init__(self, initial_workflow: str = "", initial_prompt: str = "",
                 c: float = 1.414, max_depth: int = 20):
        """
        初始化MCTS树
        
        Args:
            initial_workflow: 初始工作流代码
            initial_prompt: 初始Prompt代码
            c: UCB探索系数
            max_depth: 最大搜索深度
        """
        self.root = MCTSNode(
            workflow_code=initial_workflow,
            prompt_code=initial_prompt,
            round_id=1
        )
        self.c = c
        self.max_depth = max_depth
        
        # 节点索引
        self.all_nodes: Dict[str, MCTSNode] = {self.root.hash: self.root}
        self.round_to_node: Dict[int, MCTSNode] = {1: self.root}
        
        # 统计信息
        self.total_evaluations = 0
        self.best_score = 0.0
        self.best_node: Optional[MCTSNode] = None
    
    def select(self) -> MCTSNode:
        """
        选择阶段：从根节点开始，用UCB选择直到叶节点
        
        Returns:
            选中的叶节点
        """
        node = self.root
        
        while not node.is_leaf() and node.depth() < self.max_depth:
            # UCB选择最优子节点
            node = node.get_best_child(self.c)
        
        return node
    
    def select_with_prior(self, prior_scores: Dict[str, float]) -> MCTSNode:
        """
        带先验的选择：使用LLM评估的先验分数
        
        Args:
            prior_scores: 节点hash -> 先验分数的映射
        
        Returns:
            选中的叶节点
        """
        node = self.root
        
        while not node.is_leaf() and node.depth() < self.max_depth:
            best_child = None
            best_ucb = -float('inf')
            
            for child in node.children:
                prior = prior_scores.get(child.hash, 0.5)
                ucb = child.ucb_with_prior(self.c, prior)
                if ucb > best_ucb:
                    best_ucb = ucb
                    best_child = child
            
            node = best_child
        
        return node
    
    def expand(self, node: MCTSNode, new_workflows: List[Tuple[str, str, str]],
               start_round: int) -> List[MCTSNode]:
        """
        扩展阶段：为选中的节点添加子节点
        
        Args:
            node: 要扩展的节点
            new_workflows: [(workflow_code, prompt_code, modification), ...]
            start_round: 起始轮次ID
        
        Returns:
            新创建的子节点列表
        """
        new_nodes = []
        
        for i, (wf_code, prompt_code, modification) in enumerate(new_workflows):
            # 检查是否已存在
            temp_node = MCTSNode(workflow_code=wf_code, prompt_code=prompt_code)
            if temp_node.hash in self.all_nodes:
                logger.info(f"Workflow already exists, skipping: {modification[:50]}...")
                continue
            
            # 创建新节点
            child = node.add_child(
                workflow_code=wf_code,
                prompt_code=prompt_code,
                modification=modification,
                round_id=start_round + i
            )
            
            # 注册节点
            self.all_nodes[child.hash] = child
            self.round_to_node[child.round_id] = child
            new_nodes.append(child)
        
        return new_nodes
    
    def backpropagate(self, node: MCTSNode, score: float):
        """
        回溯阶段：从叶节点回溯到根，更新路径上所有节点
        
        Args:
            node: 评估的叶节点
            score: 评估得分
        """
        self.total_evaluations += 1
        
        # 更新最佳记录
        if score > self.best_score:
            self.best_score = score
            self.best_node = node
        
        # 回溯更新
        current = node
        while current is not None:
            current.update(score)
            current = current.parent
    
    def get_node_by_round(self, round_id: int) -> Optional[MCTSNode]:
        """通过轮次ID获取节点"""
        return self.round_to_node.get(round_id)
    
    def get_top_nodes(self, k: int = 5, metric: str = 'q_value') -> List[MCTSNode]:
        """
        获取得分最高的k个节点
        
        Args:
            k: 返回数量
            metric: 排序指标 ('q_value', 'visits', 'best_score')
        
        Returns:
            排序后的节点列表
        """
        nodes = list(self.all_nodes.values())
        
        if metric == 'q_value':
            nodes.sort(key=lambda n: n.q_value, reverse=True)
        elif metric == 'visits':
            nodes.sort(key=lambda n: n.visits, reverse=True)
        elif metric == 'best_score':
            nodes.sort(key=lambda n: max(n.scores) if n.scores else 0, reverse=True)
        
        return nodes[:k]
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取树的统计信息"""
        depths = [n.depth() for n in self.all_nodes.values()]
        scores = [n.q_value for n in self.all_nodes.values() if n.visits > 0]
        
        return {
            'total_nodes': len(self.all_nodes),
            'total_evaluations': self.total_evaluations,
            'max_depth': max(depths) if depths else 0,
            'avg_depth': sum(depths) / len(depths) if depths else 0,
            'best_score': self.best_score,
            'avg_score': sum(scores) / len(scores) if scores else 0,
            'best_round': self.best_node.round_id if self.best_node else None
        }
    
    def save(self, path: str):
        """保存树结构到文件"""
        data = {
            'statistics': self.get_statistics(),
            'nodes': [
                {
                    'round_id': node.round_id,
                    'hash': node.hash,
                    'parent_round': node.parent.round_id if node.parent else None,
                    'visits': node.visits,
                    'total_score': node.total_score,
                    'scores': node.scores,
                    'modification': node.modification,
                    'modification_path': node.modification_path
                }
                for node in self.all_nodes.values()
            ]
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def load_from_rounds(self, rounds_dir: str):
        """
        从原有的rounds目录结构加载，兼容原AFlow格式
        
        Args:
            rounds_dir: workflows目录路径
        """
        # 加载results.json获取分数信息
        results_path = os.path.join(rounds_dir, 'results.json')
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                results = json.load(f)
            
            # 按round分组统计
            round_scores = defaultdict(list)
            for r in results:
                round_scores[r['round']].append(r['score'])
        else:
            round_scores = {}
        
        # 加载各轮次的工作流
        for round_dir in sorted(os.listdir(rounds_dir)):
            if not round_dir.startswith('round_'):
                continue
            
            round_id = int(round_dir.split('_')[1])
            round_path = os.path.join(rounds_dir, round_dir)
            
            # 读取代码
            graph_path = os.path.join(round_path, 'graph.py')
            prompt_path = os.path.join(round_path, 'prompt.py')
            exp_path = os.path.join(round_path, 'experience.json')
            
            if not os.path.exists(graph_path):
                continue
            
            with open(graph_path, 'r') as f:
                workflow_code = f.read()
            
            prompt_code = ""
            if os.path.exists(prompt_path):
                with open(prompt_path, 'r') as f:
                    prompt_code = f.read()
            
            # 读取经验（获取父节点信息）
            parent_round = None
            modification = ""
            if os.path.exists(exp_path):
                with open(exp_path, 'r') as f:
                    exp = json.load(f)
                parent_round = exp.get('father node')
                modification = exp.get('modification', '')
            
            # 创建节点
            if round_id == 1:
                # 更新根节点
                self.root.workflow_code = workflow_code
                self.root.prompt_code = prompt_code
                if round_id in round_scores:
                    for score in round_scores[round_id]:
                        self.root.update(score)
            else:
                # 找到父节点
                parent_node = self.round_to_node.get(parent_round, self.root)
                
                # 创建新节点
                child = parent_node.add_child(
                    workflow_code=workflow_code,
                    prompt_code=prompt_code,
                    modification=modification,
                    round_id=round_id
                )
                
                # 注册
                self.all_nodes[child.hash] = child
                self.round_to_node[round_id] = child
                
                # 更新分数
                if round_id in round_scores:
                    for score in round_scores[round_id]:
                        self.backpropagate(child, score)
        
        logger.info(f"Loaded {len(self.all_nodes)} nodes from {rounds_dir}")
    
    def __repr__(self) -> str:
        stats = self.get_statistics()
        return (f"MCTSTree(nodes={stats['total_nodes']}, "
                f"best_score={stats['best_score']:.4f}, "
                f"evaluations={stats['total_evaluations']})")
