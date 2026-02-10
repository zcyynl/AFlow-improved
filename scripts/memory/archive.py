# -*- coding: utf-8 -*-
# @Date    : 2026-02-09
# @Author  : AFlow-Improved
# @Desc    : Workflow archive for cross-task knowledge transfer

import json
import os
import time
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict

from scripts.logs import logger


@dataclass
class WorkflowEntry:
    """工作流存档条目"""
    code: str
    prompt: str
    task_type: str
    score: float
    pattern: str
    modifications: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


class WorkflowArchive:
    """
    工作流存档
    
    改进点：
    1. 支持跨任务知识迁移
    2. 自动提取设计模式
    3. 智能检索相似工作流
    """
    
    def __init__(self, archive_path: str = "workflow_archive.json",
                 min_score: float = 0.6):
        """
        初始化
        
        Args:
            archive_path: 存档文件路径
            min_score: 最低存档分数阈值
        """
        self.archive_path = archive_path
        self.min_score = min_score
        self.workflows: List[WorkflowEntry] = []
        self.patterns: Dict[str, List[int]] = {}  # pattern -> workflow indices
        
        self._load()
    
    def _load(self):
        """从文件加载存档"""
        if os.path.exists(self.archive_path):
            try:
                with open(self.archive_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                self.workflows = [
                    WorkflowEntry(**w) for w in data.get('workflows', [])
                ]
                self.patterns = data.get('patterns', {})
                
                logger.info(f"Loaded {len(self.workflows)} workflows from archive")
            except Exception as e:
                logger.error(f"Failed to load archive: {e}")
                self.workflows = []
                self.patterns = {}
    
    def save(self):
        """保存存档到文件"""
        data = {
            'workflows': [asdict(w) for w in self.workflows],
            'patterns': self.patterns,
            'updated_at': time.time()
        }
        
        with open(self.archive_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def extract_pattern(self, workflow_code: str) -> str:
        """
        从工作流代码中提取设计模式
        
        Args:
            workflow_code: 工作流代码
        
        Returns:
            设计模式字符串
        """
        patterns = []
        code_lower = workflow_code.lower()
        
        # 检测常见模式
        pattern_keywords = {
            'Generate': ['generate', 'custom'],
            'Review': ['review'],
            'Revise': ['revise'],
            'Ensemble': ['ensemble', 'sc_ensemble', 'md_ensemble'],
            'CoT': ['chain of thought', 'step by step', 'let\'s think'],
            'Programmer': ['programmer', 'exec_code'],
            'Test': ['test(', 'test_'],
            'Loop': ['for ', 'while '],
            'Conditional': ['if ', 'elif ', 'else:'],
            'Retry': ['retry', 'for _ in range']
        }
        
        for pattern, keywords in pattern_keywords.items():
            if any(kw in code_lower for kw in keywords):
                patterns.append(pattern)
        
        # 检测复杂度
        if code_lower.count('await') >= 3:
            patterns.append('Multi-Step')
        
        return '-'.join(patterns) if patterns else 'Simple'
    
    def add(self, code: str, prompt: str, task_type: str, score: float,
            modifications: List[str] = None, metadata: Dict[str, Any] = None) -> bool:
        """
        添加工作流到存档
        
        Args:
            code: 工作流代码
            prompt: Prompt代码
            task_type: 任务类型
            score: 性能分数
            modifications: 修改历史
            metadata: 额外元数据
        
        Returns:
            是否成功添加
        """
        if score < self.min_score:
            logger.info(f"Score {score:.4f} below threshold {self.min_score}, not archiving")
            return False
        
        pattern = self.extract_pattern(code)
        
        entry = WorkflowEntry(
            code=code,
            prompt=prompt,
            task_type=task_type,
            score=score,
            pattern=pattern,
            modifications=modifications or [],
            metadata=metadata or {}
        )
        
        # 检查是否已存在相似工作流
        for existing in self.workflows:
            if existing.code == code and existing.task_type == task_type:
                # 更新分数
                if score > existing.score:
                    existing.score = score
                    existing.timestamp = time.time()
                    logger.info(f"Updated existing workflow score to {score:.4f}")
                return False
        
        # 添加新工作流
        idx = len(self.workflows)
        self.workflows.append(entry)
        
        # 更新模式索引
        if pattern not in self.patterns:
            self.patterns[pattern] = []
        self.patterns[pattern].append(idx)
        
        self.save()
        logger.info(f"Added workflow to archive: task={task_type}, pattern={pattern}, score={score:.4f}")
        
        return True
    
    def get_similar(self, task_type: str, top_k: int = 3) -> List[WorkflowEntry]:
        """
        获取相似任务的工作流
        
        Args:
            task_type: 任务类型
            top_k: 返回数量
        
        Returns:
            工作流列表
        """
        # 1. 优先返回同类任务的工作流
        same_task = [w for w in self.workflows if w.task_type == task_type]
        same_task.sort(key=lambda x: x.score, reverse=True)
        
        result = same_task[:top_k]
        
        # 2. 如果不够，补充其他高分工作流
        if len(result) < top_k:
            other = [w for w in self.workflows if w.task_type != task_type]
            other.sort(key=lambda x: x.score, reverse=True)
            result.extend(other[:top_k - len(result)])
        
        return result
    
    def get_by_pattern(self, pattern: str, task_type: str = None,
                       top_k: int = 3) -> List[WorkflowEntry]:
        """
        按设计模式获取工作流
        
        Args:
            pattern: 设计模式
            task_type: 可选的任务类型过滤
            top_k: 返回数量
        
        Returns:
            工作流列表
        """
        # 获取匹配模式的工作流
        indices = self.patterns.get(pattern, [])
        workflows = [self.workflows[i] for i in indices if i < len(self.workflows)]
        
        # 过滤任务类型
        if task_type:
            workflows = [w for w in workflows if w.task_type == task_type]
        
        # 按分数排序
        workflows.sort(key=lambda x: x.score, reverse=True)
        
        return workflows[:top_k]
    
    def get_effective_patterns(self, task_type: str) -> List[Dict[str, Any]]:
        """
        获取对该任务类型有效的设计模式
        
        Args:
            task_type: 任务类型
        
        Returns:
            按效果排序的模式列表
        """
        pattern_stats = {}
        
        for w in self.workflows:
            if w.task_type == task_type:
                if w.pattern not in pattern_stats:
                    pattern_stats[w.pattern] = {'scores': [], 'count': 0}
                pattern_stats[w.pattern]['scores'].append(w.score)
                pattern_stats[w.pattern]['count'] += 1
        
        # 计算统计信息
        results = []
        for pattern, stats in pattern_stats.items():
            scores = stats['scores']
            results.append({
                'pattern': pattern,
                'count': stats['count'],
                'avg_score': sum(scores) / len(scores),
                'max_score': max(scores),
                'min_score': min(scores)
            })
        
        # 按平均分排序
        results.sort(key=lambda x: x['avg_score'], reverse=True)
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取存档统计信息"""
        if not self.workflows:
            return {'total': 0}
        
        task_counts = {}
        pattern_counts = {}
        scores = []
        
        for w in self.workflows:
            task_counts[w.task_type] = task_counts.get(w.task_type, 0) + 1
            pattern_counts[w.pattern] = pattern_counts.get(w.pattern, 0) + 1
            scores.append(w.score)
        
        return {
            'total': len(self.workflows),
            'by_task': task_counts,
            'by_pattern': pattern_counts,
            'avg_score': sum(scores) / len(scores),
            'max_score': max(scores),
            'min_score': min(scores)
        }
    
    def format_for_prompt(self, workflows: List[WorkflowEntry], 
                          max_code_length: int = 500) -> str:
        """
        格式化工作流列表为Prompt文本
        
        Args:
            workflows: 工作流列表
            max_code_length: 代码最大长度
        
        Returns:
            格式化的文本
        """
        if not workflows:
            return "暂无参考工作流"
        
        lines = []
        for i, w in enumerate(workflows, 1):
            code_preview = w.code[:max_code_length]
            if len(w.code) > max_code_length:
                code_preview += "\n... (truncated)"
            
            lines.append(f"""
### 参考 {i}: {w.pattern} (Score: {w.score:.2%})
任务类型: {w.task_type}
```python
{code_preview}
```
""")
        
        return '\n'.join(lines)
