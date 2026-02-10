# -*- coding: utf-8 -*-
# @Date    : 2026-02-09
# @Author  : AFlow-Improved
# @Desc    : Structured experience memory for search guidance

import json
import os
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from collections import defaultdict

from scripts.logs import logger


@dataclass
class ExperienceEntry:
    """经验条目"""
    modification: str
    before_score: float
    after_score: float
    delta: float
    task_type: str
    round_id: int
    parent_round: int
    error_analysis: str = ""
    timestamp: float = field(default_factory=time.time)


class StructuredExperience:
    """
    结构化经验记忆
    
    改进点：
    1. 区分有效/无效/条件有效的修改
    2. 支持LLM总结经验规律
    3. 提供针对性的修改建议
    """
    
    def __init__(self, experience_path: str = "structured_experience.json",
                 positive_threshold: float = 0.02,
                 negative_threshold: float = -0.02):
        """
        初始化
        
        Args:
            experience_path: 经验文件路径
            positive_threshold: 正向改进阈值
            negative_threshold: 负向改进阈值
        """
        self.experience_path = experience_path
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold
        
        # 分类存储
        self.effective: List[ExperienceEntry] = []      # 有效修改
        self.ineffective: List[ExperienceEntry] = []    # 无效修改
        self.conditional: List[ExperienceEntry] = []    # 条件有效
        
        # 按任务类型索引
        self.by_task: Dict[str, Dict[str, List[int]]] = defaultdict(
            lambda: {'effective': [], 'ineffective': [], 'conditional': []}
        )
        
        # 经验总结缓存
        self.insights: List[str] = []
        self.last_summarize_time: float = 0
        
        self._load()
    
    def _load(self):
        """从文件加载经验"""
        if os.path.exists(self.experience_path):
            try:
                with open(self.experience_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                self.effective = [ExperienceEntry(**e) for e in data.get('effective', [])]
                self.ineffective = [ExperienceEntry(**e) for e in data.get('ineffective', [])]
                self.conditional = [ExperienceEntry(**e) for e in data.get('conditional', [])]
                self.insights = data.get('insights', [])
                
                # 重建索引
                self._rebuild_index()
                
                logger.info(f"Loaded experience: {len(self.effective)} effective, "
                          f"{len(self.ineffective)} ineffective, {len(self.conditional)} conditional")
            except Exception as e:
                logger.error(f"Failed to load experience: {e}")
    
    def _rebuild_index(self):
        """重建任务类型索引"""
        self.by_task = defaultdict(lambda: {'effective': [], 'ineffective': [], 'conditional': []})
        
        for i, e in enumerate(self.effective):
            self.by_task[e.task_type]['effective'].append(i)
        for i, e in enumerate(self.ineffective):
            self.by_task[e.task_type]['ineffective'].append(i)
        for i, e in enumerate(self.conditional):
            self.by_task[e.task_type]['conditional'].append(i)
    
    def save(self):
        """保存经验到文件"""
        data = {
            'effective': [asdict(e) for e in self.effective],
            'ineffective': [asdict(e) for e in self.ineffective],
            'conditional': [asdict(e) for e in self.conditional],
            'insights': self.insights,
            'updated_at': time.time()
        }
        
        with open(self.experience_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def record(self, modification: str, before_score: float, after_score: float,
               task_type: str, round_id: int, parent_round: int,
               error_analysis: str = "") -> str:
        """
        记录一次修改经验
        
        Args:
            modification: 修改描述
            before_score: 修改前分数
            after_score: 修改后分数
            task_type: 任务类型
            round_id: 当前轮次
            parent_round: 父轮次
            error_analysis: 错误分析
        
        Returns:
            经验分类 ('effective', 'ineffective', 'conditional')
        """
        delta = after_score - before_score
        
        entry = ExperienceEntry(
            modification=modification,
            before_score=before_score,
            after_score=after_score,
            delta=delta,
            task_type=task_type,
            round_id=round_id,
            parent_round=parent_round,
            error_analysis=error_analysis
        )
        
        # 分类
        if delta > self.positive_threshold:
            category = 'effective'
            self.effective.append(entry)
            self.by_task[task_type]['effective'].append(len(self.effective) - 1)
        elif delta < self.negative_threshold:
            category = 'ineffective'
            self.ineffective.append(entry)
            self.by_task[task_type]['ineffective'].append(len(self.ineffective) - 1)
        else:
            category = 'conditional'
            self.conditional.append(entry)
            self.by_task[task_type]['conditional'].append(len(self.conditional) - 1)
        
        self.save()
        logger.info(f"Recorded {category} experience: {modification[:50]}... (delta={delta:+.4f})")
        
        return category
    
    def get_effective_modifications(self, task_type: str = None, 
                                    top_k: int = 5) -> List[ExperienceEntry]:
        """获取有效的修改"""
        if task_type:
            indices = self.by_task[task_type]['effective']
            entries = [self.effective[i] for i in indices if i < len(self.effective)]
        else:
            entries = self.effective.copy()
        
        entries.sort(key=lambda x: x.delta, reverse=True)
        return entries[:top_k]
    
    def get_ineffective_modifications(self, task_type: str = None,
                                      top_k: int = 5) -> List[ExperienceEntry]:
        """获取无效的修改"""
        if task_type:
            indices = self.by_task[task_type]['ineffective']
            entries = [self.ineffective[i] for i in indices if i < len(self.ineffective)]
        else:
            entries = self.ineffective.copy()
        
        entries.sort(key=lambda x: x.delta)  # 最差的排前面
        return entries[:top_k]
    
    def is_modification_tried(self, modification: str, task_type: str = None) -> Tuple[bool, Optional[str]]:
        """
        检查修改是否已尝试过
        
        Args:
            modification: 修改描述
            task_type: 任务类型
        
        Returns:
            (是否已尝试, 结果类别)
        """
        all_entries = self.effective + self.ineffective + self.conditional
        
        for entry in all_entries:
            if task_type and entry.task_type != task_type:
                continue
            if entry.modification.lower().strip() == modification.lower().strip():
                if entry in self.effective:
                    return True, 'effective'
                elif entry in self.ineffective:
                    return True, 'ineffective'
                else:
                    return True, 'conditional'
        
        return False, None
    
    async def summarize_insights(self, llm) -> List[str]:
        """
        用LLM总结经验规律
        
        Args:
            llm: LLM实例
        
        Returns:
            经验总结列表
        """
        if not self.effective and not self.ineffective:
            return ["暂无足够的经验数据"]
        
        # 格式化经验数据
        effective_text = "\n".join([
            f"- {e.modification} (Δ={e.delta:+.2%}, task={e.task_type})"
            for e in self.effective[-10:]
        ]) or "暂无"
        
        ineffective_text = "\n".join([
            f"- {e.modification} (Δ={e.delta:+.2%}, task={e.task_type})"
            for e in self.ineffective[-10:]
        ]) or "暂无"
        
        prompt = f"""分析以下工作流优化经验，总结3-5条规律：

## 有效的修改（提升性能）
{effective_text}

## 无效的修改（降低性能）
{ineffective_text}

请总结规律，格式：
1. [规律描述] - 证据：[相关修改]
2. ...

注意：关注修改类型（添加Review、使用Ensemble等）与效果的关系"""

        try:
            response = await llm(prompt)
            self.insights = [line.strip() for line in response.strip().split('\n') if line.strip()]
            self.last_summarize_time = time.time()
            self.save()
        except Exception as e:
            logger.error(f"Failed to summarize insights: {e}")
        
        return self.insights
    
    def format_for_prompt(self, task_type: str = None, 
                          include_insights: bool = True) -> str:
        """
        格式化经验为Prompt文本
        
        Args:
            task_type: 任务类型过滤
            include_insights: 是否包含经验总结
        
        Returns:
            格式化的文本
        """
        lines = []
        
        # 有效修改
        effective = self.get_effective_modifications(task_type, top_k=5)
        if effective:
            lines.append("## 推荐的修改方向（历史有效）")
            for e in effective:
                lines.append(f"- {e.modification} (提升 {e.delta:+.2%})")
        
        # 无效修改
        ineffective = self.get_ineffective_modifications(task_type, top_k=5)
        if ineffective:
            lines.append("\n## 避免的修改方向（历史无效）")
            for e in ineffective:
                lines.append(f"- {e.modification} (下降 {e.delta:+.2%})")
        
        # 经验总结
        if include_insights and self.insights:
            lines.append("\n## 经验总结")
            for insight in self.insights[:5]:
                lines.append(f"- {insight}")
        
        return '\n'.join(lines) if lines else "暂无历史经验"
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        all_entries = self.effective + self.ineffective + self.conditional
        
        if not all_entries:
            return {'total': 0}
        
        deltas = [e.delta for e in all_entries]
        
        return {
            'total': len(all_entries),
            'effective': len(self.effective),
            'ineffective': len(self.ineffective),
            'conditional': len(self.conditional),
            'avg_delta': sum(deltas) / len(deltas),
            'max_improvement': max(e.delta for e in self.effective) if self.effective else 0,
            'max_decline': min(e.delta for e in self.ineffective) if self.ineffective else 0,
            'by_task': {task: {k: len(v) for k, v in stats.items()} 
                       for task, stats in self.by_task.items()}
        }
