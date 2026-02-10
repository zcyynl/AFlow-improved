# -*- coding: utf-8 -*-
# @Date    : 2026-02-09
# @Author  : AFlow-Improved
# @Desc    : Performance predictor for fast workflow screening

import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import time

from scripts.async_llm import AsyncLLM
from scripts.logs import logger


@dataclass
class PredictionRecord:
    """预测记录"""
    workflow_hash: str
    predicted_score: float
    actual_score: Optional[float] = None
    prediction_time: float = field(default_factory=time.time)
    error: Optional[float] = None  # actual - predicted


class PerformancePredictor:
    """
    性能预测器
    
    改进点：
    1. 用in-context learning快速预测工作流性能
    2. 自动校准预测准确度
    3. 支持置信度评估
    """
    
    def __init__(self, llm: AsyncLLM, history_size: int = 20,
                 min_samples_for_prediction: int = 3):
        """
        初始化
        
        Args:
            llm: LLM实例
            history_size: 历史样本数量
            min_samples_for_prediction: 开始预测所需的最小样本数
        """
        self.llm = llm
        self.history_size = history_size
        self.min_samples_for_prediction = min_samples_for_prediction
        
        # 历史数据
        self.history: List[Tuple[str, float]] = []  # [(workflow_code, score), ...]
        self.predictions: Dict[str, PredictionRecord] = {}  # hash -> prediction
        
        # 校准参数
        self.bias: float = 0.0  # 预测偏差
        self.scale: float = 1.0  # 预测缩放
        
        # 统计
        self.total_predictions: int = 0
        self.total_evaluations: int = 0
        self.saved_evaluations: int = 0
    
    def add_observation(self, workflow_code: str, score: float, 
                        workflow_hash: str = None):
        """
        添加观测数据
        
        Args:
            workflow_code: 工作流代码
            score: 实际评估分数
            workflow_hash: 工作流哈希（可选）
        """
        # 添加到历史
        self.history.append((workflow_code, score))
        
        # 限制历史大小
        if len(self.history) > self.history_size * 2:
            # 保留高分和低分的样本
            sorted_history = sorted(self.history, key=lambda x: x[1], reverse=True)
            self.history = (
                sorted_history[:self.history_size // 2] +
                sorted_history[-self.history_size // 2:]
            )
        
        self.total_evaluations += 1
        
        # 更新预测记录
        if workflow_hash and workflow_hash in self.predictions:
            record = self.predictions[workflow_hash]
            record.actual_score = score
            record.error = score - record.predicted_score
            
            # 更新校准参数
            self._update_calibration()
    
    def _update_calibration(self):
        """更新校准参数"""
        errors = [
            r.error for r in self.predictions.values()
            if r.error is not None
        ]
        
        if len(errors) >= 5:
            # 计算偏差和缩放
            self.bias = sum(errors) / len(errors)
            
            # 计算绝对误差
            abs_errors = [abs(e) for e in errors]
            avg_abs_error = sum(abs_errors) / len(abs_errors)
            logger.info(f"Prediction calibration: bias={self.bias:.4f}, avg_error={avg_abs_error:.4f}")
    
    def _format_history(self, max_samples: int = 10) -> str:
        """格式化历史数据为Prompt"""
        if not self.history:
            return "暂无历史数据"
        
        # 选择代表性样本
        sorted_history = sorted(self.history, key=lambda x: x[1], reverse=True)
        
        # 取高分、中分、低分样本
        n = min(max_samples, len(sorted_history))
        step = max(1, len(sorted_history) // n)
        samples = [sorted_history[i * step] for i in range(n) if i * step < len(sorted_history)]
        
        lines = []
        for code, score in samples:
            # 截取代码摘要
            code_preview = code[:300] if len(code) > 300 else code
            lines.append(f"分数: {score:.2%}\n```python\n{code_preview}\n```\n")
        
        return '\n'.join(lines)
    
    async def predict(self, workflow_code: str, 
                      workflow_hash: str = None) -> Tuple[float, float]:
        """
        预测工作流性能
        
        Args:
            workflow_code: 工作流代码
            workflow_hash: 工作流哈希（用于缓存）
        
        Returns:
            (预测分数, 置信度)
        """
        if len(self.history) < self.min_samples_for_prediction:
            logger.info(f"Not enough history ({len(self.history)}/{self.min_samples_for_prediction}), skipping prediction")
            return 0.5, 0.0  # 默认中等分数，低置信度
        
        # 检查缓存
        if workflow_hash and workflow_hash in self.predictions:
            record = self.predictions[workflow_hash]
            return record.predicted_score, 0.8
        
        prompt = f"""你是一个工作流性能评估专家。

## 任务
根据历史数据，预测新工作流的性能分数（0-100）。

## 历史数据（工作流代码 -> 准确率）
{self._format_history()}

## 待预测的工作流
```python
{workflow_code[:600]}
```

## 分析要点
1. 工作流复杂度是否合适
2. 是否包含Review/Revise/Ensemble等有效模式
3. 与历史高分工作流的相似度

请只输出一个0-100的整数分数："""

        try:
            response = await self.llm(prompt)
            raw_score = float(response.strip()) / 100.0
            
            # 应用校准
            calibrated_score = raw_score - self.bias
            calibrated_score = max(0.0, min(1.0, calibrated_score))
            
            # 计算置信度（基于历史数据量）
            confidence = min(0.9, len(self.history) / 20)
            
            self.total_predictions += 1
            
            # 记录预测
            if workflow_hash:
                self.predictions[workflow_hash] = PredictionRecord(
                    workflow_hash=workflow_hash,
                    predicted_score=calibrated_score
                )
            
            return calibrated_score, confidence
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return 0.5, 0.0
    
    def should_full_evaluate(self, predicted_score: float, 
                            confidence: float,
                            threshold: float = 0.6,
                            confidence_threshold: float = 0.5) -> bool:
        """
        判断是否需要完整评估
        
        Args:
            predicted_score: 预测分数
            confidence: 置信度
            threshold: 分数阈值
            confidence_threshold: 置信度阈值
        
        Returns:
            是否需要完整评估
        """
        # 低置信度时总是评估
        if confidence < confidence_threshold:
            return True
        
        # 预测分数高于阈值时评估
        if predicted_score >= threshold:
            return True
        
        # 否则跳过
        self.saved_evaluations += 1
        return False
    
    async def rank_candidates(self, candidates: List[Tuple[str, str]],
                             top_k: int = 3) -> List[Tuple[str, str, float]]:
        """
        对候选工作流排序
        
        Args:
            candidates: [(workflow_code, hash), ...]
            top_k: 返回数量
        
        Returns:
            [(workflow_code, hash, predicted_score), ...] 按分数降序
        """
        predictions = []
        
        for code, wf_hash in candidates:
            score, confidence = await self.predict(code, wf_hash)
            predictions.append((code, wf_hash, score, confidence))
        
        # 按分数排序
        predictions.sort(key=lambda x: x[2], reverse=True)
        
        # 返回top-k
        return [(code, wf_hash, score) for code, wf_hash, score, _ in predictions[:top_k]]
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        # 计算预测误差统计
        errors = [
            r.error for r in self.predictions.values()
            if r.error is not None
        ]
        
        error_stats = {}
        if errors:
            error_stats = {
                'mean_error': sum(errors) / len(errors),
                'mean_abs_error': sum(abs(e) for e in errors) / len(errors),
                'max_error': max(errors),
                'min_error': min(errors)
            }
        
        return {
            'history_size': len(self.history),
            'total_predictions': self.total_predictions,
            'total_evaluations': self.total_evaluations,
            'saved_evaluations': self.saved_evaluations,
            'savings_rate': self.saved_evaluations / max(1, self.total_predictions),
            'calibration': {
                'bias': self.bias,
                'scale': self.scale
            },
            'error_stats': error_stats
        }
