# -*- coding: utf-8 -*-
# @Date    : 2026-02-09
# @Author  : AFlow-Improved
# @Desc    : Error analyzer for targeted workflow improvements

import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from collections import Counter

from scripts.async_llm import AsyncLLM
from scripts.logs import logger


@dataclass
class ErrorSample:
    """错误样本"""
    input: str
    expected: str
    actual: str
    reasoning: str = ""
    error_type: str = ""


@dataclass
class ErrorAnalysisResult:
    """错误分析结果"""
    total_samples: int
    error_count: int
    error_rate: float
    error_types: Dict[str, int]
    common_patterns: List[str]
    suggestions: List[str]
    raw_analysis: str = ""


class ErrorAnalyzer:
    """
    错误分析器
    
    改进点：
    1. 细粒度错误分类
    2. 识别错误模式
    3. 生成针对性改进建议
    """
    
    ERROR_TYPES = [
        'calculation_error',      # 计算错误
        'reasoning_error',        # 推理错误
        'understanding_error',    # 理解错误
        'format_error',          # 格式错误
        'incomplete_answer',     # 答案不完整
        'hallucination',         # 幻觉/编造
        'code_syntax_error',     # 代码语法错误
        'code_logic_error',      # 代码逻辑错误
        'timeout',               # 超时
        'other'                  # 其他
    ]
    
    def __init__(self, llm: AsyncLLM):
        """
        初始化
        
        Args:
            llm: LLM实例
        """
        self.llm = llm
    
    def _parse_log_data(self, log_data: Any) -> List[Dict[str, Any]]:
        """解析日志数据"""
        if isinstance(log_data, str):
            try:
                log_data = json.loads(log_data)
            except:
                return []
        
        if isinstance(log_data, dict):
            return [log_data]
        elif isinstance(log_data, list):
            return log_data
        
        return []
    
    def _extract_errors(self, log_data: Any) -> List[ErrorSample]:
        """从日志中提取错误样本"""
        samples = self._parse_log_data(log_data)
        errors = []
        
        for sample in samples:
            # 检查是否有score字段，score < 1表示有错误
            score = sample.get('score', 1)
            if score < 1:
                errors.append(ErrorSample(
                    input=str(sample.get('input', sample.get('question', '')))[:500],
                    expected=str(sample.get('expected', sample.get('gold', '')))[:200],
                    actual=str(sample.get('output', sample.get('prediction', '')))[:200],
                    reasoning=str(sample.get('reasoning', ''))[:300]
                ))
        
        return errors
    
    async def classify_error(self, error: ErrorSample) -> str:
        """
        分类单个错误
        
        Args:
            error: 错误样本
        
        Returns:
            错误类型
        """
        prompt = f"""分类以下错误的类型。

## 输入
{error.input[:300]}

## 期望输出
{error.expected}

## 实际输出
{error.actual}

## 错误类型选项
1. calculation_error - 数学计算错误
2. reasoning_error - 逻辑推理错误
3. understanding_error - 问题理解错误
4. format_error - 输出格式错误
5. incomplete_answer - 答案不完整
6. hallucination - 编造事实
7. code_syntax_error - 代码语法错误
8. code_logic_error - 代码逻辑错误
9. timeout - 执行超时
10. other - 其他

请只输出错误类型名称（如 calculation_error）："""

        try:
            response = await self.llm(prompt)
            error_type = response.strip().lower()
            
            # 验证是否是有效类型
            if error_type in self.ERROR_TYPES:
                return error_type
            
            # 尝试匹配
            for et in self.ERROR_TYPES:
                if et in error_type or error_type in et:
                    return et
            
            return 'other'
        except Exception as e:
            logger.warning(f"Error classification failed: {e}")
            return 'other'
    
    async def analyze(self, workflow_code: str, 
                      log_data: Any,
                      max_samples: int = 10) -> ErrorAnalysisResult:
        """
        分析工作流的错误模式
        
        Args:
            workflow_code: 工作流代码
            log_data: 评估日志数据
            max_samples: 最大分析样本数
        
        Returns:
            错误分析结果
        """
        # 提取错误样本
        errors = self._extract_errors(log_data)
        
        if not errors:
            return ErrorAnalysisResult(
                total_samples=len(self._parse_log_data(log_data)),
                error_count=0,
                error_rate=0.0,
                error_types={},
                common_patterns=[],
                suggestions=[]
            )
        
        # 限制分析样本数
        analyze_errors = errors[:max_samples]
        
        # 分类错误
        error_types = Counter()
        for error in analyze_errors:
            error_type = await self.classify_error(error)
            error.error_type = error_type
            error_types[error_type] += 1
        
        # 估算总体错误类型分布
        total_samples = len(self._parse_log_data(log_data))
        scale = len(errors) / len(analyze_errors) if analyze_errors else 1
        scaled_types = {k: int(v * scale) for k, v in error_types.items()}
        
        # 用LLM分析共性问题和建议
        patterns, suggestions, raw_analysis = await self._analyze_patterns(
            workflow_code, analyze_errors, error_types
        )
        
        return ErrorAnalysisResult(
            total_samples=total_samples,
            error_count=len(errors),
            error_rate=len(errors) / total_samples if total_samples > 0 else 0,
            error_types=scaled_types,
            common_patterns=patterns,
            suggestions=suggestions,
            raw_analysis=raw_analysis
        )
    
    async def _analyze_patterns(self, workflow_code: str,
                               errors: List[ErrorSample],
                               error_types: Counter) -> tuple:
        """分析错误模式并生成建议"""
        # 格式化错误样本
        error_text = ""
        for i, e in enumerate(errors[:5], 1):
            error_text += f"""
### 错误 {i} ({e.error_type})
输入: {e.input[:150]}...
期望: {e.expected[:100]}
实际: {e.actual[:100]}
"""
        
        # 格式化错误类型统计
        type_stats = "\n".join([f"- {t}: {c}个" for t, c in error_types.most_common()])
        
        prompt = f"""分析以下工作流的错误模式，并给出改进建议。

## 工作流代码
```python
{workflow_code[:800]}
```

## 错误类型统计
{type_stats}

## 错误样本
{error_text}

## 分析任务
1. 找出错误的共性原因（2-3条）
2. 针对主要错误类型，给出具体的工作流改进建议（2-3条）

## 输出格式
### 共性问题
1. [问题描述]
2. [问题描述]

### 改进建议
1. [具体建议，如：添加Review步骤检查计算]
2. [具体建议]
"""

        try:
            response = await self.llm(prompt)
            
            # 解析响应
            patterns = []
            suggestions = []
            
            lines = response.strip().split('\n')
            section = None
            
            for line in lines:
                line = line.strip()
                if '共性问题' in line:
                    section = 'patterns'
                elif '改进建议' in line:
                    section = 'suggestions'
                elif line and line[0].isdigit() and section:
                    content = line.lstrip('0123456789.').strip()
                    if section == 'patterns':
                        patterns.append(content)
                    else:
                        suggestions.append(content)
            
            return patterns, suggestions, response
            
        except Exception as e:
            logger.error(f"Pattern analysis failed: {e}")
            return [], [], ""
    
    def format_for_prompt(self, result: ErrorAnalysisResult) -> str:
        """
        格式化错误分析结果为Prompt文本
        
        Args:
            result: 错误分析结果
        
        Returns:
            格式化的文本
        """
        if result.error_count == 0:
            return "暂无错误分析数据"
        
        lines = [f"## 错误分析 (错误率: {result.error_rate:.1%})"]
        
        # 错误类型
        if result.error_types:
            lines.append("\n### 主要错误类型")
            for error_type, count in sorted(result.error_types.items(), 
                                           key=lambda x: x[1], reverse=True):
                lines.append(f"- {error_type}: {count}个")
        
        # 共性问题
        if result.common_patterns:
            lines.append("\n### 共性问题")
            for pattern in result.common_patterns:
                lines.append(f"- {pattern}")
        
        # 改进建议
        if result.suggestions:
            lines.append("\n### 建议的改进方向")
            for i, suggestion in enumerate(result.suggestions, 1):
                lines.append(f"{i}. {suggestion}")
        
        return '\n'.join(lines)
    
    def get_priority_improvements(self, result: ErrorAnalysisResult) -> List[str]:
        """
        获取优先改进方向
        
        Args:
            result: 错误分析结果
        
        Returns:
            优先改进建议列表
        """
        if not result.error_types:
            return []
        
        # 根据错误类型给出默认建议
        default_suggestions = {
            'calculation_error': '添加代码执行验证（Programmer）或多次计算取一致结果（Ensemble）',
            'reasoning_error': '添加逐步推理引导（Chain-of-Thought）和Review步骤',
            'understanding_error': '优化问题理解的Prompt，添加问题复述步骤',
            'format_error': '添加Format算子规范输出格式',
            'incomplete_answer': '添加完整性检查的Review步骤',
            'hallucination': '添加事实核查步骤或使用代码验证',
            'code_syntax_error': '添加语法检查和Test步骤',
            'code_logic_error': '添加Test步骤验证代码逻辑',
            'timeout': '简化工作流复杂度，减少迭代次数'
        }
        
        improvements = []
        for error_type, count in sorted(result.error_types.items(),
                                       key=lambda x: x[1], reverse=True)[:3]:
            if error_type in default_suggestions:
                improvements.append(default_suggestions[error_type])
        
        # 添加自定义建议
        improvements.extend(result.suggestions[:2])
        
        return improvements[:5]
