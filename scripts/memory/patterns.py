# -*- coding: utf-8 -*-
# @Date    : 2026-02-09
# @Author  : AFlow-Improved
# @Desc    : Design pattern library for workflow optimization

import json
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from scripts.logs import logger


@dataclass
class DesignPattern:
    """设计模式定义"""
    name: str
    description: str
    template: str  # 代码模板
    applicable_tasks: List[str]  # 适用的任务类型
    avg_improvement: float = 0.0  # 平均提升
    usage_count: int = 0


class PatternLibrary:
    """
    设计模式库
    
    预定义的有效工作流设计模式，帮助引导搜索方向
    """
    
    # 预定义模式
    BUILTIN_PATTERNS = {
        'Generate-Review-Revise': DesignPattern(
            name='Generate-Review-Revise',
            description='生成初稿 -> 审查发现问题 -> 修正问题',
            template='''
solution = await self.custom(input=problem, instruction=prompt_custom.GENERATE_PROMPT)
review = await self.review(problem=problem, solution=solution['response'])
if not review.get('review_result', True):
    solution = await self.revise(
        problem=problem, 
        solution=solution['response'], 
        feedback=review.get('feedback', '')
    )
return solution['response']
''',
            applicable_tasks=['math', 'code', 'qa'],
            avg_improvement=0.05
        ),
        
        'Self-Consistency-Ensemble': DesignPattern(
            name='Self-Consistency-Ensemble',
            description='多次生成 -> 投票选择最一致的答案',
            template='''
solutions = []
for _ in range(3):
    sol = await self.custom(input=problem, instruction=prompt_custom.GENERATE_PROMPT)
    solutions.append(sol['response'])
result = await self.sc_ensemble(solutions=solutions, problem=problem)
return result['response']
''',
            applicable_tasks=['math', 'qa'],
            avg_improvement=0.08
        ),
        
        'Chain-of-Thought': DesignPattern(
            name='Chain-of-Thought',
            description='引导模型逐步推理',
            template='''
# Prompt中加入: "Let's think step by step"
solution = await self.custom(
    input=problem, 
    instruction=prompt_custom.COT_PROMPT  # 包含step-by-step引导
)
return solution['response']
''',
            applicable_tasks=['math', 'qa'],
            avg_improvement=0.03
        ),
        
        'Code-Execute-Verify': DesignPattern(
            name='Code-Execute-Verify',
            description='生成代码 -> 执行 -> 验证结果',
            template='''
result = await self.programmer(problem=problem, analysis="Solve step by step")
if result.get('output'):
    return result['output']
else:
    # Fallback to direct generation
    solution = await self.custom(input=problem, instruction=prompt_custom.GENERATE_PROMPT)
    return solution['response']
''',
            applicable_tasks=['math', 'code'],
            avg_improvement=0.10
        ),
        
        'Test-Debug-Loop': DesignPattern(
            name='Test-Debug-Loop',
            description='生成代码 -> 测试 -> 根据错误修正',
            template='''
solution = await self.custom_code_generate(
    problem=problem, 
    entry_point=entry_point,
    instruction=prompt_custom.CODE_PROMPT
)
test_result = await self.test(
    problem=problem, 
    solution=solution['response'], 
    entry_point=entry_point
)
return test_result['solution']
''',
            applicable_tasks=['code'],
            avg_improvement=0.12
        ),
        
        'Multi-Perspective-Ensemble': DesignPattern(
            name='Multi-Perspective-Ensemble',
            description='从多个角度生成答案，然后综合',
            template='''
perspectives = [
    prompt_custom.PERSPECTIVE_1,  # e.g., "作为数学家..."
    prompt_custom.PERSPECTIVE_2,  # e.g., "作为程序员..."
    prompt_custom.PERSPECTIVE_3   # e.g., "用最简单的方法..."
]
solutions = []
for perspective in perspectives:
    sol = await self.custom(input=problem, instruction=perspective)
    solutions.append(sol['response'])
result = await self.md_ensemble(solutions=solutions, problem=problem)
return result['solution']
''',
            applicable_tasks=['math', 'qa'],
            avg_improvement=0.06
        ),
        
        'Iterative-Refinement': DesignPattern(
            name='Iterative-Refinement',
            description='多轮迭代优化答案',
            template='''
solution = await self.custom(input=problem, instruction=prompt_custom.GENERATE_PROMPT)
for _ in range(2):
    review = await self.review(problem=problem, solution=solution['response'])
    if review.get('review_result', True):
        break
    solution = await self.revise(
        problem=problem,
        solution=solution['response'],
        feedback=review.get('feedback', '')
    )
return solution['response']
''',
            applicable_tasks=['math', 'code', 'qa'],
            avg_improvement=0.07
        )
    }
    
    def __init__(self, custom_patterns_path: str = None):
        """
        初始化
        
        Args:
            custom_patterns_path: 自定义模式文件路径
        """
        self.patterns: Dict[str, DesignPattern] = dict(self.BUILTIN_PATTERNS)
        self.custom_patterns_path = custom_patterns_path
        
        if custom_patterns_path and os.path.exists(custom_patterns_path):
            self._load_custom_patterns()
    
    def _load_custom_patterns(self):
        """加载自定义模式"""
        try:
            with open(self.custom_patterns_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            for name, info in data.items():
                self.patterns[name] = DesignPattern(
                    name=name,
                    description=info.get('description', ''),
                    template=info.get('template', ''),
                    applicable_tasks=info.get('applicable_tasks', []),
                    avg_improvement=info.get('avg_improvement', 0),
                    usage_count=info.get('usage_count', 0)
                )
            
            logger.info(f"Loaded {len(data)} custom patterns")
        except Exception as e:
            logger.error(f"Failed to load custom patterns: {e}")
    
    def get_applicable_patterns(self, task_type: str) -> List[DesignPattern]:
        """
        获取适用于指定任务类型的模式
        
        Args:
            task_type: 任务类型
        
        Returns:
            适用的模式列表
        """
        return [
            p for p in self.patterns.values()
            if task_type in p.applicable_tasks
        ]
    
    def get_pattern(self, name: str) -> Optional[DesignPattern]:
        """获取指定名称的模式"""
        return self.patterns.get(name)
    
    def get_top_patterns(self, task_type: str = None, 
                         top_k: int = 3) -> List[DesignPattern]:
        """
        获取效果最好的模式
        
        Args:
            task_type: 可选的任务类型过滤
            top_k: 返回数量
        
        Returns:
            按效果排序的模式列表
        """
        patterns = list(self.patterns.values())
        
        if task_type:
            patterns = [p for p in patterns if task_type in p.applicable_tasks]
        
        patterns.sort(key=lambda p: p.avg_improvement, reverse=True)
        return patterns[:top_k]
    
    def update_statistics(self, pattern_name: str, improvement: float):
        """
        更新模式统计信息
        
        Args:
            pattern_name: 模式名称
            improvement: 本次使用的提升
        """
        if pattern_name in self.patterns:
            p = self.patterns[pattern_name]
            # 移动平均更新
            p.avg_improvement = (p.avg_improvement * p.usage_count + improvement) / (p.usage_count + 1)
            p.usage_count += 1
    
    def format_for_prompt(self, task_type: str, top_k: int = 3) -> str:
        """
        格式化模式为Prompt文本
        
        Args:
            task_type: 任务类型
            top_k: 返回数量
        
        Returns:
            格式化的文本
        """
        patterns = self.get_top_patterns(task_type, top_k)
        
        if not patterns:
            return "暂无推荐的设计模式"
        
        lines = ["## 推荐的设计模式"]
        
        for i, p in enumerate(patterns, 1):
            lines.append(f"""
### {i}. {p.name} (平均提升: {p.avg_improvement:+.1%})
**描述**: {p.description}
**代码模板**:
```python
{p.template.strip()}
```
""")
        
        return '\n'.join(lines)
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'total_patterns': len(self.patterns),
            'builtin': len(self.BUILTIN_PATTERNS),
            'custom': len(self.patterns) - len(self.BUILTIN_PATTERNS),
            'patterns': {
                name: {
                    'avg_improvement': p.avg_improvement,
                    'usage_count': p.usage_count,
                    'applicable_tasks': p.applicable_tasks
                }
                for name, p in self.patterns.items()
            }
        }
