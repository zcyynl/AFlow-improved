# -*- coding: utf-8 -*-
# @Date    : 2026-02-26
# @Author  : AFlow-Enhanced
# @Desc    : 深度经验积累机制 - 从失败中学习

import json
import os
from collections import defaultdict
from typing import Dict, List, Optional, Any

from scripts.logs import logger
from scripts.utils.common import read_json_file, write_json_file

# 延迟导入，避免循环依赖
def create_llm_instance(config):
    from scripts.async_llm import create_llm_instance as _create
    return _create(config)


class EnhancedExperienceUtils:
    """
    增强版经验工具：不只记录成功/失败，还分析原因、提取教训
    
    核心改进：
    1. 失败原因分析（failure_analysis）
    2. 经验教训提取（lesson_learned）
    3. 适用场景标注（applicable_scenarios）
    4. 跨轮次知识迁移（cross_round_transfer）
    """
    
    def __init__(self, root_path: str, llm_config: dict = None):
        self.root_path = root_path
        self.llm_config = llm_config
        self.llm = None
        if llm_config:
            self.llm = create_llm_instance(llm_config)
    
    def load_experience(self, path=None, mode: str = "Graph") -> Dict:
        """加载并处理所有轮次的经验数据"""
        if mode == "Graph":
            rounds_dir = os.path.join(self.root_path, "workflows")
        else:
            rounds_dir = path

        experience_data = defaultdict(lambda: {
            "score": None, 
            "success": {}, 
            "failure": {},
            "lessons": [],  # 新增：总结的教训
            "patterns": {}  # 新增：成功/失败模式
        })

        for round_dir in os.listdir(rounds_dir):
            if os.path.isdir(os.path.join(rounds_dir, round_dir)) and round_dir.startswith("round_"):
                round_path = os.path.join(rounds_dir, round_dir)
                try:
                    round_number = int(round_dir.split("_")[1])
                    json_file_path = os.path.join(round_path, "experience.json")
                    if os.path.exists(json_file_path):
                        data = read_json_file(json_file_path, encoding="utf-8")
                        father_node = data.get("father node", round_number)

                        if experience_data[father_node]["score"] is None:
                            experience_data[father_node]["score"] = data.get("before")

                        # 增强版：包含更多信息
                        exp_entry = {
                            "modification": data.get("modification", ""),
                            "score": data.get("after"),
                            "failure_analysis": data.get("failure_analysis", ""),
                            "lesson_learned": data.get("lesson_learned", ""),
                            "applicable_scenarios": data.get("applicable_scenarios", [])
                        }

                        if data.get("succeed"):
                            experience_data[father_node]["success"][round_number] = exp_entry
                        else:
                            experience_data[father_node]["failure"][round_number] = exp_entry
                            
                except Exception as e:
                    logger.info(f"Error processing {round_dir}: {str(e)}")

        # 提取跨轮次的经验教训
        experience_data = dict(experience_data)
        self._extract_global_lessons(experience_data)

        output_path = os.path.join(rounds_dir, "processed_experience.json")
        with open(output_path, "w", encoding="utf-8") as outfile:
            json.dump(experience_data, outfile, indent=4, ensure_ascii=False)

        logger.info(f"Enhanced experience data saved to {output_path}")
        return experience_data

    def _extract_global_lessons(self, experience_data: Dict):
        """从所有经验中提取全局教训"""
        all_failures = []
        all_successes = []
        
        for round_id, data in experience_data.items():
            for fail_round, fail_data in data.get("failure", {}).items():
                all_failures.append({
                    "round": fail_round,
                    "parent": round_id,
                    **fail_data
                })
            for succ_round, succ_data in data.get("success", {}).items():
                all_successes.append({
                    "round": succ_round,
                    "parent": round_id,
                    **succ_data
                })
        
        # 分析失败模式
        failure_patterns = self._analyze_patterns(all_failures, "failure")
        success_patterns = self._analyze_patterns(all_successes, "success")
        
        # 存储到全局经验
        experience_data["_global"] = {
            "failure_patterns": failure_patterns,
            "success_patterns": success_patterns,
            "total_failures": len(all_failures),
            "total_successes": len(all_successes)
        }
    
    def _analyze_patterns(self, entries: List[Dict], pattern_type: str) -> Dict:
        """分析成功/失败模式"""
        patterns = defaultdict(int)
        
        keywords = {
            "ensemble": ["ensemble", "投票", "集成"],
            "review": ["review", "审查", "检查"],
            "revise": ["revise", "修改", "修复"],
            "retry": ["retry", "重试", "循环"],
            "decompose": ["分解", "拆分", "子任务"],
            "prompt_change": ["prompt", "提示词", "指令"]
        }
        
        for entry in entries:
            mod = entry.get("modification", "").lower()
            for pattern_name, words in keywords.items():
                if any(word in mod for word in words):
                    patterns[pattern_name] += 1
        
        return dict(patterns)

    def format_experience(self, processed_experience: Dict, sample_round: int) -> str:
        """格式化经验，用于指导下一轮优化"""
        experience_data = processed_experience.get(sample_round)
        global_data = processed_experience.get("_global", {})
        
        experience = f"## 经验总结 (基于 Round {sample_round})\n\n"
        
        if experience_data:
            experience += f"**原始分数**: {experience_data['score']}\n\n"
            
            # 失败教训（更详细）
            if experience_data.get("failure"):
                experience += "### ❌ 失败的尝试（绝对禁止重复）\n\n"
                for key, value in experience_data["failure"].items():
                    experience += f"- **修改**: {value['modification']}\n"
                    experience += f"  - 结果分数: {value['score']}\n"
                    if value.get('failure_analysis'):
                        experience += f"  - 失败原因: {value['failure_analysis']}\n"
                    if value.get('lesson_learned'):
                        experience += f"  - 教训: {value['lesson_learned']}\n"
                    experience += "\n"
            
            # 成功经验
            if experience_data.get("success"):
                experience += "### ✅ 成功的尝试（可以参考）\n\n"
                for key, value in experience_data["success"].items():
                    experience += f"- **修改**: {value['modification']} → 分数提升到 {value['score']}\n"
        
        # 全局模式（跨轮次的经验）
        if global_data:
            experience += "\n### 📊 全局经验模式\n\n"
            
            fail_patterns = global_data.get("failure_patterns", {})
            if fail_patterns:
                experience += "**容易失败的操作**:\n"
                for pattern, count in sorted(fail_patterns.items(), key=lambda x: -x[1])[:3]:
                    experience += f"- {pattern}: 失败 {count} 次\n"
            
            succ_patterns = global_data.get("success_patterns", {})
            if succ_patterns:
                experience += "\n**容易成功的操作**:\n"
                for pattern, count in sorted(succ_patterns.items(), key=lambda x: -x[1])[:3]:
                    experience += f"- {pattern}: 成功 {count} 次\n"
        
        experience += "\n\n**重要提醒**: 必须从根本上改变思路，不要重复失败的修改！\n"
        
        return experience

    def check_modification(self, processed_experience: Dict, modification: str, sample_round: int) -> bool:
        """检查修改是否与历史重复"""
        experience_data = processed_experience.get(sample_round)
        if experience_data:
            # 检查失败历史
            for key, value in experience_data.get("failure", {}).items():
                if self._is_similar_modification(value.get("modification", ""), modification):
                    logger.info(f"修改与失败历史相似，拒绝: {modification}")
                    return False
            # 检查成功历史（避免重复）
            for key, value in experience_data.get("success", {}).items():
                if self._is_similar_modification(value.get("modification", ""), modification):
                    logger.info(f"修改与成功历史相似，拒绝: {modification}")
                    return False
            return True
        return True
    
    def _is_similar_modification(self, mod1: str, mod2: str, threshold: float = 0.7) -> bool:
        """判断两个修改是否相似（简单的关键词匹配）"""
        if not mod1 or not mod2:
            return False
        
        words1 = set(mod1.lower().split())
        words2 = set(mod2.lower().split())
        
        if not words1 or not words2:
            return mod1.lower() == mod2.lower()
        
        intersection = words1 & words2
        union = words1 | words2
        
        similarity = len(intersection) / len(union) if union else 0
        return similarity >= threshold

    def create_experience_data(self, sample: Dict, modification: str) -> Dict:
        """创建增强版经验数据结构"""
        return {
            "father node": sample["round"],
            "modification": modification,
            "before": sample["score"],
            "after": None,
            "succeed": None,
            # 新增字段
            "failure_analysis": "",
            "lesson_learned": "",
            "applicable_scenarios": []
        }

    async def analyze_failure(self, graph_code: str, prompt: str, 
                               error_cases: List[Dict], modification: str) -> Dict:
        """
        用 LLM 分析失败原因（核心创新点）
        
        Args:
            graph_code: 当前工作流代码
            prompt: 当前使用的 prompt
            error_cases: 出错的案例
            modification: 本轮的修改
            
        Returns:
            包含失败分析的字典
        """
        if not self.llm:
            return {
                "failure_analysis": "无法分析（LLM 未配置）",
                "lesson_learned": "",
                "applicable_scenarios": []
            }
        
        analysis_prompt = f"""你是一个工作流优化专家。请分析以下工作流为什么效果不好。

## 工作流代码
```python
{graph_code[:2000]}  # 截断避免太长
```

## 本轮修改
{modification}

## 出错的案例（部分）
{json.dumps(error_cases[:3], ensure_ascii=False, indent=2)}

请分析：
1. **失败原因**：为什么这个修改没有提升效果？（1-2句话）
2. **经验教训**：从这次失败中学到什么？（1句话）
3. **适用场景**：这种修改可能适用于什么场景？（列出1-2个）

请用 JSON 格式返回：
```json
{{
    "failure_analysis": "...",
    "lesson_learned": "...",
    "applicable_scenarios": ["场景1", "场景2"]
}}
```
"""
        
        try:
            response = await self.llm(analysis_prompt)
            # 解析 JSON
            import re
            json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except Exception as e:
            logger.error(f"分析失败原因出错: {e}")
        
        return {
            "failure_analysis": "分析失败",
            "lesson_learned": "",
            "applicable_scenarios": []
        }

    def update_experience(self, directory: str, experience: Dict, avg_score: float,
                          graph_code: str = "", prompt: str = "", 
                          error_cases: List[Dict] = None):
        """更新经验数据（增强版）"""
        experience["after"] = avg_score
        experience["succeed"] = bool(avg_score > experience["before"])
        
        # 如果失败，尝试分析原因
        if not experience["succeed"] and self.llm and error_cases:
            import asyncio
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            
            analysis = loop.run_until_complete(
                self.analyze_failure(
                    graph_code, prompt, error_cases, experience["modification"]
                )
            )
            experience.update(analysis)
        
        write_json_file(
            os.path.join(directory, "experience.json"), 
            experience, 
            encoding="utf-8", 
            indent=4
        )
        
        logger.info(f"经验已保存: succeed={experience['succeed']}, "
                   f"score={experience['before']}->{experience['after']}")


# 向后兼容：保留原类名
ExperienceUtils = EnhancedExperienceUtils
