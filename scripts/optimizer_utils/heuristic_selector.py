# -*- coding: utf-8 -*-
# @Date    : 2026-02-28
# @Desc    : 启发式选择器——基于历史经验指导 MCTS 搜索方向

import math
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class HeuristicSelector:
    """
    启发式选择器：基于历史成功/失败经验，从候选工作流中选出最有潜力的 k 个。

    评分由三部分组成：
    1. 基础分       —— 历史评估得分
    2. 模式匹配奖惩 —— 与成功/失败模式的关键词重叠情况
    3. 多样性奖励   —— 避免已选候选过于相似（UCB 风格探索）
    """

    def __init__(self, experience_utils=None):
        """
        Args:
            experience_utils: EnhancedExperienceUtils 实例（可选，仅用于日志/扩展）
        """
        self.experience_utils = experience_utils
        self._selection_history: List[Dict[str, Any]] = []  # 选择历史，用于统计

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def select_best_candidates(
        self,
        top_rounds: List[Dict[str, Any]],
        experience: Dict[str, Any],
        k: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        从 top_rounds 中选出最有潜力的 k 个候选工作流。

        Args:
            top_rounds:  历史 top-k 工作流列表，每个元素为 dict（至少含 'score'、'modification'）
            experience:  处理后的经验数据（EnhancedExperienceUtils.process_experience 的返回值）
            k:           要选出的数量

        Returns:
            选中的候选列表（长度 ≤ k）
        """
        if not top_rounds:
            return []

        k = min(k, len(top_rounds))
        selected: List[Dict[str, Any]] = []

        # 为每个候选计算初始启发式分数
        scored = [
            (candidate, self._calculate_heuristic_score(candidate, experience))
            for candidate in top_rounds
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        # 贪心选择：每次选当前分数最高的，并给剩余候选加多样性奖励后重排
        remaining = scored[:]
        while len(selected) < k and remaining:
            # 按当前分数 + 多样性奖励排序
            remaining.sort(
                key=lambda x: x[1] + self._diversity_bonus(x[0], selected),
                reverse=True,
            )
            best_candidate, best_score = remaining.pop(0)
            selected.append(best_candidate)
            logger.info(
                f"[HeuristicSelector] selected candidate score={best_score:.4f} "
                f"mod={str(best_candidate.get('modification', ''))[:60]}"
            )

        # 记录本次选择
        self._selection_history.append(
            {"selected_count": len(selected), "pool_size": len(top_rounds), "k": k}
        )
        return selected

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _calculate_heuristic_score(
        self, round_data: Dict[str, Any], experience: Dict[str, Any]
    ) -> float:
        """
        计算候选的启发式分数。

        组成：
        - base_score:     round_data['score']（原始评估分）
        - pattern_score:  成功模式加分 − 失败模式减分
        - ucb_bonus:      UCB 探索奖励（visit_count 少的加分）
        """
        base_score = float(round_data.get("score", 0.0))

        # 从全局经验中提取成功/失败模式
        global_exp = experience.get("_global", {})
        success_patterns: Dict[str, int] = global_exp.get("success_patterns", {})
        failure_patterns: Dict[str, int] = global_exp.get("failure_patterns", {})

        modification = str(round_data.get("modification", "")).lower()

        pattern_score = 0.0
        for pattern, count in success_patterns.items():
            if pattern.lower() in modification:
                pattern_score += count * 0.05   # 成功模式加分
        for pattern, count in failure_patterns.items():
            if pattern.lower() in modification:
                pattern_score -= count * 0.05   # 失败模式减分

        # UCB 风格探索奖励：访问次数少的候选获得加分
        visit_count = int(round_data.get("visit_count", 1))
        total_visits = max(sum(
            int(r.get("visit_count", 1)) for r in [round_data]
        ), 1)
        ucb_bonus = 0.1 * math.sqrt(math.log(total_visits + 1) / (visit_count + 1))

        return base_score + pattern_score + ucb_bonus

    def _diversity_bonus(
        self, candidate: Dict[str, Any], selected: List[Dict[str, Any]]
    ) -> float:
        """
        多样性奖励：若候选与已选中的 modification 文本高度相似，则惩罚（返回负值）。

        相似度 = Jaccard 相似系数（基于词级别 token 集合）。
        """
        if not selected:
            return 0.0

        cand_tokens = set(str(candidate.get("modification", "")).lower().split())
        if not cand_tokens:
            return 0.0

        max_similarity = 0.0
        for sel in selected:
            sel_tokens = set(str(sel.get("modification", "")).lower().split())
            if not sel_tokens:
                continue
            intersection = len(cand_tokens & sel_tokens)
            union = len(cand_tokens | sel_tokens)
            similarity = intersection / union if union > 0 else 0.0
            max_similarity = max(max_similarity, similarity)

        # 相似度越高，惩罚越大（最多 -0.3）
        return -0.3 * max_similarity

    # ------------------------------------------------------------------
    # 统计接口
    # ------------------------------------------------------------------

    def get_statistics(self) -> Dict[str, Any]:
        """返回选择历史统计信息"""
        if not self._selection_history:
            return {"total_selections": 0}

        total = len(self._selection_history)
        avg_selected = sum(h["selected_count"] for h in self._selection_history) / total
        avg_pool = sum(h["pool_size"] for h in self._selection_history) / total

        return {
            "total_selections": total,
            "avg_selected_count": round(avg_selected, 2),
            "avg_pool_size": round(avg_pool, 2),
            "history": self._selection_history,
        }

    def reset_history(self) -> None:
        """清空选择历史"""
        self._selection_history = []
