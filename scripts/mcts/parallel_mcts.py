# -*- coding: utf-8 -*-
# @Date    : 2026-02-28
# @Desc    : 并行化 MCTS 评估（多 Worker 同时评估候选工作流）

import asyncio
from typing import List, Dict, Any, Optional

from scripts.logs import logger


class ParallelMCTS:
    """
    并行化 MCTS 搜索：多 Worker 并发评估候选工作流。

    原来是逐个评估（串行），改为 asyncio.gather 并发评估，
    把"一个一个等"变成"一批一批等"，大幅减少总用时。
    """

    def __init__(self, num_workers: int = 3):
        """
        Args:
            num_workers: 并行 Worker 数量（同时评估的候选数上限）
        """
        self.num_workers = num_workers
        self._semaphore: Optional[asyncio.Semaphore] = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        """懒加载 Semaphore（必须在 event loop 内创建）"""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.num_workers)
        return self._semaphore

    async def parallel_expand(
        self, candidates: List[Dict[str, Any]], evaluator
    ) -> List[Dict[str, Any]]:
        """
        并行评估多个候选工作流。

        Args:
            candidates: 候选列表，每个元素是 dict，至少包含 'graph' 和 'prompt' 键
            evaluator:  实现了 graph_evaluate(graph, prompt) 方法的评估器对象

        Returns:
            结果列表，每个元素是原 candidate dict 加上 'score'、'success'、'error' 字段
        """
        tasks = [
            self._evaluate_candidate(candidate, evaluator)
            for candidate in candidates
        ]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        return list(results)

    async def _evaluate_candidate(
        self, candidate: Dict[str, Any], evaluator
    ) -> Dict[str, Any]:
        """
        评估单个候选（在线程池中运行同步的 evaluator）。

        使用 Semaphore 控制并发数，使用 run_in_executor 避免阻塞 event loop。
        """
        async with self._get_semaphore():
            graph = candidate.get("graph", "")
            prompt = candidate.get("prompt", "")
            logger.info(f"[ParallelMCTS] evaluating candidate: {str(graph)[:60]}...")

            try:
                loop = asyncio.get_event_loop()
                # 在默认线程池中运行同步的 graph_evaluate
                score = await loop.run_in_executor(
                    None,
                    evaluator.graph_evaluate,
                    graph,
                    prompt,
                )
                result = {**candidate, "score": score, "success": True, "error": None}
                logger.info(f"[ParallelMCTS] candidate scored: {score}")
            except Exception as e:
                logger.error(f"[ParallelMCTS] candidate evaluation failed: {e}")
                result = {**candidate, "score": 0.0, "success": False, "error": str(e)}

            return result

    async def parallel_expand_with_limit(
        self, candidates: List[Dict[str, Any]], evaluator, batch_size: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        分批并行评估（当候选数量远超 num_workers 时使用）。

        Args:
            candidates:  候选列表
            evaluator:   评估器
            batch_size:  每批大小，默认等于 num_workers

        Returns:
            所有批次的评估结果（保持原顺序）
        """
        batch_size = batch_size or self.num_workers
        all_results: List[Dict[str, Any]] = []

        for i in range(0, len(candidates), batch_size):
            batch = candidates[i: i + batch_size]
            logger.info(
                f"[ParallelMCTS] processing batch {i // batch_size + 1}, size={len(batch)}"
            )
            batch_results = await self.parallel_expand(batch, evaluator)
            all_results.extend(batch_results)

        return all_results
