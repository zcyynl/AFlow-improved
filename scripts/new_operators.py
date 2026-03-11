# -*- coding: utf-8 -*-
# @Date    : 2026-03-01
# @Author  : AFlow-Improved
# @Desc    : 三个新增算子：ReActOperator / CodeActOperator / ReCodeOperator

import asyncio
import json
import logging
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

from scripts.async_llm import AsyncLLM
from scripts.logs import logger

# ============================================================
# 1. 数据结构
# ============================================================

@dataclass
class ExecutionResult:
    """代码沙箱执行结果"""
    success: bool
    output: str
    error: str


# ============================================================
# 2. SandboxExecutor —— subprocess 隔离执行 Python 代码
# ============================================================

class SandboxExecutor:
    """
    简单的 Python 代码执行沙箱。
    使用 subprocess 隔离，避免危险代码污染主进程。
    """

    # 禁止导入的模块列表
    FORBIDDEN_IMPORTS = [
        "subprocess", "multiprocessing", "socket",
        "matplotlib", "seaborn", "plotly", "tkinter",
        "PyQt5", "wx", "pyglet",
    ]

    def __init__(self, timeout: int = 30):
        self.timeout = timeout

    def _check_forbidden(self, code: str) -> Optional[str]:
        """检查代码是否包含禁止的导入，返回违规模块名或 None"""
        for lib in self.FORBIDDEN_IMPORTS:
            if f"import {lib}" in code or f"from {lib}" in code:
                return lib
        return None

    def execute(self, code: str) -> ExecutionResult:
        """
        执行 Python 代码，返回 ExecutionResult。
        - 超时：30s（可配置）
        - 自动清理临时文件
        """
        # 安全检查
        forbidden = self._check_forbidden(code)
        if forbidden:
            return ExecutionResult(
                success=False, output="",
                error=f"Forbidden import: {forbidden}"
            )

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False, encoding="utf-8"
            ) as f:
                f.write(code)
                tmp_path = f.name

            result = subprocess.run(
                ["python3", tmp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            return ExecutionResult(
                success=(result.returncode == 0),
                output=result.stdout.strip(),
                error=result.stderr.strip(),
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(success=False, output="", error="Execution timed out")
        except Exception as e:
            return ExecutionResult(success=False, output="", error=str(e))
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


# ============================================================
# 3. ReActOperator —— Thought → Action → Observe 循环
# ============================================================

class ReActOperator:
    """
    ReAct 算子（Reasoning + Acting）。

    每一步：
      1. Thought  —— LLM 思考当前状态
      2. Action   —— LLM 决定下一步动作
      3. Observe  —— 执行动作并观察结果

    支持的 Action 类型：
      Search[query]    —— LLM 模拟搜索
      Calculate[expr]  —— Python eval 安全计算
      Lookup[term]     —— 在已有 history 中查找术语
      Finish[answer]   —— 返回最终答案，结束循环
    """

    def __init__(self, llm: AsyncLLM, name: str = "ReAct", max_steps: int = 6):
        self.name = name
        self.llm = llm
        self.max_steps = max_steps

    async def __call__(self, task: str, context: str = "") -> dict:
        """
        执行 ReAct 循环。

        Args:
            task:    任务描述
            context: 初始上下文（可选）

        Returns:
            {"result": 最终答案, "history": 完整推理轨迹, "steps": 实际步数}
        """
        history = context
        for step in range(self.max_steps):
            logger.info(f"[ReAct] step {step + 1}/{self.max_steps}")

            # Step 1: Thought
            thought = await self._think(task, history)

            # Step 2: Action（一次 LLM 调用同时输出 Thought+Action）
            action, action_input = await self._decide_action(thought, task, history)

            # Step 3: Observe
            observation = await self._execute_action(action, action_input, history)

            # 追加到历史
            history += (
                f"\nThought: {thought}"
                f"\nAction: {action}[{action_input}]"
                f"\nObservation: {observation}"
            )

            if action.strip().lower() == "finish":
                return {
                    "result": self._extract_answer(observation),
                    "history": history,
                    "steps": step + 1,
                }

        # 超出最大步数，返回当前历史作为结果
        logger.warning("[ReAct] Max steps reached without Finish action")
        return {"result": history, "history": history, "steps": self.max_steps}

    async def _think(self, task: str, history: str) -> str:
        """让 LLM 输出当前思考"""
        prompt = f"""You are solving a problem step by step using the ReAct framework.

Task: {task}
{f"History:{chr(10)}{history}" if history else ""}

Think about what to do next. Output ONE concise sentence (your Thought)."""
        return (await self.llm(prompt)).strip()

    async def _decide_action(self, thought: str, task: str, history: str) -> Tuple[str, str]:
        """让 LLM 决定下一个 Action"""
        prompt = f"""You are solving: {task}
{f"History:{chr(10)}{history}" if history else ""}
Current thought: {thought}

Choose the next action. Output EXACTLY ONE LINE in this format:
  ActionName[action input]

Available actions:
  Search[query]       - Search for factual information
  Calculate[expr]     - Evaluate a Python math expression (e.g. Calculate[2 ** 10])
  Lookup[term]        - Look up a term in the conversation history
  Finish[answer]      - Return the final answer and stop

Only output the action line, nothing else."""
        response = (await self.llm(prompt)).strip()
        return self._parse_action(response)

    def _parse_action(self, response: str) -> Tuple[str, str]:
        """解析 ActionName[input] 格式，容错处理"""
        match = re.match(r"(\w+)\[(.+)\]", response, re.DOTALL)
        if match:
            return match.group(1), match.group(2).strip()
        # 容错：如果包含 "Finish"，直接返回
        if "finish" in response.lower():
            return "Finish", response
        return "Finish", response  # 兜底

    async def _execute_action(self, action: str, action_input: str, history: str) -> str:
        """执行 Action 并返回 Observation"""
        a = action.strip().lower()
        if a == "search":
            return await self._search(action_input)
        elif a == "calculate":
            return self._calculate(action_input)
        elif a == "lookup":
            return self._lookup(action_input, history)
        elif a == "finish":
            return action_input
        else:
            # 未知 Action，用 LLM 执行
            prompt = f"Perform this action and return the result:\nAction: {action}\nInput: {action_input}"
            return (await self.llm(prompt)).strip()

    async def _search(self, query: str) -> str:
        """用 LLM 模拟搜索"""
        prompt = (
            f"Provide a concise, factual answer to this search query "
            f"(2-3 sentences max):\n{query}"
        )
        return (await self.llm(prompt)).strip()

    def _calculate(self, expr: str) -> str:
        """安全计算数学表达式（只允许数字运算）"""
        try:
            # 只允许数字、运算符、括号、数学函数
            safe_globals = {
                "__builtins__": {},
                "abs": abs, "round": round, "min": min, "max": max,
                "pow": pow, "sum": sum,
            }
            result = eval(expr, safe_globals, {})  # noqa: S307
            return str(result)
        except Exception as e:
            return f"Calculation error: {e}"

    def _lookup(self, term: str, history: str) -> str:
        """在 history 中查找术语"""
        lines = history.split("\n")
        matches = [l for l in lines if term.lower() in l.lower()]
        if matches:
            return " | ".join(matches[:3])
        return f"Term '{term}' not found in history."

    def _extract_answer(self, observation: str) -> str:
        return observation.strip()


# ============================================================
# 4. CodeActOperator —— 生成代码 → 沙箱执行 → 自动修正
# ============================================================

class CodeActOperator:
    """
    CodeAct 算子。

    流程：
      1. LLM 生成 Python 代码
      2. SandboxExecutor 执行
      3. 执行成功且输出非空 → 返回结果
      4. 失败 → 附上错误信息，让 LLM 重新生成（最多 max_retries 次）

    核心优势：
      - 代码可验证（跑通 = 成功）
      - 一次可做多件事
      - 自动修正循环
    """

    def __init__(
        self,
        llm: AsyncLLM,
        name: str = "CodeAct",
        max_retries: int = 3,
        sandbox_timeout: int = 30,
    ):
        self.name = name
        self.llm = llm
        self.max_retries = max_retries
        self.sandbox = SandboxExecutor(timeout=sandbox_timeout)

    async def __call__(self, task: str, entry_point: Optional[str] = None) -> dict:
        """
        执行 CodeAct 流程。

        Args:
            task:        任务描述
            entry_point: 可选，指定主函数名（如 "solve"）

        Returns:
            {"result": 输出或 None, "success": bool, "attempts": int, "code": 最后一版代码}
        """
        current_task = task
        last_code = ""
        for attempt in range(self.max_retries):
            logger.info(f"[CodeAct] attempt {attempt + 1}/{self.max_retries}")

            code = await self._generate_code(current_task, attempt, entry_point)
            last_code = code
            exec_result = self.sandbox.execute(code)

            if exec_result.success:
                # LLM 验证输出是否符合任务要求
                if await self._validate_output(exec_result.output, task):
                    return {
                        "result": exec_result.output,
                        "success": True,
                        "attempts": attempt + 1,
                        "code": code,
                    }

            # 失败，准备修正 prompt
            error_msg = exec_result.error or "Output was empty or incorrect"
            logger.warning(f"[CodeAct] attempt {attempt + 1} failed: {error_msg[:200]}")
            if attempt < self.max_retries - 1:
                current_task = self._repair_prompt(code, error_msg, task)

        return {
            "result": None,
            "success": False,
            "attempts": self.max_retries,
            "code": last_code,
        }

    async def _generate_code(
        self, task: str, attempt: int = 0, entry_point: Optional[str] = None
    ) -> str:
        """生成 Python 代码"""
        retry_hint = (
            "\nPrevious attempt failed. Fix the errors shown above."
            if attempt > 0 else ""
        )
        func_hint = (
            f"\nThe code must define a function named `{entry_point}` and call it, printing the result."
            if entry_point else "\nThe code should print the final result to stdout."
        )
        prompt = f"""Write Python code to solve the following task