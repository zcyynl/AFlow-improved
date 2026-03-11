# -*- coding: utf-8 -*-
# @Date    : 2025-03-31
# @Author  : didi & zhaoyang
# @Desc    : operator demo of aflow

import asyncio
import concurrent.futures
import random
import sys
import traceback
from collections import Counter
from typing import Dict, List, Tuple, Optional

from tenacity import retry, stop_after_attempt, wait_fixed

from scripts.async_llm import AsyncLLM
from scripts.logs import logger
from scripts.formatter import BaseFormatter, FormatError, XmlFormatter, TextFormatter, CodeFormatter
from scripts.operator_an import (
    AnswerGenerateOp,
    CodeGenerateOp,
    FormatOp,
    GenerateOp,
    MdEnsembleOp,
    ReflectionTestOp,
    ReviewOp,
    ReviseOp,
    ScEnsembleOp,
) # All BaseModel

from scripts.prompts.prompt import (
    ANSWER_GENERATION_PROMPT,
    FORMAT_PROMPT,
    MD_ENSEMBLE_PROMPT,
    PYTHON_CODE_VERIFIER_PROMPT,
    REFLECTION_ON_PUBLIC_TEST_PROMPT,
    REVIEW_PROMPT,
    REVISE_PROMPT,
    SC_ENSEMBLE_PROMPT,
)
from scripts.utils.code import (
    extract_test_cases_from_jsonl,
    test_case_2_test_function,
)

class Operator:
    def __init__(self, llm: AsyncLLM, name: str):
        self.name = name
        self.llm = llm

    def __call__(self, *args, **kwargs):
        raise NotImplementedError

    async def _fill_node(self, op_class, prompt, mode=None, **extra_kwargs):
        # Create appropriate formatter based on mode
        formatter = self._create_formatter(op_class, mode, **extra_kwargs)
        
        try:
            # Use the formatter with AsyncLLM
            if formatter:
                response = await self.llm.call_with_format(prompt, formatter)
            else:
                # Fallback to direct call if no formatter is needed
                response = await self.llm(prompt)
                
            # Convert to expected format based on the original implementation
            if isinstance(response, dict):
                return response
            else:
                return {"response": response}
        except FormatError as e:
            print(f"Format error in {self.name}: {str(e)}")
            return {"error": str(e)}
    
    def _create_formatter(self, op_class, mode=None, **extra_kwargs) -> Optional[BaseFormatter]:
        """Create appropriate formatter based on operation class and mode"""
        if mode == "xml_fill":
            return XmlFormatter.from_model(op_class)
        elif mode == "code_fill":
            function_name = extra_kwargs.get("function_name")
            return CodeFormatter(function_name=function_name)
        elif mode == "single_fill":
            return TextFormatter()
        else:
            # Return None if no specific formatter is needed
            return None


class Custom(Operator):
    def __init__(self, llm: AsyncLLM, name: str = "Custom"):
        super().__init__(llm, name)

    async def __call__(self, input, instruction):
        prompt = instruction + input
        response = await self._fill_node(GenerateOp, prompt, mode="single_fill")
        return response


class AnswerGenerate(Operator):
    def __init__(self, llm: AsyncLLM, name: str = "AnswerGenerate"):
        super().__init__(llm, name)

    async def __call__(self, input: str) -> Tuple[str, str]:
        prompt = ANSWER_GENERATION_PROMPT.format(input=input)
        response = await self._fill_node(AnswerGenerateOp, prompt, mode="xml_fill")
        return response


class CustomCodeGenerate(Operator):
    def __init__(self, llm: AsyncLLM, name: str = "CustomCodeGenerate"):
        super().__init__(llm, name)

    async def __call__(self, problem, entry_point, instruction):
        prompt = instruction + problem
        response = await self._fill_node(GenerateOp, prompt, mode="code_fill", function_name=entry_point)
        return response


class ScEnsemble(Operator):
    """
    Paper: Self-Consistency Improves Chain of Thought Reasoning in Language Models
    Link: https://arxiv.org/abs/2203.11171
    Paper: Universal Self-Consistency for Large Language Model Generation
    Link: https://arxiv.org/abs/2311.17311
    """

    def __init__(self, llm: AsyncLLM, name: str = "ScEnsemble"):
        super().__init__(llm, name)

    async def __call__(self, solutions: List[str], problem: str):
        answer_mapping = {}
        solution_text = ""
        for index, solution in enumerate(solutions):
            answer_mapping[chr(65 + index)] = index
            solution_text += f"{chr(65 + index)}: \n{str(solution)}\n\n\n"

        prompt = SC_ENSEMBLE_PROMPT.format(question=problem, solutions=solution_text)
        response = await self._fill_node(ScEnsembleOp, prompt, mode="xml_fill")

        answer = response.get("solution_letter", "")
        answer = answer.strip().upper()

        return {"response": solutions[answer_mapping[answer]]}


def run_code(code):
    try:
        # Create a new global namespace
        global_namespace = {}

        disallowed_imports = [
            "os",
            "sys",
            "subprocess",
            "multiprocessing",
            "matplotlib",
            "seaborn",
            "plotly",
            "bokeh",
            "ggplot",
            "pylab",
            "tkinter",
            "PyQt5",
            "wx",
            "pyglet",
        ]

        # Check for prohibited imports
        for lib in disallowed_imports:
            if f"import {lib}" in code or f"from {lib}" in code:
                logger.info("Detected prohibited import: %s", lib)
                return "Error", f"Prohibited import: {lib} and graphing functionalities"

        # Use exec to execute the code
        exec(code, global_namespace)
        # Assume the code defines a function named 'solve'
        if "solve" in global_namespace and callable(global_namespace["solve"]):
            result = global_namespace["solve"]()
            return "Success", str(result)
        else:
            return "Error", "Function 'solve' not found"
    except Exception as e:
        exc_type, exc_value, exc_traceback = sys.exc_info()
        tb_str = traceback.format_exception(exc_type, exc_value, exc_traceback)
        return "Error", f"Execution error: {str(e)}\n{''.join(tb_str)}"


class Programmer(Operator):
    def __init__(self, llm: AsyncLLM, name: str = "Programmer"):
        super().__init__(llm, name)
        # Create a class-level process pool, instead of creating a new one for each execution
        self.process_pool = concurrent.futures.ProcessPoolExecutor(max_workers=1)

    def __del__(self):
        """Ensure the process pool is closed when the object is destroyed"""
        if hasattr(self, 'process_pool'):
            self.process_pool.shutdown(wait=True)

    async def exec_code(self, code, timeout=30):
        """
        Asynchronously execute code and return an error if timeout occurs.
        """
        loop = asyncio.get_running_loop()

        try:
            # Use the class-level process pool
            future = loop.run_in_executor(self.process_pool, run_code, code)
            # Wait for the task to complete or timeout
            result = await asyncio.wait_for(future, timeout=timeout)
            return result
        except asyncio.TimeoutError:
            # Only cancel this specific future, not the entire process pool
            future.cancel()
            # Force garbage collection
            import gc
            gc.collect()
            return "Error", "Code execution timed out"
        except concurrent.futures.process.BrokenProcessPool:
            # If the process pool is broken, recreate it
            self.process_pool.shutdown(wait=False)
            self.process_pool = concurrent.futures.ProcessPoolExecutor(max_workers=1)
            return "Error", "Process pool broken, try again"
        except Exception as e:
            return "Error", f"Unknown error: {str(e)}"

    async def code_generate(self, problem, analysis, feedback, mode):
        """
        Asynchronous method to generate code.
        """
        prompt = PYTHON_CODE_VERIFIER_PROMPT.format(
            problem=problem,
            analysis=analysis,
            feedback=feedback
        )
        response = await self._fill_node(CodeGenerateOp, prompt, mode, function_name="solve")
        return response

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
    async def __call__(self, problem: str, analysis: str = "None"):
        """
        Call method, generate code and execute, retry up to 3 times.
        """
        code = None
        output = None
        feedback = ""
        for i in range(3):
            code_response = await self.code_generate(problem, analysis, feedback, mode="code_fill")
            code = code_response.get("code")
            if not code:
                return {"code": code, "output": "No code generated"}
            status, output = await self.exec_code(code)
            if status == "Success":
                return {"code": code, "output": output}
            else:
                print(f"Execution error on attempt {i + 1}, error message: {output}")
                feedback = (
                    f"\nThe result of the error from the code you wrote in the previous round:\n"
                    f"Code: {code}\n\nStatus: {status}, {output}"
                )

            # Force garbage collection after each iteration
            import gc
            gc.collect()

        return {"code": code, "output": output}

class Test(Operator):
    def __init__(self, llm: AsyncLLM, name: str = "Test"):
        super().__init__(llm, name)

    def exec_code(self, solution, entry_point):
        test_cases = extract_test_cases_from_jsonl(entry_point)

        fail_cases = []
        for test_case in test_cases:
            test_code = test_case_2_test_function(solution, test_case, entry_point)
            try:
                exec(test_code, globals())
            except AssertionError as e:
                exc_type, exc_value, exc_traceback = sys.exc_info()
                tb_str = traceback.format_exception(exc_type, exc_value, exc_traceback)
                with open("tester.txt", "a") as f:
                    f.write("test_error of " + entry_point + "\n")
                error_infomation = {
                    "test_fail_case": {
                        "test_case": test_case,
                        "error_type": "AssertionError",
                        "error_message": str(e),
                        "traceback": tb_str,
                    }
                }
                fail_cases.append(error_infomation)
            except Exception as e:
                with open("tester.txt", "a") as f:
                    f.write(entry_point + " " + str(e) + "\n")
                return {"exec_fail_case": str(e)}
        if fail_cases != []:
            return fail_cases
        else:
            return "no error"

    async def __call__(self, problem, solution, entry_point, test_loop: int = 3):
        """
        "Test": {
        "description": "Test the solution with test cases, if the solution is correct, return 'no error'; if incorrect, reflect on the solution and the error information",
        "interface": "test(problem: str, solution: str, entry_point: str) -> str"
        }
        """
        for _ in range(test_loop):
            result = self.exec_code(solution, entry_point)
            if result == "no error":
                return {"result": True, "solution": solution}
            elif "exec_fail_case" in result:
                result = result["exec_fail_case"]
                prompt = REFLECTION_ON_PUBLIC_TEST_PROMPT.format(
                    problem=problem,
                    solution=solution,
                    exec_pass=f"executed unsuccessfully, error: \n {result}",
                    test_fail="executed unsucessfully",
                )
                response = await self._fill_node(ReflectionTestOp, prompt, mode="code_fill")
                solution = response["response"]
            else:
                prompt = REFLECTION_ON_PUBLIC_TEST_PROMPT.format(
                    problem=problem,
                    solution=solution,
                    exec_pass="executed successfully",
                    test_fail=result,
                )
                response = await self._fill_node(ReflectionTestOp, prompt, mode="code_fill")
                solution = response["response"]

        result = self.exec_code(solution, entry_point)
        if result == "no error":
            return {"result": True, "solution": solution}
        else:
            return {"result": False, "solution": solution}


class Format(Operator):
    def __init__(self, llm: AsyncLLM, name: str = "Format"):
        super().__init__(llm, name)

    async def __call__(self, problem, solution, mode: str = None):
        prompt = FORMAT_PROMPT.format(problem_description=problem, solution=solution)
        response = await self._fill_node(FormatOp, prompt, mode)
        return response


class Review(Operator):
    def __init__(self, llm: AsyncLLM, name: str = "Review"):
        super().__init__(llm, name)

    async def __call__(self, problem, solution, mode: str = None):
        prompt = REVIEW_PROMPT.format(problem=problem, solution=solution)
        response = await self._fill_node(ReviewOp, prompt, mode="xml_fill")
        return response


class Revise(Operator):
    def __init__(self, llm: AsyncLLM, name: str = "Revise"):
        super().__init__(llm, name)

    async def __call__(self, problem, solution, feedback, mode: str = None):
        prompt = REVISE_PROMPT.format(problem=problem, solution=solution, feedback=feedback)
        response = await self._fill_node(ReviseOp, prompt, mode="xml_fill")
        return response


class MdEnsemble(Operator):
    """
    Paper: Can Generalist Foundation Models Outcompete Special-Purpose Tuning? Case Study in Medicine
    Link: https://arxiv.org/abs/2311.16452
    """

    def __init__(self, llm: AsyncLLM, name: str = "MdEnsemble", vote_count: int = 5):
        super().__init__(llm, name)
        self.vote_count = vote_count

    @staticmethod
    def shuffle_answers(solutions: List[str]) -> Tuple[List[str], Dict[str, str]]:
        shuffled_solutions = solutions.copy()
        random.shuffle(shuffled_solutions)
        answer_mapping = {chr(65 + i): solutions.index(solution) for i, solution in enumerate(shuffled_solutions)}
        return shuffled_solutions, answer_mapping

    async def __call__(self, solutions: List[str], problem: str, mode: str = None):
        logger.info(f"solution count: {len(solutions)}")
        all_responses = []

        for _ in range(self.vote_count):
            shuffled_solutions, answer_mapping = self.shuffle_answers(solutions)

            solution_text = ""
            for index, solution in enumerate(shuffled_solutions):
                solution_text += f"{chr(65 + index)}: \n{str(solution)}\n\n\n"

            prompt = MD_ENSEMBLE_PROMPT.format(solutions=solution_text, question=problem)
            response = await self._fill_node(MdEnsembleOp, prompt, mode="xml_fill")

            answer = response.get("solution_letter", "A")
            answer = answer.strip().upper()

            if answer in answer_mapping:
                original_index = answer_mapping[answer]
                all_responses.append(original_index)

        most_frequent_index = Counter(all_responses).most_common(1)[0][0]
        final_answer = solutions[most_frequent_index]
        return {"solution": final_answer}


# ============================================================
# 新增算子：ReActOperator / CodeActOperator / ReCodeOperator
# ============================================================

import re
import subprocess
import tempfile
import os
from dataclasses import dataclass


@dataclass
class ExecutionResult:
    """代码执行结果"""
    success: bool
    output: str
    error: str


class SandboxExecutor:
    """简单的 Python 代码执行沙箱（subprocess 隔离）"""

    def __init__(self, timeout: int = 30):
        self.timeout = timeout

    def execute(self, code: str) -> ExecutionResult:
        """执行 Python 代码，返回 ExecutionResult"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            tmp_path = f.name

        try:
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
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class ReActOperator(Operator):
    """
    ReAct 算子：Thought → Action → Observe 循环。

    对 MCTS 来说是一个黑盒节点，内部迭代直到任务解决或达到最大步数。
    支持三种 Action：Search（LLM 模拟）、Calculate（eval 计算）、Finish（返回答案）。
    """

    def __init__(self, llm: AsyncLLM, name: str = "ReAct", max_steps: int = 5):
        super().__init__(llm, name)
        self.max_steps = max_steps

    async def __call__(self, task: str, context: str = "") -> dict:
        """
        执行 ReAct 循环。

        Args:
            task: 任务描述
            context: 初始上下文

        Returns:
            {"result": 最终答案, "history": 完整推理历史}
        """
        history = context
        for step in range(self.max_steps):
            logger.info(f"[ReAct] step {step + 1}/{self.max_steps}")

            thought = await self._think(task, history)
            action, action_input = await self._decide_action(thought, task, history)
            observation = await self._execute_action(action, action_input)

            history += (
                f"\nThought: {thought}"
                f"\nAction: {action}[{action_input}]"
                f"\nObservation: {observation}"
            )

            if action.strip().lower() == "finish":
                return {"result": self._extract_answer(observation), "history": history}

        # 达到最大步数，返回最后的历史作为结果
        return {"result": history, "history": history}

    async def _think(self, task: str, history: str) -> str:
        prompt = f"""You are solving a task step by step using the ReAct framework.

Task: {task}
History so far:
{history if history else "(none)"}

What is your next thought? Output a single concise sentence describing what you plan to do next."""
        return (await self.llm(prompt)).strip()

    async def _decide_action(self, thought: str, task: str, history: str) -> tuple:
        prompt = f"""Based on the following thought, decide the next action.

Task: {task}
History: {history if history else "(none)"}
Current thought: {thought}

Choose one action:
- Search[query]       : search for information using a query
- Calculate[expr]     : evaluate a math expression (Python syntax)
- Finish[answer]      : return the final answer

Output exactly one line in the format:  ActionName[input]
Do not add any explanation."""
        response = (await self.llm(prompt)).strip()
        return self._parse_action(response)

    def _parse_action(self, response: str) -> tuple:
        """从 LLM 输出中解析 Action 和 ActionInput"""
        match = re.match(r"(\w+)\[(.+)\]", response, re.DOTALL)
        if match:
            return match.group(1), match.group(2).strip()
        # 兜底：无法解析则 Finish
        return "Finish", response

    async def _execute_action(self, action: str, action_input: str) -> str:
        action_lower = action.strip().lower()
        if action_lower == "search":
            return await self._search(action_input)
        elif action_lower == "calculate":
            return self._calculate(action_input)
        elif action_lower == "finish":
            return action_input
        else:
            # 未知 Action，用 LLM 执行
            prompt = f"Action: {action}\nInput: {action_input}\nPlease perform this action and return the result."
            return (await self.llm(prompt)).strip()

    async def _search(self, query: str) -> str:
        """用 LLM 模拟搜索"""
        prompt = f"Please provide a concise and factual answer to the following search query:\n{query}"
        return (await self.llm(prompt)).strip()

    def _calculate(self, expr: str) -> str:
        """安全计算数学表达式"""
        try:
            result = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
            return str(result)
        except Exception as e:
            return f"Calculation error: {e}"

    def _extract_answer(self, observation: str) -> str:
        return observation.strip()


class CodeActOperator(Operator):
    """
    CodeAct 算子：生成代码 → 沙箱执行 → 自动修正。

    核心优势：代码可验证（跑通=成功），可做多件事，可复用。
    """

    def __init__(
        self,
        llm: AsyncLLM,
        name: str = "CodeAct",
        max_retries: int = 3,
        sandbox_timeout: int = 30,
    ):
        super().__init__(llm, name)
        self.max_retries = max_retries
        self.sandbox = SandboxExecutor(timeout=sandbox_timeout)

    async def __call__(self, task: str) -> dict:
        """
        执行 CodeAct 流程。

        Args:
            task: 任务描述

        Returns:
            {"result": 执行结果或 None, "success": bool, "attempts": 尝试次数}
        """
        current_task = task
        for attempt in range(self.max_retries):
            logger.info(f"[CodeAct] attempt {attempt + 1}/{self.max_retries}")

            code = await self._generate_code(current_task, attempt)
            exec_result = self.sandbox.execute(code)

            if exec_result.success and self._validate_result(exec_result.output, task):
                return {"result": exec_result.output, "success": True, "attempts": attempt + 1}

            if attempt < self.max_retries - 1:
                current_task = self._repair_prompt(code, exec_result.error or "Empty output", task)
                logger.warning(f"[CodeAct] attempt {attempt + 1} failed, retrying. Error: {exec_result.error[:200]}")

        return {"result": None, "success": False, "attempts": self.max_retries}

    async def _generate_code(self, task: str, attempt: int = 0) -> str:
        retry_hint = "\nPrevious attempt failed. Please fix the errors and try again." if attempt > 0 else ""
        prompt = f"""Write Python code to solve the following task.{retry_hint}

Task: {task}

Requirements:
- Output only the Python code block, no explanations
- The code should print the final result to stdout
- Use only standard library modules

```python
"""
        response = (await self.llm(prompt)).strip()
        return self._extract_code(response)

    def _extract_code(self, text: str) -> str:
        """从 LLM 输出中提取 Python 代码块"""
        # 尝试提取 ```python ... ``` 块
        match = re.search(r"```(?:python)?\n?(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        # 没有代码块标记，直接返回
        return text.strip()

    def _validate_result(self, output: str, task: str) -> bool:
        """简单验证：输出非空即视为成功"""
        return bool(output and output.strip())

    def _repair_prompt(self, code: str, error: str, original_task: str) -> str:
        return f"""Previous code failed with error:
{error}

Original task: {original_task}

Previous (broken) code:
```python
{code}
```

Fix the code to solve the task correctly."""


class ReCodeOperator(Operator):
    """
    ReCode 算子：递归分解 → 逐层解决 → 聚合结果。

    核心思想：高层任务分解为子任务，子任务可继续分解或直接执行，自动聚合子任务结果。
    """

    def __init__(self, llm: AsyncLLM, name: str = "ReCode", max_depth: int = 3):
        super().__init__(llm, name)
        self.max_depth = max_depth

    async def __call__(self, task: str, depth: int = 0) -> dict:
        """
        递归处理任务。

        Args:
            task: 任务描述
            depth: 当前递归深度（内部使用）

        Returns:
            {"result": 最终结果, "depth": 实际深度}
        """
        logger.info(f"[ReCode] depth={depth}, task={task[:80]}...")

        # 达到最大深度或判断为原子任务时直接执行
        if depth >= self.max_depth or await self._is_atomic(task):
            result = await self._execute_primitive(task)
            return {"result": result, "depth": depth}

        # 分解任务
        subtasks = await self._decompose(task)
        if not subtasks:
            result = await self._execute_primitive(task)
            return {"result": result, "depth": depth}

        # 递归处理每个子任务
        sub_results = []
        for subtask in subtasks:
            sub_out = await self(subtask, depth + 1)
            sub_results.append(sub_out["result"])

        # 聚合结果
        final = await self._aggregate(sub_results, task)
        return {"result": final, "depth": depth}

    async def _is_atomic(self, task: str) -> bool:
        """询问 LLM 任务是否为原子任务（可一步解决）"""
        prompt = f"""Is the following task simple enough to be solved in a single step, without breaking it into subtasks?

Task: {task}

Answer with only 'yes' or 'no'."""
        response = (await self.llm(prompt)).strip().lower()
        return response.startswith("yes")

    async def _decompose(self, task: str) -> List[str]:
        """将任务分解为 2-4 个子任务"""
        prompt = f"""Break down the following task into 2 to 4 smaller, independent subtasks.

Task: {task}

Output each subtask on a new line, numbered like:
1. subtask one
2. subtask two
3. subtask three

Do not add any extra explanation."""
        response = (await self.llm(prompt)).strip()
        return self._parse_subtasks(response)

    def _parse_subtasks(self, text: str) -> List[str]:
        """从编号列表中解析子任务"""
        subtasks = []
        for line in text.splitlines():
            line = line.strip()
            match = re.match(r"^\d+[\.\)]\s*(.+)", line)
            if match:
                subtasks.append(match.group(1).strip())
        return subtasks

    async def _execute_primitive(self, task: str) -> str:
        """直接用 LLM 执行原子任务"""
        prompt = f"Solve this task concisely:\n{task}"
        return (await self.llm(prompt)).strip()

    async def _aggregate(self, results: List[str], original_task: str) -> str:
        """聚合子任务结果为最终答案"""
        results_text = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(results))
        prompt = f"""Combine the following sub-results into a single coherent final answer.

Original task: {original_task}

Sub-results:
{results_text}

Final answer:"""
        return (await self.llm(prompt)).strip()
