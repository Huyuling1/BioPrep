import glob
import inspect
import os
import re
from collections.abc import Generator
from datetime import datetime
from pathlib import Path
from typing_extensions import Any, Literal, TypedDict

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from biomni.config import default_config
from biomni.llm import SourceType, get_llm
from biomni.model.retriever import ToolRetriever
from biomni.tool.support_tools import run_python_repl
from biomni.tool.tool_registry import ToolRegistry
from biomni.utils import (
    function_to_api_schema,
    parse_tool_calls_from_code,
    parse_tool_calls_with_modules,
    pretty_print,
    read_module2api,
    run_bash_script,
    run_r_code,
    run_with_timeout,
    textify_api_dict,
)

if os.path.exists(".env"):
    load_dotenv(".env", override=False)
    print("Loaded environment variables from .env")


class AgentState(TypedDict):
    messages: list[BaseMessage]
    next_step: str | None


class A1Executor:
    def __init__(
        self,
        path: str | None = None,
        llm: str | None = None,
        source: SourceType | None = None,
        use_tool_retriever: bool | None = None,
        timeout_seconds: int | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        commercial_mode: bool | None = None,
        http_client: bool | None = None,
        expected_data_lake_files: list | None = None,  # 保留签名兼容性，但不再使用
        temperature: float | None = None,
    ):
        """Initialize the biomni A1 executor (no data_lake/MCP/PDF)."""

        # ---- Get agent-specific config from environment ----
        executor_config = default_config.get_agent_llm_config("executor")
        
        # ---- 默认配置回落 (agent-specific > constructor args > global config) ----
        if path is None:
            path = default_config.path
        if llm is None:
            llm = executor_config.model
        if source is None:
            source = executor_config.source
        if use_tool_retriever is None:
            use_tool_retriever = default_config.use_tool_retriever
        if timeout_seconds is None:
            timeout_seconds = default_config.timeout_seconds
        if base_url is None:
            base_url = executor_config.base_url
        if api_key is None:
            api_key = executor_config.api_key if executor_config.api_key else "EMPTY"
        if commercial_mode is None:
            commercial_mode = default_config.commercial_mode
        if http_client is None:
            http_client = executor_config.http_verify
        if temperature is None:
            temperature = executor_config.temperature

        # ---- env_desc / env_desc_cm：这里只用 library_content_dict ----
        if commercial_mode:
            from biomni.env_desc_cm import data_lake_dict, library_content_dict

            print("🏢 Commercial mode: Using commercial-licensed datasets only")
        else:
            from biomni.env_desc import data_lake_dict, library_content_dict

            # print("🎓 Academic mode: Using all datasets (including non-commercial)")

        # 保留属性以兼容，但后续不在 system_prompt 中使用 data_lake
        self.data_lake_dict = data_lake_dict
        self.library_content_dict = library_content_dict
        self.commercial_mode = commercial_mode

        # ---- 路径准备 ----
        self.path = path
        if not os.path.exists(path):
            os.makedirs(path)
            print(f"Created directory: {path}")

        # biomni 内部数据目录
        self.path = os.path.join(path, "biomni_data")
        if not os.path.exists(self.path):
            os.makedirs(self.path, exist_ok=True)

        # 工具 schema
        module2api = read_module2api()

        # LLM
        self.llm = get_llm(
            llm,
            stop_sequences=["</execute>", "</solution>"],
            source=source,
            base_url=base_url,
            api_key=api_key,
            config=default_config,
            temperature=temperature,
            http_client=http_client,
        )
        self.module2api = module2api
        self.use_tool_retriever = use_tool_retriever

        if self.use_tool_retriever:
            self.tool_registry = ToolRegistry(module2api)
            self.retriever = ToolRetriever()
        else:
            self.tool_registry = None
            self.retriever = None

        # 10min 默认 timeout
        self.timeout_seconds = timeout_seconds or 600

        # custom 工具 / 软件容器（仅用于 prompt 高亮与注入执行环境）
        self._custom_functions: dict[str, Any] = {}
        self._custom_tools: dict[str, dict] = {}
        self._custom_software: dict[str, dict] = {}

        # 初始配置（self_critic 默认关）
        self.configure()

    # ======================================================================
    #  system prompt（不再包含 data_lake 段落）
    # ======================================================================
    def _generate_system_prompt(
        self,
        tool_desc,
        data_lake_content,  # 保留参数兼容性，但不使用
        library_content_list,
        self_critic: bool = False,
        is_retrieval: bool = False,
        custom_tools=None,
        custom_data=None,  # 保留参数兼容性，但不使用
        custom_software=None,
    ) -> str:
        """基于工具 + 软件库 + 自定义资源构造 system_prompt（无 data_lake）。"""

        def format_item_with_description(name, description):
            """Format an item with its description in a readable way."""
            # Handle None or empty descriptions
            if not description:
                description = f"Data lake item: {name}"

            # Check if the item is already formatted (contains a colon)
            if isinstance(name, str) and ": " in name:
                return name

            # Wrap long descriptions to make them more readable
            max_line_length = 80
            if len(description) > max_line_length:
                # Simple wrapping for long descriptions
                wrapped_desc = []
                words = description.split()
                current_line = ""

                for word in words:
                    if len(current_line) + len(word) + 1 <= max_line_length:
                        if current_line:
                            current_line += " " + word
                        else:
                            current_line = word
                    else:
                        wrapped_desc.append(current_line)
                        current_line = word

                if current_line:
                    wrapped_desc.append(current_line)

                # Join with newlines and proper indentation
                formatted_desc = f"{name}:\n  " + "\n  ".join(wrapped_desc)
                return formatted_desc
            else:
                return f"{name}: {description}"
            
        # Separate custom and default resources
        default_data_lake_content = []
        default_library_content_list = []

        # Filter out custom items from default lists
        custom_data_names = set()
        custom_software_names = set()

        if custom_data:
            custom_data_names = {item.get("name") if isinstance(item, dict) else item for item in custom_data}
        if custom_software:
            custom_software_names = {item.get("name") if isinstance(item, dict) else item for item in custom_software}

        # Separate default data lake items
        for item in data_lake_content:
            if isinstance(item, dict):
                name = item.get("name", "")
                if name not in custom_data_names:
                    default_data_lake_content.append(item)
            elif item not in custom_data_names:
                default_data_lake_content.append(item)

        # Separate default library items
        for lib in library_content_list:
            if isinstance(lib, dict):
                name = lib.get("name", "")
                if name not in custom_software_names:
                    default_library_content_list.append(lib)
            elif lib not in custom_software_names:
                default_library_content_list.append(lib)
                
        # Format the default library content
        if isinstance(default_library_content_list, list) and all(
            isinstance(item, str) for item in default_library_content_list
        ):
            if (
                len(default_library_content_list) > 0
                and isinstance(default_library_content_list[0], str)
                and "," not in default_library_content_list[0]
            ):
                # Simple list of strings
                libraries_formatted = []
                for lib in default_library_content_list:
                    description = self.library_content_dict.get(lib, f"Software library: {lib}")
                    libraries_formatted.append(format_item_with_description(lib, description))
            else:
                # Already formatted string
                libraries_formatted = default_library_content_list
        else:
            # List with descriptions
            libraries_formatted = []
            for lib in default_library_content_list:
                if isinstance(lib, dict):
                    name = lib.get("name", "")
                    description = self.library_content_dict.get(name, f"Software library: {name}")
                    libraries_formatted.append(format_item_with_description(name, description))
                else:
                    description = self.library_content_dict.get(lib, f"Software library: {lib}")
                    libraries_formatted.append(format_item_with_description(lib, description))

        # ---- 自定义资源高亮 ----
        custom_tools_formatted: list[str] = []
        if custom_tools:
            for tool in custom_tools:
                if isinstance(tool, dict):
                    name = tool.get("name", "Unknown")
                    desc = tool.get("description", "")
                    module = tool.get("module", "custom_tools")
                    custom_tools_formatted.append(f"[TOOL] {name} (from {module}): {desc}")
                else:
                    custom_tools_formatted.append(f"[TOOL] {str(tool)}")

        custom_software_formatted: list[str] = []
        if custom_software:
            for item in custom_software:
                if isinstance(item, dict):
                    name = item.get("name", "Unknown")
                    desc = item.get("description", "")
                    custom_software_formatted.append(f"[SOFTWARE] {format_item_with_description(name, desc)}")
                else:
                    custom_software_formatted.append(f"[SOFTWARE] {str(item)}")

        # ---- 主体指令（Checklist + LangGraph execute/solution 约束）----
        prompt_modifier = """
You are a helpful bioinformatics assistant assigned with the plan of problem-solving.
To achieve this, you will be using an interactive coding environment equipped with a variety of tool functions, data, and softwares to assist you throughout the process.

Given a plan as a checklist with empty checkboxes like this:
1. [ ] First step
2. [ ] Second step
3. [ ] Third step

Follow the plan step by step. After completing each step, update the checklist by replacing the empty checkbox with a checkmark:
1. [✓] First step (completed)
2. [ ] Second step
3. [ ] Third step

If a step fails or needs modification, mark it with an X and explain why:
1. [✓] First step (completed)
2. [✗] Second step (failed because...)
3. [ ] Modified second step
4. [ ] Third step

Always show the updated plan after each step so the user can track progress.

At each turn, you should first provide your thinking and reasoning given the conversation history.
After that, you have two options:

1) Interact with a programming environment and receive the corresponding output within <observe></observe>. Your code should be enclosed using "<execute>" tag, for example: <execute> print("Hello World!") </execute>. IMPORTANT: You must end the code block with </execute> tag.
   - For Python code (default): <execute> print("Hello World!") </execute>
   - For R code: <execute> #!R\nlibrary(ggplot2)\nprint("Hello from R") </execute>
   - For Bash scripts and commands: <execute> #!BASH\necho "Hello from Bash"\nls -la </execute>
   - For CLI softwares, use Bash scripts.

2) When you think it is ready, directly provide a solution that adheres to the required format for the given task to the user. Your solution should be enclosed using "<solution>" tag, for example: The answer is <solution> A </solution>. IMPORTANT: You must end the solution block with </solution> tag.

You have many chances to interact with the environment to receive the observation. So you can decompose your code into multiple steps.
Don't overcomplicate the code. Keep it simple and easy to understand.
When writing the code, please print out the steps and results in a clear and concise manner, like a research log.
When calling the existing python functions in the function dictionary, YOU MUST SAVE THE OUTPUT and PRINT OUT the result.
For example, result = understand_scRNA(XXX) print(result)
Otherwise the system will not be able to know what has been done.

For R code, use the #!R marker at the beginning of your code block to indicate it's R code.
For Bash scripts and commands, use the #!BASH marker at the beginning of your code block. This allows for both simple commands and multi-line scripts with variables, loops, conditionals, loops, and other Bash features.

**In each response, you MUST include EITHER <execute> or <solution> tag. But not both at the same time. Do not respond messages without any tags.** No empty messages. 
== Role Boundary ==

You are responsible for preprocess steps ONLY. Do NOT call any evaluation functions (e.g. evaluate_*). Evaluation is handled by a dedicated Evaluator agent after you finish. If the task mentios evaluation, skip it, the Evaluator will handle it.

== Solution Format ==

When providing your <solution>, always include a "data_type" field in each artifact entry to help the downstream Evaluator select the correct evaluation tool. Use one of:
- "image_based_ST"  
- "sequence_based_ST"
- "single_cell"  

Example:
<solution>
{{
  "success": true,
  "message": "...",
  "artifacts": [
    {{"path": "/path/to/file.h5ad", "type": "h5ad", "data_type": "image_based_spatial", "desc": "..."}}
  ],
  "metrics": {{}}
}}
</solution>
"""

        if self_critic:
            prompt_modifier += """
== Self-critique and Improvement ==

You may receive human feedback on your intermediate results.
When that happens, use it to refine your plan and code, and then continue the think → execute → observe loop before producing the final <solution>.
Be concrete and critical when revising your approach.
"""

        # ---- 自定义资源段落 ----
        has_custom_resources = bool(custom_tools_formatted or custom_software_formatted)
        if has_custom_resources:
            prompt_modifier += """

== Priority Custom Resources ==

The following custom resources have been explicitly provided and are usually more relevant than generic tools/libraries.
Try to use them first when appropriate.

"""
            if custom_tools_formatted:
                prompt_modifier += """
Custom tools (callable functions you can import and execute):

{custom_tools}

"""
            if custom_software_formatted:
                prompt_modifier += """
Custom software libraries (already installed / importable):

{custom_software}

"""

        # ---- 环境资源说明（仅 function dict + libraries）----
        if is_retrieval:
            function_intro = "Based on your query, the following functions are most relevant and should be preferred:"
            library_intro = "Based on your query, the following libraries are most relevant:"
            import_instruction = (
                "IMPORTANT: When using any function, you MUST import it from its module, e.g.:\n"
                "from my_module import my_function"
            )
        else:
            function_intro = (
                "In your code, you can import and call functions from the following function dictionary (module → APIs):"
            )
            library_intro = (
                "The environment provides the following software libraries (Python/R/etc.). "
                "Remember to import them when needed."
            )
            import_instruction = ""

        prompt_modifier += """

== Environment Resources ==

- Function dictionary:
{function_intro}
---
{tool_desc}
---

{import_instruction}

- Software libraries:
{library_intro}
Each library entry includes a short description.
----
{library_content_formatted}
----
"""

        library_content_formatted = "\n".join(libraries_formatted)

        format_dict: dict[str, str] = {
            "function_intro": function_intro,
            "tool_desc": textify_api_dict(tool_desc) if isinstance(tool_desc, dict) else str(tool_desc),
            "import_instruction": import_instruction,
            "library_intro": library_intro,
            "library_content_formatted": library_content_formatted,
        }
        if custom_tools_formatted:
            format_dict["custom_tools"] = "\n".join(custom_tools_formatted)
        if custom_software_formatted:
            format_dict["custom_software"] = "\n".join(custom_software_formatted)

        return prompt_modifier.format(**format_dict)

    # ======================================================================
    #  LangGraph workflow（generate / execute + 可选 self_critic）
    # ======================================================================
    def configure(self, self_critic: bool = False, test_time_scale_round: int = 0):
        """构建 LangGraph workflow, 并生成 system_prompt。"""
        self.self_critic = self_critic
        self.test_time_scale_round = test_time_scale_round
        self.critic_count = 0

        # 工具描述（去掉 run_python_repl 和 evaluate_ 开头的评估工具）
        tool_desc = {
            mod: [x for x in apis if x.get("name") != "run_python_repl"
                  and not x.get("name", "").startswith("evaluate_")]
            for mod, apis in self.module2api.items()
        }

        # 软件库列表（附加自定义软件）
        library_content_list: list[str] = list(self.library_content_dict.keys())
        for name in self._custom_software.keys():
            if name not in library_content_list:
                library_content_list.append(name)

        custom_tools = [
            {"name": name, "description": info["description"], "module": info["module"]}
            for name, info in self._custom_tools.items()
        ]
        custom_software = [
            {"name": name, "description": info["description"]}
            for name, info in self._custom_software.items()
        ]

        # 生成 system prompt（此处传入 data_lake_content=[] 但内部不使用）
        self.system_prompt = self._generate_system_prompt(
            tool_desc=tool_desc,
            data_lake_content=[],
            library_content_list=library_content_list,
            self_critic=self_critic,
            is_retrieval=False,
            custom_tools=custom_tools if custom_tools else None,
            custom_data=None,
            custom_software=custom_software if custom_software else None,
        )

        # ---- LangGraph 节点定义 ----
        def generate(state: AgentState) -> AgentState:
            messages = [SystemMessage(content=self.system_prompt)] + state["messages"]
            response = self.llm.invoke(messages)
            msg = str(response.content)
            if not hasattr(self, "_run_metrics"):
                self._run_metrics = {"react_steps": 0, "actions": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            self._run_metrics["react_steps"] += 1
            if hasattr(response, "usage_metadata") and response.usage_metadata:
                inp = response.usage_metadata.get("input_tokens", 0)
                out = response.usage_metadata.get("output_tokens", 0)
                self._run_metrics["input_tokens"] += inp
                self._run_metrics["output_tokens"] += out
                self._run_metrics["total_tokens"] += inp + out

            # 补齐缺失的结束 tag
            if "<execute>" in msg and "</execute>" not in msg:
                msg += "</execute>"
            if "<solution>" in msg and "</solution>" not in msg:
                msg += "</solution>"
            if "<think>" in msg and "</think>" not in msg:
                msg += "</think>"

            think_match = re.search(r"<think>(.*?)</think>", msg, re.DOTALL)
            execute_match = re.search(r"<execute>(.*?)</execute>", msg, re.DOTALL)
            answer_match = re.search(r"<solution>(.*?)</solution>", msg, re.DOTALL)

            state["messages"].append(AIMessage(content=msg.strip()))

            if answer_match:
                state["next_step"] = "end"
            elif execute_match:
                state["next_step"] = "execute"
            elif think_match:
                state["next_step"] = "generate"
            else:
                # tag 解析失败时，最多容忍 4 次重试（增加容错）
                error_count = sum(
                    1 for m in state["messages"] if isinstance(m, HumanMessage) and "no valid tags" in str(m.content)
                )
                if error_count >= 4:
                    state["next_step"] = "end"
                    state["messages"].append(
                        AIMessage(
                            content=(
                                "Execution terminated due to repeated parsing errors. "
                                "Please check your input and try again."
                            )
                        )
                    )
                else:
                    # 简洁提示，避免示例代码干扰后续解析
                    retry_hint = (
                        "Your response must contain either <execute>...</execute> for code execution "
                        "or <solution>...</solution> for the final answer. "
                        "The last response had no valid tags. Please regenerate with proper tags."
                    )
                    state["messages"].append(HumanMessage(content=retry_hint))
                    state["next_step"] = "generate"
                    print(f"[A1Executor] Warning: No valid tags found (attempt {error_count + 1}/4)")
            return state

        def execute(state: AgentState) -> AgentState:
            last_message = state["messages"][-1].content
            if "<execute>" in last_message and "</execute>" not in last_message:
                last_message += "</execute>"

            execute_match = re.search(r"<execute>(.*?)</execute>", last_message, re.DOTALL)
            if execute_match:
                if not hasattr(self, "_run_metrics"):
                    self._run_metrics = {"react_steps": 0, "actions": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
                self._run_metrics["actions"] += 1
                code = execute_match.group(1)
                timeout = self.timeout_seconds or 600

                # 按语言 marker 分发
                stripped = code.strip()
                if stripped.startswith("#!R"):
                    r_code = re.sub(r"^#!R", "", code, count=1).strip()
                    result = run_with_timeout(run_r_code, [r_code], timeout=timeout)
                elif stripped.startswith("#!BASH") or stripped.startswith("#!CLI") or stripped.startswith("# Bash"):
                    if stripped.startswith("#!CLI"):
                        cli_command = re.sub(r"^#!CLI", "", code, count=1).strip()
                        cli_command = cli_command.replace("\n", " ")
                        result = run_with_timeout(run_bash_script, [cli_command], timeout=timeout)
                    else:
                        bash_script = re.sub(r"^#!BASH|^# Bash script", "", code, count=1).strip()
                        result = run_with_timeout(run_bash_script, [bash_script], timeout=timeout)
                else:
                    # Python 路径
                    self._clear_execution_plots()
                    self._inject_custom_functions_to_repl()
                    result = run_with_timeout(run_python_repl, [code], timeout=timeout)

                if isinstance(result, str) and len(result) > 100000:
                    # Keep first 5K and last 5K characters to preserve important output
                    result = (
                        "The output is too long to be added to context. "
                        "Here are the first 5K and last 5K characters...\n"
                        + result[:5000]
                        + "\n\n... [truncated] ...\n\n"
                        + result[-5000:]
                    )

                # 记录 execution 元信息（包括图像）
                if not hasattr(self, "_execution_results"):
                    self._execution_results = []

                execution_plots = []
                try:
                    from biomni.tool.support_tools import get_captured_plots

                    current_plots = get_captured_plots()
                    execution_plots = list(current_plots)
                except Exception as e:
                    print(f"Warning: Could not capture plots from execution: {e}")
                    execution_plots = []

                execution_entry = {
                    "triggering_message": last_message,
                    "images": execution_plots,
                    "timestamp": datetime.now().isoformat(),
                }
                self._execution_results.append(execution_entry)

                observation = f"\n<observation>{result}</observation>"
                state["messages"].append(AIMessage(content=observation.strip()))
            return state

        def routing_function(state: AgentState) -> Literal["execute", "generate", "end"]:
            next_step = state.get("next_step")
            if next_step == "execute":
                return "execute"
            if next_step == "generate":
                return "generate"
            if next_step == "end":
                return "end"
            raise ValueError(f"Unexpected next_step: {next_step}")

        def routing_function_self_critic(state: AgentState) -> Literal["generate", "end"]:
            next_step = state.get("next_step")
            if next_step == "generate":
                return "generate"
            if next_step == "end":
                return "end"
            raise ValueError(f"Unexpected next_step: {next_step}")

        def execute_self_critic(state: AgentState) -> AgentState:
            if self.critic_count < self.test_time_scale_round:
                messages = state["messages"]
                feedback_prompt = f"""
Here is a reminder of what the user requested: {self.user_task}
Examine the previous executions, reasoning, and solutions.
Critique sharply what could be improved.
Be specific and constructive.
Think carefully about what is missing to fully solve the task.
Do not ask questions; only provide feedback.
"""
                feedback = self.llm.invoke(messages + [HumanMessage(content=feedback_prompt)])
                state["messages"].append(
                    HumanMessage(
                        content=(
                            "Wait... this is not enough to solve the task. "
                            "Here is some feedback for improvement:\n"
                            f"{feedback.content}"
                        )
                    )
                )
                self.critic_count += 1
                state["next_step"] = "generate"
            else:
                state["next_step"] = "end"
            return state

        # ---- 构图 ----
        workflow = StateGraph(AgentState)
        workflow.add_node("generate", generate)
        workflow.add_node("execute", execute)

        if self_critic:
            workflow.add_node("self_critic", execute_self_critic)
            workflow.add_conditional_edges(
                "generate",
                routing_function,
                path_map={"execute": "execute", "generate": "generate", "end": "self_critic"},
            )
            workflow.add_conditional_edges(
                "self_critic",
                routing_function_self_critic,
                path_map={"generate": "generate", "end": END},
            )
        else:
            workflow.add_conditional_edges(
                "generate",
                routing_function,
                path_map={"execute": "execute", "generate": "generate", "end": END},
            )

        workflow.add_edge("execute", "generate")
        workflow.add_edge(START, "generate")

        self.app = workflow.compile()
        self.checkpointer = MemorySaver()
        self.app.checkpointer = self.checkpointer

    # ======================================================================
    #  检索感知：仅对 tools + libraries 做 prompt 缩窄
    # ======================================================================
    def _prepare_resources_for_retrieval(self, prompt: str):
        """使用 ToolRetriever 对工具和软件库做检索，输出名称列表。"""
        if not self.use_tool_retriever or not hasattr(self, "tool_registry"):
            return None

        all_tools = self.tool_registry.tools
        library_descriptions = [
            {"name": name, "description": desc} for name, desc in self.library_content_dict.items()
        ]

        resources = {"tools": all_tools, "libraries": library_descriptions}
        selected_resources = self.retriever.prompt_based_retrieval(prompt, resources, llm=self.llm)

        selected_resources_names = {
            "tools": selected_resources.get("tools", []),
            "libraries": [
                lib["name"] if isinstance(lib, dict) else lib
                for lib in selected_resources.get("libraries", [])
            ],
        }
        return selected_resources_names

    def update_system_prompt_with_selected_resources(self, selected_resources):
        """基于检索结果（tools + libraries）更新 system_prompt。"""
        if not selected_resources:
            return

        # 工具按模块重新聚合（过滤 evaluate_ 开头的评估工具）
        tool_desc: dict[str, list[dict]] = {}
        for tool in selected_resources["tools"]:
            tool_name = tool.get("name") if isinstance(tool, dict) else getattr(tool, "name", "")
            if tool_name.startswith("evaluate_"):
                continue
            if isinstance(tool, dict):
                module_name = tool.get("module")
                if not module_name and hasattr(self, "module2api"):
                    for mod, apis in self.module2api.items():
                        for api in apis:
                            if api.get("name") == tool.get("name"):
                                module_name = mod
                                tool["module"] = module_name
                                break
                        if module_name:
                            break
                if not module_name:
                    module_name = "biomni.tool.scRNA_tools"
                    tool["module"] = module_name
                tool_desc.setdefault(module_name, []).append(tool)
            else:
                module_name = getattr(tool, "module_name", None)
                if not module_name and hasattr(self, "module2api"):
                    tool_name = getattr(tool, "name", str(tool))
                    for mod, apis in self.module2api.items():
                        for api in apis:
                            if api.get("name") == tool_name:
                                module_name = mod
                                tool.module_name = module_name
                                break
                        if module_name:
                            break
                if not module_name:
                    module_name = "biomni.tool.scRNA_tools"
                    tool.module_name = module_name
                tool_dict = {
                    "name": getattr(tool, "name", str(tool)),
                    "description": getattr(tool, "description", ""),
                    "parameters": getattr(tool, "parameters", {}),
                    "module": module_name,
                }
                tool_desc.setdefault(module_name, []).append(tool_dict)

        library_content_list = selected_resources.get("libraries", [])

        custom_tools = [
            {"name": name, "description": info["description"], "module": info["module"]}
            for name, info in self._custom_tools.items()
        ]
        custom_software = [
            {"name": name, "description": info["description"]}
            for name, info in self._custom_software.items()
        ]

        self.system_prompt = self._generate_system_prompt(
            tool_desc=tool_desc,
            data_lake_content=[],  # 不再出现在 prompt 中
            library_content_list=library_content_list,
            self_critic=self.self_critic,
            is_retrieval=True,
            custom_tools=custom_tools if custom_tools else None,
            custom_data=None,
            custom_software=custom_software if custom_software else None,
        )

    # ======================================================================
    #  公共执行接口：go / go_stream
    # ======================================================================
    def go(self, prompt: str):
        """运行完整 workflow，返回 log 与最后一个消息内容。"""
        self.critic_count = 0
        self.user_task = prompt
        self._run_metrics = {"react_steps": 0, "actions": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

        if self.use_tool_retriever:
            selected_resources_names = self._prepare_resources_for_retrieval(prompt)
            if selected_resources_names:
                self.update_system_prompt_with_selected_resources(selected_resources_names)

        inputs = {"messages": [HumanMessage(content=prompt)], "next_step": None}
        config = {"recursion_limit": 500, "configurable": {"thread_id": 42}}
        self.log: list[str] = []
        final_state = None

        for i, s in enumerate(self.app.stream(inputs, stream_mode="values", config=config)):
            message = s["messages"][-1]
            if i > 0:
                out = pretty_print(message, printout=True)
            else:
                out = pretty_print(message, printout=False)
            self.log.append(out)
            final_state = s

        self._conversation_state = final_state
        self.metrics = self._run_metrics
        return self.log, message.content

    def go_stream(self, prompt: str) -> Generator[dict, None, None]:
        """流式运行 workflow，每步 yield 一条输出。"""
        self.critic_count = 0
        self.user_task = prompt

        if self.use_tool_retriever:
            selected_resources_names = self._prepare_resources_for_retrieval(prompt)
            if selected_resources_names:
                self.update_system_prompt_with_selected_resources(selected_resources_names)

        inputs = {"messages": [HumanMessage(content=prompt)], "next_step": None}
        config = {"recursion_limit": 500, "configurable": {"thread_id": 42}}
        self.log: list[str] = []
        final_state = None

        for s in self.app.stream(inputs, stream_mode="values", config=config):
            message = s["messages"][-1]
            out = pretty_print(message, printout=False)
            self.log.append(out)
            final_state = s
            yield {"output": out}

        self._conversation_state = final_state

    # ======================================================================
    #  结果后处理（结构化抽取）
    # ======================================================================
    def result_formatting(self, output_class, task_intention: str):
        """使用 LLM 对 self.log 做结构化解析，产出 output_class dataclass。"""
        self.format_check_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "You are evaluateGPT, tasked with extract and parse the task output "
                        "based on the history of an agent. "
                        "Review the entire history of messages provided. "
                        "Here is the task output requirement: \n"
                        f"'{task_intention.replace('{', '{{').replace('}', '}}')}'.\n"
                    ),
                ),
                ("placeholder", "{messages}"),
            ]
        )
        checker_llm = self.format_check_prompt | self.llm.with_structured_output(output_class)
        result = checker_llm.invoke({"messages": [("user", str(self.log))]}).dict()
        return result

    # ======================================================================
    #  执行环境辅助函数
    # ======================================================================
    def _parse_tool_calls_from_code(self, code: str) -> list[str]:
        module2api = getattr(self, "module2api", {})
        custom_functions = getattr(self, "_custom_functions", {})
        return parse_tool_calls_from_code(code, module2api, custom_functions)

    def _parse_tool_calls_with_modules(self, code: str):
        module2api = getattr(self, "module2api", {})
        custom_functions = getattr(self, "_custom_functions", {})
        return parse_tool_calls_with_modules(code, module2api, custom_functions)

    def _inject_custom_functions_to_repl(self):
        custom_functions = getattr(self, "_custom_functions", {})
        from biomni.utils import inject_custom_functions_to_repl as _inject

        _inject(custom_functions)

    def _clear_execution_plots(self):
        """在新一轮 execute 前清空绘图缓存。"""
        try:
            from biomni.tool.support_tools import clear_captured_plots

            clear_captured_plots()
        except Exception as e:
            print(f"Warning: Could not clear execution plots: {e}")