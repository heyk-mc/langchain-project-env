from typing import Type

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import tools

from agent.env_utils import ALIBABA_API_KEY, ALIBABA_BASE_URL


# 定义大模型可调用的工具

@tool
def multiply(a : int ,b : int) -> int:
    """
        工具功能描述（给大模型看）：计算两个整数的乘法（a * b）
        :param a: 第一个整数参数
        :param b: 第二个整数参数
        :return: 两数相乘的结果
        """
    return a * b

@tool
def add(a : int ,b : int) -> int:
    """
        工具功能描述（给大模型看）：计算两个整数的加法（a + b）
        :param a: 第一个整数参数
        :param b: 第二个整数参数
        :return: 两数相加的结果
        """
    return a + b

# 初始化大模型
model = ChatOpenAI(
    model="qwen3.5-plus",
    api_key=ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL,
    temperature=0.7
)

# 绑定工具
llm_with_tools = model.bind_tools([multiply, add])

# 格式化消息
query = "计算25*48等于多少？"

message = [
    HumanMessage(content=query)
]

# 调用绑定工具的模型，模型会先分析问题，生成工具调用指令
ai_message = llm_with_tools.invoke(message)
print(ai_message.tool_calls)  # 可打印查看工具调用详情（包含工具名称、参数等）
message.append(ai_message)

# 执行模型指定的工具调用
# 遍历模型生成的工具调用指令(可能调用多个工具)
for tool_call in ai_message.tool_calls:
    # 根据工具名称匹配对应的工具函数（统一转为小写避免大小写问题）
    selected_tool = {"add": add, "multiply": multiply}[tool_call['name'].lower()]
    print(type(selected_tool))
    # 调用工具：传入工具调用指令中的参数，执行工具并获取结果
    tool_msg = selected_tool.invoke(tool_call)
    print(f"工具执行结果:{tool_msg}")
    # 将工具执行结果加入消息列表（作为上下文，供模型生成最终回答）
    message.append(tool_msg)

# 打印完整消息列表（查看上下文流转：用户消息 → 模型工具调用 → 工具结果）
print("完整消息上下文:", message)

# -------------------- 第六步：模型基于工具结果生成最终回答 --------------------
# 模型结合用户问题、工具调用指令、工具执行结果，生成自然语言回答
result = llm_with_tools.invoke(message)
print(f"AI最终回复:{result.content}")  # 输出类似：2乘以3的结果是6。
