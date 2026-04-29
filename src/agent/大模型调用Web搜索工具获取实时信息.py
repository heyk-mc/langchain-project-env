import os

from langchain_community.utilities import SearchApiAPIWrapper
from langchain_core.messages import ToolMessage
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from agent.env_utils import ALIBABA_API_KEY, ALIBABA_BASE_URL

# 设置api密钥
os.environ["SEARCH_API_API_KEY"] = os.getenv("SEARCHAPI_API_KEY")
# 实例化搜索工具对象
search = SearchApiAPIWrapper()


# 定义搜索工具函数
@tool
def search_tool(query : str):
    """搜索工具，用于获取实时信息"""
    try:
        resp = search.results(query)
        # 格式化搜索结果
        return "\n\n".join([f"来源:{res['title']}\n内容:{res['snippet']}" for res in resp['organic_results']])
    except Exception as e:
        return f"搜索失败: {str(e)}"


@tool
def add(a : int, b : int):
    """
    加法计算工具：用于执行简单的整数加法运算
    参数:
        a (int): 加数1
        b (int): 加数2
    返回:
        int: a + b的计算结果
    """
    return a + b


# 初始化大模型
model = ChatOpenAI(
    model="qwen3.5-plus",
    api_key=ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL,
    temperature=0.7
)

# 构建提示词模板
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个专业的ai助手，回答用户的问题，必要时使用搜索工具来回答。"),
        ("human", "问题：{input}")
    ]
)

# # 定义REACT智能体的提示词模板，严格遵循REACT的「思考-行动-观察」循环格式
# # 该模板是REACT智能体运行的核心指引，规定了智能体的行为逻辑和输出格式
# template = """
# Answer the following questions as best you can. You have access to the following tools:
# {tools}  # 占位符：将自动填充所有工具的名称和功能描述
# Use the following format:
# Question: the input question you must answer
# Thought: you should always think about what to do  # 思考：判断是否需要调用工具、调用哪个工具
# Action: the action to take, should be one of [{tool_names}]  # 行动：指定要调用的工具名称（必须在工具列表中）
# Action Input: the input to the action  # 行动输入：传递给工具的入参
# Observation: the result of the action  # 观察：接收工具执行后的返回结果
# ... (this Thought/Action/Action Input/Observation can repeat N times)  # 可循环多次，完成复杂任务
# Thought: I now know the final answer  # 最终思考：确认已获取足够信息，可得出最终答案
# Final Answer: the final answer to the original input question  # 最终答案：返回给用户的完整结果
#
# Begin!  # 启动指令，提示智能体开始执行任务
# Question: {input}  # 占位符：接收用户传入的查询输入
# Thought:{agent_scratchpad}  # 占位符：存储智能体的思考过程、行动记录和中间结果（不可删除）
# """


# 工具绑定与链构建
tool_dict = {"search_tool": search_tool, "add": add}
tools = [tool_dict[tool_name] for tool_name in tool_dict]
llm_with_tools = model.bind_tools(tools)

chain = {"input" : RunnablePassthrough()} | prompt_template | llm_with_tools

resp = chain.invoke({"input": "26+30等于多少？"})
# 获取模型的初始相应
print(resp)

#=====================处理工具调用逻辑======================
# 提取模型返回的工具调用指令，tool_calls为空则无需调用工具
tool_calls = resp.tool_calls

# 构建历史消息，包含初始提示词和初始模型响应
history_message = prompt_template.invoke({"input": resp.content}).to_messages()
history_message.append(resp)

# 判断是否需要调用工具
if(len(tool_calls) <= 0):
    print(f"无需调用工具，直接回答：{resp.content}")
else:
    print(f"需要调用工具，工具调用指令：{tool_calls}")
    print(f"历史消息：{history_message}")

    # 循环处理每个工具调用指令
    for tool_call in tool_calls:
        # 提取工具调用参数
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args")
        print(f"调用工具：{tool_name}，参数：{tool_args}")

        # 调用对应工具函数，获取工具输出
        tool_output = tool_dict[tool_name].invoke(tool_args)

        # 封装工具返回结果为ToolMessage（包含tool_call_id便于关联调用）
        tool_message = ToolMessage(
            tool_call_id=tool_call.get("id"),
            content=tool_output,
            name=tool_name
        )
        print(f"工具返回结果：{tool_message}")

        # 将工具返回结果添加到历史消息中
        history_message.append(tool_message)
        print(f"更新后的历史消息：{history_message}")

        # 再次调用模型，传入更新后的历史消息
        resp = llm_with_tools.invoke(history_message)
        print(f"模型响应：{resp.content}")



