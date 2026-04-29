from langchain.agents import create_agent

from agent.create_llm import qw_llm1, zhipu_llm
from agent.tools.tool_01 import web_search
from agent.tools.tool_02 import MyWebSearchTool

#todo:为什么调用千问大模型来使用联网搜索的工具可以正常运行，而调用原生智谱大模型来使用联网搜索的工具会报错？
agent = create_agent(
    qw_llm1,
    tools=[web_search],
    system_prompt="你是一个智能助手。尽可能调用工具来解决问题。",
)

# web_search2 = MyWebSearchTool()
#
# agent = create_agent(
#     qw_llm1,
#     tools=[web_search2],
#     system_prompt="你是一个智能助手。尽可能调用工具来解决问题。",
# )