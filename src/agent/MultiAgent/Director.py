# 从 operator 模块导入 add 函数，用于对列表进行累加操作
import asyncio
from operator import add
# 从 typing 模块导入 TypedDict 和 Annotated，用于类型注解
from typing import TypedDict, Annotated

from langgraph.prebuilt import create_react_agent
# 从 langchain_core.messages 导入 AnyMessage 类型，表示任何类型的消息
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph import config, graph
from langgraph.checkpoint.memory import InMemorySaver
# 从 langgraph.config 导入 get_stream_writer 函数，用于获取流式写入器
from langgraph.config import get_stream_writer
from langgraph.constants import START, END
# 从 langgraph.graph 导入 StateGraph 类，用于构建状态图
from langgraph.graph import StateGraph


from agent.env_utils import ALIBABA_API_KEY, ALIBABA_BASE_URL

NODES = [
    "supervisor",
    "travel",
    "joke",
    "couplet",
    "other"
]

llm = ChatOpenAI(
    model = "qwen3.5-plus",
    api_key=ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL,
    temperature=0.7
)

# 定义 State 类，继承自 TypedDict，用于描述状态结构
class State(TypedDict):

    # 定义 messages 字段，是一个 AnyMessage 列表，使用 add 函数进行累加合并
    messages : Annotated[list[AnyMessage], add]

    # 定义 type 字段，是一个字符串类型
    type : str

# 定义 supervisor_node 函数，作为监督节点
def supervisor_node(state: State):
    # 打印 supervisor_node 被调用的信息
    print(">>> supervisor_node")
    # 获取流式写入器对象
    writer = get_stream_writer()
    # 使用写入器写入节点信息
    writer({"node": ">>> supervisor_node"})

    #根据用户的问题进行分类，分类结果保存到 type 中
    prompt = """
    你是一个专业的客服助手，负责对用户的问题进行分类，并将任务分给其他 Agent 执行。
    如果用户的问题是和旅游路线规划相关的，那就返回 travel。
    如果用户的问题是希望讲一个笑话，那就返回 joke。
    如果用户的问题是希望对一个对联，那就返回 couplet。
    如果是其他的问题，返回 other。
    除了这几个选项外，不要返回任何其他的内容。
    """
    prompts = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": state["messages"][0]}
    ]
    # 如果已经有 type 属性了，表示问题已交由其他节点处理完成了
    if "type" in state:
        writer({"supervisor_step": f"已经获取到{state['type']}智能体处理结果"})
        return {"type":END}
    else:
        typeRes = llm.invoke(prompts).content
        writer({"supervisor_step": f"分类结果为{typeRes}"})
        if typeRes in NODES:
            return {"type":typeRes}
        else:
            raise ValueError(f"分类结果{typeRes}不在{NODES}中")


# 定义 travel_node 函数，作为旅行相关任务的节点
async def travel_node(state: State):
    # 打印 travel_node 被调用的信息
    print(">>> travel_node")
    # 获取流式写入器对象
    writer = get_stream_writer()
    # 使用写入器写入节点信息
    writer({"node": ">>> travel_node"})

    # 高德地图的 MCP 配置信息
    client = MultiServerMCPClient(
        {
            "amap-maps": {
                "command": "npx",
                "args": [
                    "-y",
                    "@amap/amap-maps-mcp-server"
                ],
                "env": {
                    "AMAP_MAPS_API_KEY": "db0eca6346db5df468b8f518da112c2f"
                },
                "transport": "stdio"
            }
        }
    )
    tools = await client.get_tools()

    # 使用 langgraph.prebuilt 的 create_react_agent，支持 MCP 工具
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt="你是一个旅游规划助手，根据用户的问题，生成一个 200 个字以内的旅游规划，用中文回答。"
    )

    # 获取最后一条用户消息作为 input
    last_msg = state["messages"][-1] if state["messages"] else ""
    user_input = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    # 异步调用 agent
    response = await agent.ainvoke({"messages": [("user", user_input)]})

    # 提取 agent 的最终结果
    result_content = response["messages"][-1].content
    writer({"travel_step": response})
    return {"messages":[HumanMessage(content=result_content)], "type":"travel"}

# 定义 joke_node 函数，作为笑话相关任务的节点
def joke_node(state: State):
    # 打印 joke_node 被调用的信息
    print(">>> joke_node")
    # 获取流式写入器对象
    writer = get_stream_writer()
    # 使用写入器写入节点信息
    writer({"node": ">>> joke_node"})

    prompt = """你是一个笑话大师，根据用户的问题，生成一个 200 个字以内的笑话"""
    prompts = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": state["messages"][0]}
    ]
    jokeRes = llm.invoke(prompts).content
    return {"messages":[HumanMessage(content=jokeRes)], "type":"joke"}

# 定义 couplet_node 函数，作为对联相关任务的节点
async def couplet_node(state: State):
    # 打印 couplet_node 被调用的信息
    print(">>> couplet_node")
    # 获取流式写入器对象
    writer = get_stream_writer()
    # 使用写入器写入节点信息
    writer({"node": ">>> couplet_node"})

    from agent.MultiAgent.couplet_search_tool import search_couplet

    # 获取最后一条用户消息作为 input
    last_msg = state["messages"][-1] if state["messages"] else ""
    user_input = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    # 使用 langgraph.prebuilt 的 create_react_agent，支持自定义工具
    agent = create_react_agent(
        model=llm,
        tools=[search_couplet],
        prompt="你是一个对联大师，根据用户的问题或主题，使用 search_couplet 工具搜索匹配的对联并返回给用户。用中文回答，每次返回 1-2 副最合适的对联即可。"
    )

    # 异步调用 agent
    response = await agent.ainvoke({"messages": [("user", user_input)]})

    # 提取 agent 的最终结果
    result_content = response["messages"][-1].content
    writer({"couplet_step": response})
    return {"messages":[HumanMessage(content=result_content)], "type":"couplet"}

# 定义 other_node 函数，作为其他任务的节点
def other_node(state: State):
    # 打印 other_node 被调用的信息
    print(">>> other_node")
    # 获取流式写入器对象
    writer = get_stream_writer()
    # 使用写入器写入节点信息
    writer({"node": ">>> other_node"})
    return {"messages":[HumanMessage(content="我暂时无法回答这个问题")], "type":"other"}

# 定义路由函数，根据状态判断路由到哪个节点
def routing_func(state: State):
    # 如果状态类型是 travel，返回 travel_node 节点
    if state["type"] == "travel":
        return "travel_node"
    # 如果状态类型是 joke，返回 joke_node 节点
    elif state["type"] == "joke":
        return "joke_node"
    # 如果状态类型是 couplet，返回 couplet_node 节点
    elif state["type"] == "couplet":
        return "couplet_node"
    # 如果状态类型是 other，返回 other_node 节点
    elif state["type"] == END:
        return END
    else:
        return "other_node"

# 构建图
builder = StateGraph(State)
# 向图中添加 supervisor_node 节点
builder.add_node("supervisor_node",supervisor_node)
# 向图中添加 travel_node 节点
builder.add_node("travel_node",travel_node)
# 向图中添加 joke_node 节点
builder.add_node("joke_node",joke_node)
# 向图中添加 couplet_node 节点
builder.add_node("couplet_node",couplet_node)
# 向图中添加 other_node 节点
builder.add_node("other_node",other_node)

# 添加 Edge 固定边
builder.add_edge(START, "supervisor_node")
# 添加条件边
builder.add_conditional_edges("supervisor_node", routing_func, ["travel_node", "joke_node", "couplet_node", "other_node", END])
builder.add_edge("travel_node", "supervisor_node")
builder.add_edge("joke_node", "supervisor_node")
builder.add_edge("couplet_node", "supervisor_node")
builder.add_edge("other_node", "supervisor_node")



# 初始化 InMemorySaver
checkpointer = InMemorySaver()
# 构建 Graph
graph = builder.compile(checkpointer=checkpointer)

if __name__ == '__main__':
    config = {
        "configurable":{
            "thread_id": "1"
        }
    }
    # for chunk in graph.stream(
    #         {"messages":["今天天气怎么样"]},
    #         config,
    #         stream_mode="values"
    # ):
    #     print(chunk)

    async def main():
        # 测试驾车路线功能
        # res = await graph.ainvoke(
        #     {"messages":["来一副关于春天的对联"]},
        #     config,
        #     stream_mode="values"
        # )

        # 测试对联功能
        res = await graph.ainvoke(
            {"messages":["来一副关于春天的对联"]},
            config,
            stream_mode="values"
        )
        # print(res["messages"][-1].content)
        print(res)

    asyncio.run(main())
