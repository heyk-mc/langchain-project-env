import json

import redis

from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory, ConfigurableFieldSpec
from langchain_openai import ChatOpenAI

from agent.env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY

# # 直接缓存到内存，简单起见
# store = {}

# 长期记忆缓存到redis

REDIS_URL = "redis://localhost:6379"

# 创建 Redis 客户端对象（用于直接操作 Redis 查看/管理数据）
redis_client = redis.from_url(REDIS_URL, decode_responses=True)

# # 双层会话历史获取函数
# def get_session_history(user_id: str, session_id: str):
#     """
#         根据「用户唯一标识（user_id）+ 会话唯一标识（session_id）」获取对应的会话历史，实现双层隔离
#         :param user_id: 租户/用户唯一标识，用于区分不同用户（多租户核心）
#         :param session_id: 会话唯一标识，用于区分同一用户的不同会话
#         :return: 对应 (user_id, session_id) 的ChatMessageHistory实例（会话历史载体）
#         """
#     if (user_id, session_id) not in store:
#
#         store[(user_id, session_id)] = InMemoryChatMessageHistory()
#
#     return store[(user_id, session_id)]
#
# # 创建 ChatOpenAI 模型实例，作为对话生成和摘要生成的核心引擎
# llm = ChatOpenAI(
#     model="qwen3.5-plus",  # 指定使用的模型名称（通义千问 plus 版本，具备较强的理解和生成能力）
#     base_url= ALIBABA_BASE_URL,  # 阿里云通义千问的 OpenAI 兼容 API 地址
#     api_key=ALIBABA_API_KEY,  # 安全存储 API 密钥（敏感信息），SecretStr 会隐藏明文展示
#     temperature=0.7)  # 模型生成内容的随机性参数（0-1区间），0.7 兼顾逻辑性和一定的创造性（注：原注释"亲密度"不准确，应为"随机性/创造性"）


# 双层会话历史获取函数
def get_session_history(user_id: str, session_id: str):
    """
        根据「用户唯一标识（user_id）+ 会话唯一标识（session_id）」获取对应的会话历史，实现双层隔离
        :param user_id: 租户/用户唯一标识，用于区分不同用户（多租户核心）
        :param session_id: 会话唯一标识，用于区分同一用户的不同会话
        :return: 对应 (user_id, session_id) 的ChatMessageHistory实例（会话历史载体）
        """
    """使用 Redis 存储对话历史"""
    key = f"chat:{user_id}:{session_id}"  # 如：chat:1:1
    return RedisChatMessageHistory(session_id=key, url=REDIS_URL)

# 创建 ChatOpenAI 模型实例，作为对话生成和摘要生成的核心引擎
llm = ChatOpenAI(
    model="qwen3.5-plus",  # 指定使用的模型名称（通义千问 plus 版本，具备较强的理解和生成能力）
    base_url= ALIBABA_BASE_URL,  # 阿里云通义千问的 OpenAI 兼容 API 地址
    api_key=ALIBABA_API_KEY,  # 安全存储 API 密钥（敏感信息），SecretStr 会隐藏明文展示
    temperature=0.7)  # 模型生成内容的随机性参数（0-1区间），0.7 兼顾逻辑性和一定的创造性（注：原注释"亲密度"不准确，应为"随机性/创造性"）


# 创建提示词模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的助手，能够根据用户的问题生成专业的回答。"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chain = prompt | llm

# 封装RunnableWithMessageHistory，为基础链赋予「多租户+多会话」双层隔离的会话历史管理能力
with_message_history = RunnableWithMessageHistory(
    chain,
    get_session_history = get_session_history,
    input_messages_key="input",
    history_messages_key="history",  # 指定会话历史对应的键名，与MessagesPlaceholder的variable_name对应
    # 定义自定义可配置字段（核心：为get_session_history传递多参数）
    history_factory_config=[
        # 定义第一个自定义字段：user_id（用户唯一标识）
        ConfigurableFieldSpec(
            id="user_id",
            name="用户id",
            description="用户唯一标识，用于区分不同用户（多租户核心）",
            annotation=str,  # 字段数据类型，指定为字符串类型
            default="",  # 字段默认值
            is_shared=True  # 标记字段为共享配置，可在config中传递
        ),
        # 定义第二个自定义字段：session_id（会话唯一标识）
        ConfigurableFieldSpec(
            id="session_id",
            name="会话id",
            description="会话唯一标识，用于区分同一用户的不同会话",
            annotation=str,  # 字段数据类型，指定为字符串类型
            default="",  # 字段默认值
            is_shared=True  # 标记字段为共享配置，可在config中传递
        ),
    ]
)

# ---------------------- 第一次调用：用户1 + 会话1 首次提问 ----------------------
# 调用带双层隔离记忆的链式结构，向（user_id=1, session_id=1）的组合发送首次提问
# resp1 = with_message_history.invoke(
#     # 传入提示词模板所需的动态参数：能力类型和用户输入（封装为HumanMessage对象）
#     {
#         "ability": "Java开发",
#         "input": "什么是JVM"
#     },
#     # 配置双层唯一标识，指定本次调用归属的「用户+会话」（实现双层隔离的关键配置）
#     config={'configurable':{"user_id":"1", 'session_id':"1"}}
# )

# 打印全局存储字典store，查看（1,1）组合的会话历史是否已创建并存储
# print(f"store1：{store}")
# 打印第一次调用的AI回复内容（提取Message对象的content属性，获取纯文本回复）
# print(f"resp1:{resp1.content}",end="\n\n")

# ---------------------- 第二次调用：用户1 + 会话1 后续追问 ----------------------
# 继续调用带双层隔离记忆的链式结构，向同一个（user_id=1, session_id=1）组合发送追问
# resp2 = with_message_history.invoke(
#     # 传入提示词模板所需的动态参数，本次要求重新回答JVM相关问题
#     {
#         "ability": "Java开发",
#         "input": "重新回答一次"
#     },
#     # 配置相同的「用户+会话」组合，确保归属同一上下文，可关联上一轮对话
#     config={'configurable':{"user_id":"1", 'session_id':"1"}}
# )

# 打印全局存储字典store，查看（1,1）组合的会话历史是否已追加本轮对话
# print(f"store2：{store}")
# 打印第二次调用的AI回复内容
# print(f"resp2:{resp2.content}",end="\n\n")


# 1. 查看所有会话键
keys = redis_client.keys("message_store:chat:*")
print(f"所有会话：{keys}")

# 2. 查看指定会话内容
def view_history(user_id, session_id):
    key = f"message_store:chat:{user_id}:{session_id}"
    messages = redis_client.lrange(key, 0, -1)  # LRANGE 读取 List
    if messages:
        print(f"\n=== 用户{user_id} - 会话{session_id} ({len(messages)} 条消息) ===")
        for msg_str in messages:
            msg = json.loads(msg_str)
            role = "用户" if msg.get("type") == "human" else "AI"
            content = msg.get("data", {}).get("content", "")[:50]
            print(f"{role}: {content}...")
    else:
        print("该会话不存在")

# 示例
view_history("1", "1")