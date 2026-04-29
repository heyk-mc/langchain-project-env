
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI

from agent.env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY

# 定义全局字典，用于存储所有用户/会话的对话记忆
store = {}

# 定义一个函数，实现多会话隔离
def get_session_history(session_id: str):
    """
        根据会话唯一标识（session_id）获取对应的会话历史，实现多会话隔离
        :param session_id: 会话唯一标识（如用户ID、会话ID），用于区分不同会话
        :return: 对应session_id的ChatMessageHistory实例（会话历史载体）
        """
    history = store.get(session_id)

    if history is None:
        history = InMemoryChatMessageHistory()
        store[session_id] = history
    return history

# 构建结构化聊天提示词模板，包含系统消息、历史消息占位符、人类输入，支持会话上下文关联
prompt = ChatPromptTemplate.from_messages([
    ('system', '你是一个专业的助手，你有{ability}的能力，用 30 个字以内回答用户的问题'),
    MessagesPlaceholder(variable_name='history', optional=True),
    ('human', '{input}'),
])

# 创建 ChatOpenAI 模型实例，作为对话生成和摘要生成的核心引擎
llm = ChatOpenAI(
    model="qwen3.5-plus",  # 指定使用的模型名称（通义千问 plus 版本，具备较强的理解和生成能力）
    base_url= ALIBABA_BASE_URL,  # 阿里云通义千问的 OpenAI 兼容 API 地址
    api_key=ALIBABA_API_KEY,  # 安全存储 API 密钥（敏感信息），SecretStr 会隐藏明文展示
    temperature=0.7)  # 模型生成内容的随机性参数（0-1区间），0.7 兼顾逻辑性和一定的创造性（注：原注释"亲密度"不准确，应为"随机性/创造性"）

# 构建链
chain = prompt | llm

# ---------------------- 为基础链添加会话历史管理与隔离能力 ----------------------
# 封装RunnableWithMessageHistory，为基础链赋予「会话历史记忆+多会话隔离」的核心能力
with_message_history = RunnableWithMessageHistory(
    chain,
    get_session_history=get_session_history,
    input_messages_key="input",  # 指定用户输入对应的键名，与prompt中的{input}和invoke传入的参数对应
    history_messages_key="history"  # 指定会话历史对应的键名，与MessagesPlaceholder的variable_name对应
)

# ---------------------- 第一次调用：会话user_123 首次提问 ----------------------
# 调用带会话历史的链式结构，向session_id=user_123的会话发送首次提问
resp1 = with_message_history.invoke(
    # 传入提示词模板所需的动态参数：能力类型和用户输入
    {
        "ability": "Java开发",
        "input": "什么是JVM"
    },
    # 配置会话唯一标识，指定本次调用归属的会话（实现会话隔离的关键配置）
    config={"configurable":{"session_id": "user_123"}}
)
# 打印全局存储字典store，查看session_id=user_123的会话历史是否已创建并存储
print(f"store1：{store}")
# 打印第一次调用的AI回复内容（提取Message对象的content属性，获取纯文本回复）
print(f"resp1:{resp1.content}",end="\n\n")

# ---------------------- 第二次调用：会话user_123 后续追问 ----------------------
# 继续调用带会话历史的链式结构，向同一个session_id=user_123的会话发送追问
resp2 = with_message_history.invoke(
    # 传入提示词模板所需的动态参数，本次要求重新回答JVM相关问题
    {
        "ability": "Java开发",
        "input": "重新回答一次"
    },
    # 配置相同的session_id=user_123，确保归属同一个会话，可关联上一轮对话上下文
    config={"configurable":{"session_id": "user_123"}}
)

# 打印全局存储字典store，查看session_id=user_123的会话历史是否已追加本轮对话
print(f"store2：{store}")
# 打印第二次调用的AI回复内容
print(f"resp2:{resp2.content}",end="\n\n")

