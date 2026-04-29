from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

# 多角色聊天提示词模板
# 先构建单条消息模板，再组合成多角色聊天提示词模板
# 构建系统提示词模板
system_template = SystemMessagePromptTemplate.from_template(
    "你是一个{role},请用{language}回答问题"
 )

# 构建用户提示词模板
user_template = HumanMessagePromptTemplate.from_template(
    "{question}"
)

# 构建多角色聊天提示词模板，包含系统提示词和用户提示词  
chat_prompt = ChatPromptTemplate.from_messages([
    system_template,
    user_template
])

#调用format_messages方法，传入变量参数，生成完整的提示词对象
messages = chat_prompt.format_messages(
    role="翻译专家",
    language="英语",
    question="请将以下中文翻译成英文：今天天气很好"
)

print(messages)

