from langchain_core.output_parsers import SimpleJsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

from agent.create_llm import qw_llm1, qw_llm2

resp = qw_llm1.invoke("你好,你用的是什么大模型")
print(type(resp))
print(resp)

# resp = qw_llm2.invoke("你好,你用的是什么大模型")
# print(type(resp))
# print(resp)

#使用SimpleJsonOutputParser格式化输出
#创建聊天提示词模板，要求模型以特定格式回答用户问题
prompt = ChatPromptTemplate.from_template(
    "尽你所能用中文回答用户问题。"
    '你必须始终输出一个包含"title","year","director","rating"键的json对象。其中"title"是电影的标题,"year"是电影的上映年份,"director"是电影的导演,"rating"是电影的评分（满分为10分）。'
    "{question}"    #用户问题占位符
)

chain = prompt | qw_llm2 | SimpleJsonOutputParser()
resp = chain.invoke({"question": "帮我整理《速度与激情8》的电影信息"})
print(resp)