from langchain_core.prompts import PromptTemplate

# 定义提示词模板
template = "请为我生成一个关于{topic}的{style}故事。"

# 创建PromptTemplate对象
prompt = PromptTemplate(
    input_variables=["topic", "style"],
    # partial_variables={"style": "励志"},
    template=template
)

# 使用模板生成提示词
result = prompt.format(topic="人工智能", style="科幻")
# print(result)

print(prompt.input_variables)


