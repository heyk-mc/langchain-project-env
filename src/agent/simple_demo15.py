from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr, BaseModel, Field

from agent.env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY

#绑定模型
llm = ChatOpenAI(
    model="qwen3.5-plus",
    temperature=0.7,
    base_url=ALIBABA_BASE_URL,  # 指定大模型服务的接口地址（阿里云通义千问兼容OpenAI格式的接口）
    api_key=SecretStr(ALIBABA_API_KEY),
)

# class UserInfo(BaseModel):
#     name: str=Field(..., title="用户姓名")
#     age: int=Field(..., title="用户年龄")
#     hobby: str=Field(..., title="用户爱好")
#
# #定义pydantic输出解析器
# parser = PydanticOutputParser(pydantic_object=UserInfo)
#
# #提示词
# template = ChatPromptTemplate.from_template("""
#         你是一个文本助手，提取用户信息{input}， 必须遵守格式{format_instructions}
#     """)
#
# #预先填充格式指令
# prompt_partial = template.partial(format_instructions=parser.get_format_instructions())
#
# chain = prompt_partial | llm | parser
#
# resp = chain.invoke({"input": "张三，18岁，喜欢篮球"})
# print(resp)
#
# #打印UserInfo模型实例
# print(type(resp))
#
# #将模型实例转换为字典
# print(resp.model_dump())


# template = ChatPromptTemplate.from_template("""
#         你是一个文本助手，提取用户信息{input}
#     """)
#
# chain = template | llm
#
# resp = chain.invoke({"input": "张三，18岁，喜欢篮球"})
# print(resp)

# ---------------------- 项目实战：大模型情感分析系统（结构化输出） ----------------------
# 定义情感分析结果的数据模型（项目中约束情感分析的输出结构）
class SentimentResult(BaseModel):
    sentiment : str  # 情感倾向（如正面/负面/中性，项目中用于业务判断）
    confidence : float  # 情感判断置信度（0-1，项目中用于评估结果可靠性）
    keyword : list[str]  # 情感相关关键词（项目中用于文本特征提取）

# 创建情感分析专用解析器（关联情感分析数据模型）
parse = PydanticOutputParser(pydantic_object=SentimentResult)
# 构建情感分析提示词模板并预先注入格式指令（项目中标准化情感分析引导语）
prompt = (ChatPromptTemplate.from_template(
    "请用中文对下面这句话进行情感分析：{input}，并给出关键词，必须遵守格式{format_instructions}")
          .partial(format_instructions = parse.get_format_instructions()))
# 构建情感分析链式调用流程
chain = prompt | llm | parse
# 传入待分析文本（项目中可替换为业务中的评论、反馈等文本数据）
response = chain.invoke({"input": "商品很好!"})
print(response)  # 打印情感分析结构化结果
print(response.model_dump())  # 转为字典，用于项目内数据处理
print(response.model_dump_json())  # 转为JSON字符串，用于项目接口返回或文件存储


