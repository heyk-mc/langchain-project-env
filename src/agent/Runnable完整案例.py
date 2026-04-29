from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_openai import ChatOpenAI

from agent.env_utils import ALIBABA_API_KEY, ALIBABA_BASE_URL

# 初始化大模型
model = ChatOpenAI(
    model="qwen3.5-plus",
    api_key=ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL,
    temperature=0.7
)

# 初始化json格式输出解析器
parser = JsonOutputParser()

# 定义提示词模板
attractions_prompt = ChatPromptTemplate.from_template(
    """
        介绍{city}的{num}个景点，返回json格式：
        {{
            "city": "城市",
            "num": "编号",
            "introduce": "景点介绍"
        }}
    """
)

book_prompt = ChatPromptTemplate.from_template(
    """
        介绍{city}相关的{num}本书籍，返回json格式：
        {{
            "city": "城市",
            "num": "编号",
            "introduce": "书籍介绍"
        }}
    """
)

# 构建独立的处理链
attractions_chain = attractions_prompt | model | parser

book_chain = book_prompt | model | parser

# 并行执行两条链
all_chain = RunnableParallel(
    attractions=attractions_chain,
    book=book_chain
)

# 构造主函数，测试并运行并行执行链
if __name__ == '__main__':

    input_data = {
        "city": "北京",
        "num": 5
    }

    resp = all_chain.invoke(input_data)
    print(resp)