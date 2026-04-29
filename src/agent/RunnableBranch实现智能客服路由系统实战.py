from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_openai import ChatOpenAI

from agent.env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY

# 初始化大语言模型
model = ChatOpenAI(
    model="qwen3.5-plus",
    base_url=ALIBABA_BASE_URL,
    api_key=ALIBABA_API_KEY,
    temperature=0.7
)


# 构建不同场景的专业子链
# 1.技术支持链
tech_prompt = ChatPromptTemplate.from_template(
    "你是一名技术专家，请回答一下问题:{input}"
)

tech_chain = tech_prompt | model | StrOutputParser()

# 2.财务问题链
bill_prompt = ChatPromptTemplate.from_template(
    "你是一名财务专员，请回答以下问题：{input}"
)

bill_chain = bill_prompt | model | StrOutputParser()

# 3.默认通用链
default_prompt = ChatPromptTemplate.from_template(
    "你是一名客服专员，请回答以下问题：{input}"
)

default_chain = default_prompt | model | StrOutputParser()

#===================定义路由判断函数===========================

def is_tech_question(input: dict) -> bool:
    """
    判断用户输入是否为技术问题
    Args:
        input: 包含用户输入的字典，格式为{"input":"用户输入的问题"}
    Returns:
        bool: 包含技术关键词返回True,否则返回False
    """
    #提取用户输入的内容，默认为空字符串，避免KeyError
    input_value = input.get("input", "")
    # 技术问题关键词列表（可根据实际业务扩展）
    tech_keywords = ["技术", "故障", "安装", "错误", "bug", "无法运行"]
    #检查输入是否包含技术关键词
    return any(keyword in input_value for keyword in tech_keywords)

def is_bill_question(input: dict) -> bool:
    """
    判断用户输入是否为财务问题
    Args:
        input: 包含用户输入的字典，格式为{"input":"用户输入的问题"}
    Returns:
        bool: 包含技术关键词返回True,否则返回False
    """
    #提取用户输入的内容，默认为空字符串，避免KeyError
    input_value = input.get("input", "")
    # 财务问题关键词列表（原代码注释错误，已修正）
    billing_keywords = ["账单", "支付", "费用", "发票", "退款"]
    #检查输入是否包含技术关键词
    return any(keyword in input_value for keyword in billing_keywords)


# ======================== 构建路由分支（模拟if-else） ========================
# RunnableBranch：按顺序执行判断，匹配第一个为True的条件则执行对应子链，否则执行默认链
# 逻辑等价于：if is_tech_question → tech_chain; elif is_billing_question → billing_chain; else → default_chain
branch = RunnableBranch(
    (is_tech_question, tech_chain),
    (is_bill_question, bill_chain),
    default_chain
)

#===============构建带日志的路由链（用于监控/调试）=============================
def log_decision(input_data):
    """日志函数：打印路由判断的输入数据，便于调试和监控"""
    print(f"路由检查输入：{input_data}")
    return input_data  # 透传输入数据，不影响后续流程

# 带日志的路由链：先打印日志 → 再执行路由分支
log_chain_branch = RunnableLambda(log_decision) | branch
print(log_chain_branch)
#=======================构建完整的路由链路=====================
# 1. RunnableLambda(lambda x: {"input": x})：将原始字符串输入转为字典（适配路由函数的输入格式）
# 2. | branch：执行路由分支，匹配对应子链
full_chain = RunnableLambda(lambda x: {"input": x}) | branch

# ======================== 测试不同类型的用户问题 ========================
# # 测试1：技术问题 → 路由到技术支持链
# tech_response = full_chain.invoke("如何处理系统安装故障？")
# print("【技术问题回复】：", tech_response)

# 测试2：财务问题 → 路由到财务链
billing_response = full_chain.invoke("如何查询本月的消费账单？")
print("【财务问题回复】：", billing_response)
#
# # 测试3：通用问题 → 路由到默认通用链
# common_response = full_chain.invoke("请问你们的工作时间是什么？")
# print("【通用问题回复】：", common_response)

