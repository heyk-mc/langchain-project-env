from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import OpenAIEmbeddings
from sympy.sets.sets import simplify_intersection

from agent.create_llm import qw_llm1

from langchain_core.output_parsers import StrOutputParser

from agent.env_utils import OPENAI_API_KEY, OPENAI_BASE_URL

# # 1.准备模型
# model = qw_llm1
#
# #2.准备提示词模板
# prompt_temp = ChatPromptTemplate.from_messages([
#     ("system", "将{text}翻译为{language}"),
#     ("human", "{input}")
# ])
#
# #3.准备解析器
#
# parser = StrOutputParser()
#
# #4.准备链
# chain = prompt_temp | model | parser
#
# #5.运行链
# result = chain.invoke({"text": "你好", "language": "英文", "input": "你好"})
# print(result)


# 1.准备模型
model = qw_llm1

# 2.文档数据
# 创建10个测试文档
documents = [
    Document(
        page_content="Python是一种高级编程语言，以其简洁的语法和强大的功能而闻名。Python广泛应用于Web开发、数据科学、人工智能等领域。",
        metadata={
            "title": "Python简介",
            "category": "programming_language",
            "tags": ["python", "introduction", "programming"],
            "author": "tech_writer",
            "date": "2024-01-15"
        }
    ),
    Document(
        page_content="机器学习是人工智能的一个分支，专注于开发算法，使计算机能够从数据中学习并做出预测或决策，而无需明确编程来执行特定任务。",
        metadata={
            "title": "机器学习概述",
            "category": "artificial_intelligence",
            "tags": ["machine_learning", "ai", "data_science"],
            "author": "ai_researcher",
            "date": "2024-01-16"
        }
    ),
    Document(
        page_content="深度学习是机器学习的一个子领域，使用多层神经网络来模拟人脑处理数据的方式。它在图像识别、语音识别和自然语言处理方面取得了显著成就。",
        metadata={
            "title": "深度学习原理",
            "category": "deep_learning",
            "tags": ["neural_networks", "deep_learning", "ai"],
            "author": "neural_expert",
            "date": "2024-01-17"
        }
    ),
    Document(
        page_content="数据科学是一门跨学科领域，结合统计学、数据分析、机器学习和相关知识，从结构化和非结构化数据中提取知识和见解。",
        metadata={
            "title": "数据科学入门",
            "category": "data_science",
            "tags": ["data_science", "statistics", "analysis"],
            "author": "data_scientist",
            "date": "2024-01-18"
        }
    ),
    Document(
        page_content="自然语言处理（NLP）是计算机科学和人工智能的分支，专注于计算机与人类语言之间的交互。NLP技术用于翻译、情感分析和语音识别等应用。",
        metadata={
            "title": "自然语言处理技术",
            "category": "nlp",
            "tags": ["nlp", "language_processing", "ai"],
            "author": "linguistics_expert",
            "date": "2024-01-19"
        }
    ),
    Document(
        page_content="云计算提供按需访问计算资源，如服务器、存储、数据库、网络、软件等，无需直接购买和维护物理硬件。主要服务模型包括IaaS、PaaS和SaaS。",
        metadata={
            "title": "云计算服务模型",
            "category": "cloud_computing",
            "tags": ["cloud", "iaas", "paas", "saas"],
            "author": "cloud_architect",
            "date": "2024-01-20"
        }
    ),
    Document(
        page_content="区块链是一种分布式账本技术，通过加密确保交易记录的安全性和不可篡改性。最初用于比特币，现已扩展到供应链管理、金融服务等多个领域。",
        metadata={
            "title": "区块链技术原理",
            "category": "blockchain",
            "tags": ["blockchain", "cryptocurrency", "security"],
            "author": "crypto_analyst",
            "date": "2024-01-21"
        }
    ),
    Document(
        page_content="网络安全是指保护网络系统免受攻击、损坏或未经授权的访问。包括防火墙、入侵检测系统、加密技术等多种防护措施。",
        metadata={
            "title": "网络安全防护策略",
            "category": "cybersecurity",
            "tags": ["security", "network", "protection"],
            "author": "security_specialist",
            "date": "2024-01-22"
        }
    ),
    Document(
        page_content="数据库管理系统（DBMS）是用于创建、管理和操作数据库的软件系统。常见的类型包括关系型数据库（如MySQL、PostgreSQL）和非关系型数据库（如MongoDB、Redis）。",
        metadata={
            "title": "数据库管理系统概论",
            "category": "databases",
            "tags": ["database", "dbms", "sql", "nosql"],
            "author": "database_admin",
            "date": "2024-01-23"
        }
    ),
    Document(
        page_content="Web开发涉及创建网站和Web应用程序，包括前端开发（HTML、CSS、JavaScript）和后端开发（服务器、数据库、API）。现代Web开发通常使用框架如React、Vue.js和Node.js。",
        metadata={
            "title": "Web开发技术栈",
            "category": "web_development",
            "tags": ["web", "frontend", "backend", "javascript"],
            "author": "web_developer",
            "date": "2024-01-24"
        }
    )
]

# 3.实例化一个向量空间

embeddings = OpenAIEmbeddings(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL
)
vector_store = Chroma.from_documents(documents, embedding = embeddings)

# 调用相似度查询
# similarity = vector_store.similarity_search("机器学习")
# print(similarity)

#检索器
retriever = RunnableLambda(vector_store.similarity_search).bind(k=1)    # 只返回相似度最高的第一个文档
# print(retriever.batch(["机器学习", "数据科学"]))


#提示模板
message = """
使用提供的上下文来回答这个问题。
{question}
上下文:{content}
"""

prompt_temp = ChatPromptTemplate.from_messages([
    ("human", message)
])

#链
chain = {'question': RunnablePassthrough(), 'content': retriever}  | prompt_temp | qw_llm1
resp = chain.invoke("请介绍一下机器学习")
print(resp.content)
