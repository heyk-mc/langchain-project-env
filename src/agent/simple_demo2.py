from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import OpenAIEmbeddings
from sympy.sets.sets import simplify_intersection

from agent.create_llm import qw_llm1

from langchain_core.output_parsers import StrOutputParser

from agent.env_utils import OPENAI_API_KEY, OPENAI_BASE_URL


# 准备模型
model = qw_llm1




