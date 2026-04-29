import os

from langchain_community.utilities import SearchApiAPIWrapper

from agent.env_utils import ALIBABA_API_KEY

# 使用LangChain内置的SearchApiAPIWrapper工具调用联网搜索


# 配置搜索api密钥
os.environ["SEARCH_API_KEY"] = os.getenv("SEARCHAPI_API_KEY")

# 实例化搜索工具对象
search = SearchApiAPIWrapper()

# 执行联网搜索
result1 = search.run("langchain框架的核心模块")
print("run方法输出：",result1)

result2 = search.results("langchain框架的核心模块")
print("results方法输出：", result2)

# 解析搜索结果示例（提取关键信息）
# results 返回的是字典，organic_results 才是结果列表
if "organic_results" in result2:
    for item in result2["organic_results"]:
        print(f"标题：{item.get('title', 'N/A')}")
        print(f"链接：{item.get('link', 'N/A')}")
        print(f"摘要：{item.get('snippet', 'N/A')}\n")
