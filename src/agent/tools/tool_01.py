from langchain_core.tools import tool

from agent.create_llm import zhipu_llm


#使用tool装饰器定义工具
@tool("web_search", parse_docstring=True)
def web_search(query: str) -> str:
    """搜索互联网工具

    Args:
        query: 搜索查询

    Returns:
        搜索结果

    """
    try:
        res = zhipu_llm.web_search.web_search(
            search_engine="search_pro",
            search_query=query
        )
        # 检查是否有搜索结果
        if res.search_result:
            # 拼接搜索结果
            return "\n\n".join(d.content for d in res.search_result)
        return "没有搜索到任何结果"

    except Exception as e:
        return f"搜索互联网失败: {e}"


# 测试
# if __name__ == "__main__":
#     print(web_search.name)
#     print(web_search.description)
#     print(web_search.args)
#     print(web_search.args_schema.model_json_schema())
#     resp = web_search.invoke({"query": "什么是langchain?"})
#     print(resp)
