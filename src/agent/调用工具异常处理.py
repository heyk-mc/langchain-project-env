from langchain_core.tools import ToolException, StructuredTool



# 定义搜索工具的核心函数
def search(query: str) -> str:

    """
    执行搜索查询的核心函数（模拟实现）

    参数:
        query (str): 需要搜索的查询字符串

    返回:
        str: 搜索结果（本示例中会抛出异常，不会正常返回）

    异常:
        ToolException: 模拟搜索过程中出现的业务异常
    """
    # 模拟搜索过程中发生异常
    # 使用 LangChain 提供的 ToolException 而非原生 Exception，便于工具层统一处理
    raise ToolException(f"搜索失败：{query}")


# 自定义异常处理函数，统一处理工具执行过程中的异常
def _handle_tool_error(e: Exception):
    """
        工具异常的自定义处理函数

        参数:
            e (Exception): 工具执行过程中捕获到的异常对象

        返回:
            str: 格式化后的异常提示信息（友好返回给调用方）
        """
    # 可以在这里扩展更复杂的异常处理逻辑：
    # 1. 区分不同异常类型（如网络异常、参数异常）
    # 2. 记录异常日志
    # 3. 返回不同的提示语
    return f"搜索结果失败，请重试，错误信息：{str(e)}"


# 构建结构化工具
structured_tool = StructuredTool.from_function(
    name="search", func=search,
    description="搜索工具，用于搜索互联网上的信息",
    handle_error=_handle_tool_error
)

if __name__ == '__main__':
    print(structured_tool.invoke({"query": "如何使用langchain进行联网搜索"}))
