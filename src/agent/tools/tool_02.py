from typing import Type

from langchain_core.tools import BaseTool
from langgraph.store.base.batch import _run
from pydantic import BaseModel, Field

from agent.create_llm import zhipu_llm


class SearchArgs(BaseModel):
    query: str = Field(..., description="搜索查询")

class MyWebSearchTool(BaseTool):

    name: str = "web_search2"

    description: str = "搜索互联网工具"

    args_schema: Type[BaseModel] = SearchArgs

    def _run(self, query: str) -> str:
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

