from langchain_core.tools import tool, StructuredTool
from pydantic import BaseModel, Field


# 定义参数校验模型
class CalculatorInput(BaseModel):
    a: int = Field(..., description="第一个参数（整数）, 用于乘法运算")
    b: int = Field(..., description="第二个参数（整数）, 用于乘法运算")

#使用@Tool装饰器定义自定义工具
@tool(
    "multiply-tool",
    args_schema=CalculatorInput,    #指定参数校验模型，用于校验和约束参数的结构和类型
    return_direct=False,    #返回False表示agent会基于结果继续生成文本，反之
    description="用于执行两个整数的乘法运算"
)
def multiply_tool(a: int, b: int) -> int:
    return a * b

# # 将普通函数（没有添加@tool注解的函数）快速封装为StructuredTool(BaseTool的子类)
# multiply = StructuredTool.from_function(multiply_tool)

# 打印查看工具的元信息
# print("工具名称：", multiply_tool.name)
# print("工具描述：", multiply_tool.description)
# print("工具参数：", multiply_tool.args)
# print("工具返回模式：", multiply_tool.return_direct)
# print("工具详细Schema:", multiply_tool.args_schema.model_json_schema())
#
# # 模拟agent调用逻辑
# print(multiply_tool.invoke({"a": 2, "b": 3}))