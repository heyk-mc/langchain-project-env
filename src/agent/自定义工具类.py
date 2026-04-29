from typing import Type, Any

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

# 定义参数校验模型
class CalculatorInput(BaseModel):
    a : int = Field(..., description="第一个参数（整数）")
    b : int = Field(..., description="第二个参数（整数）")



#自定义工具类
class CustomCalculatorTool(BaseTool):
    name : str = "custom_multiply_tool"
    description: str = "计算两个数相乘时调用"
    args_schema: Type[BaseModel] = CalculatorInput
    return_direct : bool = False


    def _run(self, a: int, b: int) -> int:
        return a * b

# 实例化工具类
multiply = CustomCalculatorTool()

print("工具名称:" , multiply.name)  # 输出：custom_multiply_tool
print("工具描述:" , multiply.description)  # 输出：当你需要计算数学问题时使用
print("工具参数:" , multiply.args)  # 输出参数列表（从args_schema解析）
print("工具返回模式:" , multiply.return_direct)  # 输出：True
# 打印参数详细Schema（JSON格式，大模型会读取该信息理解参数要求）
print("工具详细Schema:", multiply.args_schema.model_json_schema())

# 调用工具（需传入符合args_schema的参数字典）
print(multiply.invoke({"a": 3, "b": 4}))

