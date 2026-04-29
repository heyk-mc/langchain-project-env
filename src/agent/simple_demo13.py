# ===================pydantic核心用法演示（数据校验、类型转换、JSON序列化/反序列化）============
from marshmallow import ValidationError
from pydantic import BaseModel, HttpUrl


# 基础模型定义
class UserProfile(BaseModel):
    name: str
    age: int
    email: str | None = None


# 实例化验证
user = UserProfile(name="张三", age=30)
# print(user)

user2 = UserProfile(name="李四", age="23")


# print(user2)

# try:
#     user3 = UserProfile(name="12", age=12)
#     print(user3)
# except ValidationError as e:
#     print(f"数据校验失败: {e}")

# 特殊类型校验加默认值

class Website(BaseModel):
    url: HttpUrl
    visit: int
    tags: list[str] = []  # 默认值为空，可选字段

#正确实例化
valid_data = {
    "url": "https://www.baidu.com",  # 完整URL（带https协议头），符合HttpUrl要求
    "visit": 100,  # 整数类型，符合要求
    "tags": ["python", "pydantic"]  # 字符串列表，符合要求
}

#错误实例化
valid_data_error = {
    "url": "www.baidu.com",  # 完整URL（带https协议头），符合HttpUrl要求
    "visit": 100,  # 整数类型，符合要求
    "tags": ["python", "pydantic"]  # 字符串列表，符合要求
}

# try:
#     website = Website(**valid_data_error)
#     print(website)
# except ValidationError as e:
#     print(f"数据校验失败: {e}")


#JSON序列化与反序列化 演示模型与JSON字符串与字典的转换
class Item(BaseModel):
    price: float
    quantity: int

#准备JSON格式字符串
data = """
    {
        "price": 100.0,
        "quantity": 2
    }
"""

#解析JSON字符串，校验数据合法性并转换为模型实例
item = Item.model_validate_json(data)
print(item)

#将模型转换为字典数据,方便python内部数据处理
print(item.model_dump())

#将模型实例转为json字符串，方便数据传输（如接口返回），持久化（如写入.json文件），无需手动调用json.dumps()
print(item.model_dump_json())