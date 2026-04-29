from wsgiref.validate import validator

from pydantic import BaseModel, field_validator


class CheckPassword(BaseModel):
    password: str
    #给password绑定自定义校验器
    @field_validator("password")
    def check_password(cls, v):
        errors = []
        if len(v) < 8:
            errors.append("密码长度不能小于8位")
        if not any(c.isupper() for c in v):
            errors.append("密码必须包含大写字母")
        #多个错误用分号隔开，统一抛出
        if errors:
            raise ValueError("；".join(errors))
        return v

user = CheckPassword(password="12345678A")
print(user)