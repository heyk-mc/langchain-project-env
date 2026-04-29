
from typing import Any, Optional, List

from langchain_core.tools import BaseTool
from pydantic import create_model, Field

from agent.utils.db_utils import MySQLDataBaseManager


class ListTablesTool(BaseTool):
    """
    列出数据库中的所有表
    """
    name: str = "sql_db_list_tables"
    description: str = "列出MySQL数据库中的所有表以及表的注释信息"

    #数据库管理器实例
    db_manager: MySQLDataBaseManager

    def _run(self) -> str:
        try:
            tables_info = self.db_manager.get_table_with_comments()
            result = f"数据库中共有{len(tables_info)}个表\n\n"
            for i, table_info in enumerate(tables_info):
                table_name = table_info["table_name"]
                table_comment = table_info["table_comment"]

                #处理空描述的情况
                if not table_comment or table_comment.isspace():
                    description_display = "暂无描述"
                else:
                    description_display = table_comment
                result += f"{i+1}. 表名:{table_name}\n描述: {description_display}\n\n"

            return result

        except Exception as e:
            return f"获取数据库表列表失败: {str(e)}"


    # 异步运行方法
    async def _arun(self) -> str:
        return self._run()

class TableSchemaTool(BaseTool):
    """
    获取数据库表的结构信息
    """
    name: str = "sql_db_table_schema"
    description: str = "获取MySQL数据库中指定表的详细结构信息，包含列定义、主键、外键等。输入应为表名列表，每个表名之间用逗号分隔，以获取所有表信息"

    # 数据库管理器实例
    db_manager: MySQLDataBaseManager

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # self.db_manager = db_manager
        self.args_schema = create_model("TableSchemaToolArgs", table_names = (Optional[str], Field(..., description="要获取结构信息的表名列表")))

    # 同步运行方法
    def _run(self, table_names: Optional[str] = None) -> str:
        #返回表结构信息
        try:
            table_list = None
            if table_names:
                table_list = [name.strip() for name in table_names.split(",") if name.strip()]
            schema_info = self.db_manager.get_table_schema(table_list)
            return schema_info if schema_info else "未找到指定的表"
        except Exception as e:
            return f"获取数据库表结构信息失败: {str(e)}"

    # 异步运行方法
    async def _arun(self, table_names: Optional[str] = None) -> str:
        return self._run(table_names)

class SQLQueryTool(BaseTool):
    """
    执行SQL查询语句
    """
    name: str = "sql_db_query"
    description: str = "执行MySQL数据库中安全的SQL查询语句，返回查询结果，输入应为有效的SQL查询语句"

    # 数据库管理器实例
    db_manager: MySQLDataBaseManager

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # self.db_manager = db_manager
        self.args_schema = create_model("SQLQueryToolArgs", query = (str, Field(..., description="SQL查询语句")))

    # 同步运行方法
    def _run(self, query: str) -> str:
        # 返回查询结果
        try:
            result = self.db_manager.execute_query(query)
            return result
        except Exception as e:
            return f"执行查询失败: {str(e)}"

    # 异步运行方法
    async def _arun(self, query: str) -> str:
        return self._run(query=query)


class SQLQueryCheckerTool(BaseTool):
    """
    检查SQL查询语句是否安全
    """
    name: str = "sql_db_query_checker"
    description: str = "检查SQL查询语句语法是否正确，提供验证反馈，输入应为要检查的SQL查询语句"

    # 数据库管理器实例
    db_manager: MySQLDataBaseManager

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # self.db_manager = db_manager
        self.args_schema = create_model("SQLQueryCheckerToolArgs",
        query=(Optional[str], Field(..., description="SQL查询语句")))

    # 同步运行方法
    def _run(self, query: str) -> str:
        # 返回验证结果字符串
        try:
            result = self.db_manager.validate_query(query)
            return result
        except Exception as e:
            return f"验证查询失败: {str(e)}"

    # 异步运行方法
    async def _arun(self, query: str) -> str:
        return self._run(query=query)


if __name__ == '__main__':
    DB_CONFIG = {
        "username": "root",
        "password": "123456",
        "host": "127.0.0.1",
        "port": 3306,
        "database_name": "demo_db"
    }
    connection_string = f"mysql+pymysql://{DB_CONFIG['username']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database_name']}"
    manager = MySQLDataBaseManager(connection_string)

    # tool = ListTablesTool(db_manager=manager)  # 第一个测试
    # print(tool.invoke({}))

    # tool = TableSchemaTool(db_manager=manager)    #第二个测试
    # print(tool.invoke({'table_names': ['addresses', 'users', 'orders']}))

    # tool = SQLQueryTool(db_manager=manager)    #第三个测试
    # print(tool.invoke({'query': 'SELECT * FROM addresses'}))

    # tool = SQLQueryCheckerTool(db_manager=manager)  # 第四个测试
    # print(tool.invoke({'query': 'SELECT count() FROM addresses'}))
