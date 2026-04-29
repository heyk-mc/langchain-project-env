import json
from typing import Optional, List

import loguru
from langgraph_api import logging
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import SQLAlchemyError


class MySQLDataBaseManager:

    def __init__(self, connection_string: str):
        """
        初始化MySQL数据库连接

        Args:
            connection_args: 数据库连接参数,格式为：
            "mysql+pymysql://username:password@host:port/database_name"

        """
        self.engine = create_engine(connection_string, pool_size=5, pool_recycle=3600)

    def get_table_names(self) -> List[str]:
        """
        获取数据库中所有表的名称

        Returns:
            list: 所有表的名称列表
        """
        try:
            #创建一个inspect[数据库映射对象]对象
            inspector = inspect(self.engine)
            #获取所有表的名称
            table_names = inspector.get_table_names()
            return table_names
        except Exception as e:
            raise ValueError(f"获取数据库表名失败: {e}")

    def get_table_with_comments(self) -> List[dict]:
        """
        获取数据库中所有表的名称和注释

        :return: 所有表的名称和注释列表
        """
        try:
            query = text("""
            SELECT TABLE_NAME, TABLE_COMMENT FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_SCHEMA = DATABASE() AND TABLE_TYPE = 'BASE TABLE'
                ORDER BY TABLE_NAME
            """)

            with self.engine.connect() as connection:
                result = connection.execute(query)
                #将结果转换为字典列表，便于后续处理
                tables_info = [{"table_name": row[0], "table_comment": row[1]} for row in result.fetchall()]
                return tables_info
        except SQLAlchemyError as e:
            raise ValueError(f"获取数据库表注释失败: {e}")

    def get_table_schema(self, table_names: Optional[List[str]] = None) -> dict:
        """
        获取数据库中指定表的结构

        Args:
            table_names: 表名列表，默认None表示获取所有表的结构

        :return: 表的结构字典
        """
        try:
            inspector = inspect(self.engine)
            schema_info = []
            tables_to_process = table_names if table_names else self.get_table_names()
            for table_name in tables_to_process:
                #获取表结构信息
                columns = inspector.get_columns(table_name)
                #使用get_pk_constraint替代已弃用的get_primary_key
                pk_constraint = inspector.get_pk_constraint(table_name)
                primary_keys = pk_constraint['constrained_columns'] if pk_constraint else []
                foreign_keys = inspector.get_foreign_keys(table_name)
                indexes = inspector.get_indexes(table_name)

                #构建表模式描述
                table_schema = f"表名：{table_name}\n"
                table_schema += "列信息：\n"

                for column in columns:
                    #检查该列是否在主键列表中
                    pk_indicator = "主键" if column['name'] in primary_keys else ""
                    #获取字段注释，如果不存在则显示“无注释”
                    comment = column.get('comment', '无注释') if column.get('comment') else '无注释'
                    table_schema += f"-{column['name']}: {str(column['type'])} {pk_indicator} [注释：{comment}]\n"

                if foreign_keys:
                    table_schema += "索引信息：\n"
                    for idx in indexes:
                        if not idx['name'].startswith('sqlite_'):
                            table_schema += f"-{idx['name']}: {idx['column_names']} ({'唯一' if idx['unique'] else '非唯一'})\n"

                schema_info.append(table_schema)

            return "\n".join(schema_info) if schema_info else "没有表结构信息"



        except SQLAlchemyError as e:
            raise ValueError(f"获取数据库表结构失败: {e}")

    def execute_query(self, query: str) -> str:
        """
        执行SQL查询语句

        Args:
            query: SQL查询语句

        :return: 查询结果字符串
        """
        #安全检查：防止数据修改操作
        forbidden_keywords = ["INSERT", "UPDATE", "DELETE", "TRUNCATE", "DROP", "CREATE", "ALTER", "RENAME", "GRANT"]
        query_lower = query.lower().strip()

        #检查是否以select 开头，（允许子查询等复杂情况）
        if not query_lower.startswith(("select","with")) and any(keyword in query_lower for keyword in forbidden_keywords):
            raise ValueError("查询语句中包含数据修改操作，不允许执行")

        try:
            with self.engine.connect() as connection:
                result = connection.execute(text(query))

                #获取列名
                columns = result.keys()

                #获取数据（限制返回数，防止内存溢出）
                rows = result.fetchmany(100)

                if not rows:
                    return "查询结果为空"

                #格式化结果
                result_data = []
                for row in rows:
                    row_dict = {}
                    for i, col_name in enumerate(columns):
                        #处理无法序列化的数据类型
                        try:
                            #尝试json序列化来检测是否可序列化
                            if row[i] is not None:
                                json.dumps(row[i])
                            row_dict[col_name] = row[i]
                        except(TypeError, ValueError):
                            row_dict[col_name] = str(row[i])
                    result_data.append(row_dict)

                return json.dumps(result_data, ensure_ascii=False, indent=2)

        except SQLAlchemyError as e:
            raise ValueError(f"执行查询失败: {e}")

    # def validate_query(self, query: str) -> str:
    #     """
    #     验证sql语法是否正确
    #
    #     Args:
    #         query: SQL查询语句
    #
    #     :return: 验证结果字符串
    #     """
    #     #基本语法检查
    #     if not query or not query.strip():
    #         return "查询语句为空"
    #
    #     #检查是否以select或with开头
    #     query_lower = query.lower().strip()
    #     if not query_lower.startswith("select") and not query_lower.startswith("with"):
    #         return "警告：查询语句必须以select或with开头,其他操作可能被限制"
    #
    #     #尝试解析查询（不实际执行）
    #     try:
    #         with self.engine.connect() as connection:
    #             #使用SQLAlchemy解析查询,不实际执行
    #             parsed_query = text(query)
    #             compiled = parsed_query.compile(compile_kwargs={"literal_binds": True})
    #
    #             return "查询语句语法正确"
    #
    #     except Exception as e:
    #         return f"查询语句语法错误: {e}"

    def validate_query(self, query: str) -> str:
        """
        验证sql语法是否正确

        Args:
            query: SQL查询语句

        :return: 验证结果字符串
        """
        #基本语法检查
        if not query or not query.strip():
            return "查询语句为空"

        #检查是否以select或with开头
        query_lower = query.lower().strip()
        if not query_lower.startswith("select") and not query_lower.startswith("with"):
            return "警告：查询语句必须以select或with开头,其他操作可能被限制"

        #尝试解析查询（不实际执行）
        try:
            with self.engine.connect() as connection:
                #根据数据库方言构建EXPLAIN查询语句
                #这里以MYSQL举例说明，其他数据库方言可能需要调整
                if self.engine.dialect.name == "mysql":
                    explain_query = text(f"EXPLAIN {query}")
                else:
                    #其他数据库方言如PostgreSQL等，他们的EXPLAIN语法类似
                    explain_query = text(f"EXPLAIN {query}")

                #执行EXPLAIN查询
                connection.execute(explain_query)
                return "查询语句语法正确(EXPLAIN验证查询成功)"

        except Exception as e:
            return f"查询语句语法错误: {e}"


if __name__ == '__main__':
    DB_CONFIG = {
        "username": "root",
        "password": "123456",
        "host": "localhost",
        "port": 3306,
        "database_name": "demo_db"
    }
    connection_string = f"mysql+pymysql://{DB_CONFIG['username']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database_name']}"
    manager = MySQLDataBaseManager(connection_string)
    print(manager.get_table_with_comments())
