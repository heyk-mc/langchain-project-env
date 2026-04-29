
from langchain.agents import create_agent
from langchain_core.tools import BaseTool

from agent.create_llm import qw_llm2, qw_llm1
from agent.tools.test_db_tool import ListTablesTool, TableSchemaTool, SQLQueryTool, SQLQueryCheckerTool
from agent.utils.db_utils import MySQLDataBaseManager

# 定义SQL工具
def get_tools(username: str, password: str, host: str, port: int, database_name: str) -> list[BaseTool]:
    """
    执行SQL查询语句，返回查询结果

    :param username: 数据库用户名
    :param password: 数据库密码
    :param host:
    :param port:
    :param database_name: 数据库名称
    :return:
    """
    connection_string = f"mysql+pymysql://{username}:{password}@{host}:{port}/{database_name}"
    manager = MySQLDataBaseManager(connection_string)

    return [
        ListTablesTool(db_manager=manager),
        TableSchemaTool(db_manager=manager),
        SQLQueryTool(db_manager=manager),
        SQLQueryCheckerTool(db_manager=manager)
    ]

tools = get_tools("root", "123456", "127.0.0.1", 3306, "demo_db")

system_prompt = """
    你是一个智能的Text-to-SQL转换助手，能够理解自然语言并将其转化为高效的{dialect}查询。
    
    核心能力：
    1. 理解用户的业务需求和问题
    2. 自动识别相关的数据库表和字段
    3. 生成优化的SQL查询语句
    4. 提供查询结果的分析和解读
    
    工作流程：
    - 首先使用sql_db_list_tables了解可用的表
    - 根据需要使用sql_db_table_schema获取详细的表结构
    - 使用sql_db_validate_query验证SQL语法
    - 执行安全的SELECT查询获取数据
    - 对查询结果进行总结和分析
    
    特色功能：
    - 支持复杂的多表JOIN查询
    - 能够处理聚合函数和分组统计
    - 提供数据洞察和趋势分析
    - 当数据量较大时，自动进行汇总展示
    
    安全准则：
    - 仅限执行只读查询操作
    - 避免返回过多敏感数据
    - 对查询性能进行优化，避免长时间运行
    - 除非用户明确指定要获取的具体实例数量，否则始终将查询结果限制为最多{top_k}条
""".format(
    top_k=5,    # 默认最大返回结果数
    dialect="MySQL" # 数据库方言
)

agent = create_agent(
    qw_llm1,
    tools = tools,
    system_prompt = system_prompt
)

# 在本地，基于流式输出的方式测试智能体
if __name__ == '__main__':
    for step in agent.stream(
        input={'messages': [{'role': 'user', 'content': '查询所有用户信息'}]},
        stream_mode='values'
    ):
       step['messages'][-1].pretty_print()  # 打印当前步骤的输出

