#langchain支持的文件加载器
# 从langchain社区导入多种文档加载器，适配项目中不同格式文件/网页的数据读取需求
from langchain_community.document_loaders import (
    TextLoader,        # 加载纯文本文件（.txt），项目中用于读取普通文本数据
    UnstructuredURLLoader,# 加载静态网页数据，项目中用于爬取无动态渲染的网页内容
    UnstructuredFileLoader,# 通用文件加载器，适配多种非结构化文件
    PyPDFLoader,       # 加载PDF文件，项目中用于读取PDF格式的文档/报告
    Docx2txtLoader,    # 加载Word文档（.docx），项目中用于读取办公文档数据
    CSVLoader,         # 加载CSV文件，项目中用于读取表格类数据（如销售数据、用户数据）
    UnstructuredHTMLLoader,# 加载HTML文件，项目中用于读取本地/远程HTML格式数据
    SeleniumURLLoader, # 加载动态渲染网页（JS渲染），项目中用于爬取需要动态加载的网页
    WebBaseLoader,     # 通用网页加载器，简化网页数据读取流程
    JSONLoader,        # 加载JSON文件，项目中用于读取结构化JSON数据并按需提取
)

