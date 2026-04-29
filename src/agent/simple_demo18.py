#提取pdf图片实战
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("D:/langchain_project_env/src/agent/docs/demo2.pdf", extract_images=True)
pages = loader.load()
print(pages[1].page_content)