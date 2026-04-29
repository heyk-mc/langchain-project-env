#普通文本切割
from langchain_text_splitters import CharacterTextSplitter

text = """
    时间地点：冬日早晨、上学路上

    事件经过：发现小狗→送医→收养


    情感升华：从帮助他人到自我成长

    语言简洁：用短句和细节描写增强画面感（如“瑟瑟发抖”“摇着尾巴”）
"""

log = """
2023-12-15 10:23:45 [INFO] App started. Loading config...
2023-12-15 10:23:46 [DEBUG] Database connected: jdbc:mysq
2023-12-15 10:23:47 [WARN] Cache size exceeds 80% (cur
2023-12-15 10:23:49 [INFO] User login: id=1024, role=ad
2023-12-15 10:23:50 [ERROR] File not found: /tmp/data.x
2023-12-15 10:23:51 [INFO] Processing 15 requests in 
2023-12-15 10:23:53 [DEBUG] Response time: 248ms | GET
2023-12-15 10:23:55 [INFO] Shutdown hook triggered. 
"""

split = CharacterTextSplitter(
    separator="\n",
    chunk_size=100,
    chunk_overlap=10,
    length_function=len,
)

split_text = split.split_text(log)
print(len(split_text))

for i in split_text:
    print(i)
