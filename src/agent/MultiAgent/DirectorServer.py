import random

from agent.MultiAgent.Director import graph

config = {
    "configurable":{
        "thread_id": random.randint(1, 10000)
    }
}

query = "请给我讲一个笑话"

res = graph.invoke({"messages":[query]}, config, stream_mode="values")
print(res["messages"][-1].content)
