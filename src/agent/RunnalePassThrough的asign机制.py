# # 完整的 RAG 链需要使用 LangChain 的表达式语言 (LCEL):
# # chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
# print("RAG 链已配置，可以使用 retriever | format_docs | prompt | llm 进行问答")