import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # 自动读取 GOOGLE_API_KEY

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
# 模型版本会更新，去 ai.google.dev 的 models 页确认当前的 Flash 型号

resp = llm.invoke("用一句话解释什么是流动比率")
print(resp.content)