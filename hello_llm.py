import os
from dotenv import load_dotenv

from model_provider import create_chat_model

load_dotenv()

llm = create_chat_model(temperature=0)

resp = llm.invoke("用一句话解释什么是流动比率")
print(resp.content)
