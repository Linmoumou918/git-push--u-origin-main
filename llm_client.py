import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

api_key = os.getenv('ARK_API_KEY')
base_url = os.getenv('ARK_BASE_URL')
model = os.getenv('ARK_MODEL')

if not api_key:
    raise RuntimeError("没有读取到 ARK_API_KEY，请检查 .env 文件")

if not base_url:
    raise RuntimeError("没有读取到 ARK_BASE_URL，请检查 .env 文件")

if not model:
    raise RuntimeError("没有读取到 ARK_MODEL，请检查 .env 文件")

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
)

def ask_llm(prompt, messages):
    try:
        question = messages + [{'role': 'user', 'content': prompt}]
        response = client.chat.completions.create(
            model=model,
            messages=question,
            temperature=0.2
        )
    except Exception as e:
        return f'调用 API 失败: {e}'

    answer = response.choices[0].message.content
    return answer