from pathlib import Path
from llm_client import ask_llm
from rag_utils import (
    load_text,
    split_text,
    build_tfidf_index,
    retrieve,
    build_prompt,
    build_search_query,
)

def main():
    BASE_DIR = Path(__file__).parent
    text_path = BASE_DIR / 'data' / 'sample.txt'

    text = load_text(text_path)

    messages = [
        {'role': 'system', 'content': '你是一个严谨的文档问答助手。请严格根据用户提供的上下文回答，不要编造。'},
    ]
    chunks = split_text(text, chunk_size=300, overlap=50)

    print(f"一共切分出 {len(chunks)} 个 chunk")

    vectorizer, chunk_vectors = build_tfidf_index(chunks)
    print('开始运行，输入 END 结束')

    while True:
        query = input("\n请输入问题：").strip()
        if not query:
            print('问题不能为空')
            continue
        if query.lower() in ['end', 'quit', 'q']:
            print('程序已退出')
            break

        search_query = build_search_query(query, messages)

        print("\n用于检索的 search_query:")
        print(search_query)

        results = retrieve(
            query=search_query,
            chunks=chunks,
            vectorizer=vectorizer,
            chunk_vectors=chunk_vectors,
            top_k=3
        )

        if not results:
            print('没有检索到相关内容，无法构建有效答案，请重新输入问题')
            continue

        print("\n检索结果：")

        for chunk_id, chunk_text, score in results:
            print("=" * 60)
            print(f"chunk_id: {chunk_id}")
            print(f"score: {score:.4f}")
            print(chunk_text)

        prompt = build_prompt(query, results)
    
        print('\n构建好的 prompt:')
        print(prompt)

        print('正在调用的大模型回答:')
        answer = ask_llm(prompt, messages)
        messages.append({'role': 'user', 'content': query})
        messages.append({'role': 'assistant', 'content': answer})

        print('回答:')
        print(answer)

if __name__ == '__main__':
    main()