from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_text(file_path):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f'文件不存在: {file_path}')
    
    text = path.read_text(encoding='utf-8')
    return text

def split_text(text, chunk_size=500, overlap=50):
    if chunk_size <= 0:
        raise ValueError('chunk_size 必须大于 0')
    if overlap < 0:
        raise ValueError('overlap 不能小于 0')
    if chunk_size <= overlap:
        raise ValueError('chunk_size 必须大于 overlap')
    
    chunks = []
    start = 0
    step = chunk_size - overlap

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    
    return chunks

def build_tfidf_index(chunks):
    if not chunks:
        raise ValueError('chunks 不能为空')

    vectorizer = TfidfVectorizer()
    chunk_vectors = vectorizer.fit_transform(chunks)
    
    return vectorizer, chunk_vectors

def retrieve(query, chunks, vectorizer, chunk_vectors, top_k=3):
    if not chunks:
        raise ValueError('chunks 不能为空')

    top_k = min(top_k, len(chunks))

    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, chunk_vectors)[0]
    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []

    for idx in ranked_indices:
        chunk_id = int(idx)
        chunk_text = chunks[chunk_id]
        score = float(scores[chunk_id])

        if score <= 0:
            continue

        results.append((chunk_id, chunk_text, score))

    return results

def build_prompt(query, retrieved_chunks):
    context_text = ''
    for chunk_id, chunk_text, score in retrieved_chunks:
        context_text += f'\n [片段 {chunk_id}, 相似度 {score:.4f}] \n'
        context_text += chunk_text
        context_text += '\n'
    prompt =  f'''
请根据下面的上下文回答问题

要求：
1.只能根据上下文回答
2.如果上下文中没有答案，请回答“根据当前文档内容无法确定”
3.回答时说明依据来自哪些片段编号

上下文：
{context_text}

用户问题：
{query}

请给出回答
'''
    return prompt

def build_search_query(query, messages, max_history=3):
    history = []

    for message in reversed(messages):
        if message['role'] == 'user':
            history.append(message['content'])
        if len(history) >= max_history:
            break

    history.reverse()

    search_query = '\n'.join(history + [query])
    return search_query
