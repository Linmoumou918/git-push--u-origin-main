# Paper RAG Assistant

一个基于 Python 实现的轻量级论文知识库问答系统。
当前版本支持读取本地 TXT 文档，将文档切分为多个文本片段，使用 TF-IDF 进行相关内容检索，并调用大语言模型根据检索到的上下文回答用户问题。

本项目是一个从零实现的 RAG（Retrieval-Augmented Generation，检索增强生成）学习项目，目标是帮助理解 RAG 的底层流程，而不是直接依赖 LangChain、Dify、Milvus 等框架。

---

## 项目功能

当前版本已实现：

* 读取本地 `.txt` 文档
* 将长文本切分为多个 chunk
* 使用 TF-IDF 构建文本检索索引
* 根据用户问题检索相关文档片段
* 构建 RAG Prompt
* 调用大语言模型生成回答
* 支持连续问答
* 支持简单历史增强检索
* 返回回答所依据的片段编号

---

## 项目结构

```text
paper_rag_assistant/
  main.py              # 程序入口，负责整体问答流程
  rag_utils.py         # RAG 相关工具函数
  llm_client.py        # 大模型 API 调用封装
  data/
    sample.txt         # 示例文档
  .env                 # 本地环境变量配置，不上传 GitHub
  .env.example         # 环境变量示例
  requirements.txt     # 项目依赖
  README.md            # 项目说明文档
```

---

## 技术栈

* Python
* scikit-learn
* python-dotenv
* OpenAI SDK
* Ark / Doubao API

当前版本使用 `TfidfVectorizer` 实现轻量级文本检索，适合作为 RAG 入门版本。后续可以升级为 embedding + FAISS 的标准 RAG 实现。

---

## 安装依赖

建议先创建虚拟环境：

```bash
python -m venv .venv
```

激活虚拟环境：

Windows：

```bash
.venv\Scripts\activate
```

Linux / macOS：

```bash
source .venv/bin/activate
```

安装依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容示例：

```txt
openai
python-dotenv
scikit-learn
```

---

## 配置环境变量

在项目根目录下创建 `.env` 文件：

```env
ARK_API_KEY=你的_API_KEY
ARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
ARK_MODEL=你的模型名称
```

例如：

```env
ARK_API_KEY=xxxxxxxxxxxxxxxx
ARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
ARK_MODEL=doubao-seed-1-6-251015
```

注意：`.env` 文件包含个人 API Key，不应该上传到 GitHub。

可以额外创建 `.env.example`：

```env
ARK_API_KEY=your_api_key_here
ARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
ARK_MODEL=your_model_name_here
```

---

## 运行方式

确保 `data/sample.txt` 中已经放入测试文档，然后运行：

```bash
python main.py
```

程序启动后，会显示：

```text
一共切分出 X 个 chunk
开始运行，输入 END 结束
```

然后可以输入问题，例如：

```text
what is ESM
```

或：

```text
ESM 可以做什么？
```

输入以下内容可以退出程序：

```text
end
```

也可以输入：

```text
q
```

或：

```text
quit
```

---

## 示例问答

示例问题：

```text
what is ESM
```

系统会先检索相关片段，例如：

```text
[片段 3, 相似度 0.1289]
Protein language models such as ESM can generate contextual residue embeddings from amino acid sequences...
```

然后大模型会根据检索片段回答：

```text
ESM is a protein language model that can generate contextual residue embeddings from amino acid sequences, and these embeddings contain evolutionary and semantic information learned from large-scale protein sequence data.
依据来自片段3。
```

---

## RAG 流程说明

本项目的核心流程如下：

```text
读取文档
↓
文本切分
↓
构建 TF-IDF 向量索引
↓
用户输入问题
↓
构建历史增强检索 query
↓
检索相关 chunks
↓
构建 prompt
↓
调用大语言模型
↓
输出回答和引用片段
```

其中，`retrieve()` 函数负责根据用户问题检索相关 chunk，`build_prompt()` 函数负责把检索结果和用户问题组合成大模型输入。

---

## 当前版本说明

当前版本属于 RAG 学习版，重点是理解底层流程，而不是追求工程复杂度。

已经完成：

```text
v0.1：TXT + TF-IDF + LLM RAG
v0.2：连续问答 + 简单历史增强检索
```

简单历史增强检索的做法是：
将最近几轮用户问题和当前问题拼接起来，再用于 TF-IDF 检索。

例如：

```text
第一轮问题：what is ESM
第二轮问题：what can it do
```

第二轮检索时，系统实际使用的检索 query 会变成：

```text
what is ESM
what can it do
```

这样可以在一定程度上缓解“它”“这个方法”等追问指代不清的问题。

---

## 当前局限

当前版本仍然存在一些限制：

1. 只支持 TXT 文档，不支持 PDF。
2. 使用 TF-IDF 检索，主要依赖关键词匹配，语义理解能力较弱。
3. 文本切分是按字符长度切分，可能会截断单词或句子。
4. 没有保存索引，每次运行都会重新构建 TF-IDF 索引。
5. 只支持单文档问答。
6. 历史增强检索较简单，暂未使用 LLM 改写独立问题。
7. 暂无 Web 页面，只能通过命令行交互。

---

## 后续计划

后续可以逐步升级为更完整的 RAG 系统：

* [ ] 优化文本切分方式，支持按段落或句子切分
* [ ] 支持 PDF 文档解析
* [ ] 使用 embedding 替代 TF-IDF
* [ ] 使用 FAISS 构建向量索引
* [ ] 支持保存和加载向量索引
* [ ] 支持多文档知识库
* [ ] 增加页码和来源引用
* [ ] 使用 LLM 进行问题改写
* [ ] 使用 Streamlit 构建 Web 页面
* [ ] 整理成可展示的完整项目

---

## 学习目标

通过本项目，可以掌握：

* Python 项目结构设计
* 文件读取与路径处理
* 文本切分
* TF-IDF 文本检索
* 向量相似度计算
* Prompt 构建
* 大模型 API 调用
* 多轮对话消息管理
* RAG 基本工作流程

---

## 项目定位

本项目不是一个复杂的生产级 RAG 系统，而是一个面向学习和简历展示的入门项目。

它的核心价值在于：
不依赖复杂框架，亲手实现 RAG 的主要流程，从而理解文档问答系统的基本原理。

后续在理解底层逻辑后，可以继续升级到 embedding + FAISS、PDF 解析、多文档问答和 Web 页面版本。
