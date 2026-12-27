# Awesome Golang.AI

[![GitHub stars](https://img.shields.io/github/stars/promacanthus/awesome-golang-ai?style=social)](https://github.com/promacanthus/awesome-golang-ai)
[![GitHub forks](https://img.shields.io/github/forks/promacanthus/awesome-golang-ai?style=social)](https://github.com/promacanthus/awesome-golang-ai)
[![License](https://img.shields.io/github/license/promacanthus/awesome-golang-ai)](LICENSE)
[![GitHub last commit](https://img.shields.io/github/last-commit/promacanthus/awesome-golang-ai)](https://github.com/promacanthus/awesome-golang-ai/commits/main)

[English](README.md) | [中文](README-zh.md)

A curated collection of AI and machine learning libraries, frameworks, tools, and practical guides for Go developers.

## Contents

- [Benchmarks](#benchmark)
  - [Real-world tasks](#real-world-challenge) · [Text-to-speech](#text-to-speechtts) · [English tasks](#english) · [Chinese tasks](#chinese)
  - [Math](#math) · [Code](#code) · [Coding agents](#code-agent) · [Search agents](#search-agent) · [Tool use](#tool-use) · [Computer use](#computer-use)
  - [Open-ended tasks](#open-ended) · [Visual reasoning](#visual-reasoning) · [Novel problems](#novel-problem-solving) · [False refusals](#false-refusal) · [Multimodal tasks](#multi-modal)
- [Model Context Protocol (MCP)](#model-context-protocol)
- [Large language models](#large-language-model)
  - [GPT](#gpt) · [ChatGPT apps](#chatgpt-apps) · [Agents](#agent) · [SDKs](#sdks) · [Developer tools](#devtools)
- [Retrieval-augmented generation (RAG)](#rag-retrieval-augmented-generation)
  - [Document parsers](#document-parser) · [Pipelines and data versioning](#pipeline-and-data-version) · [Embeddings](#embedding) · [Vector databases](#vector-database)
- **Machine learning**
  - [General libraries](#general-machine-learning-libraries) · [Neural networks](#neural-networks) · [Natural language processing](#nlp-natural-language-processing)
  - [Linear algebra](#linear-algebra) · [Probability distributions](#probability-distributions)
  - [Decision trees](#decision-trees) · [Regression](#regression) · [Bayesian classifiers](#bayesian-classifiers)
  - [Recommendation engines](#recommendation-engines) · [Evolutionary algorithms](#evolutionary-algorithms)
  - [Graphs and imaging](#graph) · [Clustering](#cluster) · [Anomaly detection](#anomaly-detection) · [DataFrames](#dataframes) · [Model explanations](#explaining-model)
- [Books](#books) · [Basic knowledge](#basic-knowledge) · [Reinforcement learning](#reinforcement-learning) · [Datasets](#datasets)
- [Guides](#guides) · [Contributing](#contributing) · [License](#license)

## Benchmark

[Guide to AI and ML benchmarks](docs/01-AI%20and%20ML%20Benchmarks.md)

- [ADeLe](https://kinds-of-intelligence-cfi.github.io/ADELE/): ADeLe v1.0 is a comprehensive AI evaluation framework that combines explanatory analysis and predictive modeling capabilities to systematically assess AI system performance across multiple dimensions.
- [SWELancer](https://github.com/openai/SWELancer-Benchmark): The **SWE-Lancer-Benchmark** is designed to evaluate the capabilities of frontier LLMs in solving real-world freelance software engineering tasks, exploring their potential to generate economic value through complex software development scenarios.

### Real World Challenge

- [RPBench-Auto](https://github.com/boson-ai/RPBench-Auto): An automated pipeline for evaluating LLMs for role-playing.
- [SpreadsheetBench](https://github.com/RUCKBReasoning/SpreadsheetBench): Towards Challenging Real World Spreadsheet Manipulation.

### Text-to-Speech(TTS)

- [emergenttts-eval-public](https://github.com/boson-ai/emergenttts-eval-public): Benchmark for evaluating TTS models on complex prosodic, expressiveness, and linguistic challenges.

### English

- [ARC-AGI](https://github.com/fchollet/ARC-AGI): The Abstraction and Reasoning Corpus.
- [ARC-Challenge](https://github.com/allenai/ARC-Solvers?tab=readme-ov-file): AI2 Reasoning Challenge (ARC) Set.
- [BBH](https://github.com/suzgunmirac/BIG-Bench-Hard): Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them.
- [BIG-bench](https://github.com/google/BIG-bench): Beyond the Imitation Game collaborative benchmark for measuring and extrapolating the capabilities of language models.
- [GPQA](https://github.com/idavidrein/gpqa): GPQA: A Graduate-Level Google-Proof Q&A Benchmark.
- [HellaSwag](https://aclanthology.org/P19-1472/): HellaSwag: Can a Machine _Really_ Finish Your Sentence?
- [IFEval](https://huggingface.co/datasets/google/IFEval): IFEval is designed to systematically evaluate the instruction-following capabilities of large language models by incorporating 25 verifiable instruction types (e.g., format constraints, keyword inclusion) and applying dual strict-loose metrics for automated, objective assessment of model compliance.
- [LiveBench](https://github.com/LiveBench/LiveBench): A Challenging, Contamination-Free LLM Benchmark.
- [MMLU](https://github.com/hendrycks/test): Measuring Massive Multitask Language Understanding ICLR 2021.
- [MMLU-CF](https://github.com/microsoft/MMLU-CF): A Contamination-free Multi-task Language Understanding Benchmark.
- [MMLU-Pro](https://github.com/TIGER-AI-Lab/MMLU-Pro): [NeurIPS 2024] A More Robust and Challenging Multi-Task Language Understanding Benchmark.
- [MTEB](https://github.com/embeddings-benchmark/mteb): Massive Text Embedding Benchmark.
- [PIQA](https://github.com/ybisk/ybisk.github.io/tree/master/piqa): PIQA is a dataset for commonsense reasoning, and was created to investigate the physical knowledge of existing models in NLP.
- [WinoGrande](https://github.com/allenai/winogrande): An Adversarial Winograd Schema Challenge at Scale.

### Chinese

- [C-Eval](https://github.com/hkust-nlp/ceval): [NeurIPS 2023] A Chinese evaluation suite for foundation models.
- [CMMLU](https://github.com/haonan-li/CMMLU): Measuring massive multitask language understanding in Chinese.
- [C-SimpleQA](https://github.com/OpenStellarTeam/ChineseSimpleQA): A Chinese Factuality Evaluation for Large Language Models.

### Math

- [AIME](https://github.com/eth-sri/matharena): Evaluation of LLMs on latest math competitions.
- [grade-school-math](https://github.com/openai/grade-school-math): The GSM8K dataset contains 8.5K grade school math word problems designed to evaluate multi-step reasoning capabilities in language models, revealing that even large transformers struggle with these conceptually simple yet procedurally complex tasks.
- [MATH](https://github.com/hendrycks/math): The MATH Dataset for NeurIPS 2021, is a benchmark for evaluating mathematical problem-solving capabilities, offering dataset loaders, evaluation code, and pre-training data.
- [matharena](https://github.com/eth-sri/matharena): Evaluation of LLMs on latest math competitions.
- [MathVista](https://github.com/lupantech/MathVista): MathVista: data, code, and evaluation for Mathematical Reasoning in Visual Contexts.
- [Omni-MATH](https://github.com/KbsdJames/Omni-MATH): Omni-MATH is a comprehensive and challenging benchmark specifically designed to assess LLMs' mathematical reasoning at the Olympiad level.
- [imobench](https://github.com/google-deepmind/superhuman/tree/main/imobench): The IMO-Bench dataset is a gold-standard suite of rigorous mathematical reasoning benchmarks derived from International Mathematical Olympiad problems, used to test the limits of AI's ability to perform complex, robust mathematical proofs and derivations.
- [TAU-bench](https://github.com/sierra-research/tau-bench): Evaluates how agents use tools and follow policies in simulated airline and retail conversations.

### Code

- [AIDER](https://github.com/Aider-AI/aider): The leaderboards page of aider presents a performance comparison of various LLMs in programming-related tasks, such as code writing and editing.
- [BFCL](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html): BFCL aims to provide a thorough study of the function-calling capability of different LLMs.
- [BigCodeBench](https://github.com/bigcode-project/bigcodebench/): [ICLR'25] BigCodeBench: Benchmarking Code Generation Towards AGI.
- [Code4Bench](https://github.com/code4bench/Code4Bench): A Multidimensional Benchmark of Codeforces Data for Different Program Analysis Techniques.
- [CRUXEval](https://github.com/facebookresearch/cruxeval): Code Reasoning, Understanding, and Execution Evaluation.
- [HumanEval](https://github.com/openai/human-eval): Code for the paper "Evaluating Large Language Models Trained on Code".
- [HLE](https://github.com/centerforaisafety/hle): Humanity's Last Exam.
- [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench): Holistic and Contamination Free Evaluation of Large Language Models for Code.
- [MBPP](https://github.com/google-research/google-research/tree/master/mbpp): The benchmark consists of around 1,000 crowd-sourced Python programming problems, designed to be solvable by entry level programmers, covering programming fundamentals, standard library functionality, and so on.
- [MultiPL-E](https://github.com/nuprl/MultiPL-E): A multi-programming language benchmark for LLMs.
- [multi-swe-bench](https://github.com/multi-swe-bench/multi-swe-bench): The Multi-SWE-bench project, developed by ByteDance's Doubao team, is the first open-source multilingual dataset for evaluating and enhancing large language models' ability to automatically debug code, covering 7 major programming languages (e.g., Java, C++, JavaScript) with real-world GitHub issues to benchmark "full-stack engineering" capabilities.

### Code Agent

- [Multi-SWE-Bench](https://github.com/multi-swe-bench/multi-swe-bench): Multi-SWE-bench: A Multilingual Benchmark for Issue Resolving.
- [SWE-Bench](https://github.com/SWE-bench/SWE-bench): SWE-bench: Can Language Models Resolve Real-world Github Issues?
- [Terminal‑Bench](https://github.com/laude-institute/terminal-bench): A benchmark for LLMs on complicated tasks in the terminal.

### Search Agent

- [BrowseComp](https://openai.com/index/browsecomp/): An OpenAI benchmark with 1,266 questions that test how well AI agents can find hard-to-locate information on the web and return short, verifiable answers.
- [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus): BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent.

### Tool Use

- [BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard): Training and Evaluating LLMs for Function Calls (Tool Calls).
- [MCP-Bench](https://github.com/Accenture/mcp-bench): MCP-Bench: Benchmarking Tool-Using LLM Agents with Complex Real-World Tasks via MCP Servers.
- [MCPMark](https://github.com/eval-sys/mcpmark): MCPMark is a comprehensive, stress-testing MCP benchmark designed to evaluate model and agent capabilities in real-world MCP use.
- [MCP-Universe](https://github.com/SalesforceAIResearch/MCP-Universe): MCP-Universe is a comprehensive framework designed for developing, testing, and benchmarking AI agents.
- [Tool Decathlon](https://github.com/hkust-nlp/Toolathlon):The Tool Decathlon: Benchmarking Language Agents for Diverse, Realistic, and Long-Horizon Task Execution.
- [T-Eval](https://github.com/open-compass/T-Eval): [ACL2024] T-Eval: Evaluating Tool Utilization Capability of Large Language Models Step by Step.
- [WildBench](https://github.com/allenai/WildBench): Benchmarking LLMs with Challenging Tasks from Real Users.
- [τ²-Bench](https://github.com/sierra-research/tau2-bench): τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment.

### Computer Use

- [OSWorld](https://github.com/xlang-ai/OSWorld): OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments.

### Open ended

- [Arena-Hard](https://github.com/lmarena/arena-hard-auto): Arena-Hard-Auto: An automatic LLM benchmark.

### Visual Reasoning

- [MMMU](https://github.com/MMMU-Benchmark/MMMU): MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI.

### Novel Problem Solving

- [ARC-AGI](https://github.com/fchollet/arc-agi): The Abstraction and Reasoning Corpus.
- [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2): ARC can be seen as a general artificial intelligence benchmark, as a program synthesis benchmark, or as a psychometric intelligence test.

### Safety

### False refusal

- [Xstest](https://github.com/paul-rottger/xstest): Röttger et al. (NAACL 2024): "XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models".

### Multi-modal

- [DPG-Bench](https://github.com/TencentQQGYLab/ELLA): The DPG benchmark tests a model’s ability to follow complex image generation prompts.
- [geneval](https://github.com/djghosh13/geneval): GenEval: An object-focused framework for evaluating text-to-image alignment.
- [LongVideoBench](https://github.com/longvideobench/LongVideoBench): [Neurips 24' D&B] Official Dataloader and Evaluation Scripts for LongVideoBench.
- [MLVU](https://github.com/JUNJIE99/MLVU): Multi-task Long Video Understanding Benchmark.
- [perception_test](https://github.com/google-deepmind/perception_test): A Diagnostic Benchmark for Multimodal Video Models is a multimodal benchmark designed to comprehensively evaluate the perception and reasoning skills of multimodal video models.
- [TempCompass](https://github.com/llyx97/TempCompass): A benchmark to evaluate the temporal perception ability of Video LLMs.
- [VBench](https://github.com/Vchitect/VBench): VBench is an open-source project aiming to build a comprehensive evaluation benchmark for video generation models.
- [Video-MME](https://github.com/BradyFU/Video-MME): [CVPR 2025] Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis.

## [Model Context Protocol](https://modelcontextprotocol.io/introduction)

[Guide to MCP implementations](docs/02-Model%20Context%20Protocol%20Implementations.md)

- [diasso-scan](https://github.com/diasso-dev/diasso-scan): CLI and stdio MCP server that lists the AI providers and models a codebase calls, with the file and line for each. Standard library only.
- [gateway](https://github.com/centralmind/gateway): Universal MCP-Server for your Databases optimized for LLMs and AI-Agents.
- [hindsight-go-port](https://github.com/nkopylov/hindsight-go-port): Unofficial Go port of the Hindsight agent memory server: long-term memory (retain, recall, reflect) through an HTTP API and MCP tools (Streamable HTTP), and knowledge banks for documents, on Postgres with pgvector, in one static binary.
- [mcp-go](https://github.com/mark3labs/mcp-go): A Go implementation of the Model Context Protocol (MCP), enabling seamless integration between LLM applications and external data sources and tools.
- [mcp-golang](https://github.com/metoro-io/mcp-golang): Write Model Context Protocol servers in few lines of go code.
- [registry](https://github.com/modelcontextprotocol/registry): A community driven registry service for Model Context Protocol (MCP) servers.

## Large Language Model

[Guide to large language model tools](docs/03-Large%20Language%20Model%20Tools.md)

### GPT

- [gpt-go](https://github.com/zakirullin/gpt-go): Tiny GPT implemented from scratch in pure Go. Trained on Jules Verne books.

### ChatGPT Apps

- [feishu-openai](https://github.com/ConnectAI-E/feishu-openai): Feishu (Lark) integrated with (GPT-4 + GPT-4V + DALL·E-3 + Whisper) delivers an extraordinary work experience.
- [chatgpt-telegram](https://github.com/m1guelpf/chatgpt-telegram): Run your own GPTChat Telegram bot, with a single command.

### Agent

- [anyi](https://github.com/jieliu2000/anyi): A Golang autonomous AI agent framework for assisting real work.
- [AgenticGoKit](https://github.com/kunalkushwaha/AgenticGoKit): Event-driven Agentic AI framework in Go. LLM-agnostic with MCP tool discovery, built-in observability, and production patterns.
- [agent-sdk-go](https://github.com/pontus-devoteam/agent-sdk-go): Build AI agents in light speed.
- [code-editing-agent](https://github.com/promacanthus/code-editing-agent): A Go-based AI agent that edits code using the DeepSeek model, offering a clear example of how AI agents work.
- [golem](https://github.com/abubakarsiddik31/golem): A Go-first framework for building dependable AI agents with compile-time type safety via generics, zero external dependencies, and native MCP support.
- [quilzo](https://github.com/quilzo/quilzo): A self-hosted control plane for AI agents, Go standard library only: each agent's declaration enforced at one gate, a model gateway with PII masking and memory, a governed MCP gateway, A2A 1.0, and receipts provable against a signed log.
- [kodama](https://github.com/optimiware/kodama): API-first, multi-tenant software factory in Go (Apache-2.0) running sequential container pipelines and AI coding agents (Claude Code, OpenCode, Codex, Pi) on Podman 5 or Kubernetes Jobs, with REST and MCP JSON-RPC edges, an external MCP proxy, an OpenAI-compatible model gateway, gitolite-style Git access control, and human-in-the-loop role inbox approvals.
- [jargo](https://github.com/gojargo/jargo): Framework for real-time voice AI agents in Go, with STT, LLM and TTS pipelines or speech-to-speech models over WebRTC, WebSocket, LiveKit and telephony, plus turn-taking and barge-in.
- [harness9](https://github.com/ZhangShenao/harness9): Local-first Go agent harness with a public, embeddable Go SDK (`github.com/ZhangShenao/harness9/v2`): a one-method Provider interface, tools from plain Go functions, and typed run events via Run or RunStream.
- [mempher](https://github.com/gojargo/mempher): Long-term memory for AI agents in Go, in one PostgreSQL database with pgvector: an append-only message log, hybrid vector and full-text recall, and model-extracted facts with validity windows.
- [jops-for-jenkins](https://github.com/PerrinYong/jops-for-jenkins): Pure Go 1.24 stdlib CLI (`jops`, Apache-2.0) and Agent Skill for Jenkins CI/CD engineering: build preflight, state-change-only run tracking, bounded failure log diagnosis, `config.xml` diffs, and SHA-256 artifact verification for coding agents.

### SDKs

- [anthropic-sdk-go](https://github.com/anthropics/anthropic-sdk-go): Access to Anthropic's safety-first language model APIs via Go.
- [cohere-go](https://github.com/cohere-ai/cohere-go): Go Library for Accessing the Cohere API.
- [deepseek-go](https://github.com/cohesion-org/deepseek-go): A Deepseek client written for Go supporting R-1, Chat V3, and Coder. Also supports external providers like Azure, OpenRouter and Local Ollama.
- [go-anthropic](https://github.com/liushuangls/go-anthropic): Anthropic Claude API wrapper for Go.
- [go-openai](https://github.com/sashabaranov/go-openai): OpenAI ChatGPT, GPT-3, GPT-4, DALL·E, Whisper API wrapper for Go.
- [go-genai](https://github.com/googleapis/go-genai): Google Gen AI Go SDK provides an interface for developers to integrate Google's generative models into their Go applications.
- [generative-ai-go](https://github.com/google/generative-ai-go): Deprecated Google AI Go SDK. Use `go-genai` for new projects.
- [magic-hour-go](https://github.com/magichourhq/magic-hour-go): Official MIT-licensed Go SDK for the Magic Hour API to generate and edit AI video, images, and audio (text-to-video, image-to-video, lip sync, face swap, AI voice).
- [openai-go](https://github.com/openai/openai-go): The official Go library for the OpenAI API.
- [volcengine-go-sdk](https://github.com/volcengine/volcengine-go-sdk): The Volcengine Go SDK is the official Go language SDK for ByteDance's Volcengine cloud computing platform, providing developers with programmatic access to various cloud services through a standardized API interface.

### DevTools

- [LocalAI](https://github.com/mudler/LocalAI): 🤖 The free, Open Source alternative to OpenAI, Claude and others. Self-hosted and local-first. Drop-in replacement for OpenAI, running on consumer-grade hardware. No GPU required. Runs gguf, transformers, diffusers and many more models architectures. Features: Generate Text, Audio, Video, Images, Voice Cloning, Distributed, P2P inference.
- [ai-gateway](https://github.com/ferro-labs/ai-gateway): High-performance AI gateway in Go that routes LLM requests across multiple providers through a single OpenAI-compatible API, with routing, guardrails, caching, observability, and MCP support.
- [ollama](https://github.com/ollama/ollama): Get up and running with Llama 3.3, DeepSeek-R1, Phi-4, Gemma 2, and other large language models.
- [go-attention](https://github.com/takara-ai/go-attention): A full attention mechanism and transformer in pure go.
- [langchaingo](https://github.com/tmc/langchaingo): LangChain for Go, the easiest way to write LLM-based programs in Go.
- [gpt4all-bindings](https://github.com/nomic-ai/gpt4all/tree/41c9013fa46a194b3e4fee6ced1b9d1b65e177ac/gpt4all-bindings/golang): GPT4All Language Bindings provide cross-language interfaces to easily integrate and interact with GPT4All's local LLMs, simplifying model loading and inference for developers.
- [go-openai](https://github.com/sashabaranov/go-openai): OpenAI ChatGPT, GPT-3, GPT-4, DALL·E, Whisper API wrapper for Go.
- [llama.go](https://github.com/gotzmann/llama.go): llama.go is like llama.cpp in pure Golang.
- [eino](https://github.com/cloudwego/eino): The ultimate LLM/AI application development framework in Golang.
- [fabric](https://github.com/danielmiessler/fabric): fabric is an open-source framework for augmenting humans using AI. It provides a modular framework for solving specific problems using a crowdsourced set of AI prompts that can be used anywhere.
- [genkit](https://github.com/genkit-ai/genkit): An open source framework for building AI-powered apps with familiar code-centric patterns. Genkit makes it easy to develop, integrate, and test AI features with observability and evaluations. Genkit works with various models and platforms.
- [swarmgo](https://github.com/prathyushnallamothu/swarmgo): SwarmGo (agents-sdk-go) is a Go package that allows you to create AI agents capable of interacting, coordinating, and executing tasks.
- [orra](https://github.com/orra-dev/orra): The orra-dev/orra project offers resilience for AI agent workflows.
- [core](https://github.com/jpmcb/agent-api-core): A fast, agnostic, and powerful Go AI framework for one-shot workflows, building autonomous agents, and working with LLM providers.
- [gollm](https://github.com/teilomillet/gollm): Unified Go interface for Language Model (LLM) providers. Simplifies LLM integration with flexible prompt management and common task functions.
- [llm-box](https://github.com/alib8b8/llm-box): Terminal-based AI workflow engine with YAML-driven pipelines, 20+ LLM providers (DeepSeek, Qwen, GLM, Mistral, etc.), and a TUI for workflow management.
- [ai-panel](https://github.com/ai-dashboad/ai-panel): MIT-licensed self-hosted AI API gateway built with Go (Kratos) and React. OpenAI-compatible multi-provider relay (OpenAI, Anthropic, Gemini, DeepSeek, etc.) with built-in per-token billing, user quotas, failover, and usage analytics.
- [9RouterX](https://github.com/yanstd888/9routerx): MIT-licensed single-binary self-hosted LLM gateway and token saver written in Go with an embedded web dashboard, OpenAI- and Anthropic-compatible endpoints, failover routing, and support for hundreds of providers.

## RAG (Retrieval Augmented Generation)

[Guide to RAG components](docs/04-RAG%20Components.md)

### Document Parser

- [markitdown](https://github.com/microsoft/markitdown): Python tool for converting files and office documents to Markdown.
- [MinerU](https://github.com/opendatalab/MinerU): A high-quality tool for convert PDF to Markdown and JSON.
- [docling](https://github.com/docling-project/docling): Get your documents ready for gen AI.
- [marker](https://github.com/datalab-to/marker): Convert PDF to markdown + JSON quickly with high accuracy.
- [huntsman](https://github.com/TulipFarm/huntsman): Self-hosted web scraper written in Go that converts any web page into Markdown for LLMs, with a Firecrawl-compatible /v1/scrape endpoint.

### Pipeline and Data Version

- [pachyderm](https://github.com/pachyderm/pachyderm): Data-Centric Pipelines and Data Versioning.

### Embedding

- [embedding-knowledge-base](https://pkg.go.dev/github.com/webws/embedding-knowledge-base): a local knowledge base based on chatgpt Embedding and qdrant, supporting data import and Q&A.

#### Benchmark

- [MTEB](https://github.com/embeddings-benchmark/mteb): MTEB (Massive Text Embedding Benchmark) is an open-source benchmarking framework for evaluating and comparing text embedding models across 8 tasks (e.g., classification, retrieval, clustering) using 58 datasets in 112 languages, providing standardized performance metrics for model selection.
- [BRIGHT](https://github.com/xlang-ai/BRIGHT): BRIGHT is a realistic, challenging benchmark for reasoning-intensive retrieval, featuring 12 diverse datasets (math, code, biology, etc.) to evaluate retrieval models across complex, context-rich queries requiring logical inference.

### Vector Database

> Indexer and Retriever.

- [chroma](https://github.com/chroma-core/chroma): Open-source search and retrieval database for AI applications.
- [cli](https://github.com/pinecone-io/cli): Work seamlessly with Pinecone from the command line.
- [milvus](https://github.com/milvus-io/milvus): Milvus is a high-performance, cloud-native vector database built for scalable vector ANN search.
- [pinecone](https://github.com/pinecone-io/go-pinecone): Pinecone.io Golang Client.
- [qdrant](https://github.com/qdrant/go-client): Go client for Qdrant vector search engine.
- [tidb](https://github.com/pingcap/tidb): TiDB - the open-source, cloud-native, distributed SQL database designed for modern applications.
- [weaviate](https://github.com/weaviate/weaviate): Weaviate is an open-source vector database that stores both objects and vectors, allowing for the combination of vector search with structured filtering with the fault tolerance and scalability of a cloud-native database​.

## General Machine Learning libraries

[Guide to machine learning libraries](docs/05-Machine%20Learning%20Libraries.md)

- [eaopt](https://github.com/MaxHalford/eaopt): Evolutionary optimization library for Go (genetic algorithm, particle swarm optimization, differential evolution).
- [go-datamining](https://github.com/vly/go-datamining): Basic collection of data mining algorithms implemented in Go.
- [goml](https://github.com/cdipaolo/goml)：On-line Machine Learning in Go (and so much more).
- [golearn](https://github.com/sjwhitworth/golearn): simple and customizable batteries included ML library in Go.
- [gonum](https://github.com/gonum/gonum)：Gonum is a set of numeric libraries for the Go programming language. It contains libraries for matrices, statistics, optimization, and more.
- [gorgonia](https://github.com/gorgonia/gorgonia): Gorgonia is a library that helps facilitate machine learning in Go.
- [spago](https://github.com/nlpodyssey/spago): Self-contained Machine Learning and Natural Language Processing library in Go.
- [goro](https://github.com/aunum/goro): A High-level Machine Learning Library for Go.
- [goga](https://github.com/tomcraven/goga): Golang Genetic Algorithm.
- [hep](https://github.com/go-hep/hep): hep is the mono repository holding all of go-hep.org/x/hep packages and tools.
- [hector](https://github.com/xlvector/hector): Golang machine learning lib.
- [sklearn](https://github.com/pa-m/sklearn): bits of sklearn ported to Go.
- [stats](https://github.com/montanaflynn/stats): A well tested and comprehensive Golang statistics library package with no dependencies.
- [tokenizer](https://github.com/sugarme/tokenizer): NLP tokenizers written in Go language.

## Neural Networks

- [emergent](https://github.com/emer/emergent): Biologically based neural network simulations of the brain written in Go with a 3D GUI powered by Cogent Core.
- [gobrain](https://github.com/goml/gobrain): Neural Networks written in go.
- [go-ctr](https://github.com/auxten/go-ctr): Go DeepLearning based Recommendation Framework.
- [go-deep](https://github.com/patrikeh/go-deep): Artificial Neural Network.
- [go-infer](https://github.com/f8-pub/go-infer): Go framework for DL model inference and API deployment.
- [gomind](https://github.com/surenderthakran/gomind): A simplistic Neural Network Library in Go.
- [gomlx](https://github.com/gomlx/gomlx): An Accelerated Machine Learning Framework For Go.
- [go-neural](https://github.com/NOX73/go-neural): Neural network implementation on golang.
- [go-neural](https://github.com/milosgajdos/go-neural): Feedforward Neural Networks in Go.
- [gonn](https://github.com/fxsjy/gonn): GoNN is an implementation of Neural Network in Go Language, which includes BPNN, RBF, PCN.
- [gonn](https://github.com/sausheong/gonn): Building a simple neural network in Go.
- [gosom](https://github.com/milosgajdos/gosom): Self-organizing maps in Go.
- [go-perceptron-go](https://github.com/made2591/go-perceptron-go): A single / multi layer / recurrent neural network written in Golang.
- [olivia](https://github.com/olivia-ai/olivia): Your new best friend powered by an artificial neural network.
- [neurgo](https://github.com/tleyden/neurgo): Neural Network toolkit in Go.
- [tensorflow](https://github.com/tensorflow/tensorflow/tree/master/tensorflow/go): TensorFlow is an open source software library for numerical computation using data flow graphs.

## NLP (Natural Language Processing)

- [jiagu](https://github.com/bububa/jiagu): Jiagu深度学习自然语言处理工具 知识图谱关系抽取 中文分词 词性标注 命名实体识别 情感分析 新词发现 关键词 文本摘要 文本聚类.
- [lingua-go](https://github.com/pemistahl/lingua-go): The most accurate natural language detection library for Go, suitable for short text and mixed-language text.
- [nlp](https://github.com/james-bowman/nlp): Selected Machine Learning algorithms for natural language processing and semantic analysis in Golang.
- [DecisionGator](https://github.com/CarlFreeAiEngineer/DecisionGator): Offline library that answers a yes/no question about English text, or picks one option from a list, with a probability. Written in Rust with a C interface; called from Go through cgo ([example](https://github.com/CarlFreeAiEngineer/DecisionGator/tree/main/examples/go), which requires the native library and a separately downloaded local model bundle of about 600 MB).

## Linear Algebra

- [gosl](https://github.com/cpmech/gosl): Linear algebra, eigenvalues, FFT, Bessel, elliptic, orthogonal polys, geometry, NURBS, numerical quadrature, 3D transfinite interpolation, random numbers, Mersenne twister, probability distributions, optimisation, differential equations.
- [sparse](https://github.com/james-bowman/sparse): Sparse matrix formats for linear algebra supporting scientific and machine learning applications.

## Probability Distributions

- [godist](https://github.com/e-dard/godist): Probability distributions and associated methods in Go.

## Decision Trees

- [CloudForest](https://github.com/ryanbressler/CloudForest): CloudForest is a fast, flexible Go library for multi-threaded decision tree ensembles (Random Forest, Gradient Boosting, etc.) designed for high-dimensional heterogeneous data with missing values, emphasizing speed and robustness for real-world machine learning tasks.

## Regression

- [regression](https://github.com/sajari/regression): Multivariable regression library in Go.
- [ridge](https://pkg.go.dev/github.com/promacanthus/ridge): Ridge regression in Go.

## Bayesian Classifiers

- [bayesian](https://github.com/jbrukh/bayesian): Naive Bayesian Classification for Golang.
- [multibayes](https://github.com/lytics/multibayes): Multiclass Naive Bayesian Classification.

## Recommendation Engines

- [regommend](https://github.com/muesli/regommend): Recommendation engine for Go.
- [gorse](https://github.com/gorse-io/gorse): Gorse open source recommender system engine.
- [too](https://github.com/FurqanSoftware/too): Simple recommendation engine implementation built on top of Redis.

## Evolutionary Algorithms

- [eaopt](https://github.com/MaxHalford/eaopt): Evolutionary optimization library for Go (genetic algorithm, particle swarm optimization, differential evolution).
- [evo](https://github.com/cbarrick/evo): Evolutionary Algorithms in Go.

## Graph

- [gocv](https://github.com/hybridgroup/gocv): Go package for computer vision using OpenCV 4 and beyond. Includes support for DNN, CUDA, OpenCV Contrib, and OpenVINO.
- [go-face](https://github.com/Kagami/go-face): Face recognition with Go.
- [gogl](https://github.com/sdboyer/gogl): A graph library in Go.
- [imaging](https://github.com/disintegration/imaging): Imaging is a simple image processing package for Go.
- [plot](https://github.com/gonum/plot): A repository for plotting and visualizing data.
- [wasmvision](https://github.com/wasmvision/wasmvision): wasmVision gets you going with computer vision using WebAssembly.

## Cluster

- [go-cluster](https://github.com/e-XpertSolutions/go-cluster): k-modes and k-prototypes clustering algorithms implementation in Go.
- [gokmeans](https://github.com/mash/gokmeans): K-means algorithm implemented in Go (golang).
- [kmeans](https://github.com/muesli/kmeans): k-means clustering algorithm implementation written in Go.

## Anomaly Detection

- [morgoth](https://github.com/nathanielc/morgoth): Metric anomaly detection.
- [anomalyzer](https://github.com/lytics/anomalyzer): Probabilistic anomaly detection for time series data.
- [goanomaly](https://github.com/sec51/goanomaly): Golang library for anomaly detection. Uses the Gaussian distribution and the probability density formula.

## DataFrames

- [gota](https://github.com/go-gota/gota): Gota: DataFrames and data wrangling in Go.
- [dataframe-go](https://github.com/rocketlaunchr/dataframe-go): DataFrames for Go: For statistics, machine-learning, and data manipulation/exploration.
- [qframe](https://github.com/tobgu/qframe): Immutable data frame for Go.

## Explaining Model

- [lime](https://github.com/marcotcr/lime): Lime: Explaining the predictions of any machine learning classifier.

## Books

[Guide to educational resources](docs/06-Educational%20Resources.md)

- [Machine Learning With go](https://github.com/promacanthus/awesome-golang-ai/blob/main/books/Machine%20Learning%20with%20Go.pdf)
- [Machine-Learning-With-Go](https://github.com/promacanthus/Machine-Learning-With-Go): example code.
- [Go Machine Learning Projects](https://github.com/PacktPublishing/Go-Machine-Learning-Projects): Go Machine Learning Projects, published by Packt.
- [机器学习：Go语言实现](https://github.com/promacanthus/awesome-golang-ai/blob/main/books/%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%20Go%E8%AF%AD%E8%A8%80%E5%AE%9E%E7%8E%B0.pdf)
- [GO语言机器学习实战](https://book.douban.com/subject/35037170/)

## Basic Knowledge

### Reinforcement Learning

- [Hands-on Reinforcement Learning](https://hrl.boyuai.com/)

## Datasets

- [LendingClub](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

## Guides

- [AI/ML Benchmarks](docs/01-AI%20and%20ML%20Benchmarks.md) — Choose benchmarks and plan repeatable evaluations.
- [Model Context Protocol Implementations](docs/02-Model%20Context%20Protocol%20Implementations.md) — Explore MCP clients and servers in Go and troubleshoot connections.
- [Large Language Model Tools](docs/03-Large%20Language%20Model%20Tools.md) — Explore provider SDKs, agent frameworks, and developer tools.
- [RAG Components](docs/04-RAG%20Components.md) — Follow a document from parsing and embedding through retrieval and generation.
- [Machine Learning Libraries](docs/05-Machine%20Learning%20Libraries.md) — Explore numerical computing, model training, and inference in Go.
- [Educational Resources](docs/06-Educational%20Resources.md) — Plan a learning path with books, tutorials, and hands-on projects.

## Contributing

For most new resources, edit only the English README. Add a working link and a short description under the most relevant heading. Update a guide when you have a useful explanation, comparison, or example to share. Guides do not need to cover every entry.

## License

[MIT License](LICENSE)
