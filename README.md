# Awesome Golang.AI

[![GitHub stars](https://img.shields.io/github/stars/promacanthus/awesome-golang-ai?style=social)](https://github.com/promacanthus/awesome-golang-ai)
[![GitHub forks](https://img.shields.io/github/forks/promacanthus/awesome-golang-ai?style=social)](https://github.com/promacanthus/awesome-golang-ai)
[![License](https://img.shields.io/github/license/promacanthus/awesome-golang-ai)](LICENSE)
[![GitHub last commit](https://img.shields.io/github/last-commit/promacanthus/awesome-golang-ai)](https://github.com/promacanthus/awesome-golang-ai/commits/main)

[English](README.md) | [中文](README-zh.md)

A curated collection of AI and machine learning libraries, frameworks, tools, and practical guides for Go developers.

## Contents

- [LLM development](#llm-development)
  - [Model APIs and SDKs](#model-apis-and-sdks) · [Application frameworks](#application-frameworks) · [Agents and workflows](#agents-and-workflows)
  - [Model implementations and local inference](#model-implementations-and-local-inference) · [Model gateways](#model-gateways) · [Applications and CLI tools](#applications-and-cli-tools)
- [Model Context Protocol (MCP)](#model-context-protocol)
- [Retrieval-augmented generation (RAG)](#retrieval-augmented-generation)
  - [Data ingestion and knowledge bases](#data-ingestion-and-knowledge-bases) · [Vector storage and search](#vector-storage-and-search) · [Vector database clients and CLI tools](#vector-database-clients-and-cli-tools)
- [Machine learning](#machine-learning)
  - [General libraries](#general-libraries) · [Neural networks and inference](#neural-networks-and-inference) · [Natural language processing](#natural-language-processing)
  - [Computer vision and image processing](#computer-vision-and-image-processing) · [Numerical computing and statistics](#numerical-computing-and-statistics) · [DataFrames](#dataframes)
  - [Classification and regression](#classification-and-regression) · [Clustering and anomaly detection](#clustering-and-anomaly-detection)
  - [Recommender systems](#recommender-systems) · [Evolutionary algorithms](#evolutionary-algorithms)
- [Books and examples](#books-and-examples)
- [Guides](#guides) · [Contributing](#contributing) · [License](#license)

## LLM development

[Guide to LLM development](docs/03-Large%20Language%20Model%20Tools.md)

### Model APIs and SDKs

- [anthropic-sdk-go](https://github.com/anthropics/anthropic-sdk-go): Official Go SDK for sending messages and streaming responses from Claude.
- [cohere-go](https://github.com/cohere-ai/cohere-go): Official Go client for Cohere APIs, including text generation, embeddings, and reranking.
- [deepseek-go](https://github.com/cohesion-org/deepseek-go): Community Go client for DeepSeek with support for other providers and local models through Ollama.
- [generative-ai-go](https://github.com/google/generative-ai-go): Deprecated Google AI Go SDK, superseded by `go-genai` for new projects.
- [go-anthropic](https://github.com/liushuangls/go-anthropic): Community Go client for sending messages to Claude through the Anthropic API.
- [go-genai](https://github.com/googleapis/go-genai): Official Google Gen AI SDK for accessing Gemini models from Go.
- [go-openai](https://github.com/sashabaranov/go-openai): Community Go client for OpenAI chat, image generation, and audio APIs.
- [gollm](https://github.com/teilomillet/gollm): Provides a common Go interface for model providers and reusable prompt templates.
- [magic-hour-go](https://github.com/magichourhq/magic-hour-go): Official Go SDK for generating and editing video, images, and audio with Magic Hour.
- [openai-go](https://github.com/openai/openai-go): Official Go SDK for calling the OpenAI API and streaming model responses.
- [volcengine-go-sdk](https://github.com/volcengine/volcengine-go-sdk): Official Volcengine Go SDK with an `arkruntime` client for model inference through Ark.

### Application frameworks

- [agent-api-core](https://github.com/jpmcb/agent-api-core): Go framework for single-step requests and autonomous agents across multiple model providers.
- [Eino](https://github.com/cloudwego/eino): Go framework for composing models, retrievers, and tools into chains and graphs.
- [Genkit](https://github.com/genkit-ai/genkit): Framework with a Go SDK for building, tracing, and evaluating AI workflows across model providers.
- [langchaingo](https://github.com/tmc/langchaingo): Go implementation of LangChain for composing model calls, retrieval steps, and tools.

### Agents and workflows

- [agent-sdk-go](https://github.com/pontus-espe/agent-sdk-go): Go framework for building agents that call functions and hand off tasks to other agents.
- [AgenticGoKit](https://github.com/kunalkushwaha/AgenticGoKit): Event-driven Go framework for agents with MCP tool discovery and tracing.
- [anyi](https://github.com/jieliu2000/anyi): Builds agent workflows with a common interface for model providers and validation of model outputs.
- [golem](https://github.com/abubakarsiddik31/golem): Uses Go generics to type agent dependencies and outputs, with built-in MCP support.
- [harness9](https://github.com/ZhangShenao/harness9): Embeddable Go runtime that turns functions into agent tools and streams typed events during execution.
- [jargo](https://github.com/gojargo/jargo): Builds real-time voice agents with turn detection and interruption handling over WebRTC, WebSocket, and telephony.
- [Kodema](https://github.com/optimiware/kodema): Runs coding agents in container pipelines with human approval steps and MCP integration.
- [mempher](https://github.com/gojargo/mempher): Stores long-term agent memories in PostgreSQL and combines full-text search with vector retrieval using pgvector.
- [orra](https://github.com/orra-dev/orra): Plans and executes agent workflows across services with recovery from failed steps.
- [quilzo](https://github.com/quilzo/quilzo): Self-hosted control plane that enforces agent permissions and budgets and records each run in a signed log.
- [swarmgo](https://github.com/prathyushnallamothu/swarmgo): Coordinates multiple agents that share tasks and hand off execution.

### Model implementations and local inference

- [go-attention](https://github.com/takara-ai/go-attention): Implements attention mechanisms and a transformer in pure Go for studying model architecture.
- [gpt-go](https://github.com/zakirullin/gpt-go): Implements a small GPT model from scratch in Go and trains it on books by Jules Verne.
- [GPT4All Go bindings](https://github.com/nomic-ai/gpt4all/tree/41c9013fa46a194b3e4fee6ced1b9d1b65e177ac/gpt4all-bindings/golang): Go bindings for loading local models and running inference with the GPT4All native backend.
- [llama.go](https://github.com/gotzmann/llama.go): Pure Go implementation of LLaMA inference inspired by llama.cpp.
- [LocalAI](https://github.com/mudler/LocalAI): Serves local text, image, and audio models through an OpenAI-compatible API.
- [Ollama](https://github.com/ollama/ollama): Downloads and runs models locally through a command-line interface or HTTP API.

### Model gateways

- [9RouterX](https://github.com/yanstd888/9routerx): Self-hosted gateway with OpenAI- and Anthropic-compatible endpoints, automatic failover, and a web dashboard.
- [ai-gateway](https://github.com/ferro-labs/ai-gateway): Routes requests across model providers through an OpenAI-compatible API with caching and monitoring.
- [ai-panel](https://github.com/ai-dashboad/ai-panel): Self-hosted API gateway with usage reports, per-token billing, user quotas, and provider failover.

### Applications and CLI tools

- [chatgpt-telegram](https://github.com/m1guelpf/chatgpt-telegram): Go bot that connects Telegram to ChatGPT using a Telegram bot token and an authenticated ChatGPT session.
- [code-editing-agent](https://github.com/promacanthus/code-editing-agent): Demonstrates how a Go agent uses DeepSeek to edit source files.
- [Fabric](https://github.com/danielmiessler/fabric): Applies reusable prompt templates to text from the command line.
- [feishu-openai](https://github.com/ConnectAI-E/feishu-openai): Connects Feishu (Lark) to OpenAI for chat, image generation, and speech transcription.
- [jops-for-jenkins](https://github.com/PerrinYong/jops-for-jenkins): Go CLI and agent skill for running Jenkins builds, diagnosing failures, and verifying artifacts.
- [llm-box](https://github.com/alib8b8/llm-box): Terminal application for defining and running multi-provider model workflows from YAML files.

## Model Context Protocol

[Guide to MCP implementations](docs/02-Model%20Context%20Protocol%20Implementations.md) · [Protocol overview](https://modelcontextprotocol.io/introduction)

- [CentralMind Gateway](https://github.com/centralmind/gateway): Exposes database queries as MCP tools that agents can call.
- [diasso-scan](https://github.com/diasso-dev/diasso-scan): CLI and MCP server that locates calls to AI providers and models by file and line number.
- [hindsight-go-port](https://github.com/nkopylov/hindsight-go-port): Unofficial Go port of Hindsight that stores agent memories in PostgreSQL with pgvector and exposes them over HTTP and MCP.
- [MCP Registry](https://github.com/modelcontextprotocol/registry): Community registry service for publishing and discovering MCP servers.
- [mcp-go](https://github.com/mark3labs/mcp-go): Go library for building MCP clients and servers that exchange tools, resources, and prompts.
- [mcp-golang](https://github.com/metoro-io/mcp-golang): Go library for exposing functions as tools on an MCP server.

## Retrieval-augmented generation

[Guide to RAG components](docs/04-RAG%20Components.md)

### Data ingestion and knowledge bases

- [embedding-knowledge-base](https://pkg.go.dev/github.com/webws/embedding-knowledge-base): Local knowledge base that uses OpenAI embeddings and Qdrant to answer questions about imported documents.
- [Huntsman](https://github.com/TulipFarm/huntsman): Go web scraper that converts pages to Markdown through a Firecrawl-compatible API.
- [Pachyderm](https://github.com/pachyderm/pachyderm): Tracks dataset versions and runs containerized pipelines for repeatable document processing and indexing.

### Vector storage and search

- [Chroma](https://github.com/chroma-core/chroma): Vector database for retrieving documents by similarity through a community Go client.
- [Milvus](https://github.com/milvus-io/milvus): Vector database for approximate nearest neighbor search across large collections of embeddings.
- [TiDB](https://github.com/pingcap/tidb): Distributed SQL database that supports vector similarity search alongside relational queries.
- [Weaviate](https://github.com/weaviate/weaviate): Vector database that combines similarity search with filters on object properties.

### Vector database clients and CLI tools

- [Pinecone CLI](https://github.com/pinecone-io/cli): Command-line tool for managing Pinecone indexes and other resources.
- [Pinecone Go client](https://github.com/pinecone-io/go-pinecone): Go client for creating Pinecone indexes, writing vectors, and querying similar records.
- [Qdrant Go client](https://github.com/qdrant/go-client): Go client for storing and searching vectors in Qdrant with payload filters.

## Machine learning

[Guide to machine learning libraries](docs/05-Machine%20Learning%20Libraries.md)

### General libraries

- [go-datamining](https://github.com/vly/go-datamining): Implements similarity measures, recommendation algorithms, and decision trees for data mining in Go.
- [GoLearn](https://github.com/sjwhitworth/golearn): Provides datasets, classifiers, and evaluation tools for building machine learning pipelines in Go.
- [goml](https://github.com/cdipaolo/goml): Supports online learning so models can update as new observations arrive.
- [Gorgonia](https://github.com/gorgonia/gorgonia): Builds computation graphs and computes gradients automatically for training models in Go.
- [goro](https://github.com/aunum/goro): Defines and trains sequential neural networks through a high-level Go API.
- [sklearn](https://github.com/pa-m/sklearn): Ports selected scikit-learn algorithms and data preprocessing utilities to Go.
- [Spago](https://github.com/nlpodyssey/spago): Go framework for deep learning and natural language processing with automatic differentiation.

### Neural networks and inference

- [emergent](https://github.com/emer/emergent): Simulates biologically inspired neural networks with interactive 3D visualization.
- [fxsjy/gonn](https://github.com/fxsjy/gonn): Implements backpropagation networks, radial basis function networks, and perceptrons in Go.
- [go-deep](https://github.com/patrikeh/go-deep): Trains feedforward networks for classification and regression with parallel batch processing.
- [go-infer](https://github.com/f8-pub/go-infer): Serves deep learning models through APIs that separate request handling from inference.
- [go-perceptron-go](https://github.com/made2591/go-perceptron-go): Implements single-layer, multilayer, and recurrent neural networks in Go.
- [gobrain](https://github.com/goml/gobrain): Implements feedforward and Elman recurrent neural networks for training in Go.
- [gomind](https://github.com/surenderthakran/gomind): Trains neural networks with a single hidden layer using backpropagation.
- [GoMLX](https://github.com/gomlx/gomlx): Go framework for accelerated tensor computation, model training, and inference.
- [gosom](https://github.com/milosgajdos/gosom): Trains self-organizing maps to group similar observations on a grid.
- [milosgajdos/go-neural](https://github.com/milosgajdos/go-neural): Implements a feedforward classifier with network architectures configurable through YAML.
- [neurgo](https://github.com/tleyden/neurgo): Provides feedforward and recurrent networks with training handled by separate modules.
- [NOX73/go-neural](https://github.com/NOX73/go-neural): Builds multilayer networks with configurable layer sizes and saves trained weights to disk.
- [sausheong/gonn](https://github.com/sausheong/gonn): Walks through building a simple neural network from scratch in Go.
- [TensorFlow Go bindings](https://github.com/tensorflow/tensorflow/tree/master/tensorflow/go): Go bindings for running TensorFlow computation graphs through the TensorFlow C library.

### Natural language processing

- [DecisionGator](https://github.com/CarlFreeAiEngineer/DecisionGator): Answers yes/no and multiple-choice questions about English text offline. The [Go example](https://github.com/CarlFreeAiEngineer/DecisionGator/tree/main/examples/go) requires cgo, a native library, and a separate model bundle (~600 MB).
- [jiagu](https://github.com/bububa/jiagu): Processes Chinese text with word segmentation, part-of-speech tagging, and named entity recognition.
- [lingua-go](https://github.com/pemistahl/lingua-go): Detects languages in short passages and texts that mix multiple languages.
- [nlp](https://github.com/james-bowman/nlp): Uses statistical text representations to find documents with similar meanings.
- [Olivia](https://github.com/olivia-ai/olivia): Go chatbot that uses a neural network to recognize user intent.
- [tokenizer](https://github.com/sugarme/tokenizer): Converts text into model inputs using tokenization pipelines written in Go.

### Computer vision and image processing

- [go-face](https://github.com/Kagami/go-face): Detects and recognizes faces in Go using dlib, libjpeg, and three separately downloaded model files.
- [GoCV](https://github.com/hybridgroup/gocv): Go bindings for OpenCV with support for image processing and deep neural network inference.
- [imaging](https://github.com/disintegration/imaging): Resizes, crops, and rotates images in Go to prepare inputs for vision models.
- [wasmVision](https://github.com/wasmvision/wasmvision): Runs computer vision pipelines with WebAssembly modules for processing video frames.

### Numerical computing and statistics

- [godist](https://github.com/e-dard/godist): Implements continuous and discrete probability distributions and their statistical properties.
- [Gonum](https://github.com/gonum/gonum): Provides matrix operations, statistical functions, and optimization routines for implementing machine learning algorithms.
- [gosl](https://github.com/cpmech/gosl): Go library for numerical integration, optimization, and linear algebra. Its linear algebra package uses cgo to link OpenBLAS and LAPACKE.
- [sparse](https://github.com/james-bowman/sparse): Stores and processes sparse matrices for datasets with many zero values.
- [stats](https://github.com/montanaflynn/stats): Computes descriptive statistics such as means, medians, and percentiles from numeric samples.

### DataFrames

- [dataframe-go](https://github.com/rocketlaunchr/dataframe-go): Supports tabular data exploration and preparation for statistical analysis and machine learning.
- [gota](https://github.com/go-gota/gota): Provides DataFrames and series for filtering, joining, and reshaping training data.
- [qframe](https://github.com/tobgu/qframe): Provides immutable DataFrames for filtering and transforming data while preserving the original dataset.

### Classification and regression

- [bayesian](https://github.com/jbrukh/bayesian): Trains a naive Bayes classifier to assign documents to categories.
- [CloudForest](https://github.com/ryanbressler/CloudForest): Trains decision tree ensembles on high-dimensional data with mixed feature types and missing values.
- [hector](https://github.com/xlvector/hector): Trains binary classifiers using logistic regression, decision tree ensembles, and neural networks.
- [multibayes](https://github.com/lytics/multibayes): Uses naive Bayes to assign multiple labels to a single document.
- [regression](https://github.com/sajari/regression): Fits linear regression models with multiple predictors and estimates values for new observations.
- [ridge](https://pkg.go.dev/github.com/promacanthus/ridge): Implements ridge regression to fit linear models with L2 regularization.

### Clustering and anomaly detection

- [anomalyzer](https://github.com/lytics/anomalyzer): Combines probabilistic methods to detect anomalous values in time series.
- [go-cluster](https://github.com/e-XpertSolutions/go-cluster): Clusters categorical and mixed data with the k-modes and k-prototypes algorithms.
- [goanomaly](https://github.com/sec51/goanomaly): Flags unlikely observations using probability densities from a Gaussian distribution.
- [gokmeans](https://github.com/mash/gokmeans): Implements k-means clustering with goroutines for concurrent computation.
- [kmeans](https://github.com/muesli/kmeans): Partitions multidimensional observations into clusters based on their nearest centroids.
- [morgoth](https://github.com/nathanielc/morgoth): Detects unusual metric patterns by comparing time windows against a dictionary of normal behavior.

### Recommender systems

- [go-ctr](https://github.com/auxten/go-ctr): Trains recommendation models to predict click-through rates from user and item features.
- [Gorse](https://github.com/gorse-io/gorse): Builds personalized recommendations from user feedback and item data.
- [regommend](https://github.com/muesli/regommend): Recommends items and finds similar users based on their ratings.
- [too](https://github.com/FurqanSoftware/too): Redis-backed recommendation engine that tracks user preferences to suggest items.

### Evolutionary algorithms

- [eaopt](https://github.com/MaxHalford/eaopt): Implements evolutionary optimization with genetic algorithms, particle swarms, and differential evolution.
- [evo](https://github.com/cbarrick/evo): Go framework for implementing genetic algorithms and other evolutionary search methods.
- [goga](https://github.com/tomcraven/goga): Implements genetic algorithms with configurable simulation, selection, and mating strategies.

## Books and examples

[Guide to learning resources](docs/06-Educational%20Resources.md)

- [Go Machine Learning Projects (code)](https://github.com/PacktPublishing/Go-Machine-Learning-Projects): Companion code for the book’s hands-on projects in data analysis and machine learning with Go.
- [Go语言机器学习实战](https://book.douban.com/subject/35037170/): Chinese-language book on applying machine learning techniques to practical projects in Go.
- [Machine Learning With Go](https://github.com/promacanthus/awesome-golang-ai/blob/main/books/Machine%20Learning%20with%20Go.pdf): English-language book covering data preparation, predictive modeling, and model evaluation in Go.
- [Machine Learning With Go (code)](https://github.com/promacanthus/Machine-Learning-With-Go): Companion repository with Go source code organized by chapter for Machine Learning With Go.
- [机器学习：Go语言实现](https://github.com/promacanthus/awesome-golang-ai/blob/main/books/%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%20Go%E8%AF%AD%E8%A8%80%E5%AE%9E%E7%8E%B0.pdf): Chinese-language book explaining how to implement machine learning algorithms in Go.

## Guides

- [Large Language Model Tools](docs/03-Large%20Language%20Model%20Tools.md) — Explore provider SDKs, agent frameworks, and developer tools.
- [Model Context Protocol Implementations](docs/02-Model%20Context%20Protocol%20Implementations.md) — Explore MCP clients and servers in Go and troubleshoot connections.
- [RAG Components](docs/04-RAG%20Components.md) — Follow a document from parsing and embedding through retrieval and generation.
- [Machine Learning Libraries](docs/05-Machine%20Learning%20Libraries.md) — Explore numerical computing, model training, and inference in Go.
- [Educational Resources](docs/06-Educational%20Resources.md) — Plan a learning path with books, code examples, and hands-on projects.

## Contributing

Choose resources that help developers build AI applications or machine learning systems in Go. Include Go libraries and applications, AI services with a Go client or binding, and learning materials with Go examples. External tools used in a specific workflow can be explained in the relevant guide.

Add each resource once to the most relevant section of the English README. Keep entries alphabetical and use the format `- [Name](URL): Short description.` Explain the purpose and any essential dependencies. Update both navigation lists when categories change. Guides can cover selected resources in more depth.

## License

[MIT License](LICENSE)
