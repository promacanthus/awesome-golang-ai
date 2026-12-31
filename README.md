<div align="center">

# Awesome Golang.AI

A curated list of AI and machine learning libraries, frameworks, tools, and books for Go developers.

[![GitHub stars](https://img.shields.io/github/stars/promacanthus/awesome-golang-ai?style=social)](https://github.com/promacanthus/awesome-golang-ai)
[![GitHub forks](https://img.shields.io/github/forks/promacanthus/awesome-golang-ai?style=social)](https://github.com/promacanthus/awesome-golang-ai)
[![License](https://img.shields.io/github/license/promacanthus/awesome-golang-ai)](LICENSE)
[![GitHub last commit](https://img.shields.io/github/last-commit/promacanthus/awesome-golang-ai)](https://github.com/promacanthus/awesome-golang-ai/commits/main)

[English](README.md) | [中文](README-zh.md)

</div>

## Contents

- **[LLM development](#llm-development)**
  - [Model APIs and SDKs](#model-apis-and-sdks) · [Application frameworks](#application-frameworks) · [Agents and workflows](#agents-and-workflows)
  - [Model implementations and local inference](#model-implementations-and-local-inference) · [Model gateways](#model-gateways) · [Applications and CLI tools](#applications-and-cli-tools)
- **[Model Context Protocol (MCP)](#model-context-protocol)**
- **[Retrieval-augmented generation (RAG)](#retrieval-augmented-generation)**
  - [Data ingestion and knowledge bases](#data-ingestion-and-knowledge-bases) · [Vector storage and search](#vector-storage-and-search) · [Vector database clients and CLI tools](#vector-database-clients-and-cli-tools)
- **[Machine learning](#machine-learning)**
  - [General libraries](#general-libraries) · [Neural networks and inference](#neural-networks-and-inference) · [Natural language processing](#natural-language-processing)
  - [Computer vision and image processing](#computer-vision-and-image-processing) · [Numerical computing and statistics](#numerical-computing-and-statistics) · [DataFrames](#dataframes)
  - [Classification and regression](#classification-and-regression) · [Clustering and anomaly detection](#clustering-and-anomaly-detection)
  - [Recommender systems](#recommender-systems) · [Evolutionary algorithms](#evolutionary-algorithms)
- **[Books and examples](#books-and-examples)**
- **[Contributing](#contributing)** · **[License](#license)**

## LLM development

### Model APIs and SDKs

**[anthropic-sdk-go](https://github.com/anthropics/anthropic-sdk-go)** — Official Go SDK for sending messages and streaming responses from Claude.

**[cohere-go](https://github.com/cohere-ai/cohere-go)** — Official Go client for Cohere APIs, including text generation, embeddings, and reranking.

**[deepseek-go](https://github.com/cohesion-org/deepseek-go)** — Community Go client for DeepSeek with support for other providers and local models through Ollama.

**[go-anthropic](https://github.com/liushuangls/go-anthropic)** — Community Go client for sending messages to Claude through the Anthropic API.

**[go-genai](https://github.com/googleapis/go-genai)** — Official Google Gen AI SDK for Gemini in Go. Migrate from the deprecated `generative-ai-go` SDK to `google.golang.org/genai`.

**[go-openai](https://github.com/sashabaranov/go-openai)** — Community Go client for OpenAI chat, image generation, and audio APIs.

**[gollm](https://github.com/teilomillet/gollm)** — Provides a common Go interface for model providers and reusable prompt templates.

**[magic-hour-go](https://github.com/magichourhq/magic-hour-go)** — Official Go SDK for generating and editing video, images, and audio with Magic Hour.

**[openai-go](https://github.com/openai/openai-go)** — Official Go SDK for calling the OpenAI API and streaming model responses.

**[volcengine-go-sdk](https://github.com/volcengine/volcengine-go-sdk/tree/master/service/arkruntime)** — Official Volcengine Go SDK with an `arkruntime` client for model inference through Ark.

### Application frameworks

**[agent-api-core](https://github.com/jpmcb/agent-api-core)** — Go framework for single-step requests and autonomous agents across multiple model providers.

**[Eino](https://github.com/cloudwego/eino)** — Go framework for composing models, retrievers, and tools into chains and graphs.

**[Genkit](https://github.com/genkit-ai/genkit/tree/main/go)** — Framework with a Go SDK for building, tracing, and evaluating AI workflows across model providers.

**[langchaingo](https://github.com/tmc/langchaingo)** — Go implementation of LangChain for composing model calls, retrieval steps, and tools.

### Agents and workflows

**[agent-sdk-go](https://github.com/pontus-espe/agent-sdk-go)** — Go framework for building agents that call functions and hand off tasks to other agents.

**[AgenticGoKit](https://github.com/AgenticGoKit/AgenticGoKit)** — Event-driven Go framework for agents with MCP tool discovery and tracing.

**[anyi](https://github.com/jieliu2000/anyi)** — Builds agent workflows with a common interface for model providers and validation of model outputs.

**[golem](https://github.com/abubakarsiddik31/golem)** — Uses Go generics to type agent dependencies and outputs, with built-in MCP support.

**[harness9](https://github.com/ZhangShenao/harness9)** — Embeddable Go runtime that turns functions into agent tools and streams typed events during execution.

**[HobStack](https://github.com/HobStack/hobstack)** — Go application that runs teams of Claude Code agents from a local browser task board; requires a logged-in Claude Code CLI.

**[jargo](https://github.com/gojargo/jargo)** — Builds real-time voice agents with turn detection and interruption handling over WebRTC, WebSocket, and telephony.

**[Kodema](https://github.com/optimiware/kodema)** — Runs coding agents in container pipelines with human approval steps and MCP integration.

**[mempher](https://github.com/gojargo/mempher)** — Stores long-term agent memories in PostgreSQL and combines full-text search with vector retrieval using pgvector.

**[orra](https://github.com/orra-dev/orra)** `Archived` — Go workflow engine that shows how agents recover from failed steps across services.

**[quilzo](https://github.com/quilzo/quilzo)** — Uses an AI agent to build and operate web apps with human approvals and a signed audit log.

**[swarmgo](https://github.com/prathyushnallamothu/swarmgo)** — Coordinates multiple agents that share tasks and hand off execution.

### Model implementations and local inference

**[go-attention](https://github.com/takara-ai/go-attention)** — Implements attention mechanisms and a transformer in pure Go for studying model architecture.

**[gpt-go](https://github.com/zakirullin/gpt-go)** — Implements a small GPT model from scratch in Go and trains it on books by Jules Verne.

**[GPT4All Go bindings](https://github.com/nomic-ai/gpt4all/tree/41c9013fa46a194b3e4fee6ced1b9d1b65e177ac/gpt4all-bindings/golang)** — Historical Go bindings for local inference, removed from the main branch. This snapshot requires a matching `libgpt4all.a` and model file.

**[llama.go](https://github.com/gotzmann/llama.go)** — Early implementation of LLaMA inference in pure Go that requires weights converted to its `.bin` format.

**[LocalAI](https://github.com/mudler/LocalAI)** — Serves local text, image, and audio models through an OpenAI-compatible API.

**[Ollama](https://github.com/ollama/ollama)** — Downloads and runs models locally through a command-line interface or HTTP API.

### Model gateways

**[9RouterX](https://github.com/yanstd888/9routerx)** — Self-hosted gateway with OpenAI- and Anthropic-compatible endpoints, automatic failover, and a web dashboard.

**[ai-gateway](https://github.com/ferro-labs/ai-gateway)** — Routes requests across model providers through an OpenAI-compatible API with caching and monitoring.

**[ai-panel](https://github.com/ai-dashboad/ai-panel)** — Self-hosted API gateway with usage reports, per-token billing, user quotas, and provider failover.

**[GoModel](https://github.com/ENTERPILOT/GoModel)** — Self-hosted AI gateway written in Go with OpenAI-, Anthropic- and Gemini-compatible APIs, failover, budgets and usage tracking.

### Applications and CLI tools

**[aflare](https://github.com/alib8b8/aflare)** — Formerly `llm-box`, this Go CLI runs local AI workflows defined in YAML.

**[chatgpt-telegram](https://github.com/m1guelpf/chatgpt-telegram)** — Go bot that connects Telegram to ChatGPT using a Telegram bot token and an authenticated ChatGPT session.

**[code-editing-agent](https://github.com/promacanthus/code-editing-agent)** — Demonstrates how a Go agent uses DeepSeek to edit source files.

**[Fabric](https://github.com/danielmiessler/fabric)** — Applies reusable prompt templates to text from the command line.

**[feishu-openai](https://github.com/ConnectAI-E/feishu-openai)** — Historical Go example connecting Feishu (Lark) to OpenAI for chat, image generation, and speech transcription.

**[jops-for-jenkins](https://github.com/PerrinYong/jops-for-jenkins)** — Go CLI and agent skill for running Jenkins builds, diagnosing failures, and verifying artifacts.

[↑ Back to top](#awesome-golangai)

---

## Model Context Protocol

[Protocol overview](https://modelcontextprotocol.io/introduction)

**[CentralMind Gateway](https://github.com/centralmind/gateway)** — Exposes database queries as MCP tools that agents can call.

**[diasso-scan](https://github.com/diasso-dev/diasso-scan)** — CLI and MCP server that locates calls to AI providers and models by file and line number.

**[hindsight-go-port](https://github.com/nkopylov/hindsight-go-port)** — Unofficial Go port of Hindsight that stores agent memories in PostgreSQL with pgvector and exposes them over HTTP and MCP.

**[Lite Mail MCP](https://github.com/KartikJain14/lite-mail-mcp)** — Self-hosted MCP server that lets AI agents send email and attachments through an SMTP account; remote clients sign in with OAuth.

**[MCP Registry](https://github.com/modelcontextprotocol/registry)** — Community registry service for publishing and discovering MCP servers.

**[mcp-go](https://github.com/mark3labs/mcp-go)** — Go library for building MCP clients and servers that exchange tools, resources, and prompts.

**[mcp-golang](https://github.com/metoro-io/mcp-golang)** — Go library for exposing functions as tools on an MCP server.

[↑ Back to top](#awesome-golangai)

---

## Retrieval-augmented generation

### Data ingestion and knowledge bases

**[embedding-knowledge-base](https://pkg.go.dev/github.com/webws/embedding-knowledge-base)** — Historical Go module for answering questions about documents using OpenAI embeddings and Qdrant. The upstream repository is no longer publicly accessible.

**[Huntsman](https://github.com/TulipFarm/huntsman)** — Go web scraper that converts pages to Markdown through a Firecrawl-compatible API.

**[Pachyderm](https://github.com/pachyderm/pachyderm)** — Tracks dataset versions and runs containerized pipelines for repeatable document processing and indexing.

### Vector storage and search

**[Chroma](https://github.com/chroma-core/chroma)** — Vector database for retrieving documents by similarity through a [community Go client](https://github.com/amikos-tech/chroma-go).

**[Milvus](https://github.com/milvus-io/milvus)** — Vector database for approximate nearest neighbor search across large collections of embeddings.

**[TiDB](https://github.com/pingcap/tidb)** — Distributed SQL database that supports vector similarity search alongside relational queries.

**[Weaviate](https://github.com/weaviate/weaviate)** — Vector database that combines similarity search with filters on object properties.

### Vector database clients and CLI tools

**[Pinecone CLI](https://github.com/pinecone-io/cli)** — Command-line tool for managing Pinecone indexes and other resources.

**[Pinecone Go client](https://github.com/pinecone-io/go-pinecone)** — Go client for creating Pinecone indexes, writing vectors, and querying similar records.

**[Qdrant Go client](https://github.com/qdrant/go-client)** — Go client for storing and searching vectors in Qdrant with payload filters.

[↑ Back to top](#awesome-golangai)

---

## Machine learning

### General libraries

**[go-datamining](https://github.com/vly/go-datamining)** — Early Go examples of similarity measures, recommendation algorithms, and decision trees.

**[GoLearn](https://github.com/sjwhitworth/golearn)** — Provides datasets, classifiers, and evaluation tools for building machine learning pipelines in Go.

**[goml](https://github.com/cdipaolo/goml)** — Supports online learning so models can update as new observations arrive.

**[Gorgonia](https://github.com/gorgonia/gorgonia)** — Builds computation graphs and computes gradients automatically for training models in Go.

**[goro](https://github.com/aunum/goro)** — Defines and trains sequential neural networks through a high-level Go API.

**[sklearn](https://github.com/pa-m/sklearn)** — Ports selected scikit-learn algorithms and data preprocessing utilities to Go.

**[Spago](https://github.com/nlpodyssey/spago)** — Go framework for deep learning and natural language processing with automatic differentiation.

### Neural networks and inference

**[emergent](https://github.com/emer/emergent)** — Simulates biologically inspired neural networks with interactive 3D visualization.

**[fxsjy/gonn](https://github.com/fxsjy/gonn)** — Implements backpropagation networks, radial basis function networks, and perceptrons in Go.

**[go-deep](https://github.com/patrikeh/go-deep)** — Trains feedforward networks for classification and regression with parallel batch processing.

**[go-infer](https://github.com/f8-pub/go-infer)** — Serves deep learning models through APIs that separate request handling from inference.

**[go-perceptron-go](https://github.com/made2591/go-perceptron-go)** — Implements single-layer, multilayer, and recurrent neural networks in Go.

**[gobrain](https://github.com/goml/gobrain)** — Implements feedforward and Elman recurrent neural networks for training in Go.

**[gomind](https://github.com/surenderthakran/gomind)** — Trains neural networks with a single hidden layer using backpropagation.

**[GoMLX](https://github.com/gomlx/gomlx)** — Go framework for accelerated tensor computation, model training, and inference.

**[gosom](https://github.com/milosgajdos/gosom)** — Trains self-organizing maps to group similar observations on a grid.

**[milosgajdos/go-neural](https://github.com/milosgajdos/go-neural)** — Implements a feedforward classifier with network architectures configurable through YAML.

**[neurgo](https://github.com/tleyden/neurgo)** `Archived` — Library that models neurons as goroutines communicating over channels. Training requires a separate module.

**[NOX73/go-neural](https://github.com/NOX73/go-neural)** — Builds multilayer networks with configurable layer sizes and saves trained weights to disk.

**[sausheong/gonn](https://github.com/sausheong/gonn)** — Walks through building a simple neural network from scratch in Go.

**[TensorFlow Go bindings](https://github.com/tensorflow/tensorflow/tree/master/tensorflow/go)** — Runs computation graphs through the TensorFlow C library. The Go API is unstable, and the community maintains the installation guide.

### Natural language processing

**[DecisionGator](https://github.com/CarlFreeAiEngineer/DecisionGator)** — Answers yes/no and multiple-choice questions about English text offline. The [Go example](https://github.com/CarlFreeAiEngineer/DecisionGator/tree/main/examples/go) requires cgo, a native library, and a separate model bundle (~600 MB).

**[jiagu](https://github.com/bububa/jiagu)** — Segments Chinese text, tags parts of speech, and recognizes named entities. Use Git LFS to fetch the model and data files.

**[lingua-go](https://github.com/pemistahl/lingua-go)** — Detects languages in short passages and texts that mix multiple languages.

**[nlp](https://github.com/james-bowman/nlp)** — Uses statistical text representations to find documents with similar meanings.

**[Olivia](https://github.com/olivia-ai/olivia)** `Archived` — Go chatbot that demonstrates how a neural network classifies user intent.

**[tokenizer](https://github.com/sugarme/tokenizer)** — Converts text into model inputs using tokenization pipelines written in Go.

### Computer vision and image processing

**[go-face](https://github.com/Kagami/go-face)** — Detects and recognizes faces in Go using dlib, libjpeg, and three separately downloaded model files.

**[GoCV](https://github.com/hybridgroup/gocv)** — Go bindings for OpenCV with support for image processing and deep neural network inference.

**[imaging](https://github.com/disintegration/imaging)** — Resizes, crops, and rotates images in Go to prepare inputs for vision models.

**[wasmVision](https://github.com/wasmvision/wasmvision)** — Runs computer vision pipelines with WebAssembly modules for processing video frames.

### Numerical computing and statistics

**[godist](https://github.com/e-dard/godist)** — Implements continuous and discrete probability distributions and their statistical properties.

**[Gonum](https://github.com/gonum/gonum)** — Provides matrix operations, statistical functions, and optimization routines for implementing machine learning algorithms.

**[gosl](https://github.com/cpmech/gosl)** — Go library for numerical integration, optimization, and linear algebra, now in maintenance mode. Its linear algebra package uses cgo with OpenBLAS and LAPACKE.

**[sparse](https://github.com/james-bowman/sparse)** — Stores and processes sparse matrices for datasets with many zero values.

**[stats](https://github.com/montanaflynn/stats)** — Computes descriptive statistics such as means, medians, and percentiles from numeric samples.

### DataFrames

**[dataframe-go](https://github.com/rocketlaunchr/dataframe-go)** — Supports tabular data exploration and preparation for statistical analysis and machine learning.

**[gota](https://github.com/go-gota/gota)** `Archived` — Go library providing DataFrames and series for filtering, joining, and reshaping training data.

**[qframe](https://github.com/tobgu/qframe)** — Provides immutable DataFrames for filtering and transforming data while preserving the original dataset.

### Classification and regression

**[bayesian](https://github.com/jbrukh/bayesian)** — Trains a naive Bayes classifier to assign documents to categories.

**[CloudForest](https://github.com/ryanbressler/CloudForest)** — Trains decision tree ensembles on high-dimensional data with mixed feature types and missing values.

**[hector](https://github.com/xlvector/hector)** — Trains binary classifiers using logistic regression, decision tree ensembles, and neural networks.

**[multibayes](https://github.com/lytics/multibayes)** — Uses naive Bayes to assign multiple labels to a single document.

**[regression](https://github.com/sajari/regression)** — Fits linear regression models with multiple predictors and estimates values for new observations.

**[ridge](https://pkg.go.dev/github.com/promacanthus/ridge)** — Historical Go module for fitting linear models with L2 regularization. The upstream repository is no longer publicly accessible.

### Clustering and anomaly detection

**[anomalyzer](https://github.com/lytics/anomalyzer)** — Combines probabilistic methods to detect anomalous values in time series.

**[go-cluster](https://github.com/e-XpertSolutions/go-cluster)** — Clusters categorical and mixed data with the k-modes and k-prototypes algorithms.

**[goanomaly](https://github.com/sec51/goanomaly)** — Flags unlikely observations using probability densities from a Gaussian distribution.

**[gokmeans](https://github.com/mash/gokmeans)** — Implements k-means clustering with goroutines for concurrent computation.

**[kmeans](https://github.com/muesli/kmeans)** — Partitions multidimensional observations into clusters based on their nearest centroids.

**[morgoth](https://github.com/nathanielc/morgoth)** — Detects unusual metric patterns by comparing time windows against a dictionary of normal behavior.

### Recommender systems

**[go-ctr](https://github.com/auxten/go-ctr)** — Trains recommendation models to predict click-through rates from user and item features.

**[Gorse](https://github.com/gorse-io/gorse)** — Builds personalized recommendations from user feedback and item data.

**[regommend](https://github.com/muesli/regommend)** — Recommends items and finds similar users based on their ratings.

**[too](https://github.com/FurqanSoftware/too)** — Redis-backed recommendation engine that tracks user preferences to suggest items.

### Evolutionary algorithms

**[eaopt](https://github.com/MaxHalford/eaopt)** — Implements evolutionary optimization with genetic algorithms, particle swarms, and differential evolution.

**[evo](https://github.com/cbarrick/evo)** — Go framework for implementing genetic algorithms and other evolutionary search methods.

**[goga](https://github.com/tomcraven/goga)** — Implements genetic algorithms with configurable simulation, selection, and mating strategies.

[↑ Back to top](#awesome-golangai)

---

## Books and examples

**[Go Machine Learning Projects (code)](https://github.com/PacktPublishing/Go-Machine-Learning-Projects)** — Companion code for the book’s hands-on projects in data analysis and machine learning with Go.

**[Go语言机器学习实战](https://book.douban.com/subject/35037170/)** — Chinese translation of Go Machine Learning Projects, with examples of house price prediction, spam filtering, and face detection.

**[Machine Learning With Go](https://www.packtpub.com/en-us/product/machine-learning-with-go-9781785882104)** — Covers data preparation, predictive modeling, and model evaluation in Go (first edition, ISBN 9781785882104).

**[Machine Learning With Go (code)](https://github.com/promacanthus/Machine-Learning-With-Go)** — Community fork of Packt’s chapter examples with a Go 1.20 module and compatibility fixes.

**[机器学习：Go语言实现](https://www.aijiaocai.com/textbook/details?textbook_id=715790)** — Catalog record for the Chinese translation of Machine Learning With Go, covering data preparation and model training (ISBN 9787111609797).

[↑ Back to top](#awesome-golangai)

## Contributing

To suggest a resource, add one entry to the most relevant section of this README. See [Contributing](CONTRIBUTING.md) for selection criteria, an example, and what to check before opening a pull request.

## License

[MIT License](LICENSE)
