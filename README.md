# Graphiti (MemFlowAI Fork)

> [!NOTE]
> **Academic Acknowledgement**: This project is a modified version of the original [Graphiti](https://github.com/getzep/graphiti) framework developed by Zep Software, Inc. We acknowledge and credit the original authors for their foundational work in building temporally-aware knowledge graphs for AI agents. This fork incorporates specific enhancements for the MemFlowAI ecosystem.
>
> **Project Context**: This repository serves as the **Final Project for the CORE (Cognitive Reasoning) course**.

Graphiti is a framework for building and querying temporally-aware knowledge graphs, tailored for AI agents. It continuously integrates user interactions into a coherent, queryable graph, supporting incremental updates and efficient retrieval.

## Installation & Deployment

This project requires **Python 3.12+**.

### 1. Environment Setup

We recommend using a virtual environment (conda or venv).

```bash
# Example using conda
conda create -n graphiti python=3.12
conda activate graphiti
```

### 2. Install Dependencies

Install the package in editable mode:

```bash
pip install -e .
```

### 3. Database Setup

You need a graph database backend. The recommended default is **Neo4j**. We have provided a `docker-compose.yml` file for easy deployment.

**Important**: Before starting, you **must** create a local `db` directory. This serves as the mount point for Docker volumes config, preventing data loss when containers are restarted.

```bash
# 1. Create local database directory to share data with container
mkdir -p db

# 2. Start the database service
docker compose up -d
```

The database service will be available at:
- **Bolt Port (for code)**: `neo4j://localhost:7999`
- **Browser UI**: http://localhost:7888
- **Auth**: `neo4j` / `12345678`

#### Optional: Visualization with Neo4j Desktop

If you prefer using a desktop client for visualization:
1. Download and install [Neo4j Desktop](https://neo4j.com/download/).
2. In your project view, click **Add > Remote connection**.
3. Enter the connection URL: `neo4j://localhost:7999` (replace `localhost` with your server IP if remote).
4. Enter authentication details (`neo4j` / `12345678`) to connect.

### 4. Configuration

Make sure your environment variables are set up correctly for the LLM provider and Database connection. You can use a `.env` file.

Example `.env` (matching the Docker setup above):
```bash
# LLM Configuration
OPENAI_API_KEY=your_key_here
DEFAULT_MODEL="gemini-2.0-flash-lite"

# Neo4j Connection
NEO4J_URI=neo4j://<database_ip>:7999
NEO4J_USER=neo4j
NEO4J_PASSWORD=12345678
```
