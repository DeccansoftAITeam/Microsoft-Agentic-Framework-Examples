# Module 1 — LLM Foundations & Agent Concepts
## Microsoft Agentic Framework Course

**Source:** [Microsoft Learn — Agent Framework](https://learn.microsoft.com/agent-framework/overview/)  
**Prerequisites:** Basic Python and C# familiarity · No prior AI/agent experience required

---

## Learning Objectives

By the end of this module, you will be able to:

1. Explain how a Large Language Model works — tokens, context windows, inference, and temperature
2. Describe the limitations of a raw LLM call and why an "agent" abstraction is needed
3. Explain what Microsoft Agent Framework is and how it relates to Semantic Kernel and AutoGen
4. Identify the key components of an agent: `Agent`, `ChatClient`, `AgentSession`, `Tool`, `Middleware`, `Workflow`
5. Set up a Python and C# development environment connected to Azure OpenAI
6. Build and run your first working agent in both Python and C#

---

## Section 1.1 — How LLMs Work

> **Why this matters:** Before building agents, you need to understand what is happening "under the hood" — tokens, context windows, and how the model generates responses. This foundation shapes every decision you make when designing agents.

### 1.1.1 What is a Large Language Model?

A **Large Language Model (LLM)** is a neural network trained on massive amounts of text data to predict the next token in a sequence. Through this single training objective — *given all previous tokens, what comes next?* — the model learns language structure and world knowledge.

At its core, an LLM is just two things:

1. **Model weights** — billions of numerical parameters learned during training, encoding the model's knowledge
2. **Architecture code** — the neural network structure (typically a Transformer) that runs the weights to produce output

LLMs power products like ChatGPT, GitHub Copilot, and Microsoft Copilot. As a developer, you interact with an LLM through an API — you send messages in, you get a response back.

---

### 1.1.2 Tokens — The Building Block of Everything

LLMs do not process raw text character by character. They work with **tokens** — sub-word units from a fixed vocabulary. A token might be a full word, part of a word, or punctuation.

**Example tokenization:**

```
Input text:  "Tokenization is fascinating!"
Tokens:      ["Token", "ization", " is", " fascinating", "!"]
Token IDs:   [4421,    2860,      382,   33733,           0]
```

> Notice the spaces before some tokens — tokenization is not always word-aligned.

The model operates entirely on token IDs — not on text. When it produces output, it generates token IDs that are decoded back to text.

**Why tokens matter for you as a developer:**

| What is measured in tokens | Impact |
|---|---|
| **Pricing** | You pay per input token + per output token |
| **Context window** | Maximum tokens the model can handle in one call |
| **Prompt length** | Longer prompts consume more tokens, leave less room for the response |

**Rule of thumb:** 1 token ≈ ¾ of a word in English.

> **Try it:** Use the [OpenAI tokenizer](https://platform.openai.com/tokenizer) to see how your prompts are tokenized before sending them to the model.

---

### 1.1.3 How the Model Generates a Response (Inference)

When you send a request, the model generates its response **one token at a time** — a process called **autoregressive generation**:

```
Step 1: Your full prompt is converted to tokens and fed into the model
Step 2: Model produces a probability distribution → selects the next token
Step 3: New token is appended to the sequence
Step 4: Full updated sequence is fed back into the model
Step 5: Repeat until stop token or length limit
```

This means the model reads the **entire sequence** for every token it generates. This is why there is a hard **context window limit** — everything must fit: your system instructions, conversation history, injected context, and the model's growing response.

**Context window visualized:**

```
Context window (e.g., 128,000 tokens)
┌──────────────────────────────────────────────────────────────┐
│  System         │  Conversation  │  User   │ ← Response →   │
│  Instructions   │  History       │  Input  │                 │
│         ←  input tokens  →               │  output tokens   │
└──────────────────────────────────────────────────────────────┘
```

Modern models offer windows from 4K to over 1M tokens — but it is always finite. This is your **working memory budget**.

> **Important:** Because generation is one token at a time, longer responses take proportionally longer. This is why **streaming** — sending tokens to the client as they are generated — is the standard pattern in agent applications. You will use streaming in Lab 1.

---

### 1.1.4 How LLMs Are Accessed: APIs

All LLM providers expose their models through an HTTP API. Regardless of the API style, they share the same fundamental **message format** with three roles:

| Role | Purpose | Example |
|---|---|---|
| **System** | Sets the model's behavior, persona, and constraints (applied to every call) | `"You are a helpful assistant that answers questions about weather."` |
| **User** | The human's input or question | `"What's the weather like in Seattle?"` |
| **Assistant** | The model's previous responses (included for multi-turn context) | `"Seattle is currently partly cloudy, 15°C."` |

A typical request (simplified):

```
Messages:
  [system]     "You are a helpful assistant that answers concisely."
  [user]       "What is the capital of France?"

Response:
  [assistant]  "The capital of France is Paris."
```

The model processes all messages in the context window and generates the next assistant response. Each API call is **stateless** — the model has no memory of previous calls unless you include the conversation history in the messages. This is one of the core problems the `AgentSession` (Module 3) solves.

#### Two API styles in the industry

Over time, LLM providers have settled on two distinct API styles. **Microsoft Agent Framework supports both:**

| API style | Characteristics | MAF client (Python) | Best for |
|---|---|---|---|
| **Chat Completions API** | Stateless request/response. You manage the full message list. Widest model compatibility. | `OpenAIChatCompletionClient` | Simple agents, broad model support, existing integrations |
| **Responses API** | Newer standard. Optionally stateful (server manages history). Richer tool support. **Recommended for new agent work.** | `OpenAIChatClient` | Full-featured agents — code interpreter, file search, web search, hosted MCP |

> **Which one should you use?** The official MAF docs recommend the **Responses API** (`OpenAIChatClient`) for new projects — it gives you the full hosted-tool surface (Code Interpreter, File Search, Web Search, Hosted MCP). Use Chat Completions when you need maximum model compatibility or are migrating an existing integration.

#### What about Anthropic's API?

Anthropic (makers of Claude) uses a different endpoint — `/messages` — with slightly different request/response schema. Similarly, Google, Mistral, and other providers each have their own API styles.

**This is exactly the problem MAF solves.** You never call any of these APIs directly. Instead, you create a provider-specific **chat client** once, pass it to `Agent(client=...)`, and the rest of your agent code is identical regardless of whether the underlying model is GPT-4o, Claude, or any other supported provider.

```
Your agent code (identical for all providers)
       │
       ▼
  Agent Framework
       │
  ┌────┴──────────────────────────────────┐
  │  OpenAIChatClient   FoundryChatClient  │
  │  AnthropicClient    OllamaClient  ...  │
  └────────────────────────────────────────┘
       │
  Provider APIs
  (Responses API / Chat Completions / /messages / etc.)
```

---

### 1.1.5 Temperature and Determinism

**Temperature** controls the randomness of the model's output by adjusting how it samples from its probability distribution:

| Temperature | Behaviour | Best for |
|---|---|---|
| `0` | Most deterministic — picks the highest-probability token each time | Structured data extraction, consistent agent responses |
| `0.1–0.3` | Slightly creative, still focused | Q&A, summarization, tool-calling agents |
| `0.7–1.0` | Creative and varied | Writing, brainstorming, creative tasks |

> **Important:** Even at `temperature=0`, LLMs are not fully deterministic. Small variations can occur due to floating-point arithmetic and infrastructure differences. Do not design systems that depend on identical output for identical input.

---

### 1.1.6 What LLMs Excel At

LLMs are outstanding at tasks that involve **language understanding and generation**:

- **Reasoning and analysis** — breaking down problems, comparing options, explaining concepts
- **Content generation** — writing articles, emails, reports, and code
- **Summarization** — distilling long documents into concise key points
- **Translation** — converting between natural languages or between formats (JSON ↔ prose)
- **Code generation** — writing, explaining, and debugging code across many languages
- **Classification and extraction** — categorizing text, extracting structured data from unstructured input
- **Structured output** — generating responses in precise formats like JSON, essential for tool calling

---

### 1.1.7 What LLMs Struggle With

Understanding limitations is critical for building reliable agents:

| Limitation | What it means for your application |
|---|---|
| **No real-time knowledge** | Training data has a cutoff date. The model doesn't know recent events. |
| **Hallucinations** | LLMs generate confident but sometimes factually incorrect responses. |
| **No persistent memory** | Each API call is stateless — the model doesn't remember previous calls. |
| **Limited math and logic** | LLMs can make errors in precise calculations and formal logic. |
| **Non-deterministic** | The same prompt can produce different responses across calls. |
| **No ability to act** | LLMs generate text — they can't send emails, query databases, or call APIs. |

> **The key insight:** Many of these limitations are exactly what agents are designed to address. **Tools** give agents the ability to act and retrieve real-time data. **Sessions** provide persistent memory. **Middleware** adds reliability. You will build each of these capabilities across Modules 2–4.

---

### 1.1.8 How LLMs "Use" Tools (Conceptual Foundation for Module 2)

Before jumping to agents, it helps to understand how tool calling actually works — because it is simpler than it sounds.

LLMs can only generate tokens. They cannot browse the web or call an API on their own. So how do they "use" tools?

**Answer: Tool calling is just token generation with a special format.**

During training, models are fine-tuned on examples that include tool interactions. They learn a structured format — when the model determines a tool is needed, instead of generating a natural language response, it generates structured tokens that represent a tool call:

```json
{
  "tool": "get_weather",
  "arguments": { "location": "Seattle" }
}
```

To the model, this is not fundamentally different from generating any other text. But because it was trained on thousands of examples, it learns *when* a tool is helpful, *which* tool to use, and *what arguments* to provide.

**The key safety boundary:**

```
LLM generates: { "tool": "delete_file", "arguments": { "path": "..." } }
           ↓
Your code (or Agent Framework) parses this and decides whether to execute it
           ↓
Result is fed back to the model as the next message
```

> **The LLM never executes anything.** It only generates the request. Your application code — or an agent framework like MAF — is responsible for parsing the tool call, executing the function, and feeding the result back. This is a key safety boundary you will use when building tool approval workflows in Module 2.

**Why tool descriptions matter:**
- Tool definitions are included in the prompt and consume tokens from your context window
- More tools = fewer tokens available for conversation history and the model's response
- Poor descriptions = the model calls the wrong tool or uses wrong arguments
- Always write clear, precise descriptions — the model reads them, not you

---

## Section 1.2 — From Chatbot to Agent

### 1.2.1 The Problem with Raw LLM Calls

A raw LLM API call works perfectly for a single question. But the moment you try to build a real application, you hit a wall:

```
request:
  messages:
    [system]   "You are a helpful assistant."
    [user]     "What's the capital of France?"

response:
  [assistant] "The capital of France is Paris."
```

Now imagine a multi-turn conversation, or needing real-time data, or wanting to take an action. You quickly discover:

| Problem | What you have to build yourself |
|---|---|
| **No memory** | Manually append every message to the context on every call |
| **No tools** | Write all tool-dispatch orchestration code from scratch |
| **No identity** | Re-send system instructions on every single call |
| **No guardrails** | Write custom logic to intercept and validate every response |
| **No encapsulation** | Every call site needs to know about all available tools |
| **Tightly coupled** | Your code is written against one specific provider's API — switching models means rewriting |

Each of these is solvable individually, but solving all of them for every application is significant engineering work. That is exactly what the **agent abstraction** provides.

---

### 1.2.2 What an Agent Adds

An **agent** wraps a raw LLM call with the structure needed for real applications:

```
┌──────────────────────────────────────────────────┐
│  Agent                                           │
│                                                  │
│  ┌──────────────┐  ┌────────┐  ┌─────────────┐   │
│  │ Instructions │  │ Tools  │  │   Session   │   │
│  └──────────────┘  └────────┘  └─────────────┘   │
│                                                  │
│  ┌──────────────────────────────────────────┐    │
│  │          Middleware Pipeline             │    │
│  └──────────────────────────────────────────┘    │
│                                                  │
│  ┌──────────────────────────────────────────┐    │
│  │       LLM Provider (swappable)           │    │
│  └──────────────────────────────────────────┘    │
└──────────────────────────────────────────────────┘
```

| Component | What it does | Taught in |
|---|---|---|
| **Instructions** | Define the agent's persona, constraints, and output format. Set once, applied to every call. | Module 1 (this module) |
| **Tools** | Give the agent the ability to act — call APIs, query databases, run code. MAF handles the tool-call loop automatically. | Module 2 |
| **Session** | Maintain conversation history so the agent remembers what happened before. | Module 3 |
| **Middleware** | Intercept requests and responses for logging, guardrails, caching, or overrides. | Module 4 |
| **LLM Provider** | Abstract the LLM backend. Swap providers without changing agent code. | Module 1 (setup) |
| **Workflows** | Graph-based orchestration for multi-step, multi-agent tasks. | Module 5 |

---

### 1.2.3 Microsoft Agent Framework — What It Is and Where It Comes From

**Microsoft Agent Framework (MAF)** is an open-source SDK for building production-grade AI agents and multi-agent workflows in Python and C#/.NET.

**Lineage — why it exists:**

```
Semantic Kernel          AutoGen
(enterprise features:    (simple multi-agent
 sessions, type safety,   abstractions, group
 filters, telemetry)      chat, event-driven)
        \                     /
         \                   /
          ↓                 ↓
     Microsoft Agent Framework
     (the next generation of both)
```

MAF was created by the **same teams** that built Semantic Kernel and AutoGen at Microsoft. It combines:

- AutoGen's **simple agent abstractions** for single and multi-agent patterns
- Semantic Kernel's **enterprise-grade features** — session-based state management, type safety, filters, telemetry, extensive model support
- **Graph-based workflows** — giving developers explicit control over multi-agent execution paths
- A **robust state management system** for long-running and human-in-the-loop scenarios

> **If you have used Semantic Kernel or AutoGen before:** MAF is the direct successor. Migration guides are available at `https://learn.microsoft.com/agent-framework/migration-guide/from-semantic-kernel` and `https://learn.microsoft.com/agent-framework/migration-guide/from-autogen`.

---

### 1.2.4 Two Primary Capabilities

MAF provides two primary categories of capability:

| Capability | Description |
|---|---|
| **Agents** | Individual agents that use LLMs to process inputs, call tools and MCP servers, and generate responses. Supports Azure OpenAI, OpenAI, Microsoft Foundry, Anthropic, Ollama, and more. |
| **Workflows** | Graph-based workflows that connect agents and functions for multi-step tasks with type-safe routing, checkpointing, and human-in-the-loop support. |

---

### 1.2.5 When to Use an Agent vs a Workflow

A common question when starting out is: when should I use an agent, and when should I use a workflow?

| Use an **Agent** when… | Use a **Workflow** when… |
|---|---|
| The task is open-ended or conversational | The process has well-defined steps |
| You need autonomous tool use and planning | You need explicit control over execution order |
| A single LLM call (possibly with tools) suffices | Multiple agents or functions must coordinate |

> **Rule of thumb from the MAF docs:** *"If you can write a function to handle the task, do that instead of using an AI agent."* Agents are powerful but add complexity — use them where the LLM's reasoning actually helps.

You will build your first agent in this module. Workflows are covered in Module 5.

---

## Section 1.3 — Environment Setup

You need two things before writing any agent code:
1. A **Python or C#/.NET environment** with MAF installed
2. An **Azure OpenAI** (or Microsoft Foundry) resource to connect to

---

### 1.3.1 Python Environment Setup

**Step 1 — Install Python 3.11 or later**

Check your version:
```
python --version
```
If below 3.11, download from https://www.python.org/downloads/

**Step 2 — Create a virtual environment**

```
# Create the virtual environment
python -m venv .venv

# Activate it (Windows)
.venv\Scripts\activate

# Activate it (macOS/Linux)
source .venv/bin/activate
```

**Step 3 — Install Microsoft Agent Framework**

The core package plus the Foundry provider and Azure identity:

```
pip install agent-framework
pip install agent-framework-foundry
pip install azure-identity
pip install python-dotenv
```

> **Provider packages are optional add-ons.** `agent-framework` is the core. `agent-framework-foundry` adds `FoundryChatClient` — the recommended client for Azure AI Foundry project endpoints. `azure-identity` provides `DefaultAzureCredential`, which picks up authentication from Azure CLI (`az login`), Managed Identity, Visual Studio Code, and other sources automatically.

**Step 4 — Create your `.env` file**

Create a file named `.env` in your project root (never commit this to source control):

```
# Azure AI Foundry credentials (Entra identity — no API key needed)
FOUNDRY_PROJECT_ENDPOINT=https://your-project.services.ai.azure.com/api/projects/your-project-id
FOUNDRY_MODEL=gpt-4o
```

> **Important:** MAF does NOT automatically load `.env` files. You must call `load_dotenv()` at the start of your script, or set environment variables directly in your shell. Before running scripts, authenticate once with `az login`.

**Step 5 — Verify your connection**

Run `az login` once if you have not already, then create `test_connection.py`:

```python
import asyncio, os
from dotenv import load_dotenv
from agent_framework import Agent
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential

load_dotenv()

async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )
    agent = Agent(client=client, name="TestAgent", instructions="You are a helpful assistant.")
    result = await agent.run("Say hello in one sentence.")
    print(result)

asyncio.run(main())
```

Run it:
```
python test_connection.py
```

Expected output: `Hello! How can I assist you today?` (or similar)

> **`DefaultAzureCredential` credential chain:** It tries Azure CLI → Managed Identity → VS Code → Visual Studio → environment variables in order, and uses the first that succeeds. Running `az login` before the script satisfies the Azure CLI check.

---

### 1.3.2 Azure AI Foundry Setup

The current recommended way to provision models for MAF is through **Azure AI Foundry** — the unified Azure platform for AI development (previously called Azure AI Studio). Foundry gives you a project endpoint, model deployments, and access to the full MAF toolset in one place.

> **For instructor-led labs:** Your instructor will provide the `FOUNDRY_PROJECT_ENDPOINT` and model deployment name. Copy these directly into your `.env` file and skip to Step 5 in Section 1.3.1.

**Step 1 — Log in to the Foundry portal**

Go to [https://ai.azure.com](https://ai.azure.com) and sign in with your Azure account.

**Step 2 — Create a Foundry project**

1. Click **+ New project** (or **New Foundry** if shown).
2. Choose or create a **Foundry account** (the top-level resource — one per subscription is typical).
3. Give your project a name, e.g., `agents-lab`.
4. Select a region — choose one that supports `gpt-4o` (e.g., East US, Sweden Central).
5. Click **Create**.

**Step 3 — Deploy a model**

1. Inside your project, go to **Models + Endpoints** → **Deploy model**.
2. Select **gpt-4o** (or `gpt-4o-mini` for lower cost during labs).
3. Set a deployment name — note it down (e.g., `gpt-4o`).
4. Leave token capacity at the default and click **Deploy**.

**Step 4 — Copy the Foundry project endpoint**

1. In the Foundry portal, go to your project's home page.
2. Look for the **Project details** panel (top of the overview page). You will see a **Project endpoint** field that looks like:  
   `https://your-project.services.ai.azure.com/api/projects/your-project-id`
3. Copy this full endpoint and paste it into your `.env` as `FOUNDRY_PROJECT_ENDPOINT`.
4. Add the deployment name you set in Step 3:

```
FOUNDRY_PROJECT_ENDPOINT=https://your-project.services.ai.azure.com/api/projects/your-project-id
FOUNDRY_MODEL=gpt-4o
```

> **For instructor-led labs:** Your instructor provides the `FOUNDRY_PROJECT_ENDPOINT` and model name. Paste them directly into `.env`.

> **Why no API key?** `FoundryChatClient` uses Entra identity authentication (`DefaultAzureCredential`) — there is no API key parameter. This is the recommended approach for Azure AI Foundry. Run `az login` once before running your scripts.

---

### 1.3.3 C#/.NET Environment Setup

**Step 1 — Install .NET 8 SDK**

Download from https://dotnet.microsoft.com/download/dotnet/8.0

Check version:
```
dotnet --version
```
Should show `8.x.x`

**Step 2 — Create a Console Project**

```
dotnet new console -n MyFirstAgent
cd MyFirstAgent
```

**Step 3 — Add NuGet Packages**

```
dotnet add package Azure.AI.Projects --prerelease
dotnet add package Azure.Identity
dotnet add package Microsoft.Agents.AI.Foundry --prerelease
```

> **Note:** The `--prerelease` flag is required as MAF is in active development. Pin specific versions in production.

**Step 4 — Set environment variables**

Set these before running (no secrets in files):

```
# Windows (Command Prompt)
set FOUNDRY_PROJECT_ENDPOINT=https://your-project.services.ai.azure.com/api/projects/your-project-id
set FOUNDRY_MODEL=gpt-4o

# Windows (PowerShell)
$env:FOUNDRY_PROJECT_ENDPOINT="https://your-project.services.ai.azure.com/api/projects/your-project-id"
$env:FOUNDRY_MODEL="gpt-4o"
```

**Step 5 — Verify setup**

Run `az login` once, then replace the contents of `Program.cs` with:

```csharp
using System;
using Azure.AI.Projects;
using Azure.Identity;
using Microsoft.Agents.AI;

var endpoint = Environment.GetEnvironmentVariable("FOUNDRY_PROJECT_ENDPOINT")
    ?? throw new InvalidOperationException("Set FOUNDRY_PROJECT_ENDPOINT");
var model = Environment.GetEnvironmentVariable("FOUNDRY_MODEL") ?? "gpt-4o";

AIAgent agent = new AIProjectClient(new Uri(endpoint), new DefaultAzureCredential())
    .AsAIAgent(
        model: model,
        instructions: "You are a helpful assistant.",
        name: "HelloAgent");

Console.WriteLine(await agent.RunAsync("Say hello in one sentence."));
```

Run it:
```
dotnet run
```

Expected output: `Hello! How can I help you today?` (or similar)

---

## Lab 1 — Your First Agent

**Objective:** Build a working conversational agent from scratch in Python, then observe the equivalent in C#. Understand non-streaming vs streaming responses and how system instructions shape agent behaviour.

**Time:** ~90 minutes

**What you need:** A configured `.env` file with working Azure OpenAI credentials (from Section 1.3)

---

### Project: Hello Agent

**Folder structure:**
```
hello-agent/
├── .env                  ← your Azure credentials (never commit)
├── hello_agent.py        ← Python agent (you write this)
└── README.md
```

---

### Part A — Python: Building the Agent Step by Step

Open `hello_agent.py` and follow these steps sequentially.

---

#### Step 1 — Imports and Environment Loading

```python
import asyncio
import os
from dotenv import load_dotenv
from agent_framework import Agent
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential

# MAF does NOT auto-load .env — you must call this
load_dotenv()
```

> **Why `asyncio`?** MAF is built on Python's async model — `agent.run()` is an async operation. All agent code runs inside an `async def main()` function called with `asyncio.run()`.

---

#### Step 2 — Create the Chat Client

The `ChatClient` is the bridge between your agent and the LLM provider. Here we connect to Azure AI Foundry using Entra identity:

```python
async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )
```

> **What is `FoundryChatClient`?** It is the MAF client for Azure AI Foundry project endpoints. `DefaultAzureCredential` handles authentication automatically — it picks up `az login`, Managed Identity, VS Code login, and more. MAF abstracts all provider-specific details — your `Agent` code never changes when you switch providers.

---

#### Step 3 — Create the Agent

```python
    agent = Agent(
        client=client,
        name="HelloAgent",
        instructions="You are a helpful assistant who answers concisely.",
    )
```

The three core elements of an agent at this stage:
- **`client`** — which LLM provider to use
- **`name`** — an identifier for your agent (useful for logging and DevUI later)
- **`instructions`** — the system prompt, applied to every single call

> **Instructions are your most powerful tool at this stage.** They define who the agent "is". A well-written instruction set can produce dramatically different behaviour from the same model.

---

#### Step 4 — Non-Streaming Response

```python
    # Non-streaming: wait for the complete response
    result = await agent.run("What is the capital of France?")
    print(f"Agent: {result}")
```

Run the file:
```
python hello_agent.py
```

Expected output:
```
Agent: The capital of France is Paris.
```

---

#### Step 5 — Streaming Response

Replace the non-streaming call with a streaming version:

```python
    # Streaming: receive and print tokens as they are generated
    print("Agent (streaming): ", end="", flush=True)
    async for chunk in agent.run("Tell me a fun fact about Paris.", stream=True):
        if chunk.text:
            print(chunk.text, end="", flush=True)
    print()  # newline at the end
```

Run again. Observe the output appearing word-by-word instead of all at once.

> **When to use streaming:** Streaming dramatically improves perceived responsiveness in interactive applications — the user starts reading while the model is still generating. Use streaming whenever you have a user-facing interface. Use non-streaming for background processing where you only care about the final result.

---

#### Step 6 — Complete `hello_agent.py`

Your final file should look like this:

```python
import asyncio
import os
from dotenv import load_dotenv
from agent_framework import Agent
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential

load_dotenv()

async def main():
    # Create the client (bridge to Azure AI Foundry via Entra identity)
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )

    # Create the agent with instructions
    agent = Agent(
        client=client,
        name="HelloAgent",
        instructions="You are a helpful assistant who answers concisely.",
    )

    # Non-streaming: complete response at once
    result = await agent.run("What is the capital of France?")
    print(f"Non-streaming: {result}\n")

    # Streaming: tokens arrive as they are generated
    print("Streaming: ", end="", flush=True)
    async for chunk in agent.run("Tell me a fun fact about Paris.", stream=True):
        if chunk.text:
            print(chunk.text, end="", flush=True)
    print()

asyncio.run(main())
```

**`.env` for this lab:**
```
FOUNDRY_PROJECT_ENDPOINT=https://your-project.services.ai.azure.com/api/projects/your-project-id
FOUNDRY_MODEL=gpt-4o
```

---

### Part B — C#/.NET: Parallel Walkthrough

The same agent in C# — observe how the concepts map across languages.

**Create `Program.cs`:**

```csharp
using System;
using Azure.AI.Projects;
using Azure.Identity;
using Microsoft.Agents.AI;

var endpoint = Environment.GetEnvironmentVariable("FOUNDRY_PROJECT_ENDPOINT")
    ?? throw new InvalidOperationException("FOUNDRY_PROJECT_ENDPOINT is not set.");
var model = Environment.GetEnvironmentVariable("FOUNDRY_MODEL") ?? "gpt-4o";

AIAgent agent = new AIProjectClient(new Uri(endpoint), new DefaultAzureCredential())
    .AsAIAgent(
        model: model,
        instructions: "You are a helpful assistant who answers concisely.",
        name: "HelloAgent");

// Non-streaming: complete response
string result = await agent.RunAsync("What is the capital of France?");
Console.WriteLine($"Non-streaming: {result}\n");

// Streaming: tokens arrive as they are generated
Console.Write("Streaming: ");
await foreach (var update in agent.RunStreamingAsync("Tell me a fun fact about Paris."))
{
    Console.Write(update);
}
Console.WriteLine();
```

Run:
```
dotnet run
```

**Key differences vs Python:**
| Python | C# |
|---|---|
| `async def main()` + `asyncio.run()` | Top-level `await` statements (C# 9+ feature) |
| `async for chunk in agent.run(..., stream=True)` | `await foreach (var update in agent.RunStreamingAsync(...))` |
| `FoundryChatClient` + `DefaultAzureCredential` | `AIProjectClient` + `DefaultAzureCredential` + `.AsAIAgent()` |
| `agent-framework-foundry` + `azure-identity` packages | `Azure.AI.Projects` + `Azure.Identity` + `Microsoft.Agents.AI.Foundry` NuGets |
| Credentials via `.env` + `load_dotenv()` | Credentials via environment variables; `az login` required |

---

### Exercises

Complete all four exercises before moving to Module 2.

---

**Exercise 1 — Run the agent (15 min)**

Build the complete `hello_agent.py` from the steps above and run it successfully.

Expected output:
```
Non-streaming: The capital of France is Paris.

Streaming: Did you know that Paris is home to the world's...
```

---

**Exercise 2 — Change the system instructions (20 min)**

Modify the `instructions` parameter and observe how the same question gets a completely different answer.

Try each of these instructions in turn:

```python
# Instruction set A — bullet points only
instructions = "You are a helpful assistant. Always respond using bullet points only. Never use paragraphs."

# Instruction set B — Shakespearean character
instructions = "You are Shakespeare's ghost. Answer all questions as William Shakespeare would, using Early Modern English."

# Instruction set C — strict expert
instructions = "You are a strict geography professor. Answer only geography questions. For all other questions, say: 'That is outside my area of expertise.'"
```

Ask the same question with each:
```python
result = await agent.run("What is the capital of France?")
```

Then ask a non-geography question with Instruction set C:
```python
result = await agent.run("What is 2 + 2?")
```

**Questions to reflect on:**
- How do the instructions change the tone and format of the response?
- What happens when the user asks something the instructions prohibit?
- Who writes the instructions in a real application — the developer? The end user?

---

**Exercise 3 — Temperature experiment (20 min)**

Temperature is not a parameter on the Agent itself in MAF — it is passed via the client configuration. Explore how it affects creativity.

```python
credential = DefaultAzureCredential()

# Create two clients with different temperatures
creative_client = FoundryChatClient(
    project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
    model=os.environ["FOUNDRY_MODEL"],
    credential=credential,
    temperature=1.0,  # high creativity
)

focused_client = FoundryChatClient(
    project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
    model=os.environ["FOUNDRY_MODEL"],
    credential=credential,
    temperature=0.0,  # deterministic
)

creative_agent = Agent(client=creative_client, instructions="You are a creative writer.")
focused_agent = Agent(client=focused_client, instructions="You are a precise assistant.")

prompt = "Write a two-sentence story about a robot."

print("=== Temperature 1.0 (creative) ===")
for i in range(3):
    result = await creative_agent.run(prompt)
    print(f"Run {i+1}: {result}\n")

print("=== Temperature 0.0 (focused) ===")
for i in range(3):
    result = await focused_agent.run(prompt)
    print(f"Run {i+1}: {result}\n")
```

**Questions to reflect on:**
- At temperature 1.0: are the three responses different from each other?
- At temperature 0.0: are the three responses nearly identical?
- For an agent that must give consistent, reliable answers (e.g., a data extractor), which temperature would you choose?

---

**Exercise 4 — Multi-turn conversation preview (15 min)**

> **Note:** Full session management (persistent memory) is covered in Module 3. This exercise gives you a preview of the *problem* — why memory matters.

Run the following two calls independently (no session) and observe the problem:

```python
# Call 1 — tell the agent your name
result1 = await agent.run("My name is Suresh. Please remember it.")
print(f"Call 1: {result1}")

# Call 2 — ask about the name
result2 = await agent.run("What is my name?")
print(f"Call 2: {result2}")
```

**Expected result:** The agent will say something like *"I don't have access to previous conversations..."* — it has completely forgotten Call 1.

**Why this happens:** Every `agent.run()` call is independent and stateless by default. The model only sees the single message you pass in Call 2 — it has no knowledge of Call 1.

**Write down:** What would you need to do manually (without MAF) to make the agent remember your name across calls? (This is the problem `AgentSession` solves in Module 3.)

---

### Lab Deliverable

Your `hello_agent.py` should:
- ✅ Connect to Azure AI Foundry via `FoundryChatClient` + `DefaultAzureCredential`
- ✅ Create an `Agent` with custom instructions
- ✅ Demonstrate non-streaming `agent.run()`
- ✅ Demonstrate streaming `agent.run(..., stream=True)`
- ✅ Show different behaviour when instructions are changed (Exercise 2)

Show your instructor a successful run of the final script. The output should demonstrate both non-streaming and streaming responses.

---

## Knowledge Check

Answer these questions before moving to Module 2:

**1.** What is a "token" in the context of LLMs, and why does it matter for cost and context limits?

**2.** You are building an agent that extracts structured data from legal contracts. Should you use `temperature=0` or `temperature=0.9`? Why?

**3.** Fill in the blank: "When an LLM 'calls a tool', it is actually __________ a structured sequence of tokens. Your application code is responsible for __________ the tool and feeding the result back."

**4.** A raw LLM API call is stateless. What does this mean, and which MAF component solves it?

**5.** Microsoft Agent Framework is described as the "next generation" of two earlier Microsoft frameworks. Name them and describe what each contributed to MAF.

<details>
<summary>Answers (instructor reference)</summary>

1. A token is a sub-word unit (roughly ¾ of an English word). It matters because pricing is per-token, context windows are measured in tokens, and longer prompts use more tokens leaving less room for the response.

2. `temperature=0` — data extraction requires consistent, deterministic output. High temperature would introduce randomness and cause inconsistent field extraction.

3. "...generating..." / "executing..."

4. Stateless means every API call starts fresh — the model has no knowledge of previous calls unless you manually include the conversation history in the messages. `AgentSession` (Module 3) solves this by maintaining a conversation buffer.

5. **Semantic Kernel** contributed enterprise features: session-based state management, type safety, filters, telemetry, extensive model support. **AutoGen** contributed simple agent abstractions for single and multi-agent patterns, group chat, and event-driven runtime.

</details>

---

## Summary

In this module you covered:

| Topic | Key Takeaway |
|---|---|
| LLMs and tokens | Everything is tokens. Pricing, context limits, and response time are all token-based. |
| API styles | Chat Completions (stateless, broad support) vs Responses API (recommended, full hosted-tool support). MAF abstracts both — and Anthropic `/messages`, Ollama, etc. — behind the same `Agent` interface. |
| Temperature | Lower = deterministic (agents). Higher = creative (writing). Never fully deterministic. |
| LLM limitations | No real-time data, no memory, no ability to act, hallucinations. Agents are designed to address these. |
| Tool calling | The LLM generates structured tokens representing a tool call. Your code executes it. |
| The agent abstraction | Wraps a raw LLM with instructions, tools, session, middleware, and a swappable provider. |
| MAF lineage | Successor to Semantic Kernel + AutoGen, created by the same teams at Microsoft. |
| Environment setup | Azure AI Foundry → copy Foundry project endpoint. `pip install agent-framework agent-framework-foundry azure-identity`. Run `az login` once. |
| Your first agent | `FoundryChatClient(project_endpoint, DefaultAzureCredential())` → `Agent` → `agent.run()` (non-streaming or streaming) |

---

## What's Next

**Module 2 — Function Tools & Built-in Tools**

You have an agent that can answer questions from its training data. But what if the question requires:
- Looking up a real-time stock price?
- Reading a file on your server?
- Searching the web for today's news?

In Module 2, you will give your agent tools — functions it can call to access real-world data and take actions. You will also learn about built-in tools (Code Interpreter, File Search, Web Search) and how to connect MCP servers.

---

## Reference Links

| Resource | URL |
|---|---|
| MAF Overview | https://learn.microsoft.com/agent-framework/overview/ |
| LLM Fundamentals (full) | https://learn.microsoft.com/agent-framework/journey/llm-fundamentals |
| From LLMs to Agents (full) | https://learn.microsoft.com/agent-framework/journey/from-llms-to-agents |
| Your First Agent (official sample) | https://learn.microsoft.com/agent-framework/get-started/your-first-agent |
| OpenAI Provider setup | https://learn.microsoft.com/agent-framework/agents/providers/openai |
| GitHub sample code | https://github.com/microsoft/agent-framework/blob/main/python/samples/01-get-started/01_hello_agent.py |
| OpenAI Tokenizer tool | https://platform.openai.com/tokenizer |
| Andrej Karpathy LLM Deep Dive (video) | https://www.youtube.com/watch?v=7xTGNNLPyMI |
