# Module 2 — Function Tools & Built-in Tools

**Course:** Microsoft Agentic Framework  
**Prerequisites:** Module 1 — LLM Foundations & Agent Concepts  
**Source of Truth:** [Microsoft Learn — Microsoft Agent Framework](https://learn.microsoft.com/agent-framework/)

---

## Learning Objectives

By the end of this module, you will be able to:

1. Explain the tool-calling loop and how an LLM decides to invoke a tool
2. Define custom function tools in Python using the `@tool` decorator and type annotations
3. Define function tools in C# using `Description` attributes and `AIFunctionFactory`
4. Implement human-in-the-loop tool approval for sensitive operations
5. Attach provider-hosted tools (Code Interpreter, Web Search, File Search) to an agent
6. Connect an agent to a hosted MCP server using `FoundryChatClient`
7. Write effective tool descriptions that guide the model's tool selection

---

## Section 2.1 — What Are Tools?

### The gap tools fill

In Module 1 you built an agent that could hold a conversation. But that agent only knows what was in its training data — it cannot look up today's stock price, query your database, or send an email. It answers from pattern-matched knowledge, not from live reality.

**Tools bridge this gap.** A tool is a function your agent can call to interact with the outside world. Adding tools is the single most impactful step toward making an agent genuinely useful.

> "Without tools, an agent is a conversationalist. With tools, it becomes an operator."  
> — Microsoft Agent Framework docs

### What happens under the hood

In Module 1 (Section 1.1) you learned that an LLM generates tokens — including a special **structured format** that represents a tool call. The model is trained to emit this format when it determines a tool should be used. But the model itself **never executes anything.** It is the Agent Framework that:

1. Detects the tool call in the model's response
2. Runs the actual function
3. Returns the result back to the model
4. Lets the model incorporate the result and continue

This round-trip loop repeats until the model produces a final answer.

### The tool-calling loop (visualised)

```
User: "What is the weather in Seattle?"
          │
          ▼
  Agent sends messages + tool definitions to LLM
          │
          ▼
    ┌─────────────────┐
    │  LLM responds   │
    └──┬──────────┬───┘
       │          │
 Tool call?      No ──────────────────────────────────┐
       │                                              │
       ▼                                              ▼
 Agent Framework executes tool             Final answer returned
 get_weather("Seattle")                    to user
       │
       ▼
 Tool result sent back to LLM
       │
       └──── (loop back to "LLM responds")
```

**Key points:**

- You do **not** write this loop — Agent Framework manages it automatically.
- The model may call **multiple tools in a single turn** (sequentially or in parallel).
- The model selects tools based on their **names and descriptions** — good descriptions are critical.

### Tool description quality matters

The model reads every tool description at inference time. It uses names and descriptions to decide *which* tool to call and *how* to fill in the arguments. A vague description causes the model to misuse tools or skip them entirely.

| Bad description | Good description |
|---|---|
| `"Does stuff with data"` | `"Queries the product inventory database and returns stock count and price for a given SKU."` |
| `"Gets info"` | `"Fetches real-time weather conditions (temperature, humidity, wind) for a given city name."` |
| `"Deletes things"` | `"Permanently deletes a customer record by customer ID. This action cannot be undone."` |

### Tool selection considerations

| Consideration | Detail |
|---|---|
| **Latency** | Each tool call adds a round trip — model → framework → tool → model. Multi-step queries compound this. |
| **Token overhead** | Every tool definition (name, description, parameter schema) is included in every prompt. Many tools eat into available context window. |
| **Debugging** | When something goes wrong, the cause may be in model reasoning, argument generation, or tool execution. Register only tools the agent actually needs. |
| **Reliability** | The model may call the wrong tool or pass incorrect arguments. Clear descriptions and tool approval reduce this risk. |

### Types of tools in Agent Framework

| Type | Where it runs | Best for |
|---|---|---|
| **Function tools** | Your process | Custom business logic, internal APIs, calculations |
| **Hosted MCP tools** | Provider infrastructure | Turnkey capabilities (Microsoft Learn search, GitHub, etc.) |
| **Local MCP tools** | Your MCP server | Reusable tools shared across multiple agents |
| **Provider-hosted tools** | Provider infrastructure | Code execution, file search, web search |

---

## Section 2.2 — Defining Function Tools in Python

### The simplest tool: docstring + type annotation

Any plain Python function can become a tool. Pass it directly to the `tools` parameter when creating the agent. The framework extracts the tool's schema automatically from the function name, docstring, and type annotations.

```python
import asyncio
import os
from dotenv import load_dotenv
from agent_framework import Agent
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential

load_dotenv()

def get_weather(location: str) -> str:
    """Get the current weather for a given location."""
    # In a real tool this would call a weather API
    return f"The weather in {location} is cloudy with a high of 15°C."

async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )
    agent = Agent(
        client=client,
        name="WeatherAgent",
        instructions="You are a helpful weather assistant. Use the get_weather tool to answer questions.",
        tools=[get_weather],
    )
    result = await agent.run("What is the weather like in Amsterdam?")
    print(result.text)

asyncio.run(main())
```

What the framework extracts automatically:

| Source | What is used |
|---|---|
| Function name | Tool name exposed to the model |
| Docstring | Tool description |
| Type annotations | Parameter types in JSON Schema |
| Parameter names | Parameter names in JSON Schema |

### Adding richer descriptions with `Annotated` and `Field`

For multi-parameter tools, use `Annotated` with Pydantic `Field` to add per-parameter descriptions. The model reads these to understand what value to fill in.

```python
from typing import Annotated
from pydantic import Field

def get_weather(
    location: Annotated[str, Field(description="The city name to get weather for, e.g. 'Amsterdam'.")],
    unit: Annotated[str, Field(description="Temperature unit: 'celsius' or 'fahrenheit'.")] = "celsius",
) -> str:
    """Get the current weather conditions for a given city."""
    return f"The weather in {location} is 15° {unit}."
```

### Using the `@tool` decorator for explicit control

The `@tool` decorator lets you override the tool's name and description, independent of the function name and docstring. Use this when the function name is not descriptive enough for the model.

```python
from typing import Annotated
from pydantic import Field
from agent_framework import tool

@tool(name="weather_lookup", description="Retrieves current weather conditions for any city worldwide.")
def get_weather(
    location: Annotated[str, Field(description="City name, e.g. 'Seattle' or 'Amsterdam'.")],
) -> str:
    return f"The weather in {location} is cloudy with a high of 15°C."
```

> **Rule of thumb:** Use the docstring approach for simple tools. Use `@tool` when you need the model-facing name or description to differ from the function name/docstring.

### Explicit schema with `@tool`

When you need full control over the JSON Schema exposed to the model, pass a Pydantic model as the `schema` parameter:

```python
from pydantic import BaseModel, Field
from typing import Annotated
from agent_framework import tool

class WeatherInput(BaseModel):
    location: Annotated[str, Field(description="The city to get weather for.")]
    unit: Annotated[str, Field(description="Temperature unit: celsius or fahrenheit.")] = "celsius"

@tool(
    name="get_weather",
    description="Get the current weather for a given location.",
    schema=WeatherInput,
)
def get_weather(location: str, unit: str = "celsius") -> str:
    return f"The weather in {location} is 22 degrees {unit}."
```

### Grouping related tools in a class

When several tools share state (a database connection, a feature flag, an API client), wrap them in a class. Pass bound methods to the agent.

```python
import asyncio, os
from typing import Annotated
from agent_framework import Agent, tool
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

class MathTools:
    def __init__(self, safe_divide: bool = True):
        self.safe_divide = safe_divide

    def divide(
        self,
        a: Annotated[int, "Numerator"],
        b: Annotated[int, "Denominator"],
    ) -> str:
        """Divide two numbers."""
        if b == 0 and self.safe_divide:
            return f"{a} / {b} = ∞"
        return f"{a} / {b} = {a / b}"

    def add(
        self,
        x: Annotated[int, "First number"],
        y: Annotated[int, "Second number"],
    ) -> str:
        """Add two numbers."""
        return f"{x} + {y} = {x + y}"

async def main():
    math = MathTools(safe_divide=True)
    # Apply @tool decorator to a bound method
    add_tool = tool(description="Add two integers together.")(math.add)

    agent = Agent(
        client=FoundryChatClient(
            project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
            model=os.environ["FOUNDRY_MODEL"],
            credential=DefaultAzureCredential(),
        ),
        name="MathAgent",
        instructions="Use the provided math tools to answer calculations.",
        tools=[add_tool, math.divide],
    )
    result = await agent.run("Divide 10 by 0, then add 5 and 3.")
    print(result.text)

asyncio.run(main())
```

### Passing runtime context to a tool

Use `FunctionInvocationContext` to inject runtime-only values (like a logged-in user's ID) that the model should not supply. This parameter is hidden from the tool schema.

```python
import asyncio, os
from typing import Annotated
from pydantic import Field
from agent_framework import Agent, FunctionInvocationContext, tool
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

@tool(approval_mode="never_require")
def get_personalized_weather(
    location: Annotated[str, Field(description="The city to get weather for.")],
    ctx: FunctionInvocationContext,   # injected at runtime, invisible to the model
) -> str:
    """Get weather for a given location, personalized to the current user."""
    user_id = ctx.kwargs.get("user_id", "anonymous")
    print(f"[log] Weather lookup for user: {user_id}")
    return f"The weather in {location} is cloudy with a high of 15°C."

async def main():
    agent = Agent(
        client=FoundryChatClient(
            project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
            model=os.environ["FOUNDRY_MODEL"],
            credential=DefaultAzureCredential(),
        ),
        name="PersonalWeatherAgent",
        instructions="Use the get_personalized_weather tool to answer weather questions.",
        tools=[get_personalized_weather],
    )
    # Pass runtime context — not visible to or generated by the model
    result = await agent.run(
        "What's the weather in Seattle?",
        function_invocation_kwargs={"user_id": "user_42"},
    )
    print(result.text)

asyncio.run(main())
```

### Declaration-only tools

If a tool must be executed outside the framework (for example, client-side in a browser UI), declare it without an implementation. The model can still reason about and invoke it; your application supplies the result manually.

```python
from agent_framework import FunctionTool

get_user_location = FunctionTool(
    name="get_user_location",
    func=None,   # no server-side implementation
    description="Get the user's current city. Only the client application can resolve this.",
    input_model={
        "type": "object",
        "properties": {
            "reason": {"type": "string", "description": "Why the location is needed"},
        },
    },
)
```

---

## Section 2.3 — Tool Approval (Human-in-the-Loop)

### Why approval matters

Some tool calls are consequential — deleting a record, sending an email, booking a flight, reading confidential files. You should not let the agent execute these autonomously. **Tool approval** lets you pause execution and ask a human before the tool runs.

This pattern is called **human-in-the-loop (HITL)**:

```
Agent decides to call a tool
          │
          ▼
  Tool requires approval?
     │            │
    YES           NO
     │            │
     ▼            ▼
Pause + return  Execute tool
approval request  immediately
to caller
     │
     ▼
Human approves (True) or rejects (False)
     │
     ▼
Pass decision back to agent
     │
     ▼
Agent continues (or informs user of rejection)
```

### Python: marking a tool as requiring approval

Use `approval_mode="always_require"` in the `@tool` decorator:

```python
from typing import Annotated
from agent_framework import tool

@tool                                     # auto-approve (default)
def get_weather(location: Annotated[str, "City name"]) -> str:
    """Get weather for a location."""
    return f"It is cloudy in {location}."

@tool(approval_mode="always_require")     # pause and ask user
def delete_customer_record(customer_id: Annotated[str, "Customer ID to delete"]) -> str:
    """Permanently delete a customer record. This cannot be undone."""
    # In production: call the database
    return f"Customer {customer_id} deleted."
```

### Python: checking for approval requests and responding

After calling `agent.run()`, check `result.user_input_requests`. If any exist, display them to the user and send back a response.

```python
import asyncio, os
from typing import Any
from agent_framework import Agent, Message, tool
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

@tool(approval_mode="always_require")
def delete_customer_record(customer_id: str) -> str:
    """Permanently delete a customer record."""
    return f"Customer {customer_id} has been deleted."

async def run_with_approvals(query: str, agent: Agent) -> str:
    """Keep running until no more approval requests remain."""
    current_input: str | list[Any] = query

    while True:
        result = await agent.run(current_input)

        if not result.user_input_requests:
            return result.text   # done — no more approvals needed

        # Build context: original query + all approval requests + responses
        new_inputs: list[Any] = [query]
        for request in result.user_input_requests:
            print(f"\nApproval needed: {request.function_call.name}")
            print(f"Arguments: {request.function_call.arguments}")
            user_input = input("Approve? (y/n): ")
            approved = user_input.strip().lower() == "y"

            new_inputs.append(Message("assistant", [request]))
            new_inputs.append(
                Message("user", [request.create_response(approved)])
            )

        current_input = new_inputs

async def main():
    agent = Agent(
        client=FoundryChatClient(
            project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
            model=os.environ["FOUNDRY_MODEL"],
            credential=DefaultAzureCredential(),
        ),
        name="CustomerAgent",
        instructions="Help manage customer records. Always ask for approval before deletions.",
        tools=[delete_customer_record],
    )
    final_answer = await run_with_approvals(
        "Delete the customer record for ID C-4829.", agent
    )
    print(f"\nAgent: {final_answer}")

asyncio.run(main())
```

**Run this with:**
```
cd lab2-research-assistant
python approval_demo.py
```

### Python: approval with streaming

When streaming, collect `user_input_requests` from chunks and handle them after the stream completes:

```python
async def run_with_approvals_streaming(query: str, agent: Agent) -> None:
    current_input: str | list[Any] = query
    has_pending = True

    while has_pending:
        has_pending = False
        collected_requests: list[Any] = []

        async for chunk in agent.run(current_input, stream=True):
            if chunk.text:
                print(chunk.text, end="", flush=True)
            if chunk.user_input_requests:
                collected_requests.extend(chunk.user_input_requests)

        if collected_requests:
            has_pending = True
            new_inputs: list[Any] = [query]
            for request in collected_requests:
                print(f"\nApproval: {request.function_call.name} — approve? (y/n): ", end="")
                approved = input().strip().lower() == "y"
                new_inputs.append(Message("assistant", [request]))
                new_inputs.append(Message("user", [request.create_response(approved)]))
            current_input = new_inputs
```

### `approval_mode` values

| Value | Behaviour |
|---|---|
| `"never_require"` | Tool always executes immediately (default for most tools) |
| `"always_require"` | Always pause and ask for approval before executing |

> **When to use `"always_require"`:** destructive operations (delete, send, book), operations with financial cost, operations that access sensitive data.

---

## Section 2.4 — Provider-Hosted Built-in Tools

Provider-hosted tools run **on the provider's infrastructure**, not in your process. You attach them to an agent with one line; no server-side code required.

> **Provider support:** `FoundryChatClient` supports Code Interpreter, Web Search, File Search, and Hosted MCP. These are all available with the Foundry project endpoint used in these labs. See the [Provider Support Matrix](https://learn.microsoft.com/agent-framework/agents/tools/#provider-support-matrix).

### 2.4.1 — Web Search

Gives the agent access to real-time internet search. Answers questions beyond the model's training cutoff.

```python
import asyncio, os
from agent_framework import Agent
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )

    # Create the web search tool (provider manages the search infrastructure)
    web_search_tool = client.get_web_search_tool(
        user_location={"city": "Hyderabad", "region": "IN"},
    )

    agent = Agent(
        client=client,
        name="NewsAgent",
        instructions="You are a helpful assistant. Search the web to answer questions about current events.",
        tools=[web_search_tool],
    )

    result = await agent.run("What are the top technology news stories today?")
    print(result.text)

asyncio.run(main())
```

**Run with:**
```
python web_search_demo.py
```

### 2.4.2 — Code Interpreter

The agent writes Python code and executes it in a sandboxed environment. Useful for:

- Precise arithmetic (the LLM computes, not guesses)
- Data analysis and transformation
- File processing

> **From Module 1 context:** LLMs approximate calculations based on training patterns. Code Interpreter solves this by actually running the code. The answer is computed, not predicted.

```python
import asyncio, os
from agent_framework import Agent, Content
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )

    agent = Agent(
        client=client,
        instructions="You are a helpful assistant that writes and executes Python code to solve problems.",
        tools=client.get_code_interpreter_tool(),
    )

    query = "Use code to calculate the factorial of 100."
    print(f"User: {query}")
    result = await agent.run(query)
    print(f"\nFinal answer:\n{result}\n")

    # Inspect what code was generated and what the output was
    for message in result.messages:
        code_blocks = [c for c in message.contents if c.type == "code_interpreter_tool_call"]
        outputs = [c for c in message.contents if c.type == "code_interpreter_tool_result"]

        if code_blocks:
            for content in (code_blocks[0].inputs or []):
                if isinstance(content, Content) and content.type == "text":
                    print(f"Generated code:\n{content.text}")
        if outputs:
            print("Execution output:")
            for out in (outputs[0].outputs or []):
                if isinstance(out, Content) and out.type == "text":
                    print(out.text)

asyncio.run(main())
```

**Run with:**
```
python code_interpreter_demo.py
```

### 2.4.3 — File Search

Upload documents (PDFs, Word files, code) and let the agent search through them to answer questions. The provider handles chunking, embedding, and vector search automatically.

| Setting | Default |
|---|---|
| Chunk size | 800 tokens |
| Chunk overlap | 400 tokens |
| Max chunks in context | 20 |
| Search type | Hybrid (keyword + semantic) |

```python
import asyncio, os
from agent_framework import Agent
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )

    # Attach a file search tool (provider manages the vector store)
    file_search_tool = client.get_file_search_tool()

    agent = Agent(
        client=client,
        instructions="You are a helpful assistant that answers questions from uploaded documents.",
        tools=[file_search_tool],
    )

    # Upload a file and ask questions about it
    result = await agent.run("What are the main findings in the uploaded report?")
    print(result.text)

asyncio.run(main())
```

> **Note:** File Search requires uploading files to the provider's vector store before querying. Full file upload workflow is covered in Module 6 (RAG).

---

## Section 2.5 — MCP Tools (Model Context Protocol)

### What is MCP?

[Model Context Protocol (MCP)](https://modelcontextprotocol.io/) is an open standard that defines how applications expose tools to LLMs. Instead of writing tool logic yourself, you connect to an **MCP server** — a hosted endpoint that exposes a set of tools over a standard API.

Think of it like REST APIs: instead of every developer writing their own HTTP client, everyone uses the same protocol. MCP does the same for tool integration.

**Two flavours:**

| Flavour | Infrastructure | When to use |
|---|---|---|
| **Hosted MCP** | Managed by provider (Foundry) | Turnkey tools — Microsoft Learn search, Bing, GitHub |
| **Local MCP** | You run the server | Custom tools shared across agents, or third-party MCP servers |

### 2.5.1 — Hosted MCP Tools (FoundryChatClient)

Hosted MCP tools require `FoundryChatClient` (Foundry provider). The Foundry service manages the MCP server; you just point to its URL.

**Required `.env` variables (same as all labs in this course):**

```ini
FOUNDRY_PROJECT_ENDPOINT=https://your-project.services.ai.azure.com/api/projects/your-project-id
FOUNDRY_MODEL=gpt-4o
```

**Basic hosted MCP example — Microsoft Learn search:**

```python
import asyncio, os
from agent_framework import Agent
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )

    # Connect to Microsoft Learn's hosted MCP server
    learn_mcp = client.get_mcp_tool(
        name="Microsoft Learn MCP",
        url="https://learn.microsoft.com/api/mcp",
        approval_mode="never_require",
    )

    agent = Agent(
        client=client,
        name="DocsAgent",
        instructions="You answer questions by searching Microsoft Learn documentation only.",
        tools=[learn_mcp],
    )

    result = await agent.run(
        "What is the difference between AgentSession and in-memory history in Microsoft Agent Framework?"
    )
    print(result.text)

asyncio.run(main())
```

**Run with:**
```
python hosted_mcp_demo.py
```

**Multiple MCP tools on one agent:**

```python
async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )

    learn_mcp = client.get_mcp_tool(
        name="Microsoft Learn MCP",
        url="https://learn.microsoft.com/api/mcp",
        approval_mode="never_require",
    )
    github_mcp = client.get_mcp_tool(
        name="GitHub MCP",
        url="https://api.githubcopilot.com/mcp/",
        approval_mode="always_require",           # GitHub writes require approval
        headers={"Authorization": f"Bearer {os.getenv('GITHUB_PAT')}"},
    )

    agent = Agent(
        client=client,
        name="DevAgent",
        instructions="You can search documentation and access GitHub repositories.",
        tools=[learn_mcp, github_mcp],
    )

    result = await agent.run(
        "Find the Agent Framework docs on tool approval, then check if microsoft/agent-framework has any open issues about it."
    )
    print(result.text)
```

### 2.5.2 — Local MCP Tools

For custom or third-party MCP servers running locally, use `FoundryChatClient` or any MAF client with local MCP support. The framework connects via stdio or HTTP transport.

```python
# Local MCP servers are covered in detail in Module 5 (Workflows).
# Conceptually: you start an MCP server process, then connect the agent to it.
# The tool calling loop is identical — the framework handles the protocol.
```

> **Local MCP deep dive** is covered in Module 5 alongside multi-agent workflow patterns, where shared tool servers become most useful.

---

## Section 2.6 — Defining Function Tools in C#/.NET

### NuGet packages

```bash
dotnet add package Azure.AI.Projects --prerelease
dotnet add package Azure.Identity
dotnet add package Microsoft.Agents.AI.Foundry --prerelease
dotnet add package Microsoft.Extensions.AI --prerelease
```

### Defining a tool with `[Description]`

Any C# method can become a tool using `AIFunctionFactory.Create`. Add `[Description]` attributes on the method and its parameters to give the model better context.

```csharp
using System.ComponentModel;

[Description("Get the current weather for a given location.")]
static string GetWeather(
    [Description("The city name to get the weather for, e.g. 'Amsterdam'.")] string location
) => $"The weather in {location} is cloudy with a high of 15°C.";
```

### Creating an agent with the tool

```csharp
using System;
using Azure.AI.Projects;
using Azure.Identity;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;

var endpoint = Environment.GetEnvironmentVariable("FOUNDRY_PROJECT_ENDPOINT")
    ?? throw new InvalidOperationException("FOUNDRY_PROJECT_ENDPOINT not set.");
var model = Environment.GetEnvironmentVariable("FOUNDRY_MODEL") ?? "gpt-4o";

AIAgent agent = new AIProjectClient(new Uri(endpoint), new DefaultAzureCredential())
    .AsAIAgent(
        model: model,
        instructions: "You are a helpful assistant.",
        tools: [AIFunctionFactory.Create(GetWeather)]);

Console.WriteLine(await agent.RunAsync("What is the weather like in Amsterdam?"));
```

### Multiple tools

```csharp
using System.ComponentModel;
using Microsoft.Extensions.AI;

[Description("Look up a product price by SKU.")]
static string GetProductPrice(
    [Description("The product SKU code.")] string sku
) => $"SKU {sku}: $49.99";

[Description("Calculate a percentage discount.")]
static string CalcDiscount(
    [Description("Original price in USD.")] double price,
    [Description("Discount percentage, e.g. 10 for 10%.")] double pct
) => $"${price * (1 - pct / 100):F2}";

AIAgent agent = new AIProjectClient(new Uri(endpoint), new DefaultAzureCredential())
    .AsAIAgent(
        model: model,
        instructions: "You are a shopping assistant. Help customers find prices and calculate discounts.",
        tools: [
            AIFunctionFactory.Create(GetProductPrice),
            AIFunctionFactory.Create(CalcDiscount)
        ]);

Console.WriteLine(await agent.RunAsync("What is the price of SKU XYZ-001 with a 15% discount?"));
```

### Tool approval in C#

Wrap any `AIFunction` in `ApprovalRequiredAIFunction` to require human confirmation before execution:

```csharp
using System;
using System.ComponentModel;
using System.Linq;
using Azure.AI.Projects;
using Azure.Identity;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;

[Description("Permanently delete a customer record. This cannot be undone.")]
static string DeleteCustomer(
    [Description("The customer ID to delete.")] string customerId
) => $"Customer {customerId} has been deleted.";

// Wrap in ApprovalRequiredAIFunction
AIFunction deleteFunction = AIFunctionFactory.Create(DeleteCustomer);
AIFunction approvedDelete = new ApprovalRequiredAIFunction(deleteFunction);

AIAgent agent = new AIProjectClient(new Uri(endpoint), new DefaultAzureCredential())
    .AsAIAgent(
        model: model,
        instructions: "You manage customer records.",
        tools: [approvedDelete]);

// Run — the agent will pause and request approval
AgentSession session = await agent.CreateSessionAsync();
AgentResponse response = await agent.RunAsync("Delete customer C-4829.", session);

// Check for approval requests
var approvalRequests = response.Messages
    .SelectMany(m => m.Contents)
    .OfType<FunctionApprovalRequestContent>()
    .ToList();

if (approvalRequests.Any())
{
    var req = approvalRequests.First();
    Console.WriteLine($"Approval needed for: {req.FunctionCall.Name}");
    Console.WriteLine($"Arguments: {req.FunctionCall.Arguments}");
    Console.Write("Approve? (y/n): ");
    bool approved = Console.ReadLine()?.Trim().ToLower() == "y";

    var approvalMsg = new ChatMessage(ChatRole.User, [req.CreateResponse(approved)]);
    Console.WriteLine(await agent.RunAsync(approvalMsg, session));
}
```

### Built-in tools in C# (Code Interpreter, Web Search)

```csharp
// Code Interpreter
AIAgent codeAgent = new AIProjectClient(new Uri(endpoint), new DefaultAzureCredential())
    .AsAIAgent(
        model: model,
        instructions: "You can write and execute Python code.",
        tools: [new CodeInterpreterToolDefinition()]);

var codeResponse = await codeAgent.RunAsync("Calculate the factorial of 100 using code.");

// Read code interpreter output
foreach (var message in codeResponse.Messages)
{
    foreach (var content in message.Contents)
    {
        if (content is CodeInterpreterContent ci)
        {
            Console.WriteLine($"Code:\n{ci.Code}");
            Console.WriteLine($"Output:\n{ci.Output}");
        }
    }
}

// Web Search
AIAgent webAgent = new AIProjectClient(new Uri(endpoint), new DefaultAzureCredential())
    .AsAIAgent(
        model: model,
        instructions: "Search the web to answer current-events questions.",
        tools: [new WebSearchToolDefinition()]);

Console.WriteLine(await webAgent.RunAsync("What is the current Microsoft stock price?"));
```

---

## Section 2.7 — Common Tool Pitfalls

| Pitfall | What goes wrong | Fix |
|---|---|---|
| **Too many tools** | Token budget fills up; model confusion increases | Register only tools relevant to the agent's purpose |
| **Vague descriptions** | Model calls wrong tool or skips it | Write descriptions as API docs: what it does, parameters, return |
| **No error handling** | Tool failure crashes the loop | Return a clear error string so the model can reason and retry |
| **Overly permissive tools** | `run_any_sql()` is a security risk | Scope tools to specific, well-defined operations |
| **Missing approval on destructive ops** | Agent deletes/sends without checking | Add `approval_mode="always_require"` to consequential tools |
| **Too few tools** | Agent hallucinates data it cannot retrieve | Add tools for data the agent needs but cannot know from training |

---

## Lab 2 — Multi-Tool Research Assistant

### Overview

Build an agent with **three custom function tools**, one **built-in web search tool**, and **tool approval** on a sensitive operation. The agent researches a topic, performs calculations, and reads a local file — pausing for human confirmation before reading.

### What you will build

A research assistant that can:
- Search the web for current information (via Web Search tool)
- Read a local knowledge base file (with human approval)
- Perform arithmetic calculations
- Combine all three to answer a structured research query

### Project setup

```
lab2-research-assistant/
├── .env
├── knowledge_base/
│   └── cloud_providers.txt
├── research_agent.py
└── requirements.txt
```

**`requirements.txt`:**
```
agent-framework
python-dotenv
pydantic
```

**`knowledge_base/cloud_providers.txt`:**
```
AWS (Amazon Web Services)
- 2024 Revenue: $107.6 billion (est.)
- Market share: ~31%
- Key services: EC2, S3, Lambda, RDS

Azure (Microsoft)
- 2024 Revenue: $76.8 billion (est.)
- Market share: ~24%
- Key services: Azure OpenAI, Cosmos DB, AKS

Google Cloud
- 2024 Revenue: $43.2 billion (est.)
- Market share: ~13%
- Key services: Vertex AI, BigQuery, GKE
```

**`.env`:**
```ini
FOUNDRY_PROJECT_ENDPOINT=https://your-project.services.ai.azure.com/api/projects/your-project-id
FOUNDRY_MODEL=gpt-4o
```

### Step 1 — Define the three custom tools

```python
# research_agent.py
import asyncio
import os
from typing import Annotated, Any
from pydantic import Field
from dotenv import load_dotenv
from agent_framework import Agent, Message, tool
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential

load_dotenv()

# ----- Tool 1: Web search (simulated — swap for real API if available) -----
@tool(name="search_web", description="Search the web for current information on any topic.")
def search_web(
    query: Annotated[str, Field(description="The search query to look up.")],
) -> str:
    # In a real implementation: call Bing, Google, or Tavily API
    mock_results = {
        "cloud providers revenue 2024": (
            "AWS leads cloud market with ~$107.6B revenue. "
            "Azure follows at ~$76.8B. Google Cloud at ~$43.2B. "
            "Combined cloud market grew 22% YoY in 2024."
        ),
        "top cloud providers": (
            "Top cloud providers in 2024: AWS (31% share), Azure (24%), "
            "Google Cloud (13%), Alibaba Cloud (4%), IBM Cloud (3%)."
        ),
    }
    for key, value in mock_results.items():
        if any(word in query.lower() for word in key.split()):
            return value
    return f"[Mock search result for: '{query}'] No cached result. In production, call a real search API."

# ----- Tool 2: Read file (requires approval — sensitive local file access) -----
@tool(
    name="read_knowledge_base",
    description="Read detailed data from the local knowledge base file. Returns structured text about cloud providers.",
    approval_mode="always_require",
)
def read_knowledge_base(
    filename: Annotated[str, Field(description="Filename inside the knowledge_base/ folder, e.g. 'cloud_providers.txt'.")],
) -> str:
    base_path = os.path.join(os.path.dirname(__file__), "knowledge_base")
    file_path = os.path.join(base_path, filename)
    if not os.path.exists(file_path):
        return f"Error: File '{filename}' not found in knowledge_base/."
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

# ----- Tool 3: Calculator -----
@tool(name="calculate", description="Evaluate a mathematical expression and return the result.")
def calculate(
    expression: Annotated[str, Field(description="A valid Python math expression, e.g. '107.6 / 43.2'.")],
) -> str:
    try:
        # Restrict to safe math operations
        allowed_names = {"__builtins__": {}}
        result = eval(expression, allowed_names)  # noqa: S307
        return f"{expression} = {result}"
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"
```

### Step 2 — Build the approval loop

```python
async def run_with_approvals(query: str, agent: Agent) -> str:
    """Run the agent, handling tool approval requests interactively."""
    current_input: str | list[Any] = query

    while True:
        result = await agent.run(current_input)

        if not result.user_input_requests:
            return result.text

        # Rebuild full context for next pass
        new_inputs: list[Any] = [query]
        for request in result.user_input_requests:
            tool_name = request.function_call.name
            tool_args = request.function_call.arguments
            print(f"\n[APPROVAL REQUIRED]")
            print(f"  Tool    : {tool_name}")
            print(f"  Arguments: {tool_args}")
            user_input = input("  Approve? (y/n): ").strip().lower()
            approved = user_input == "y"

            new_inputs.append(Message("assistant", [request]))
            new_inputs.append(Message("user", [request.create_response(approved)]))

        current_input = new_inputs
```

### Step 3 — Create the agent and run it

```python
async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )

    # Attach the web search built-in tool
    web_search_tool = client.get_web_search_tool()

    agent = Agent(
        client=client,
        name="ResearchAssistant",
        instructions=(
            "You are a research assistant. To answer questions:\n"
            "1. Use search_web for current market data.\n"
            "2. Use read_knowledge_base to read detailed local data (requires user approval).\n"
            "3. Use calculate for any arithmetic.\n"
            "4. Combine all findings into a structured report."
        ),
        tools=[search_web, read_knowledge_base, calculate, web_search_tool],
    )

    query = (
        "Research the top 3 cloud providers. Compare their estimated 2024 revenues. "
        "Calculate the ratio of AWS revenue to Google Cloud revenue. "
        "Read the knowledge base for detailed figures. Present a structured comparison."
    )

    print(f"User: {query}\n")
    answer = await run_with_approvals(query, agent)
    print(f"\nAssistant:\n{answer}")

asyncio.run(main())
```

### Step 4 — Run the project

```bash
# 1. Create and activate virtual environment (if not already done from Module 1)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure credentials
# Edit .env with your Azure OpenAI endpoint, model, API version, and key

# 4. Run the agent
python research_agent.py
```

**Expected interaction:**
```
User: Research the top 3 cloud providers...

[Agent calls search_web — auto-approved]
[Agent calls read_knowledge_base — paused for approval]

[APPROVAL REQUIRED]
  Tool     : read_knowledge_base
  Arguments: {"filename": "cloud_providers.txt"}
  Approve? (y/n): y

[Agent calls calculate — auto-approved]
[Agent produces final structured report]
```

### Exercise Tasks

Work through these in order. Each builds on the previous step.

**Exercise 1 — Run the baseline agent**  
Run `python research_agent.py`. Observe the approval gate for `read_knowledge_base`. Say `y` to approve, then `n` to reject. Note how the agent's final answer changes when you reject access to the file.

**Exercise 2 — Add a fourth tool: currency converter**  
Add a new function tool that converts between two currencies using a fixed exchange rate table. Register it alongside the existing tools. Ask the agent: *"If AWS revenue of $107.6B were reported in Euros, what would it be?"*

```python
EXCHANGE_RATES = {"USD_EUR": 0.92, "USD_GBP": 0.79, "USD_INR": 84.1}

@tool(name="convert_currency", description="Convert an amount from one currency to another.")
def convert_currency(
    amount: Annotated[float, Field(description="Amount to convert.")],
    from_currency: Annotated[str, Field(description="Source currency code, e.g. 'USD'.")],
    to_currency: Annotated[str, Field(description="Target currency code, e.g. 'EUR'.")],
) -> str:
    key = f"{from_currency}_{to_currency}"
    rate = EXCHANGE_RATES.get(key)
    if rate is None:
        return f"No exchange rate found for {from_currency} → {to_currency}."
    converted = amount * rate
    return f"{amount} {from_currency} = {converted:.2f} {to_currency} (rate: {rate})"
```

**Exercise 3 — Change `read_knowledge_base` to `never_require`**  
Remove the `approval_mode="always_require"` and re-run. Observe that the agent now reads the file without pausing. Discuss with the group: in what real scenarios would you keep the gate? (Think: HR records, financial documents, PII.)

**Exercise 4 — Add a second knowledge base file**  
Create `knowledge_base/ai_providers.txt` with brief data about Azure OpenAI, Anthropic, and Google Vertex AI. Ask the agent a new question that requires reading that file. Observe whether the model selects the right file based on the tool description.

### C# Extension

Replicate the research assistant in C#/.NET. Use the same three operations as separate tool methods.

**Project setup:**
```bash
dotnet new console -n ResearchAssistant
cd ResearchAssistant
dotnet add package Azure.AI.Projects --prerelease
dotnet add package Azure.Identity
dotnet add package Microsoft.Agents.AI.Foundry --prerelease
dotnet add package Microsoft.Extensions.AI --prerelease
```

**`Program.cs`:**
```csharp
using System;
using System.ComponentModel;
using System.IO;
using System.Linq;
using Azure.AI.Projects;
using Azure.Identity;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;

// ── Tool definitions ────────────────────────────────────────────────────────

[Description("Search the web for current information on a topic.")]
static string SearchWeb([Description("The search query.")] string query) =>
    $"[Mock web result for '{query}']: AWS leads cloud market. Azure second. Google Cloud third.";

[Description("Read local knowledge base file. Returns structured cloud provider data.")]
static string ReadKnowledgeBase([Description("Filename inside knowledge_base/, e.g. cloud_providers.txt.")] string filename)
{
    var path = Path.Combine(AppContext.BaseDirectory, "knowledge_base", filename);
    return File.Exists(path) ? File.ReadAllText(path) : $"Error: '{filename}' not found.";
}

[Description("Evaluate a math expression and return the numeric result.")]
static string Calculate([Description("Math expression, e.g. '107.6 / 43.2'.")] string expression)
{
    try
    {
        // Simple expression parser — for production use a proper library
        var result = new System.Data.DataTable().Compute(expression, null);
        return $"{expression} = {result}";
    }
    catch (Exception ex)
    {
        return $"Error: {ex.Message}";
    }
}

// ── Agent setup ─────────────────────────────────────────────────────────────

var endpoint = Environment.GetEnvironmentVariable("AZURE_FOUNDRY_PROJECT_ENDPOINT")
    ?? throw new InvalidOperationException("AZURE_FOUNDRY_PROJECT_ENDPOINT not set.");
var model = Environment.GetEnvironmentVariable("AZURE_OPENAI_DEPLOYMENT_NAME") ?? "gpt-4o-mini";

// Wrap ReadKnowledgeBase in approval gate
AIFunction readKbFunction = AIFunctionFactory.Create(ReadKnowledgeBase);
AIFunction approvedReadKb = new ApprovalRequiredAIFunction(readKbFunction);

AIAgent agent = new AIProjectClient(new Uri(endpoint), new DefaultAzureCredential())
    .AsAIAgent(
        model: model,
        instructions: "You are a research assistant. Use search_web, read_knowledge_base, and calculate to answer questions.",
        tools: [
            AIFunctionFactory.Create(SearchWeb),
            approvedReadKb,
            AIFunctionFactory.Create(Calculate)
        ]);

// ── Run with approval loop ───────────────────────────────────────────────────

string query = "Compare the top 3 cloud providers by 2024 revenue. Calculate the AWS-to-Google ratio.";
Console.WriteLine($"User: {query}\n");

AgentSession session = await agent.CreateSessionAsync();
AgentResponse response = await agent.RunAsync(query, session);

while (true)
{
    var approvals = response.Messages
        .SelectMany(m => m.Contents)
        .OfType<FunctionApprovalRequestContent>()
        .ToList();

    if (!approvals.Any()) break;

    var req = approvals.First();
    Console.WriteLine($"\n[APPROVAL REQUIRED] Tool: {req.FunctionCall.Name}");
    Console.WriteLine($"Arguments: {req.FunctionCall.Arguments}");
    Console.Write("Approve? (y/n): ");
    bool approved = Console.ReadLine()?.Trim().ToLower() == "y";

    var approvalMsg = new ChatMessage(ChatRole.User, [req.CreateResponse(approved)]);
    response = await agent.RunAsync(approvalMsg, session);
}

Console.WriteLine($"\nAssistant:\n{response}");
```

**Run with:**
```bash
dotnet run
```

### Lab Deliverable

By the end of this lab you have:

- [ ] A Python research agent with 3 custom tools + 1 built-in web search tool
- [ ] Tool approval working for the file-reading operation
- [ ] Tested both approve and reject paths
- [ ] Added a fourth tool (currency converter)
- [ ] A C# equivalent running the same multi-tool query with approval gate

---

## Knowledge Check

<details>
<summary><strong>Q1: The LLM executes tool code directly inside its inference process. True or false?</strong></summary>

**False.** The LLM generates a structured tool-call *token* that represents a request to run a function. It is the Agent Framework (your application) that detects this token, executes the actual function, and returns the result back to the model. The model never executes code — it only generates text.

</details>

<details>
<summary><strong>Q2: What two Python mechanisms are used to provide per-parameter descriptions to the model?</strong></summary>

**`Annotated`** from Python's `typing` module combined with **`Field(description="...")`** from Pydantic. Example:

```python
location: Annotated[str, Field(description="The city name to get weather for.")]
```

The framework reads these annotations and includes the descriptions in the tool's JSON Schema that is sent to the model.

</details>

<details>
<summary><strong>Q3: You want the agent to pause and ask a human before calling a tool that sends emails. Which approval_mode should you set?</strong></summary>

`approval_mode="always_require"` on the `@tool` decorator:

```python
@tool(approval_mode="always_require")
def send_email(to: str, subject: str, body: str) -> str:
    ...
```

After the model decides to call `send_email`, the framework returns a `user_input_requests` object instead of executing the tool. Your code must check for this, present the call details to the user, and pass back a `create_response(True/False)` message.

</details>

<details>
<summary><strong>Q4: What is the difference between a Hosted MCP tool and a Local MCP tool?</strong></summary>

| Aspect | Hosted MCP | Local MCP |
|---|---|---|
| **Infrastructure** | Managed by Foundry or a third-party provider | You run the MCP server yourself |
| **Setup** | Just provide a URL and optional API key | Start a server process, configure transport |
| **Best for** | Turnkey tools (Microsoft Learn, GitHub) | Custom tools, shared across multiple agents |
| **Provider** | Requires `FoundryChatClient` for Foundry-hosted tools | Any provider that supports local MCP |

</details>

<details>
<summary><strong>Q5: Why is Code Interpreter a better choice than asking the LLM to compute "factorial of 100" directly?</strong></summary>

LLMs generate tokens based on pattern matching — they do not perform arithmetic. When asked to compute `factorial(100)`, the model predicts what the answer "looks like" based on training data. This works surprisingly often for small numbers but fails unpredictably for large ones.

Code Interpreter solves this by having the model **write Python code**, which is then **executed in a sandbox**. The result is computed exactly, not predicted, and fed back to the model for use in the final answer.

</details>

---

## Summary

| Concept | Key takeaway |
|---|---|
| Tool-calling loop | Framework-managed; model generates tool requests, framework executes, result goes back to model |
| Function tools (Python) | Plain functions + docstrings; enhanced with `Annotated`/`Field`; optionally `@tool` decorator |
| Function tools (C#) | Any method + `[Description]` attribute + `AIFunctionFactory.Create` |
| Tool descriptions | Model reads name + description to decide; vague = wrong tool selection |
| Tool approval | `approval_mode="always_require"` → framework pauses, caller checks `user_input_requests`, passes back `create_response(bool)` |
| Web Search | `client.get_web_search_tool()` — real-time internet; no server to manage |
| Code Interpreter | `client.get_code_interpreter_tool()` — exact computation via sandboxed code execution |
| File Search | `client.get_file_search_tool()` — provider-hosted RAG over uploaded documents (full RAG in Module 6) |
| Hosted MCP | `FoundryChatClient` + `client.get_mcp_tool(name, url)` — connect to managed MCP endpoints |

---

## What's Next — Module 3: Memory & Multi-Turn Conversations

Every `agent.run()` call so far has started fresh — no memory of previous turns. Ask the agent *"What did I just say?"* and it will have no idea. Module 3 introduces:

- **`AgentSession`** — a conversation buffer that persists history across multiple `run()` calls
- **Context providers** — swap the in-memory buffer for Redis or Cosmos DB for production persistence
- **Context compaction** — automatically summarise old turns to stay within the context window
- **Multi-session isolation** — ensure user A's conversation never leaks into user B's

---

## Reference Links

| Resource | URL |
|---|---|
| Tools Overview | https://learn.microsoft.com/agent-framework/agents/tools/ |
| Adding Tools (journey) | https://learn.microsoft.com/agent-framework/journey/adding-tools |
| Function Tools | https://learn.microsoft.com/agent-framework/agents/tools/function-tools |
| Tool Approval | https://learn.microsoft.com/agent-framework/agents/tools/tool-approval |
| Code Interpreter | https://learn.microsoft.com/agent-framework/agents/tools/code-interpreter |
| File Search | https://learn.microsoft.com/agent-framework/agents/tools/file-search |
| Web Search | https://learn.microsoft.com/agent-framework/agents/tools/web-search |
| Hosted MCP Tools | https://learn.microsoft.com/agent-framework/agents/tools/hosted-mcp-tools |
| Local MCP Tools | https://learn.microsoft.com/agent-framework/agents/tools/local-mcp-tools |
| Provider Support Matrix | https://learn.microsoft.com/agent-framework/agents/tools/#provider-support-matrix |
| GitHub Samples (Python) | https://github.com/microsoft/agent-framework/tree/main/python/samples |
| GitHub Samples (.NET) | https://github.com/microsoft/agent-framework/tree/main/dotnet/samples |