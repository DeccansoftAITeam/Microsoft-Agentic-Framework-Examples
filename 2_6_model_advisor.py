# model_advisor.py
import asyncio
import os
from typing import Annotated, Any
from pydantic import Field
from dotenv import load_dotenv
from agent_framework import Agent, Message, tool
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential

load_dotenv()


# ----- Tool 1: Read internal resource file (requires approval) -----
@tool(
    name="read_resource_file",
    description=(
        "Read an internal document from the resources/ folder. "
        "Available files: project_requirements.txt, vendor_evaluation.txt, monthly_budget.txt."
    ),
    approval_mode="always_require",
)
def read_resource_file(
    filename: Annotated[
        str,
        Field(description="Filename inside resources/, e.g. 'vendor_evaluation.txt'."),
    ],
) -> str:
    base_path = os.path.join(os.path.dirname(__file__), "resources")
    file_path = os.path.join(base_path, filename)
    if not os.path.exists(file_path):
        return f"Error: '{filename}' not found in resources/. Available: project_requirements.txt, vendor_evaluation.txt, monthly_budget.txt"
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


# ----- Tool 2: Calculator -----
@tool(
    name="calculate",
    description="Evaluate a mathematical expression and return the result.",
)
def calculate(
    expression: Annotated[
        str,
        Field(
            description="A valid Python math expression, e.g. '500000 * 30 * 5 / 1_000_000'."
        ),
    ],
) -> str:
    print(f"\n[TOOL CALL] calculate: {expression}")
    try:
        allowed_names = {"__builtins__": {}}
        result = eval(expression, allowed_names)  # noqa: S307
        print(f"[TOOL RESULT] calculate: {expression} = {result}")
        return f"{expression} = {result}"
    except Exception as e:
        print(f"[TOOL ERROR] calculate: {e}")
        return f"Error evaluating '{expression}': {e}"


async def run_with_approvals(query: str, agent: Agent) -> str:
    """Run the agent, handling tool approval requests interactively."""
    current_input: str | list[Any] = query

    while True:
        result = await agent.run(current_input)

        # Log all tool calls visible in the result messages
        for message in result.messages:
            for content in message.contents:
                if not hasattr(content, "type"):
                    continue
                ctype = content.type
                if ctype == "search_tool_call":
                    query_text = getattr(content, "arguments", None)
                    print(f"\n[TOOL CALL] web_search: {query_text}")
                elif ctype == "search_tool_result":
                    num_items = len(getattr(content, "items", None) or [])
                    print(f"[TOOL RESULT] web_search: {num_items} result(s) returned")
                elif ctype == "function_call":
                    fname = getattr(content, "name", "")
                    if fname not in ("read_resource_file", "calculate"):
                        print(
                            f"\n[TOOL CALL] {fname}: {getattr(content, 'arguments', '')}"
                        )

        if not result.user_input_requests:
            return result.text

        new_inputs: list[Any] = [query]
        for request in result.user_input_requests:
            tool_name = request.function_call.name
            tool_args = request.function_call.arguments
            print(f"\n[APPROVAL REQUIRED]")
            print(f"  Tool     : {tool_name}")
            print(f"  Arguments: {tool_args}")
            user_input = input("  Approve? (y/n): ").strip().lower()
            approved = user_input == "y"

            new_inputs.append(Message("assistant", [request]))
            new_inputs.append(
                Message("user", [request.to_function_approval_response(approved)])
            )

        current_input = new_inputs


async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )

    # Built-in Bing web search — real search, no function needed
    # .as_dict() is required: converts the hosted tool descriptor to the dict format the SDK expects
    web_search_tool = client.get_web_search_tool().as_dict()

    agent = Agent(
        client=client,
        name="ModelAdvisor",
        instructions=(
            "You are an AI model procurement advisor. When answering questions:\n"
            "1. Use web search to find current public pricing and model capabilities.\n"
            "2. Use read_resource_file to load internal documents when needed.\n"
            "3. Use calculate for cost projections (e.g., tokens/day × price/token × 30 days).\n"
            "4. Combine all findings into a structured recommendation with a cost breakdown.\n"
            "If a file read fails, answer using only publicly available information.\n"
            "IMPORTANT: Call tools immediately and directly without asking the user for permission first."
        ),
        tools=[read_resource_file, calculate, web_search_tool],
    )

    # Default query — exercises all three tools
    # query = (
    #     "Read our project requirements and vendor evaluation results. "
    #     "Search the web for the latest pricing for the models in our evaluation. "
    #     "Calculate the monthly API cost for each model at our expected volume "
    #     "(500,000 input tokens/day, 150,000 output tokens/day). "
    #     "Recommend the best model given our budget and compliance requirements."
    # )
    query = "What are the current prices for GPT-5.2 and Gemini 3.5 flash per million tokens?"

    print(f"User: {query}\n")
    answer = await run_with_approvals(query, agent)
    print(f"\nAssistant:\n{answer}")


asyncio.run(main())
