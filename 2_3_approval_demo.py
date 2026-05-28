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
            return result.text  # done — no more approvals needed

        # Build context: original query + all approval requests + responses
        new_inputs: list[Any] = [query]
        for request in result.user_input_requests:
            print(f"\nApproval needed: {request.function_call.name}")
            print(f"Arguments: {request.function_call.arguments}")
            user_input = input("Approve? (y/n): ")
            approved = user_input.strip().lower() == "y"

            new_inputs.append(Message("assistant", [request]))
            new_inputs.append(
                Message("user", [request.to_function_approval_response(approved)])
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
        instructions="Help manage customer records. Use the delete_customer_record tool when asked to delete records.",
        tools=[delete_customer_record],
    )
    final_answer = await run_with_approvals(
        "Delete the customer record for ID C-4829.", agent
    )
    print(f"\nAgent: {final_answer}")


asyncio.run(main())
