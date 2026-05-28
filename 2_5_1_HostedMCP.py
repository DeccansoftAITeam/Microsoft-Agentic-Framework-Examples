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
