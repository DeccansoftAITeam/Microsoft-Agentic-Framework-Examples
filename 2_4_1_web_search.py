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
    # Use as_dict() for deep serialization so the agent framework tool parser can handle it correctly
    web_search_tool = client.get_web_search_tool(
        user_location={"city": "Hyderabad", "region": "IN"},
    ).as_dict()

    agent = Agent(
        client=client,
        name="NewsAgent",
        instructions="You are a helpful assistant. Search the web to answer questions about current events.",
        tools=[web_search_tool],
    )

    result = await agent.run("What are the top technology news stories today?")
    print(result.text)


asyncio.run(main())
