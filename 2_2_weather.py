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
