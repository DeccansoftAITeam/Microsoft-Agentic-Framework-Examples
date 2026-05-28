import asyncio
import os
from dotenv import load_dotenv
from agent_framework import Agent
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential

# MAF does NOT auto-load .env — you must call this
load_dotenv()


async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )

    agent = Agent(
        client=client,
        name="HelloAgent",
        instructions="You are a helpful assistant who answers concisely.",
    )

    # Non-streaming: wait for the complete response
    result = await agent.run("What is the capital of France?")
    print(f"Agent: {result}")


asyncio.run(main())
