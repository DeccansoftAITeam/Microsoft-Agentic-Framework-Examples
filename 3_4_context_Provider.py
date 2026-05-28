import asyncio
import os
from typing import Any
from dotenv import load_dotenv
from agent_framework import (
    Agent,
    AgentSession,
    ContextProvider,
    InMemoryHistoryProvider,
    SessionContext,
)
from agent_framework.foundry import FoundryChatClient
from azure.identity import DefaultAzureCredential

load_dotenv()


class UserPreferenceProvider(ContextProvider):
    def __init__(self) -> None:
        super().__init__("user-preferences")

    async def before_run(
        self,
        *,
        agent: Any,
        session: AgentSession,
        context: SessionContext,
        state: dict[str, Any],
        **_: Any,
    ) -> None:
        if favorite := state.get("favorite_food"):
            context.extend_instructions(
                self.source_id,
                f"The user's favorite food is {favorite}. Mention it when relevant.",
            )

    async def after_run(
        self,
        *,
        agent: Any,
        session: AgentSession,
        context: SessionContext,
        state: dict[str, Any],
        **_: Any,
    ) -> None:
        for message in context.input_messages:
            text = (message.text or "") if hasattr(message, "text") else ""
            if isinstance(text, str) and "favorite food is" in text.lower():
                food = text.split("favorite food is", 1)[1].strip().rstrip(".")
                state["favorite_food"] = food


async def main():
    client = FoundryChatClient(
        project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        model=os.environ["FOUNDRY_MODEL"],
        credential=DefaultAzureCredential(),
    )

    agent = Agent(
        client=client,
        name="PersonalBot",
        instructions="You are a personalized assistant.",
        context_providers=[
            InMemoryHistoryProvider("memory", load_messages=True),
            UserPreferenceProvider(),
        ],
    )

    session = agent.create_session()

    result = await agent.run("My favorite food is sushi.", session=session)
    print(f"Agent: {result}\n")

    result = await agent.run("Suggest a dinner idea.", session=session)
    print(f"Agent: {result}\n")

    result = await agent.run("What food did I mention earlier?", session=session)
    print(f"Agent: {result}")

    print(f"\n[Session state]: {session.state}")


asyncio.run(main())
