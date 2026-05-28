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
        tools=client.get_code_interpreter_tool().as_dict(),
    )

    query = "Use code to calculate the factorial of 100."
    print(f"User: {query}")
    result = await agent.run(query)
    print(f"\nFinal answer:\n{result}\n")

    # Inspect what code was generated and what the output was
    for message in result.messages:
        code_blocks = [
            c for c in message.contents if c.type == "code_interpreter_tool_call"
        ]
        outputs = [
            c for c in message.contents if c.type == "code_interpreter_tool_result"
        ]

        if code_blocks:
            for content in code_blocks[0].inputs or []:
                if isinstance(content, Content) and content.type == "text":
                    print(f"Generated code:\n{content.text}")
        if outputs:
            print("Execution output:")
            for out in outputs[0].outputs or []:
                if isinstance(out, Content) and out.type == "text":
                    print(out.text)


asyncio.run(main())
