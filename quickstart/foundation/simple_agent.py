import asyncio
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.adapters.openai import OpenAIChatModel
from beeai_framework.tools.weather import OpenMeteoTool
from beeai_framework.tools.search.wikipedia import WikipediaTool

async def main():
    # provider doesn't support 'single' tool choice mode
    # so we set tool_choice_support to {"none", "auto"}
    llm = OpenAIChatModel.from_name("openai:qwen/qwen3-235b-a22b-2507", tool_choice_support={"none", "auto"})

    agent = RequirementAgent(
        llm=llm,
        role="friendly AI assistant",
        instructions="Be helpful and conversational in all your interactions.",
        tools=[WikipediaTool(), OpenMeteoTool()]
    )

    prompt  = "What's the current weather in New York and tell me about the history of the city?"
    response = await agent.run(prompt)
    print(response.last_message.text)

if __name__ == "__main__":
    asyncio.run(main())
    
    
    
    
#     Use one of the provided options:
# 1. ChatModel.from_name('openai:qwen/qwen3-235b-a22b-2507', tool_choice_support={"none", "auto"})
# 2. model = OpenAIChatModel(...) 
#    model.tool_choice_support = {"none", "auto"}
# 3. OpenAIChatModel.tool_choice_support.discard("single")
