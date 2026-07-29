from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from langchain_core.messages import ChatMessage, HumanMessage, SystemMessage, AIMessage, ToolMessage
load_dotenv()

def prompt_message_demo():
    """Demonstrates the usage of ChatPromptTemplate for formatting messages."""
    #chat prompt template
    prompt = ChatPromptTemplate.from_template("Tell me a {adjective} joke about {topic}.")

    #format and inspect
    messages = prompt.format_messages(adjective="funny", topic="programming")
    print("Formatted Messages:", messages)

    #multi-message prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that translates {input_language} to {output_language}."),
        ("human", "Translates the following text: {text}")
    ])

    messages = prompt.format_messages(
        input_language="English",
        output_language="French",
        text="Hello, how are you?"
    )
    print("Formatted Multi-Messages:", messages)
    
    model = init_chat_model("gpt-4o-mini", temperature=0.7)
    response = model.invoke(messages)
    print("Model Response:", response.content)

def demo_message_types():
    """Demonstrates the usage of different message types in LangChain."""
    # Create messages of different types
    # messages = [
    #     HumanMessage(content="Hello"),
    #     AIMessage(content="Hi There! How can I assist you today?"),
    #     SystemMessage(content="This is a system message."),
    #     ToolMessage(content="Tool executed successfully."),
    #     ChatMessage(content="This is a general chat message.")
    # ]

    # Fewshot examples
    examples = [{
        "input": "happy", "output": "sad"
    },{
        "input": "tall", "output": "short"
    }]

    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "{input}"),
        ("ai", "{output}")
    ])
    fewshot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=examples,
        )
    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that provides antonyms."),
        fewshot_prompt,
        ("human", "{input}")
    ])
    model = init_chat_model("gpt-4o-mini", temperature=0.7)
    response = model.invoke(final_prompt.format_messages(input="big"))
    print("Fewshot Model Response:", response.content)

def reusable_components_prompt_1():
    """Demonstrates reusable components in prompt templates."""
    # Define a reusable component for greeting
    greeting_component = ChatPromptTemplate.from_template("Hello! I am your assistant. {greeting}")

    # Use the reusable component in a larger prompt
    main_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        greeting_component,
        ("human", "Can you tell me a joke?")
    ])

    model = init_chat_model("gpt-4o-mini", temperature=0.7)
    response = model.invoke(main_prompt.format_messages(greeting="How can I help you today?"))
    print("Reusable Component Model Response:", response.content)

def reusable_components_prompt_2():
    """Demonstrates reusable components in prompt templates."""
    system_prompt = ChatPromptTemplate.from_messages([("system", "You are a {role}.")])
    user_prompt = ChatPromptTemplate.from_messages([("human", "{question}.")])
    # combine the system and user prompts into a single prompt template
    combined_prompt = system_prompt + user_prompt
    final_prompt = combined_prompt.format_messages(role="helpful assistant", question="What is the weather like today")
    model = init_chat_model("gpt-4o-mini", temperature=0.7)
    response = model.invoke(final_prompt)
    print("Reusable Component Model Response 2:", response.content)

if __name__ == "__main__":
    # demo_message_types()
    reusable_components_prompt_2()

"""
Research on different types of message types and their use cases:
AIMessage, ChatMessage, HumanMessage, SystemMessage, ToolMessage etc. and their use cases in LangChain.
"""