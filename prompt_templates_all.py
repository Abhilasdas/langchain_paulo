"""
Prompt Templates and Messages in Langchain
"""
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate,
    PromptTemplate,
    StringPromptTemplate,
    FewShotPromptTemplate,
    ChatMessagePromptTemplate,
)
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    BaseMessage,
)
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

def demo_basic_templates():
    """
    Demonstrates the usage of basic prompt templates in Langchain.
    """
    # Create a simple prompt template
    simple = ChatPromptTemplate.from_template(
        "You are a helpful assistant that translates '{text}' to {language}.")
    messages = simple.format_messages(text="Hello, how are you?", language="French")
    print(messages)
    for msg in messages:
        print(msg)

    # multi-message template
    multi = ChatPromptTemplate.from_messages([
        ("system", "You are a translator. Be concise."),
        ("human", "Please translate the following text: '{text}' to {language}."),
    ])
    messages = multi.format_messages(text="Hello, how are you?", language="Spanish")
    print("\nMulti-message templates:", messages)
    for msg in messages:
        print(f"{type(msg).__name__}: {msg.content}")

def demo_message_types():
    """
    Demonstrates the usage of different message types in Langchain.
    """
    model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)

    #Build conversation manually
    messages = [
        SystemMessage(content="You are a math tutor, Be brief and concise."),
        HumanMessage(content="What is 5*5?"),
        AIMessage(content="25"),
        HumanMessage(content="And if I add 10 to that?"),
    ]
    response = model.invoke (messages)
    print("\nManual conversation response:", response.content)

def demo_messages_placeholder():
    """
    Demonstrates the usage of MessagesPlaceholder in Langchain.
    """
    # Create a prompt template with a messages placeholder
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}")
        ])

    #simulate a conversation history
    history = [
        HumanMessage(content="My name is Abhilas."),
        AIMessage(content="Nice to meet you, Abhilas")
    ]
    # Execute Way No - 1
    def execute_without_chain():
        messages = prompt.format_messages(history=history, question="What's my name ?")
        print("With history placeholder:")
        for msg in messages:
            print(f"{type(msg).__name__}: {msg.content[:50]}...")
        #Execute
        model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
        response = model.invoke(messages)
        print(f"\nResponse 1: {response.content}")

    def execute_with_chain():
        model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
        chain = prompt | model
        response = chain.invoke({"history": history, "question": "What's my name?"})
        print("\n Response 2:", response.content)
    execute_with_chain()

def demo_few_shot():
    """
    Few-shot prompting with examples.
    """
    examples = [
        {"word": "happy", "opposite": "sad"},
        {"word": "fast", "opposite": "slow"},
        {"word": "big", "opposite": "small"},
    ]

    #Tempalte for each example
    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "What is the opposite of '{word}'?"),
        ("ai", "The opposite of '{word}' is '{opposite}'."),
    ]) 

    #Few-shot wrapper
    few_shot = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,    # Example usage of few-shot prompt
        examples=examples,
    )

    #Final prompt
    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that provides the opposite of words."),
        few_shot,
        ("human", "What is the opposite of '{word}'?"),
    ])

    #Test
    model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    chain = final_prompt | model
    response = chain.invoke({"word": "hot"})
    print("\nFew-shot response:", response.content)     


def demo_prompt_composition():
    """
    Compose prompts from reusable parts.
    """
    # Reusable system prompt
    persona = ChatPromptTemplate.from_messages([
        ("system", "You are a {role}. Your tone is {tone}.")
    ])

    # Reusable task prompt
    task = ChatPromptTemplate.from_messages([
        ("human", "{task}")
    ])

    # combine the reusable prompts
    full_prompt = persona | task

    # Test different combinations
    model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    chain = full_prompt | model
    response = chain.invoke({
        "role": "mathematician",
        "tone": "concise",
        "task": "What is logarithm?"
    })
    print("\nComposed prompt Pirate response:", response.content)

    


if __name__ == "__main__":
    # demo_basic_templates()
    # demo_message_types()
    # demo_messages_placeholder()
    demo_few_shot()

