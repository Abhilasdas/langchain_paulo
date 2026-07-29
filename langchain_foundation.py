from dotenv import load_dotenv
load_dotenv()


from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


def langchain_openai_main():
    llm = ChatOpenAI(
        model_name="gpt-4o-mini",
        temperature=0.7)
    response = llm.invoke("Hello, What is the current date time of yours ?")
    print("OpenAI Response:", response.content)

# Langchain core concepts  - LCEL and RUnnables



def demo_basic_chain():
    """Demonstrates a basic chain using LangChain's LCEL and Runnables."""
    prompt = ChatPromptTemplate.from_template("You are a helpful assistant. Answer the following question: {question}")
    model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)
    parser = StrOutputParser()

    #compose with pipe operator
    chain = prompt | model | parser

    question = "What is Langchain?"
    response = chain.invoke({"question": question})
    print("Chain Response:", response)

def demo_batch_execution():
    """Demonstrates batch execution of a chain."""
    prompt = ChatPromptTemplate.from_template("You are a helpful assistant. Answer the following question: {question}")
    model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)
    parser = StrOutputParser()

    #compose with pipe operator
    chain = prompt | model | parser

    questions = [
        {"question": "What is Langchain?"},
        {"question": "Explain the concept of Runnables in LangChain."},
        {"question": "How does LangChain handle output parsing?"}
    ]

    responses = chain.batch(questions)

    for text in zip(questions, responses):
        print(f"Question: {text[0]['question']}\nResponse: {text[1]}\n")

def demo_streaming():
    """Demonstrates streaming responses from the model."""
    prompt = ChatPromptTemplate.from_template("You are a helpful assistant. Answer the following question: {question}")
    model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7, streaming=True)
    parser = StrOutputParser()

    #compose with pipe operator
    chain = prompt | model | parser

    question = {"question": "Write a short 3 liner poem about Python programming?"}
    
    # Stream the response
    for chunk in chain.stream(question):
        print(chunk, end='', flush=True)
    print()  # For a new line after streaming is done

def exercise_first_chain():
    """
    Exercise: Create a chain that:
    1. Takes a product name and target audiaence as input.
    2. Generates a marketting tagline for the product.
    3. Return just the tagline as a string output.

    Test with: Product: "Eco-Friendly Water Bottle", Target Audience: "Environmentally conscious consumers"
    Test with: product= "AI Course", audiance = "developers and tech enthusiasts"
    """
    pass

def new_way_of_model_initiation():
    """
    Demonstrates a new way of model initiation using LangChain's Runnables.
    The universal way to initiate a model.
    """
    model = init_chat_model(
        model="gpt-4o-mini",
        temperature=0.7,
        max_tokens=1500)
    prompt = ChatPromptTemplate.from_template("You are a helpful assistant. Answer the following question: {question}")
    parser = StrOutputParser()
    chain = prompt | model | parser
    question = {"question": "Who is india's current pm ?"}
    response = chain.invoke(question)
    print("New Way Chain Response:", response)

def demo_init_chat_model():
    """ Demonstrates the use of init_chat_model for model initialization. """
    chat_model = init_chat_model(
        model="gpt-4o-mini",
        temperature=0.7,
        max_tokens=1500,
        # streaming=True,
        max_retries=3,
    )
    return chat_model


def demo_messages():
    """ Demonstrates the use of messages with init_chat_model. """
    chat_model = demo_init_chat_model()
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="What is the capital of France?")
    ]
    response = chat_model.invoke(messages)
    print("Messages Response:", response.content)

    messages.append(response)
    print("The raw detailed of AI messages are:", messages)

    print("\n Multi-turn conversation example:")
    messages.append(HumanMessage(content="What is the population of France?"))
    response = chat_model.invoke(messages)
    print("Multi-turn Response:", response.content)


def exercise_multi_model():
    """
    Exercise: Create a function that:
    1. Takes a question and a list of model names
    2. For each model, it should create a chain and invoke the model with the question.
    3. Return a dictionary with model names as keys and their respective responses as values.

    Test with: Question= "What is AI ?", Models= ["gpt-4o-mini", "gpt-3.5-turbo"]
    """
    pass


    



if __name__ == "__main__":
    # langchain_openai_main()
    # demo_basic_chain()
    # demo_batch_execution()
    # demo_streaming()
    # new_way_of_model_initiation()
    demo_messages()

