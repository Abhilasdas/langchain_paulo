"""
Understanding chains in Langchain v.1
LCEL patterns, composition, and debugging techniques.
"""

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableSequence, 
    RunnableParallel, 
    RunnablePassthrough, 
    RunnableLambda,
    RunnableBranch
)


load_dotenv()

model = init_chat_model(model="gpt-4o-mini", temperature=0)  # Corrected model name

def demo_basic_chain():
    """
    Demonstrates a basic chain in Langchain v.1.
    """
    prompt = ChatPromptTemplate.from_template("Summarize the following text in one sentence: {text}")
    parser = StrOutputParser()  # Corrected class name
    chain = prompt | model | parser
    result = chain.invoke({"text": "Langchain is a framework for building applications with LLMs. it provides tools for prompt management, output parsing, and chaining multiple components together."})
    print(result)  # Output: "Langchain is a framework for building applications with LLMs."

def demo_parallel_chain():
    """
    Demonstrates a parallel chain in Langchain v.1.
    """
    prompt = ChatPromptTemplate.from_template("Translate the following text to French: {text}")
    parser = StrOutputParser()  # Corrected class name
    chain = prompt | model | parser
    texts = [
        {"text": "Hello, how are you?"},
        {"text": "What is your name?"},
        {"text": "I love programming."}
    ]
    results = chain.batch(texts)
    for text, result in zip(texts, results):
        print(f"Input: {text['text']}\nOutput: {result}\n")

def demo_parallel_chain_with_different_prompts():
    """
    Run multiple chains in parallel with different prompts and models.
    """
    # define individual chains
    summarization_prompt = ChatPromptTemplate.from_template("Summarize the following text in one sentence: {text}")
    keyword_extraction_prompt = ChatPromptTemplate.from_template("Extract 5 keywords from the following text: {text}\n Return as a comma-separated list.")
    sentiment_analysis_prompt = ChatPromptTemplate.from_template("Analyze the sentiment of the following text: {text}\n Return as Positive, Negative, or Neutral.")
    parser = StrOutputParser()  # Corrected class name
    # parallel execution of chains
    parallel_chain = RunnableParallel(
        {
            "summary": summarization_prompt | model | parser,
            "keywords": keyword_extraction_prompt | model | parser,
            "sentiment": sentiment_analysis_prompt | model | parser
        }
    )

    # texts = [
    #     {"text": "Langchain is a powerful framework for building applications with LLMs. It provides tools for prompt management, output parsing, and chaining multiple components together."},
    #     {"text": "I love programming in Python. It's a versatile language with a rich ecosystem of libraries."},
    #     {"text": "The weather today is gloomy and rainy. I hope it clears up soon."}    
    # ]
    text = """ The new AI featurs in Langchain v.1 are impressive.
    The framework now supports advanced prompt management, output parsing, and chaining multiple components together seamlessly.
    Developers can build complex applications with LLMs more efficiently than ever before. 
    Overall, the progress in Langchain v.1 is a significant step forward for AI application development."""
    results = parallel_chain.invoke({"text": text})
    print("Results of Parallel Chain Execution:")
    print("Summary:", results["summary"])
    print("Keywords:", results["keywords"])
    print("Sentiment:", results["sentiment"])

def demo_passthrough_chain():
    """
    Demonstrates a passthrough chain in Langchain v.1.
    """
    prompt = ChatPromptTemplate.from_template("original question: {question}\n"
    "Context: {context}\n\n"
    "Answer the question based on the context.")

    #simulate a retrieve operation
    def fake_retrieve(question):
        # In a real application, this function would retrieve relevant context from a database or knowledge base.
        return "Langchain is a framework for building applications with LLMs. It provides tools for prompt management, output parsing, and chaining multiple components together."

    chain = (RunnableParallel({
        "context": RunnableLambda(lambda inputs: fake_retrieve(inputs["question"])),
        "question": RunnablePassthrough()
    }) | prompt | model) | StrOutputParser() 

    result = chain.invoke({"question": "What is Langchain?"})
    print("Passthrough Chain Result:", result)  # Output: "Langchain is


def demo_chain_branching():
    """
    Demonstrates a branching chain in Langchain v.1.
    """
    # Different prompts for different types of questions
    code_prompt = ChatPromptTemplate.from_template("You are a coding assistant. Answer the following coding question: {question}")
    general_prompt = ChatPromptTemplate.from_template("You are a general assistant. Answer the following question: {question}") 

    #classify the question type
    classifier_prompt = ChatPromptTemplate.from_template("Classify the following question as 'code' or 'general': {question}\n Return only 'code' or 'general'.")
    classifier_chain = classifier_prompt | model | StrOutputParser()

    #Branching chain based on classification
    def is_code_question(inputs):
        classification = classifier_chain.invoke({"question": inputs["question"]})
        return classification.strip().lower() == "code"

    branch = RunnableBranch(
        (is_code_question, code_prompt | model | StrOutputParser()),
        general_prompt | model | StrOutputParser(),
    )
    # Test
    question1 = "How do I reverse a string in Python?"
    question2 = "What is Langchain?"
    print("Branching Chain Result 1:", branch.invoke({"question": question1}))
    print("Branching Chain Result 2:", branch.invoke({"question": question2}))

def demo_debugging():
    """ Debugging a chain in Langchain v.1."""
    prompt = ChatPromptTemplate.from_template("Say hello to {name}.")
    chain = prompt | model | StrOutputParser()

    #Method1: Get the configuration of the chain
    print("Chain input schema:", chain.input_schema.model_json_schema())
    print("Chain output schema:", chain.output_schema.model_json_schema())

    #Method2 : Use with_config for tracing and debugging
    result = chain.with_config(run_name= "greeting_chain",
    trace=True).invoke({"name": "Alice"})
    print("Debugging Result:", result)
    
    #Method3: Inspect intermediate steps
    # Using RunnableLambda for custom logging
    print("------------- Step - 3: -----------")
    def log_step(x, step_name):
        print(f"Step {step_name} {type(x).__name__} : {str(x)[:100]}")
        return x
    
    debug_chain = (RunnableLambda(lambda inputs: log_step(inputs, "Input")) | 
                   prompt | 
                   RunnableLambda(lambda x: log_step(x, "After Prompt")) | 
                   model | 
                   RunnableLambda(lambda x: log_step(x, "After Model")) | 
                   StrOutputParser() | 
                   RunnableLambda(lambda x: log_step(x, "Final Output")))
    result = debug_chain.invoke({"name": "Bob"})
    print("\nDebugging Chain Result:", result)


if __name__ == "__main__":
    # demo_basic_chain()
    # demo_parallel_chain()
    # demo_parallel_chain_with_different_prompts()
    # demo_passthrough_chain()
    # demo_chain_branching()
    demo_debugging()
