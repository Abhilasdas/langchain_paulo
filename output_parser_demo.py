from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    MessagesPlaceholder
)
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import (
    StrOutputParser,
    JsonOutputParser,
    PydanticOutputParser
)
from dotenv import load_dotenv
from pydantic import BaseModel, Field
load_dotenv()  # Load environment variables from .env file



def demo_output_parser():
    """
    Demonstrates the usage of output parsers in Langchain.
    """
    parser = StrOutputParser()
    # prompt = ChatPromptTemplate.from_messages([("system", "You are a helpful assistant."), ("human", "write a short poem about {topic}.")])
    
    prompt = ChatPromptTemplate.from_template("write a short poem about {topic}.")
    llm_model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    chain = prompt | llm_model | parser
    response = chain.invoke({"topic": "the beauty of nature"})
    print("\nOutput parser response:", response)


def demo_json_output_parser():
    """
    Demonstrates the usage of JSON output parsers in Langchain.
    """
    parser = JsonOutputParser()
    prompt = ChatPromptTemplate.from_template("Return a JSON object with 'name' and 'age' for {description}.")
    llm_model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    chain = prompt | llm_model | parser
    response = chain.invoke({"description": "a 25-year-old  developer named Alice"})
    print("\nJSON Output parser response:", response)

def pydantic_output_parser_demo():
    """
    Demonstrates the usage of Pydantic output parsers in Langchain.
    """
    from pydantic import BaseModel

    class Person(BaseModel):
        name: str = Field(..., description="The name of the person")
        age: int = Field(..., description="The age of the person")

    parser = PydanticOutputParser(pydantic_object=Person)
    prompt = ChatPromptTemplate.from_template(
        "Return a JSON object with 'name' and 'age' for {description}."
        ).partial(
            format_instructions=parser.get_format_instructions()
        )
    llm_model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    chain = prompt | llm_model | parser
    response = chain.invoke({"description": "a 30-year-old engineer named Bob"})
    print("\nPydantic Output parser response:", response)

def structured_output_parser_demo():
    """
    Demonstrates the usage of structured output parsers in Langchain.
    """
    from pydantic import BaseModel

    class MovieReview(BaseModel):
        title: str = Field(..., description="The title of the movie")
        review: str = Field(..., description="The review of the movie")
        rating: int = Field(..., description="The rating of the movie out of 10")
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    #Bind the schema to the output parser
    structured_model = llm.with_structured_output(MovieReview)
    result = structured_model.invoke("Write a review for the movie 'Inception' with a rating out of 10.")
    print("\nStructured Output parser response:", result) 

def demo_complex_schema():
    """
    Demonstrates the usage of complex schema in Langchain.
    """
    class Address(BaseModel):
        street: str
        city: str
        country: str

    class Company(BaseModel):
        name: str
        industry: str
        employee_count: int
        headquarters: Address
        products: list[str]

    model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    structured_model = model.with_structured_output(Company)
    prompt = ChatPromptTemplate.from_template("Extract company information from the following text: {text}")
    chain = prompt | structured_model
    result = chain.invoke({"text":
        "Generate a company profile for a tech startup named 'TechNova' based in San Francisco, USA."
        "The company operates in the software industry, has 50 employees, and produces innovative software solutions."
    })
    print(f"Company Name: {result.name}")
    print(f"Industry: {result.industry}")
    print(f"Employee Count: {result.employee_count}")
    print(f"Headquarters: {result.headquarters.street}, {result.headquarters.city}, {result.headquarters.country}")
    print(f"Products: {', '.join(result.products)}")

def exercise_strucutred_extraction():
    """
    Excercise: Demonstrates the usage of structured extraction in Langchain.
    Create a schema and chain that extracts:
    - Movie title
    - Year released
    - Director
    - Main actors(list)
    - Genre
    - Rating(1-10)

    Test with the following text:
    "The Shawshank Redemption is a 1994 drama film directed by Frank Darabont. The film stars Tim Robbins and Morgan Freeman. It is based on the Stephen King novella 'Rita Hayworth and Shawshank Redemption'. The movie is widely regarded as one of the greatest films of all time and has a rating of 9.3/10 on IMDb."
    """

if __name__ == "__main__":
    # demo_output_parser()
    # demo_json_output_parser()
    # pydantic_output_parser_demo()
    # structured_output_parser_demo()
    demo_complex_schema()

