from langchain_openai import OpenAIEmbeddings
# from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
import numpy as np
load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# free_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2") #384 dimensions

def embedding_test():
    # single test
    text = "This is a simple text to be embedded."
    embedding = embeddings.embed_query(text)
    print(len(embedding), "dimensions")
    # print(f"Embedding for the text: {embedding}")

    # multiple test
    embeds = embeddings.embed_documents([text, "This is another text to be embedded."])
    print(embeds)
    print(f"Embeddings for multiple texts: {len(embeds)}")
    for i, embed in enumerate(embeds):
        print(f"Embedding {i} has {len(embed)} dimensions")
        # print(f"Embedding {i} for the text: {embed}")

def free_embedding_test():
    # single test
    text = "This is a simple text to be embedded."
    embedding = free_embeddings.embed_query(text)
    print(len(embedding), "dimensions")
    # print(f"Embedding for the text: {embedding}")

    # multiple test
    embeds = free_embeddings.embed_documents([text, "This is another text to be embedded."])
    print(embeds)
    print(f"Embeddings for multiple texts: {len(embeds)}")
    for i, embed in enumerate(embeds):
        print(f"Embedding {i} has {len(embed)} dimensions")
        # print(f"Embedding {i} for the text: {embed}")


def embeddings_deep_dive_similarity():
    text = "What is machine learning?"
    single_embedding = embeddings.embed_query(text)
    print(f"Vector dimensions: {len(single_embedding)}")
    print(f"First 10 dimensions of the embedding: {single_embedding[:10]}")
    print(f"Vector norm: {np.linalg.norm(single_embedding)}")



if __name__ == "__main__":
    # embedding_test()
    # free_embedding_test()
    embeddings_deep_dive_similarity()