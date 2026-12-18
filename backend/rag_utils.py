
from langchain_openai import ChatOpenAI
import os

def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    """
    Performs semantic similarity search over the FAISS vector database.

    Parameters:
        query (str): The search phrase or question entered by the hotel staff.
        k (int): Number of closest vector matches to retrieve (defaults to 2).
        vectorstore (FAISS): Loaded FAISS instance containing document embeddings.

    Returns:
        list[str]: Formatting of matched document chunks along with source metadata.
    """
    # Query the database to get top-k matches based on cosine similarity
    results = vectorstore.similarity_search(query, k=k)

    # Format each chunk to explicitly separate content and metadata for prompt safety
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

def generate(query, retrieved_chunks, model) -> str:
    """
    Constructs a structured context-grounded prompt and invokes the generator LLM.

    Parameters:
        query (str): Original user question.
        retrieved_chunks (list): Contextual text snippets retrieved from the vector index.
        model (ChatOpenAI): Configured OpenAI-compatible LLM instance.

    Returns:
        str: Grounded response adhering strictly to the retrieval context.
    """
    prompt = f"""
    You are an AI assistant answering guest policy queries for hotel staff at AuroraStay Hotels using
    only the information provided in the retrieved hotel policy documentation.

    User Query:
    {query}

    Retrieved AuroraStay Documentation:
    {retrieved_chunks}

    Rules:
    1. Answer the question using only information explicitly supported by the
      retrieved documentation.

    2. Do not use outside knowledge, assumptions, or information that is not
      present in the retrieved documentation.

    3. Answer the user's specific question directly and completely.

    4. When the documentation provides steps, workflows, processes, or fee tables, present them clearly and in the
      correct order.

    5. Preserve important hotel-specific details such as:
      - Rate plans (Flexible, Advance Purchase, Promotional, Group, etc.)
      - Cancellation deadlines and fee structures
      - Specific hotel names, room types, and check-in/out guidelines
      - Refund conditions and dispute workflows
      - Pet, parking, smoking, and service animal policies
      - Limits, conditions, and exceptions

    6. Do not invent policies, fees, exceptions, timelines, or procedures.

    7. If the documentation mentions prerequisites or conditions required for
      a policy or workflow, include them when relevant to the question.

    8. If the retrieved documentation does not contain enough information to
      answer the question, respond exactly with:

      "The available documents do not contain enough information to answer this question."

    9. If the retrieved documentation contains conflicting information, clearly
      identify the conflict rather than choosing an answer based on outside
      knowledge.

    10. Do not include unrelated information from the retrieved documentation.

    11. Keep the response concise, clear, and easy to understand.

    Answer:
    """
    return model.invoke(prompt)

def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None,
    openai_api_key=None,
    openai_api_base=None
):
    """
    Executes the entire RAG pipeline from retrieval to text generation.

    Parameters:
        query (str): The search query.
        k (int): Number of context chunks to fetch.
        model_name (str): LLM model family (defaults to 'gpt-4o-mini').
        temperature (float): Controls generation randomness (0.0 for deterministic outputs).
        top_p (float): Controls token diversity selection.
        max_tokens (int): Caps output length.
        vectorstore: The active vector storage instance.
        openai_api_key: Optional API key override.
        openai_api_base: Optional API base URL override.
    """
    # Resolve API credentials securely, using overrides or falling back to system environment variables
    api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
    api_base = openai_api_base or os.getenv('OPENAI_API_BASE')

    # Instantiate the chat client
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=api_key,
        openai_api_base=api_base
    )

    # Step 1: Retrieve context chunks
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)

    # Step 2: Generate response grounded strictly in the context
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
