import os
from dotenv import load_dotenv
from openai import OpenAI

from .hybrid_search import HybridSearch
from .search_utils import(
    DEFAULT_SEARCH_LIMIT,
    RRF_K,
    SEARCH_MULTIPLIER,
    load_movies
)

load_dotenv()
api_key = os.environ.get("OPENROUTER_API_KEY")
if not api_key:
    raise ValueError("OPENROUTER_API_KEY not set")

client = OpenAI(base_url = "https://openrouter.ai/api/v1", api_key = api_key)
model = "openrouter/free"

def generate_citations(search_results,query, limit = 5)->str:
    context = ""
    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"
    prompt = f"""Answer the query below and give information based on the provided documents.

    The answer should be tailored to users of Webflyx, a movie streaming service.
    If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

    Query: {query}

    Documents:
    {context}

    Instructions:
    - Provide a comprehensive answer that addresses the query
    - Cite sources in the format [1], [2], etc. when referencing information
    - If sources disagree, mention the different viewpoints
    - If the answer isn't in the provided documents, say "I don't have enough information"
    - Be direct and informative

    Answer:"""
    response = client.chat.completions.create(
                model = model, messages = [{"role":"user","content":prompt}]
            )
    return (response.choices[0].message.content or "").strip()

def generate_summary(search_results, query, limit = 5) ->str:
    context = ""
    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"

    prompt = f"""Provide information useful to the query below by synthesizing data from multiple search results in detail.

    The goal is to provide comprehensive information so that users know what their options are.
    Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.

    This should be tailored to Webflyx users. Webflyx is a movie streaming service.

    Query: {query}

    Search results:
    {context}

    Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:"""

    response = client.chat.completions.create(
            model = model, messages = [{"role":"user","content":prompt}]
        )
    return (response.choices[0].message.content or "").strip()

def generate_answer(search_results, query, limit = 5)->str:
    context = ""
    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"
    
    prompt = f"""Answer the query below and give information based on the provided documents.

    The answer should be tailored to users of Webflyx, a movie streaming service.
    If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

    Query: {query}

    Documents:
    {context}

    Instructions:
    - Provide a comprehensive answer that addresses the query
    - Cite sources in the format [1], [2], etc. when referencing information
    - If sources disagree, mention the different viewpoints
    - If the answer isn't in the provided documents, say "I don't have enough information"
    - Be direct and informative

    Answer:"""

    response = client.chat.completions.create(
        model = model, messages = [{"role":"user","content":prompt}]
    )
    return (response.choices[0].message.content or "").strip()

def generate_answer_for_question(search_results, query, limit = 5)->str:
    context = ""
    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"
    
    prompt = f"""Answer the user's question based on the provided movies that are available on Webflyx, a streaming service.

    Question: {query}

    Documents:
    {context}

    Instructions:
    - Answer questions directly and concisely
    - Be casual and conversational
    - Don't be cringe or hype-y
    - Talk like a normal person would in a chat conversation

    Answer:"""

    response = client.chat.completions.create(
        model = model, messages = [{"role":"user","content":prompt}]
        )
    return (response.choices[0].message.content or "").strip()

def rag(query, limit=DEFAULT_SEARCH_LIMIT):
    movies=load_movies()
    hybrid_search = HybridSearch(movies)
    search_results = hybrid_search.rrf_search(
        query,k=RRF_K,limit = limit*SEARCH_MULTIPLIER
    )

    if not search_results:
        return {
            "query":query,
            "search_results":[],
            "error":"No results found"
        }

    answer = generate_answer(search_results,query,limit)
    return {
        "query":query,
        "search_results":search_results[:limit],
        "answer":answer,
    }

def rag_command(query):
    return rag(query)

def summarize(query, limit=DEFAULT_SEARCH_LIMIT):
    movies=load_movies()
    hybrid_search = HybridSearch(movies)
    search_results = hybrid_search.rrf_search(
        query,k=RRF_K,limit = limit*SEARCH_MULTIPLIER
        )
    
    if not search_results:
        return {
        "query":query,
        "search_results":[],
        "error":"No results found"
        }
    answer = generate_summary(search_results,query,limit)
    return {
        "query":query,
        "search_results":search_results[:limit],
        "answer":answer,
        }

def summarize_command(query):
    return summarize(query)

def citations(query, limit = DEFAULT_SEARCH_LIMIT):
    movies=load_movies()
    hybrid_search = HybridSearch(movies)
    search_results = hybrid_search.rrf_search(
        query,k=RRF_K,limit = limit*SEARCH_MULTIPLIER
        )
    
    if not search_results:
        return {
        "query":query,
        "search_results":[],
        "error":"No results found"
        }
    answer = generate_citations(search_results,query,limit)
    return {
        "query":query,
        "search_results":search_results[:limit],
        "answer":answer,
        }

def citations_command(query):
    return citations(query)

def question(query, limit = DEFAULT_SEARCH_LIMIT):
    movies=load_movies()
    hybrid_search = HybridSearch(movies)
    search_results = hybrid_search.rrf_search(
        query,k=RRF_K,limit = limit*SEARCH_MULTIPLIER
        )
    
    if not search_results:
        return {
        "query":query,
        "search_results":[],
        "error":"No results found"
        }
    answer = generate_answer_for_question(search_results,query,limit)
    return {
        "query":query,
        "search_results":search_results[:limit],
        "answer":answer,
        }

def question_command(query):
    return question(query)
