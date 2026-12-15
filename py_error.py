
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from sentence_transformers import CrossEncoder

# Python error database with IDs
documents = [
    Document(page_content="ERR1001 ModuleNotFoundError: No module named pandas. Solution: Install pandas using pip install pandas."),
    Document(page_content="ERR1002 ModuleNotFoundError: No module named numpy. Solution: Install numpy using pip install numpy."),
    Document(page_content="ERR1003 ImportError: cannot import name. Solution: Check the imported function name and module."),
    Document(page_content="ERR1004 NameError: name x is not defined. Solution: Define the variable before using it."),
    Document(page_content="ERR1005 TypeError: unsupported operand type. Solution: Check data types before performing operations."),
    Document(page_content="ERR1006 ValueError: invalid literal for int. Solution: Check input before converting it into an integer."),
    Document(page_content="ERR1007 IndexError: list index out of range. Solution: Check list length and use a valid index."),
    Document(page_content="ERR1008 KeyError: missing dictionary key. Solution: Check whether the dictionary contains the requested key."),
    Document(page_content="ERR1009 ZeroDivisionError: division by zero. Solution: Make sure the denominator is not zero."),
    Document(page_content="ERR1010 FileNotFoundError: file does not exist. Solution: Check the file path and filename.")
]

# Initialize embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Create vector database
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)

# Vector search
vector_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

# BM25 keyword search
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 5

# Search query
query = "ModuleNotFoundError"

# Retrieve documents
vector_results = vector_retriever.invoke(query)
bm25_results = bm25_retriever.invoke(query)

# Combine results and remove duplicates
combined_results = list({
    doc.page_content: doc
    for doc in vector_results + bm25_results
}.values())

# Load Cross Encoder
reranker = CrossEncoder(
    "BAAI/bge-reranker-base"
)

# Create query-document pairs
pairs = [
    [query, doc.page_content]
    for doc in combined_results
]

# Calculate relevance scores
scores = reranker.predict(pairs)

# Combine scores and documents
ranked_results = sorted(
    zip(scores, combined_results),
    key=lambda x: x[0],
    reverse=True
)

# Display results
print("\nHYBRID SEARCH WITH RERANKING")

for rank, (score, doc) in enumerate(ranked_results, start=1):
    print("\nRank:", rank)
    print("Score:", round(float(score), 4))
    print("Error ID:", doc.page_content.split()[0])
    print("Content:", doc.page_content)
