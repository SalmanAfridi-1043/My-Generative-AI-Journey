import re


# 1. Query Processing Function
def process_query(query: str) -> str:

    # Check empty input
    if not query or not query.strip():
        raise ValueError("Query cannot be empty!")

    # Remove unnecessary spaces
    query = query.strip()

    # Replace multiple spaces with a single space
    query = re.sub(r"\s+", " ", query)

    # Return processed query
    return query


# 2. Original User Query
user_query = "   WHAT IS    MACHINE LEARNING???   "
# user_query = "     Explain      Artificial Intelligence    "


# 3. Process Query
processed_query = process_query(user_query)


# 4. Display Results
print("\nOriginal Query:", repr(user_query))
print("\nProcessed Query:", repr(processed_query))
print()


# Query Processing means preparing a user's question before sending it to a retriever.
