from langchain_core.documents import Document


def load_sample_documents() -> list[Document]:
    """
    Load a diverse collection of sample documents
    covering AI, ML, GenAI, Retrieval, and Technology.
    """

    sample_data = [
        # 1. Artificial Intelligence
        (
            """
            Artificial Intelligence (AI) is a branch of computer science
            focused on developing machines that can perform tasks requiring
            human intelligence. These tasks include reasoning, learning,
            problem-solving, decision-making, perception, and language
            understanding. AI is used in healthcare, finance, education,
            robotics, transportation, and autonomous systems.
            """,
            "Artificial Intelligence",
            "John",
            2024,
            "artificial_intelligence.txt",
        ),
        # 2. Machine Learning
        (
            """
            Machine Learning (ML) is a subset of Artificial Intelligence
            that enables computers to learn patterns from data and make
            predictions without explicitly programming every rule.
            Machine learning systems improve their performance through
            experience and training data. Major approaches include
            supervised learning, unsupervised learning, and reinforcement
            learning.
            """,
            "Machine Learning",
            "David",
            2024,
            "machine_learning.txt",
        ),
        # 3. Supervised Learning
        (
            """
            Supervised Learning is a machine learning approach where
            models learn from labeled training data. Each training example
            contains input features and a known target output. Classification
            predicts categories, such as spam or not spam, while regression
            predicts numerical values, such as house prices. Common
            algorithms include Linear Regression, Decision Trees,
            Random Forests, and Support Vector Machines.
            """,
            "Machine Learning",
            "Alex",
            2024,
            "supervised_learning.txt",
        ),
        # 4. Unsupervised Learning
        (
            """
            Unsupervised Learning trains machine learning models using
            unlabeled data. The goal is to discover hidden patterns,
            structures, and relationships. Clustering groups similar
            data points, while dimensionality reduction simplifies
            datasets. Popular algorithms include K-Means, DBSCAN,
            Hierarchical Clustering, and Principal Component Analysis.
            """,
            "Machine Learning",
            "Michael",
            2024,
            "unsupervised_learning.txt",
        ),
        # 5. Reinforcement Learning
        (
            """
            Reinforcement Learning is a machine learning technique where
            an agent learns by interacting with an environment. The agent
            performs actions and receives rewards or penalties based on
            its behavior. Its objective is to maximize cumulative rewards.
            Important concepts include agents, environments, states,
            actions, policies, and rewards. Applications include robotics,
            game playing, and autonomous navigation.
            """,
            "Machine Learning",
            "Sarah",
            2025,
            "reinforcement_learning.txt",
        ),
        # 6. Deep Learning
        (
            """
            Deep Learning is a subset of Machine Learning that uses
            artificial neural networks with multiple layers to learn
            complex patterns from large datasets. It is particularly
            effective in image recognition, natural language processing,
            speech recognition, and autonomous driving. Deep learning
            frameworks include PyTorch and TensorFlow.
            """,
            "Deep Learning",
            "Sarah",
            2025,
            "deep_learning.txt",
        ),
        # 7. Neural Networks
        (
            """
            Neural Networks are computational models inspired by the
            structure of the human brain. They consist of interconnected
            artificial neurons organized into input, hidden, and output
            layers. Each connection has a weight, and neurons use
            activation functions to process information. Neural networks
            learn by adjusting weights during training using
            backpropagation and optimization algorithms.
            """,
            "Deep Learning",
            "Michael",
            2025,
            "neural_networks.txt",
        ),
        # 8. Natural Language Processing
        (
            """
            Natural Language Processing (NLP) is a field of AI that
            enables computers to understand, interpret, and generate
            human language. NLP applications include sentiment analysis,
            machine translation, text classification, question answering,
            named entity recognition, and chatbots. Common techniques
            include tokenization, stemming, lemmatization, and embeddings.
            """,
            "Natural Language Processing",
            "Emma",
            2025,
            "natural_language_processing.txt",
        ),
        # 9. Computer Vision
        (
            """
            Computer Vision is a field of Artificial Intelligence that
            enables computers to interpret and understand visual
            information from images and videos. Common tasks include
            image classification, object detection, image segmentation,
            and facial recognition. Applications include medical imaging,
            autonomous vehicles, surveillance, and industrial inspection.
            """,
            "Computer Vision",
            "Daniel",
            2025,
            "computer_vision.txt",
        ),
        # 10. Speech Recognition
        (
            """
            Speech Recognition is an AI technology that converts spoken
            language into text. It uses acoustic models, language models,
            and machine learning techniques to understand human speech.
            Applications include voice assistants, automatic transcription,
            accessibility tools, and voice-controlled systems. Modern
            speech recognition often uses deep neural networks.
            """,
            "Speech AI",
            "Olivia",
            2025,
            "speech_recognition.txt",
        ),
        # 11. Generative AI
        (
            """
            Generative AI is a category of Artificial Intelligence that
            creates new content based on patterns learned from training
            data. It can generate text, images, audio, video, and computer
            code. Common technologies include Large Language Models,
            diffusion models, and generative adversarial networks.
            Applications include content creation, software development,
            research assistance, and creative design.
            """,
            "Generative AI",
            "James",
            2025,
            "generative_ai.txt",
        ),
        # 12. Large Language Models
        (
            """
            Large Language Models (LLMs) are AI models trained on large
            amounts of text to understand and generate human language.
            They can perform summarization, translation, question answering,
            text generation, and reasoning tasks. LLMs generate responses
            by predicting subsequent tokens based on context. Examples
            include GPT-style models, Claude, and Gemini.
            """,
            "Generative AI",
            "Sophia",
            2025,
            "large_language_models.txt",
        ),
        # 13. Transformers
        (
            """
            Transformers are deep learning architectures widely used
            in modern NLP and Generative AI. Their key innovation is
            the attention mechanism, which allows models to identify
            relationships between different tokens in a sequence.
            Important components include self-attention, positional
            encoding, feed-forward networks, and attention heads.
            Transformers are the foundation of many modern LLMs.
            """,
            "Deep Learning",
            "William",
            2025,
            "transformers.txt",
        ),
        # 14. Prompt Engineering
        (
            """
            Prompt Engineering is the process of designing effective
            instructions for Large Language Models. A good prompt
            provides clear context, specific tasks, constraints, and
            expected output formats. Techniques include role prompting,
            few-shot prompting, zero-shot prompting, chain-of-thought
            prompting, and structured output prompting. It helps improve
            the relevance and quality of model responses.
            """,
            "Generative AI",
            "Sophia",
            2025,
            "prompt_engineering.txt",
        ),
        # 15. Embeddings
        (
            """
            Embeddings are numerical vector representations of text,
            images, or other data. They capture semantic information
            and relationships between different inputs. Similar
            meanings generally produce vectors that are close in
            embedding space. Embeddings are important for semantic
            search, recommendation systems, clustering, and Retrieval
            Augmented Generation applications.
            """,
            "AI Retrieval",
            "David",
            2025,
            "embeddings.txt",
        ),
        # 16. Vector Databases
        (
            """
            Vector Databases store and search high-dimensional vector
            embeddings efficiently. They support similarity search to
            identify data points that are semantically related to a query.
            Common similarity measures include cosine similarity,
            Euclidean distance, and dot product. Vector databases such
            as ChromaDB and FAISS are used in semantic search and RAG
            applications.
            """,
            "AI Retrieval",
            "Alex",
            2025,
            "vector_databases.txt",
        ),
        # 17. Retrieval Augmented Generation
        (
            """
            Retrieval Augmented Generation (RAG) combines information
            retrieval with Large Language Models. First, relevant
            documents are retrieved from an external knowledge source.
            The retrieved information is then provided as context to
            an LLM, which generates an answer grounded in that context.
            RAG helps improve factual relevance and provides access
            to information outside the model's training data.
            """,
            "AI Retrieval",
            "John",
            2025,
            "rag.txt",
        ),
        # 18. Semantic Search
        (
            """
            Semantic Search retrieves information based on the meaning
            and intent of a query rather than relying only on exact
            keyword matches. It commonly uses embedding models to
            convert queries and documents into vectors. Similarity
            search identifies relevant results even when the query
            uses different words from the original document.
            """,
            "Information Retrieval",
            "Michael",
            2025,
            "semantic_search.txt",
        ),
        # 19. Keyword Search and BM25
        (
            """
            Keyword Search retrieves documents by matching important
            words and terms in a user's query. BM25 is a popular
            ranking algorithm that evaluates document relevance using
            term frequency, inverse document frequency, and document
            length normalization. Unlike semantic search, keyword
            retrieval focuses primarily on lexical matching.
            It is useful for exact names, technical terms, and identifiers.
            """,
            "Information Retrieval",
            "Daniel",
            2025,
            "keyword_search_bm25.txt",
        ),
        # 20. Hybrid Search
        (
            """
            Hybrid Search combines semantic retrieval and keyword
            retrieval to improve search quality. Semantic retrieval
            captures conceptual similarity, while keyword retrieval
            identifies exact term matches. Their results can be
            combined using Reciprocal Rank Fusion (RRF) or other
            ranking strategies. Hybrid search is useful when both
            meaning and exact terminology are important.
            """,
            "Information Retrieval",
            "David",
            2025,
            "hybrid_search.txt",
        ),
        # 21. AI Agents
        (
            """
            AI Agents are systems that use language models or other
            decision-making mechanisms to perform tasks autonomously.
            They can interpret instructions, plan actions, use tools,
            observe results, and continue working toward a goal.
            Agent systems may use memory, planning, tool calling,
            and external APIs to complete multi-step tasks.
            """,
            "AI Agents",
            "Emma",
            2025,
            "ai_agents.txt",
        ),
        # 22. Tool Calling
        (
            """
            Tool Calling allows an AI model to request external
            functions or services to perform specific operations.
            Tools may access APIs, search the web, calculate values,
            query databases, or execute application functions.
            The model identifies when a tool is needed and provides
            structured arguments. The application executes the tool
            and returns its result to the model.
            """,
            "AI Agents",
            "William",
            2025,
            "tool_calling.txt",
        ),
        # 23. Python Programming
        (
            """
            Python is a high-level programming language known for
            its readable syntax and large ecosystem of libraries.
            It is widely used in web development, automation,
            data science, machine learning, and Artificial Intelligence.
            Popular libraries include NumPy, Pandas, Matplotlib,
            Scikit-learn, PyTorch, and LangChain.
            """,
            "Programming",
            "Alex",
            2025,
            "python.txt",
        ),
        # 24. Data Science
        (
            """
            Data Science combines statistics, programming, mathematics,
            and domain knowledge to extract useful insights from data.
            Its workflow commonly includes data collection, cleaning,
            exploration, visualization, feature engineering, modeling,
            and evaluation. Tools such as Python, Pandas, NumPy,
            Matplotlib, and Scikit-learn support data science workflows.
            """,
            "Data Science",
            "Olivia",
            2025,
            "data_science.txt",
        ),
        # 25. Model Training and Evaluation
        (
            """
            Machine Learning Model Training is the process of teaching
            an algorithm to identify patterns using training data.
            Data is commonly divided into training, validation, and
            testing sets. Model performance is evaluated using metrics
            such as accuracy, precision, recall, F1-score, and mean
            squared error. Cross-validation helps estimate how well
            a model generalizes to unseen data.
            """,
            "Machine Learning",
            "Sarah",
            2025,
            "model_training_evaluation.txt",
        ),
        # 26. Fine-Tuning
        (
            """
            Fine-Tuning is the process of adapting a previously
            pretrained machine learning model to a specific task
            or domain using additional training data. It can improve
            performance for specialized applications without
            training an entire model from scratch. Common approaches
            include full fine-tuning and parameter-efficient
            techniques such as LoRA.
            """,
            "Generative AI",
            "James",
            2025,
            "fine_tuning.txt",
        ),
        # 27. Tokenization
        (
            """
            Tokenization is the process of splitting text into smaller
            units called tokens. Depending on the tokenizer, tokens
            may represent words, subwords, characters, or punctuation.
            Large Language Models process token sequences rather than
            complete sentences directly. Tokenization affects model
            input length, context windows, and API usage costs.
            """,
            "Natural Language Processing",
            "Sophia",
            2025,
            "tokenization.txt",
        ),
        # 28. Cloud Computing
        (
            """
            Cloud Computing provides computing resources such as
            servers, storage, databases, and networking through
            internet-based services. It allows organizations to
            scale infrastructure without managing all physical
            hardware themselves. Common service models include
            Infrastructure as a Service, Platform as a Service,
            and Software as a Service.
            """,
            "Technology",
            "Daniel",
            2024,
            "cloud_computing.txt",
        ),
        # 29. Cybersecurity
        (
            """
            Cybersecurity focuses on protecting computer systems,
            networks, applications, and data from unauthorized access
            and digital attacks. Important areas include network
            security, encryption, authentication, access control,
            vulnerability management, and threat detection.
            Machine learning can help identify suspicious activity
            and unusual patterns in security data.
            """,
            "Technology",
            "Michael",
            2024,
            "cybersecurity.txt",
        ),
        # 30. SQL and Databases
        (
            """
            SQL is a language used to manage and query relational
            databases. It supports operations such as SELECT, INSERT,
            UPDATE, and DELETE. Relational databases organize data
            into tables containing rows and columns. Important
            concepts include primary keys, foreign keys, joins,
            indexes, and database normalization. SQL databases
            are widely used in business applications and analytics.
            """,
            "Database Technology",
            "John",
            2024,
            "sql_databases.txt",
        ),
    ]

    documents = [
        Document(
            page_content=content.strip(),
            metadata={
                "category": category,
                "author": author,
                "year": year,
                "source": source,
            },
        )
        for content, category, author, year, source in sample_data
    ]

    return documents
