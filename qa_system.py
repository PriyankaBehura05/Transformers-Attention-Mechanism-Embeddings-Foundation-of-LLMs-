from transformers import pipeline

# Load pre-trained Question Answering model
qa_pipeline = pipeline(
    "question-answering",
    model="distilbert-base-cased-distilled-squad"
)

# Knowledge Context
context = """
Python is a programming language created by Guido van Rossum.
It is widely used in AI, web development, automation, and data science.
"""

# Questions
questions = [
    "Who created Python?",
    "Where is Python used?"
]

# Answer each question
for question in questions:
    result = qa_pipeline(
        question=question,
        context=context
    )

    print("\n" + "=" * 50)
    print("Question :", question)
    print("Answer   :", result["answer"])
    print("Confidence Score :", round(result["score"], 4))