LLM Foundations: Understanding How Large Language Models Work
Introduction

Large Language Models (LLMs) have transformed the field of Artificial Intelligence (AI) by enabling machines to understand, generate, summarize, translate, and reason about human language. Popular systems such as ChatGPT, Gemini, Claude, LLaMA, and DeepSeek are all built upon the transformer architecture and trained on vast amounts of text data.

When a user asks ChatGPT a question, the model appears to understand language similarly to a human. However, underneath the surface, the model performs a series of mathematical operations involving tokenization, embeddings, attention mechanisms, neural networks, and probability calculations. These components work together to process the input and generate meaningful responses.

This report explains the foundations of LLMs, including how ChatGPT understands a question, how embeddings represent meaning, how attention enables context understanding, why transformers replaced recurrent neural networks (RNNs), and how LLMs generate the next word.

What is a Large Language Model (LLM)?

A Large Language Model is a deep learning model trained on massive collections of text data. It learns statistical patterns, grammar, context, facts, and relationships between words.

Examples of popular LLMs include:

ChatGPT (OpenAI)
Gemini (Google)
Claude (Anthropic)
LLaMA (Meta)
DeepSeek

These models are built using transformer architectures and contain millions or billions of parameters.

Main Capabilities

LLMs can perform tasks such as:

Text generation
Question answering
Summarization
Translation
Sentiment analysis
Code generation
Semantic search

The foundation of these abilities lies in understanding language patterns from training data.

How ChatGPT Understands a Question

Although ChatGPT appears to understand language like humans do, it actually processes text through several computational stages.

The workflow can be represented as:

User Question
      ↓
Tokenization
      ↓
Embeddings
      ↓
Transformer Layers
      ↓
Attention Processing
      ↓
Probability Calculation
      ↓
Generated Response

Let us examine each stage.

Step 1: Receiving the Input

Suppose the user asks:

What is Artificial Intelligence?

The model first receives the text as a sequence of characters.

At this stage, the model cannot directly work with words or letters.

The text must be converted into a numerical form.

Step 2: Tokenization

Tokenization is the process of splitting text into smaller units called tokens.

Example:

What is Artificial Intelligence?

may become:

["What", "is", "Artificial", "Intelligence", "?"]

Some tokenizers break words into subwords.

Example:

unbelievable

may become:

["un", "believ", "able"]

Each token receives a unique numerical ID.

Example:

What → 2054
is → 2003
Artificial → 7976
Intelligence → 4454

Now the text is represented numerically.

Step 3: Converting Tokens into Embeddings

The numerical IDs are transformed into embeddings.

Embeddings are dense numerical vectors that represent meaning.

Example:

Artificial Intelligence

might become:

[0.45, -0.23, 0.78, ...]

These vectors contain hundreds or thousands of dimensions.

Unlike simple word IDs, embeddings capture semantic information.

The model now has a meaningful representation of the text.

Step 4: Processing Through Transformer Layers

The embeddings are passed through multiple transformer layers.

Each layer performs:

Attention calculations
Feed-forward processing
Layer normalization
Residual connections

The purpose is to learn relationships between words and build contextual understanding.

Step 5: Context Understanding Through Attention

Attention enables the model to determine which words are important when interpreting a sentence.

Example:

The cat sat on the mat because it was tired.

The word:

it

should refer to:

cat

rather than:

mat

Attention allows the model to identify this relationship.

Step 6: Generating a Response

After processing the entire question, the model calculates probabilities for possible response tokens.

Example:

Artificial Intelligence is

Possible next tokens:

a → 75%
an → 10%
the → 5%
used → 3%

The model selects the most probable token and continues generating one token at a time.

This process repeats until a complete answer is produced.

How Embeddings Represent Meaning

Embeddings are one of the most important innovations in modern NLP.

They convert words, phrases, and sentences into numerical vectors that capture semantic relationships.

Traditional Word Representation

Earlier NLP systems used one-hot encoding.

Example:

Dog = [1,0,0]
Cat = [0,1,0]
Car = [0,0,1]

Problem:

The model sees all words as equally different.

It cannot understand that:

Dog
Cat

are more related than:

Dog
Car
Embedding Representation

Embeddings solve this problem.

Example:

Dog → [0.23, 0.51, -0.12]
Cat → [0.25, 0.48, -0.10]
Car → [-0.77, 0.11, 0.62]

The vectors for Dog and Cat are closer together.

This indicates semantic similarity.

Semantic Relationships

Embeddings capture meaningful relationships.

A famous example is:

King - Man + Woman ≈ Queen

The vector mathematics reflects semantic concepts.

Sentence Embeddings

Modern systems use sentence embeddings.

Example:

Sentence 1:

AI is changing the world.

Sentence 2:

Artificial Intelligence is transforming industries.

Even though the wording differs, their embeddings are very similar because their meanings are related.

Why Embeddings Matter

Embeddings enable:

Semantic search
Recommendation systems
Chatbots
Question answering
Retrieval-Augmented Generation (RAG)

Without embeddings, modern LLMs would not be able to understand meaning effectively.

How Attention Helps Models Understand Context

Attention is the core innovation behind transformer models.

It allows every word in a sentence to interact with every other word.

The Problem with Older Models

Consider the sentence:

The animal didn't cross the road because it was too tired.

To understand:

it

the model must remember:

animal

which appeared several words earlier.

Older architectures struggled with long-distance relationships.

Self-Attention

Self-attention enables a word to examine all other words in the sentence.

Each token creates:

Query (Q)
Key (K)
Value (V)

The model calculates how much attention each word should pay to other words.

Example

Sentence:

The student solved the problem because she studied hard.

The word:

she

should focus strongly on:

student

Attention assigns a higher weight to the relevant word.

Benefits of Attention
Better Context Understanding

Words can access information from the entire sentence.

Long-Range Dependency Handling

Relationships between distant words are captured effectively.

Parallel Processing

All words are processed simultaneously.

Improved Accuracy

The model understands context more accurately.

Why Transformers Replaced RNNs

Before transformers, most NLP systems used:

Recurrent Neural Networks (RNNs)
Long Short-Term Memory Networks (LSTMs)
Gated Recurrent Units (GRUs)

Although successful, these architectures had limitations.

How RNNs Work

RNNs process text sequentially.

Example:

I → love → learning → AI

Each word is processed one after another.

The hidden state carries information forward.

Problems with RNNs
Slow Training

Words must be processed sequentially.

Parallel computation is difficult.

Vanishing Gradient Problem

Information from earlier words may be lost.

Example:

The professor who teaches at the university that was founded many years ago...

The model may forget important earlier information.

Poor Long-Term Memory

Long sequences are difficult to manage effectively.

How Transformers Solved These Problems
Parallel Processing

All words are processed simultaneously.

Example:

I
love
learning
AI

are processed together.

Self-Attention

Every word can directly access every other word.

No information bottleneck exists.

Better Scalability

Transformers scale efficiently to billions of parameters.

Faster Training

Modern GPUs can process transformer architectures much more efficiently.

Comparison
Feature	RNN	Transformer
Processing	Sequential	Parallel
Speed	Slow	Fast
Long Context	Limited	Excellent
Scalability	Difficult	Easy
Attention	Limited	Core Feature
Modern LLM Usage	Rare	Standard

Because of these advantages, transformers have largely replaced RNNs in NLP.

How LLMs Generate the Next Word

One of the most fascinating aspects of LLMs is next-token prediction.

The model generates text one token at a time.

Training Objective

During training, the model learns:

Given previous words,
predict the next word.

Example:

The sky is

Possible predictions:

blue
dark
clear
beautiful

The model assigns probabilities.

Probability Distribution

Example:

blue = 65%
clear = 15%
dark = 10%
beautiful = 5%
other = 5%

The highest-probability token is selected.

Iterative Generation

Suppose the prompt is:

The future of AI is

Step 1:

The future of AI is bright

Step 2:

The future of AI is bright and

Step 3:

The future of AI is bright and full

The process continues until completion.

Sampling Methods

LLMs do not always choose the highest-probability token.

Different techniques include:

Greedy Decoding

Choose the most probable token.

Top-K Sampling

Choose from the top K candidates.

Top-P Sampling

Choose from the smallest set whose cumulative probability exceeds a threshold.

Temperature

Controls randomness.

Low temperature:

More deterministic

High temperature:

More creative
Putting Everything Together

The complete workflow of ChatGPT can be summarized as:

User Question
      ↓
Tokenization
      ↓
Token IDs
      ↓
Embeddings
      ↓
Transformer Layers
      ↓
Self-Attention
      ↓
Context Understanding
      ↓
Probability Calculation
      ↓
Next Token Prediction
      ↓
Generated Response

Each stage contributes to the model's ability to understand language and produce coherent answers.