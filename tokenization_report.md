Tokenization Experiment Report
Introduction

Tokenization is the process of breaking text into smaller units called tokens. These tokens are then converted into numerical IDs so that transformer models can process them.

In this experiment, the Hugging Face BERT tokenizer (bert-base-uncased) was used to:

Convert text into tokens.
Convert tokens into token IDs.
Decode token IDs back into text.
Compare token counts for different types of input.
1. Short Sentence
Input
Artificial Intelligence is amazing.
Observation

The tokenizer splits the sentence into a small number of tokens because it contains only a few words.

Example Tokens
['artificial', 'intelligence', 'is', 'amazing', '.']
Token Count
5
Analysis

Short sentences generate fewer tokens and require less computational effort for transformer models.

2. Long Paragraph
Input

A paragraph describing Artificial Intelligence and its applications.

Observation

The paragraph is broken into many tokens because it contains multiple sentences and more vocabulary.

Example
artificial
intelligence
is
transforming
industries
across
the
world
...
Token Count
Approximately 25–40 tokens

(Exact count depends on tokenizer version.)

Analysis

Longer text produces more tokens, which increases memory usage and processing time.

3. Programming Code
Input
def add(a, b):
    return a + b
Observation

The tokenizer treats programming symbols and keywords as separate tokens.

Example Tokens
['def',
 'add',
 '(',
 'a',
 ',',
 'b',
 ')',
 ':',
 'return',
 'a',
 '+',
 'b']
Token Count

Usually more than expected because punctuation and operators become separate tokens.

Analysis

Programming code often generates many tokens because symbols such as:

(
)
:
+
=
,

are tokenized individually.

Comparison of Token Counts
Input Type	Approximate Token Count
Short Sentence	5
Long Paragraph	25–40
Programming Code	15–25
Key Findings
Short Sentences
Generate fewer tokens.
Faster processing.
Lower memory consumption.
Long Paragraphs
Generate more tokens.
Require more computation.
Provide richer context to the model.
Programming Code
Symbols and operators are treated as separate tokens.
Token count can increase quickly.
Specialized code models often use custom tokenizers.
Why Tokenization Is Important

Transformer models cannot directly understand text. They work with numerical representations.

The tokenization process follows:

Text
   ↓
Tokens
   ↓
Token IDs
   ↓
Embeddings
   ↓
Transformer Model

Without tokenization, models like BERT, GPT, and LLaMA would not be able to process natural language.