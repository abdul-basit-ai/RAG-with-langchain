<div align="center">

# Retrieval-Augmented QA for Hugging Face Documentation

**A LangChain notebook that makes the retrieved context visible.**

</div>

> **Problem.** How can a language model answer a question about a documentation library and show which passages it used?
>
> **Answer.** Embed the documentation chunks, retrieve candidates with FAISS, and optionally rerank them with ColBERT. A 4-bit Zephyr model receives the selected text and the question. The notebook prints the answer alongside the passages it supplied to the model.

<div align="center">

[Open the notebook and saved outputs](rag_jupyter_with_results.ipynb) · [Read the RAG and BERT notes](RAG%20%26%20BERT.pdf)

</div>

## From a question to an answer

```mermaid
flowchart LR
    docs["Hugging Face documentation"] --> chunks["Token-aware chunks<br/>512-token target · 10% overlap"]
    chunks --> index["gte-small embeddings<br/>FAISS index"]
    question["User question"] --> search["Similarity search"]
    index --> search
    search --> select["30 candidates → up to 5 snippets<br/>Optional ColBERT reranking"]
    select --> context["Question + numbered text snippets"]
    question --> context
    context --> reader["Zephyr 7B Beta<br/>4-bit inference"]
    reader --> result["Generated answer + selected passages"]

    classDef source fill:#dcebf7,stroke:#376587,color:#132a3c
    classDef retrieval fill:#dcf4eb,stroke:#31806e,color:#163e35
    classDef generation fill:#f9ecd4,stroke:#946625,color:#452d0e
    class docs,question source
    class chunks,index,search,select retrieval
    class context,reader,result generation
```

The notebook starts with character-based chunking, plots the token-length distribution, then builds a deduplicated index using tokenizer-aware chunks. A saved PaCMAP plot shows the query alongside the document embeddings. The reader receives chunk text in the prompt. The vectors are used for search. [Inspect the indexing and projection cells](rag_jupyter_with_results.ipynb)

## Worked example

**Question.** How do you create a Transformers pipeline object?

| Saved notebook stage | What the output shows |
| :--- | :--- |
| Initial FAISS lookup | The first retrieved passage comes from the Transformers quick tour. |
| First generation | The model interprets the question as asking how to implement a custom pipeline class. |
| Final example with ColBERT | The model demonstrates the existing `pipeline()` API. The printed context includes matching examples for object detection and sentiment analysis. |

The example shows how the supplied context can affect what the model answers. The notebook uses sampled generation for one question. Measuring accuracy or a reranking benefit would require a controlled comparison across a question set. The numbered snippets are positions in the prompt. The final function returns their text and drops the original URL metadata. [See the saved answers and passages](rag_jupyter_with_results.ipynb)

## Run or inspect

- **Inspect the saved run.** The notebook contains the chunk-length plots, the embedding projection, retrieved passages, and generated answers. You can read the saved answer and passages without downloading models. The interactive projection can be viewed in a notebook frontend that renders Plotly output.
- **Rerun the notebook.** Open it in a GPU-enabled Colab or Jupyter runtime and run the cells in order. The setup cell installs the dependencies. Subsequent cells download the `m-ric/huggingface_doc` corpus and model weights. Package versions are unpinned, and the saved run records LangChain deprecation warnings.
- **Read the source export.** [`Rag_main.py`](Rag_main.py) is a Colab export that includes `!pip` notebook syntax. Use the notebook as the runnable entry point.

The workflow follows Aymeric Roucher’s [Hugging Face Open-Source AI Cookbook example](https://huggingface.co/learn/cookbook/en/advanced_rag). This repository collects the walkthrough, saved run, and accompanying notes.
