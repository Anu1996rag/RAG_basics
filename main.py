import json
from typing import List

# Unstructured for document parsing
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

# Langchain Components
from langchain_core.documents import Document
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage

# Step 1 : Partition given file into sections, title
def partition_document(file_path):
    print("Partitioning document : {}".format(file_path))

    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res", # use most accurate (but slower) method of extraction
        infer_table_structure=True, # keep tables in structured HTML format
        extract_image_block_types=["Image"], # grab images found
        extract_image_block_to_payload=True, # store images as base64 data
    )

    print("Extracted elements : {}".format(len(elements)))
    return elements

def create_chunks_by_title(elements):
    print("Creating chunks by title")

    chunks = chunk_by_title(
        elements=elements,
        max_characters=3000, # hard - limit set per chunk
        new_after_n_chars=2400, # try to start new chunk after 2400 characters
        combine_text_under_n_chars=500, # if chunk is less than 500 characters, merge them with neighbors
    )

    print(f"{len(chunks)} chunks created")
    return chunks

def separate_content_types(chunk):
    """Analyze what types of content are in a chunk"""
    content_data = {
        "text": chunk.text,
        "tables":[],
        "images": [],
        "types":["text"]
    }

    # Check for tables and images in original elements
    if hasattr(chunk,'metadata') and hasattr(chunk.metadata,'orig_elements'):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__

            # handling tables
            if element_type == "Table":
                content_data["types"].append("table")
                table_data = getattr(element.metadata,"text_as_html", element.text)
                content_data["tables"].append(table_data)

            # handling images
            elif element_type == "Image":
                if hasattr(element, 'metadata') and hasattr(element.metadata, "image_base64"):
                    content_data["types"].append("image")
                    content_data["images"].append(element.metadata.image_base64)

    content_data["types"] = list(set(content_data["types"]))
    return content_data

def create_ai_enhanced_summary(text: str, tables: List[str], images: List[str]) -> str:
    """Create AI-enhanced summary for mixed content"""
    try:
        llm = OllamaLLM(model="llama3.2:1b")

        # building the text prompt
        prompt = f"""
        You are creating a searchable description for the document content retrieval.

        CONTENT TO ANALYZE:
        TEXT CONTENT:
        {text}
        """

        # Adding tables if present
        if tables:
            prompt += "TABLES:\n"

            for i, table in enumerate(tables):
                prompt += f"Table:{i+1}\n{table}\n\n"

                prompt += """
                YOUR TASK:
                Generate a comprehensive, searchable description which covers:
                1. Key facts, numbers, data points from the text and tables
                2. Main topics and concepts discussed
                3. Questions that this content could answer
                4. Visual Content Analysis (charts, diagram, patterns in images)

                Make it detailed and searchable.

                SEARCHABLE DESCRIPTION:
                """
        message_content = [{
            "type": "text",
            "text": prompt,
        }]

        # Add images to message
        if images:
            for image_base64 in images:
                message_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    })
        # send message to AI and get response
        message = HumanMessage(content=message_content)
        response = llm.invoke([message])
        return response
    except Exception as e:
        print(f" ❌ AI summary failed: {e}")
        # Fallback to simple summary
        summary = f"{text[:300]}..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary


def summarise_chunks(chunks):
    """Process all chunks with AI Summaries"""
    print("🧠 Processing chunks with AI Summaries...")

    langchain_documents = []
    total_chunks = len(chunks)

    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i+1} of {total_chunks}")

        # Analyze chunk content
        content_data = separate_content_types(chunk)

        print(f"Type Found : {content_data['types']}")
        print(f"Total Images Found : {len(content_data['images'])}")
        print(f"Total Tables Found : {len(content_data['tables'])}")

        # Create AI-enhanced summary if chunk has tables/images
        if content_data['images'] or content_data['tables']:
            print(f"     → Creating AI summary for mixed content...")

            try:
                enhanced_content = create_ai_enhanced_summary(
                    content_data['text'],
                    content_data['tables'],
                    content_data['images']
                )
                print(f"     → AI summary created successfully")
                print(f"     → Enhanced content preview: {enhanced_content[:200]}...")
            except Exception as e:
                print(f" ❌ AI summary failed: {e}")
                enhanced_content = content_data['text']
        else:
            print(f"     → Using raw text (no tables/images)")
            enhanced_content = content_data['text']

        # Create LangChain Document with rich metadata
        doc = Document(
            page_content=enhanced_content,
            metadata = {
                "original_content":json.dumps({
                    "raw_text": content_data['text'],
                    "tables_html": content_data['tables'],
                    "images_base64": content_data['images']
                })
            }
        )
        langchain_documents.append(doc)

    print(f"✅ Processed {len(langchain_documents)} chunks")
    return langchain_documents


def export_to_json_file(chunks,filename="chunks_export.json"):
    export_data = []

    for i, chunk in enumerate(chunks):
        chunk_data = {
            "chunk_id": i+1,
            "enhanced_content": chunk.page_content,
            "metadata": {
                "original_content": json.loads(chunk.metadata.get("original_content", "{}")),
            }
        }
        export_data.append(chunk_data)

    # save to file
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=4)

    print(f"✅ Exported {len(export_data)} chunks to {filename}")
    return export_data

def create_vector_store(documents, persist_directory="dbv1/chroma_db"):
    print("🔮 Creating embeddings and storing in ChromaDB...")

    embedding_model = OllamaEmbeddings(model="nomic-embed-text")

    print("Creating vector store...")
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("Completed creating vector store...")
    print(f"✅ Vector store created and saved to {persist_directory}")
    return vector_store

def run_complete_ingestion_pipeline(pdf_path: str):
    """Run the complete RAG ingestion pipeline"""
    print("🚀 Starting RAG Ingestion Pipeline")
    print("=" * 50)

    # Step 1: Partition
    elements = partition_document(pdf_path)

    # Step 2: Chunk
    chunks = create_chunks_by_title(elements)

    # Step 3: AI Summarization
    summarised_chunks = summarise_chunks(chunks)

    # Step 4: Vector Store
    db = create_vector_store(summarised_chunks, persist_directory="dbv2/chroma_db")

    print("🎉 Pipeline completed successfully!")
    return db

def generate_final_answer(chunks, query):
    try:
        llm = OllamaLLM(model="llama3.2:1b")
        prompt = f"""
                 Based on the following documents, please answer this question {query}

                 CONTENT TO ANALYZE:
                 """
        for i, chunk in enumerate(chunks):
            prompt += f"--- Document :{i+1} ---\n"

            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata.get("original_content", "{}"))

                # add raw text
                raw_text = original_data.get("raw_text","")
                if raw_text:
                    prompt += f"TEXT:\n{raw_text}\n\n"

                # add tables
                tables_html = original_data.get("tables_html",[])
                if tables_html:
                    prompt += f"TABLES:\n"
                    for j, table in enumerate(tables_html):
                        prompt += f"Table: {j+1}\n{table}\n\n"

            prompt += "\n"

        prompt += """
        Please provide a clear comprehensive answer using the text, table and images above.
        If the documents don't contain sufficient information to answer the question, say "I don't have enough information to answer that question based on the provided documents.
        """

        # build a message content starting with text
        message_content = [
            {
                "type": "text",
                "text": prompt,
            }
        ]

        # add all images from chunks
        for chunk in chunks:
            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata.get("original_content", "{}"))
                images_base64 = original_data.get("images_base64", [])

                for image_base64 in images_base64:
                    message_content.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        }
                    )

        message = HumanMessage(content=message_content)
        response = llm.invoke([message])

        return response
    except Exception as e:
        print(f"❌ Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."

# Usage
vector_db = run_complete_ingestion_pipeline("attention-is-all-you-need.pdf")
retriever = vector_db.as_retriever(search_kwargs={"k":3})

#after retrieval
user_query = "what is attention model ?"
retrieved_chunks = retriever.invoke(user_query)

# final answer generation by LLM
final_answer = generate_final_answer(retrieved_chunks, user_query)
print(final_answer)