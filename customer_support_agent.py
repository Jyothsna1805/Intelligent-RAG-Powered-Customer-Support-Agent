import os
import streamlit as st
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime
import tempfile
import shutil
from pathlib import Path
import traceback

# LangChain imports
try:
    from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS, Chroma
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain.chains import ConversationalRetrievalChain
    from langchain.memory import ConversationBufferWindowMemory
    from langchain.prompts import PromptTemplate
    from langchain.schema import Document
except ImportError as e:
    st.error(f"Import error: {e}. Please install required packages: pip install -r requirements.txt")
    st.stop()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CustomerSupportAgent:
    """RAG-powered Customer Support Agent"""

    def __init__(self,
                 openai_api_key: Optional[str] = None,
                 embedding_model: str = "huggingface",
                 vector_store_type: str = "faiss",
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200):
        """
        Initialize the Customer Support Agent

        Args:
            openai_api_key: OpenAI API key for embeddings and LLM
            embedding_model: Type of embedding model ("openai" or "huggingface")
            vector_store_type: Vector store type ("faiss" or "chroma")
            chunk_size: Size of text chunks for processing
            chunk_overlap: Overlap between chunks
        """
        self.openai_api_key = openai_api_key
        self.embedding_model = embedding_model
        self.vector_store_type = vector_store_type
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Initialize components
        self.embeddings = None
        self.vector_store = None
        self.qa_chain = None
        self.memory = None

        # Initialize embeddings
        self._initialize_embeddings()

        # Initialize memory
        self._initialize_memory()

    def _initialize_embeddings(self):
        """Initialize embedding model"""
        try:
            if self.embedding_model == "openai" and self.openai_api_key:
                self.embeddings = OpenAIEmbeddings(
                    openai_api_key=self.openai_api_key,
                    model="text-embedding-ada-002"
                )
                logger.info("Initialized OpenAI embeddings")
            else:
                # Use free HuggingFace embeddings as default
                self.embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={'device': 'cpu'},
                    encode_kwargs={'normalize_embeddings': True}
                )
                logger.info("Initialized HuggingFace embeddings")
        except Exception as e:
            logger.error(f"Error initializing embeddings: {e}")
            raise

    def _initialize_memory(self):
        """Initialize conversation memory"""
        self.memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            k=5,
            return_messages=True,
            output_key='answer'
        )

    def load_documents_from_pdfs(self, pdf_files) -> List[Document]:
        """Load documents from uploaded PDF files"""
        documents = []
        temp_dir = None

        try:
            # Create temporary directory
            temp_dir = tempfile.mkdtemp()

            for pdf_file in pdf_files:
                # Save uploaded file to temp directory
                temp_path = os.path.join(temp_dir, pdf_file.name)
                with open(temp_path, "wb") as f:
                    f.write(pdf_file.getvalue())

                # Load PDF
                try:
                    loader = PyPDFLoader(temp_path)
                    docs = loader.load()
                    documents.extend(docs)
                    logger.info(f"Loaded {len(docs)} pages from {pdf_file.name}")
                except Exception as e:
                    logger.error(f"Error loading PDF {pdf_file.name}: {str(e)}")
                    st.warning(f"Could not load {pdf_file.name}: {str(e)}")

        except Exception as e:
            logger.error(f"Error in PDF loading process: {e}")
            raise
        finally:
            # Clean up temporary directory
            if temp_dir and os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)

        return documents

    def load_documents_from_urls(self, urls: List[str]) -> List[Document]:
        """Load documents from web URLs"""
        documents = []
        for url in urls:
            try:
                loader = WebBaseLoader(url)
                docs = loader.load()
                documents.extend(docs)
                logger.info(f"Loaded content from {url}")
            except Exception as e:
                logger.error(f"Error loading URL {url}: {str(e)}")
                st.warning(f"Could not load {url}: {str(e)}")
        return documents

    def process_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        if not documents:
            return []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        splits = text_splitter.split_documents(documents)
        logger.info(f"Split {len(documents)} documents into {len(splits)} chunks")
        return splits

    def create_vector_store(self, documents: List[Document]):
        """Create vector store from processed documents"""
        if not documents:
            raise ValueError("No documents provided to create vector store")

        try:
            if self.vector_store_type == "faiss":
                self.vector_store = FAISS.from_documents(
                    documents,
                    self.embeddings
                )
            else:  # chroma
                persist_directory = "./chroma_db"
                self.vector_store = Chroma.from_documents(
                    documents,
                    self.embeddings,
                    persist_directory=persist_directory
                )

            logger.info(f"Created {self.vector_store_type} vector store with {len(documents)} documents")

        except Exception as e:
            logger.error(f"Error creating vector store: {e}")
            raise

    def setup_qa_chain(self):
        """Setup the question-answering chain"""
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Load documents first.")

        try:
            # Custom prompt template for customer support
            prompt_template = """You are a helpful and professional customer support agent. Use the following context to answer the customer's question accurately and helpfully.

If you cannot find the answer in the provided context, politely say that you don't have that specific information in your knowledge base and suggest they contact a human agent for further assistance.

Always be:
- Polite and professional
- Clear and concise
- Helpful and solution-oriented

Context: {context}

Question: {question}

Answer:"""

            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )

            # Initialize LLM
            if self.openai_api_key:
                llm = ChatOpenAI(
                    temperature=0.1,
                    openai_api_key=self.openai_api_key,
                    model_name="gpt-3.5-turbo"
                )
            else:
                # Use a free alternative or local model
                from langchain_community.llms import HuggingFacePipeline
                try:
                    llm = HuggingFacePipeline.from_model_id(
                        model_id="microsoft/DialoGPT-medium",
                        task="text-generation",
                        model_kwargs={"temperature": 0.1, "max_length": 512}
                    )
                except:
                    # Fallback to a simple response
                    st.warning("No LLM available. Using simple retrieval responses.")
                    llm = None

            # Create retrieval chain
            if llm:
                self.qa_chain = ConversationalRetrievalChain.from_llm(
                    llm=llm,
                    retriever=self.vector_store.as_retriever(
                        search_type="similarity",
                        search_kwargs={"k": 3}
                    ),
                    memory=self.memory,
                    combine_docs_chain_kwargs={"prompt": PROMPT},
                    return_source_documents=True,
                    verbose=False
                )
            else:
                # Simple retrieval without LLM
                self.qa_chain = None

            logger.info("QA chain setup completed")

        except Exception as e:
            logger.error(f"Error setting up QA chain: {e}")
            raise

    def get_response(self, question: str) -> Dict[str, Any]:
        """Get response from the customer support agent"""
        if not self.vector_store:
            return {
                "answer": "I'm sorry, but my knowledge base hasn't been initialized yet. Please upload some documents first.",
                "source_documents": []
            }

        try:
            if self.qa_chain:
                # Use full QA chain with LLM
                response = self.qa_chain.invoke({"question": question})
                return {
                    "answer": response.get("answer", "I couldn't generate a response."),
                    "source_documents": response.get("source_documents", [])
                }
            else:
                # Simple retrieval without LLM
                retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
                docs = retriever.get_relevant_documents(question)

                if docs:
                    # Combine relevant documents
                    context = "\n\n".join([doc.page_content for doc in docs[:2]])
                    answer = f"Based on the available information:\n\n{context[:500]}..."
                else:
                    answer = "I couldn't find relevant information in my knowledge base for your question."

                return {
                    "answer": answer,
                    "source_documents": docs
                }

        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            return {
                "answer": "I'm experiencing technical difficulties. Please try again or contact a human agent.",
                "source_documents": []
            }


def initialize_session_state():
    """Initialize Streamlit session state variables"""
    if 'agent' not in st.session_state:
        st.session_state.agent = None

    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []

    if 'documents_processed' not in st.session_state:
        st.session_state.documents_processed = False

    if 'processing' not in st.session_state:
        st.session_state.processing = False


def main():
    """Streamlit web interface"""
    # Configure page
    st.set_page_config(
        page_title="AI Customer Support Agent",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Initialize session state
    initialize_session_state()

    # Main title
    st.title("🤖 AI Customer Support Agent")
    st.markdown("Upload your knowledge base documents and start providing automated customer support!")

    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        # API Key input
        openai_key = st.text_input(
            "OpenAI API Key (Optional)",
            type="password",
            help="Required for OpenAI embeddings and GPT models. Leave empty to use free alternatives."
        )

        # Model selection
        embedding_model = st.selectbox(
            "Embedding Model",
            ["huggingface", "openai"],
            index=0,
            help="HuggingFace is free, OpenAI requires API key but offers better quality"
        )

        vector_store_type = st.selectbox(
            "Vector Store",
            ["faiss", "chroma"],
            help="FAISS is faster, Chroma offers persistence"
        )

        st.markdown("---")

        # Document upload section
        st.header("📚 Knowledge Base")

        # PDF upload
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload PDF documents that contain your support information"
        )

        # URL input
        urls_input = st.text_area(
            "Website URLs (one per line)",
            height=100,
            help="Enter website URLs to scrape for additional knowledge"
        )

        # Advanced settings
        with st.expander("🔧 Advanced Settings"):
            chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100)
            chunk_overlap = st.slider("Chunk Overlap", 50, 500, 200, 50)

        st.markdown("---")

        # Process documents button
        process_button = st.button(
            "🚀 Process Documents",
            disabled=st.session_state.processing,
            use_container_width=True
        )

        if process_button:
            if uploaded_files or urls_input.strip():
                st.session_state.processing = True

                with st.spinner("Processing documents... This may take a few minutes."):
                    try:
                        # Initialize agent
                        agent = CustomerSupportAgent(
                            openai_api_key=openai_key if openai_key else None,
                            embedding_model=embedding_model,
                            vector_store_type=vector_store_type,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap
                        )

                        documents = []

                        # Process uploaded PDFs
                        if uploaded_files:
                            st.info(f"Processing {len(uploaded_files)} PDF files...")
                            pdf_docs = agent.load_documents_from_pdfs(uploaded_files)
                            documents.extend(pdf_docs)

                        # Process URLs
                        if urls_input.strip():
                            urls = [url.strip() for url in urls_input.split('\n') if url.strip()]
                            st.info(f"Processing {len(urls)} URLs...")
                            url_docs = agent.load_documents_from_urls(urls)
                            documents.extend(url_docs)

                        # Create vector store
                        if documents:
                            st.info("Creating vector database...")
                            processed_docs = agent.process_documents(documents)

                            if processed_docs:
                                agent.create_vector_store(processed_docs)
                                agent.setup_qa_chain()

                                # Store agent in session state
                                st.session_state.agent = agent
                                st.session_state.documents_processed = True

                                st.success(
                                    f"✅ Successfully processed {len(documents)} documents into {len(processed_docs)} chunks!")
                                st.balloons()
                            else:
                                st.error("No content could be extracted from the documents.")
                        else:
                            st.error("No documents were successfully loaded.")

                    except Exception as e:
                        st.error(f"❌ Error processing documents: {str(e)}")
                        logger.error(f"Document processing error: {traceback.format_exc()}")

                    finally:
                        st.session_state.processing = False
                        st.rerun()
            else:
                st.warning("⚠️ Please upload PDF files or enter URLs before processing.")

        # Status indicator
        if st.session_state.documents_processed:
            st.success("✅ Knowledge base ready!")
        elif st.session_state.processing:
            st.info("🔄 Processing...")
        else:
            st.info("📋 Upload documents to get started")

    # Main chat interface
    if st.session_state.agent and st.session_state.documents_processed:
        st.header("💬 Customer Support Chat")

        # Chat container
        chat_container = st.container()

        with chat_container:
            # Display conversation history
            for i, (question, answer, sources) in enumerate(st.session_state.conversation_history):
                # User message
                with st.chat_message("user"):
                    st.write(question)

                # Agent response
                with st.chat_message("assistant"):
                    st.write(answer)

                    # Show sources if available
                    if sources:
                        with st.expander(f"📄 Sources ({len(sources)} documents)"):
                            for j, doc in enumerate(sources):
                                st.markdown(f"**Source {j + 1}:**")
                                # Show source metadata if available
                                if hasattr(doc, 'metadata') and doc.metadata:
                                    if 'source' in doc.metadata:
                                        st.caption(f"From: {doc.metadata['source']}")
                                # Show content preview
                                content_preview = doc.page_content[:300] + "..." if len(
                                    doc.page_content) > 300 else doc.page_content
                                st.text(content_preview)
                                st.markdown("---")

        # Chat input
        user_question = st.chat_input("Ask me anything about your documents...")

        if user_question:
            # Add user message to history
            with st.chat_message("user"):
                st.write(user_question)

            # Get agent response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = st.session_state.agent.get_response(user_question)

                    st.write(response["answer"])

                    # Show sources
                    if response["source_documents"]:
                        with st.expander(f"📄 Sources ({len(response['source_documents'])} documents)"):
                            for j, doc in enumerate(response["source_documents"]):
                                st.markdown(f"**Source {j + 1}:**")
                                if hasattr(doc, 'metadata') and doc.metadata:
                                    if 'source' in doc.metadata:
                                        st.caption(f"From: {doc.metadata['source']}")
                                content_preview = doc.page_content[:300] + "..." if len(
                                    doc.page_content) > 300 else doc.page_content
                                st.text(content_preview)
                                st.markdown("---")

            # Add to conversation history
            st.session_state.conversation_history.append((
                user_question,
                response["answer"],
                response["source_documents"]
            ))

        # Action buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear Chat History"):
                st.session_state.conversation_history = []
                if st.session_state.agent and hasattr(st.session_state.agent, 'memory'):
                    st.session_state.agent.memory.clear()
                st.rerun()

        with col2:
            if st.button("🔄 Reset Agent"):
                st.session_state.agent = None
                st.session_state.documents_processed = False
                st.session_state.conversation_history = []
                st.rerun()

    else:
        # Welcome screen
        st.header("🚀 Getting Started")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            ### How it works:
            1. **📚 Upload Documents**: Add PDF files or website URLs
            2. **⚙️ Configure**: Choose your preferred models  
            3. **🚀 Process**: Create your knowledge base
            4. **💬 Chat**: Start answering customer questions!
            """)

        with col2:
            st.markdown("""
            ### Features:
            - 🤖 **AI-Powered**: Smart responses using RAG
            - 📄 **Multi-Source**: PDFs and websites
            - 🔍 **Source Attribution**: See where answers come from
            - 💬 **Conversational**: Maintains context
            - 🆓 **Free Option**: Works without API keys
            """)

        # Example section
        st.header("💡 Example Use Cases")

        examples = [
            {
                "title": "Product Support",
                "description": "Upload product manuals and documentation",
                "icon": "🛠️"
            },
            {
                "title": "Company Policies",
                "description": "Employee handbook and policy documents",
                "icon": "📋"
            },
            {
                "title": "Technical Documentation",
                "description": "API docs, user guides, and tutorials",
                "icon": "📚"
            },
            {
                "title": "FAQ Knowledge Base",
                "description": "Common questions and troubleshooting guides",
                "icon": "❓"
            }
        ]

        cols = st.columns(2)
        for i, example in enumerate(examples):
            with cols[i % 2]:
                st.markdown(f"""
                **{example['icon']} {example['title']}**  
                {example['description']}
                """)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"Application error: {str(e)}")
        logger.error(f"Application error: {traceback.format_exc()}")
        st.info("Please refresh the page and try again.")