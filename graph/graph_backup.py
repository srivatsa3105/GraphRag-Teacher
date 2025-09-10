"""
Graph RAG Application using LangChain, Ollama Llama 3.2, HuggingFace embeddings, and Neo4j

This module provides a GraphRAG class that implements a Graph-based Retrieval Augmented Generation
system with intelligent PDF processing and incremental indexing.
"""

import os
import hashlib
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_neo4j import Neo4jVector
from langchain_neo4j import Neo4jGraph
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import re
import spacy


class GraphRAG:
    """
    A Graph-based Retrieval Augmented Generation system that processes PDF documents,
    creates knowledge graphs, and provides intelligent question answering.
    """
    
    def __init__(
        self,
        data_dir: str = "data",
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_username: str = "neo4j",
        neo4j_password: str = "password",
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        ollama_model: str = "llama3.2",
        index_name: str = "pdf_documents"
    ):
        """
        Initialize the GraphRAG system.
        
        Args:
            data_dir: Directory containing PDF files
            neo4j_uri: Neo4j database URI
            neo4j_username: Neo4j username
            neo4j_password: Neo4j password
            chunk_size: Size of text chunks for processing
            chunk_overlap: Overlap between chunks
            embedding_model: HuggingFace embedding model name
            ollama_model: Ollama model name
            index_name: Name for the vector index in Neo4j
        """
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.index_name = index_name
        
        # Setup logging
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self._init_embeddings(embedding_model)
        self._init_llm(ollama_model)
        self._init_text_splitter()
        self._init_graph_db(neo4j_uri, neo4j_username, neo4j_password)
        self._init_entity_extraction()
        
        # Track processed files
        self.processed_files_path = self.data_dir / ".processed_files.json"
        self.processed_files = self._load_processed_files()
        
        # Ensure data directory exists
        self.data_dir.mkdir(exist_ok=True)
        
    def _init_embeddings(self, model_name: str):
        """Initialize HuggingFace embeddings."""
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={'device': 'cuda'}  # Change to 'cuda' if GPU available
            )
            self.logger.info(f"✅ Initialized embeddings with model: {model_name}")
        except Exception as e:
            self.logger.error(f"❌ Failed to initialize embeddings: {e}")
            raise
    
    def _init_llm(self, model_name: str):
        """Initialize Ollama LLM."""
        try:
            self.llm = ChatOllama(
                model=model_name,
                temperature=0.1,
                top_p=0.9
            )
            self.logger.info(f"✅ Initialized Ollama with model: {model_name}")
        except Exception as e:
            self.logger.error(f"❌ Failed to initialize Ollama: {e}")
            raise
    
    def _init_text_splitter(self):
        """Initialize text splitter with specified chunk size and overlap."""
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        self.logger.info(f"✅ Initialized text splitter (chunk_size={self.chunk_size}, overlap={self.chunk_overlap})")
    
    def _init_entity_extraction(self):
        """Initialize entity extraction components."""
        try:
            # Try to load spaCy model, fallback to basic extraction if not available
            try:
                self.nlp = spacy.load("en_core_web_sm")
                self.use_spacy = True
                self.logger.info("✅ Initialized spaCy for entity extraction")
            except OSError:
                self.logger.warning("⚠️ spaCy model 'en_core_web_sm' not found. Using LLM-based extraction.")
                self.use_spacy = False
                # Create entity extraction prompt
                self.entity_extraction_prompt = PromptTemplate(
                    input_variables=["text"],
                    template="""
                    Extract entities and their relationships from the following text.
                    Focus on: people, organizations, concepts, locations, events, and important terms.
                    
                    Text: {text}
                    
                    Return the result in this format:
                    ENTITIES:
                    - Entity Name (Type)
                    
                    RELATIONSHIPS:
                    - Entity1 -> Relationship -> Entity2
                    
                    Keep it concise and focus on the most important entities and relationships.
                    """
                )
                self.entity_extractor = self.entity_extraction_prompt | self.llm | StrOutputParser()
            
        except Exception as e:
            self.logger.error(f"❌ Failed to initialize entity extraction: {e}")
            self.use_spacy = False
    
    def _init_graph_db(self, uri: str, username: str, password: str):
        """Initialize Neo4j graph database connection."""
        try:
            # Store connection parameters for later use
            self.neo4j_uri = uri
            self.neo4j_username = username
            self.neo4j_password = password
            
            self.graph = Neo4jGraph(
                url=uri,
                username=username,
                password=password
            )
            
            # Test connection
            self.graph.query("MATCH (n) RETURN count(n) as count LIMIT 1")
            self.logger.info("✅ Connected to Neo4j database")
            
            # Create constraints and indexes for better performance
            self._setup_graph_schema()
            
        except Exception as e:
            self.logger.error(f"❌ Failed to connect to Neo4j: {e}")
            self.logger.error("Make sure Neo4j is running and credentials are correct")
            raise
    
    def _setup_graph_schema(self):
        """Setup Neo4j schema for optimal performance."""
        try:
            # Create constraints
            constraints = [
                "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
                "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            ]
            
            for constraint in constraints:
                try:
                    self.graph.query(constraint)
                except Exception as e:
                    # Constraint might already exist
                    pass
            
            self.logger.info("✅ Graph schema setup completed")
        except Exception as e:
            self.logger.warning(f"⚠️ Could not setup graph schema: {e}")
    
    def _load_processed_files(self) -> Dict[str, str]:
        """Load the record of previously processed files."""
        if self.processed_files_path.exists():
            try:
                with open(self.processed_files_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.warning(f"Could not load processed files record: {e}")
        return {}
    
    def _save_processed_files(self):
        """Save the record of processed files."""
        try:
            with open(self.processed_files_path, 'w') as f:
                json.dump(self.processed_files, f, indent=2)
        except Exception as e:
            self.logger.error(f"Could not save processed files record: {e}")
    
    def _get_file_hash(self, file_path: Path) -> str:
        """Calculate MD5 hash of a file."""
        hash_md5 = hashlib.md5()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            self.logger.error(f"Could not calculate hash for {file_path}: {e}")
            return ""
    
    def _generate_chunk_id(self, doc: Document, chunk_index: int) -> str:
        """Generate a deterministic chunk ID based on content and metadata."""
        # Create a consistent ID based on source file, page, and content hash
        source_file = doc.metadata.get('source_file', 'unknown')
        page = doc.metadata.get('page', 0)
        content_hash = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()[:8]
        
        return f"chunk_{source_file}_{page}_{chunk_index}_{content_hash}"
    
    def _get_new_and_updated_files(self) -> List[Path]:
        """Identify new and updated PDF files in the data directory."""
        if not self.data_dir.exists():
            self.logger.warning(f"Data directory {self.data_dir} does not exist")
            return []
        
        pdf_files = list(self.data_dir.glob("*.pdf"))
        self.logger.info(f"📁 Found {len(pdf_files)} PDF files: {[f.name for f in pdf_files]}")
        new_or_updated = []
        
        for pdf_file in pdf_files:
            file_str = str(pdf_file)
            current_hash = self._get_file_hash(pdf_file)
            
            if file_str not in self.processed_files or self.processed_files[file_str] != current_hash:
                new_or_updated.append(pdf_file)
                self.processed_files[file_str] = current_hash
                self.logger.info(f"🔄 Marked for processing: {pdf_file.name}")
            else:
                self.logger.info(f"✅ Already processed: {pdf_file.name}")
        
        return new_or_updated
    
    def load_and_split_documents(self, file_paths: List[Path]) -> List[Document]:
        """Load and split PDF documents into chunks."""
        documents = []
        
        for file_path in file_paths:
            try:
                self.logger.info(f"📄 Loading document: {file_path.name}")
                loader = PyPDFLoader(str(file_path))
                pages = loader.load()
                
                if not pages:
                    self.logger.warning(f"⚠️ No pages found in {file_path.name}")
                    continue
                
                # Add metadata
                for page in pages:
                    page.metadata.update({
                        'source_file': file_path.name,
                        'file_path': str(file_path),
                        'file_hash': self.processed_files[str(file_path)]
                    })
                
                # Split documents
                chunks = self.text_splitter.split_documents(pages)
                documents.extend(chunks)
                
                self.logger.info(f"📝 Created {len(chunks)} chunks from {file_path.name}")
                
            except Exception as e:
                self.logger.error(f"❌ Failed to process {file_path}: {e}")
                continue
        
        return documents
    
    def extract_entities_and_relationships(self, documents: List[Document]) -> None:
        """Extract entities and relationships from documents and store in Neo4j."""
        self.logger.info("🔍 Extracting entities and relationships...")
        
        # Clear entities and relationships only for the files being reprocessed
        if documents:
            # Get unique source files being processed
            source_files = set(doc.metadata.get('source_file', 'unknown') for doc in documents)
            self.logger.info(f"🧹 Clearing entities for files: {list(source_files)}")
            
            # Clear entities associated with chunks from these specific files
            for source_file in source_files:
                clear_query = """
                MATCH (c:Chunk)
                WHERE c.source_file = $source_file
                WITH c
                MATCH (e:Entity)-[r:MENTIONED_IN]->(c)
                DETACH DELETE e
                """
                self.graph.query(clear_query, {"source_file": source_file})
            
            # Also clear the chunks themselves for these files
            for source_file in source_files:
                clear_chunks_query = """
                MATCH (c:Chunk)
                WHERE c.source_file = $source_file
                DELETE c
                """
                self.graph.query(clear_chunks_query, {"source_file": source_file})
        
        for i, doc in enumerate(documents):
            try:
                if self.use_spacy:
                    self._extract_with_spacy(doc, i)
                else:
                    self._extract_with_llm(doc, i)
            except Exception as e:
                self.logger.error(f"Failed to extract entities from document {i}: {e}")
                continue
    
    def _extract_with_spacy(self, doc: Document, doc_index: int):
        """Extract entities using spaCy."""
        text = doc.page_content
        spacy_doc = self.nlp(text)
        
        entities = []
        for ent in spacy_doc.ents:
            if len(ent.text.strip()) > 2:  # Filter out very short entities
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char
                })
        
        # Store entities in Neo4j
        self._store_entities_in_graph(entities, doc, doc_index)
        
        # Extract relationships based on sentence structure
        self._extract_relationships_spacy(spacy_doc, entities, doc, doc_index)
    
    def _extract_with_llm(self, doc: Document, doc_index: int):
        """Extract entities using LLM."""
        try:
            # Split text if too long
            text = doc.page_content
            if len(text) > 2000:
                text = text[:2000] + "..."
            
            result = self.entity_extractor.invoke({"text": text})
            entities, relationships = self._parse_llm_extraction(result)
            
            # Store entities and relationships
            self._store_entities_in_graph(entities, doc, doc_index)
            self._store_relationships_in_graph(relationships, doc, doc_index)
            
        except Exception as e:
            self.logger.error(f"LLM entity extraction failed: {e}")
    
    def _parse_llm_extraction(self, extraction_result: str):
        """Parse LLM extraction result."""
        entities = []
        relationships = []
        
        lines = extraction_result.split('\n')
        current_section = None
        
        for line in lines:
            line = line.strip()
            if line.upper().startswith('ENTITIES:'):
                current_section = 'entities'
            elif line.upper().startswith('RELATIONSHIPS:'):
                current_section = 'relationships'
            elif line.startswith('-') and current_section == 'entities':
                # Parse entity line: "- Entity Name (Type)"
                match = re.match(r'-\s*(.+?)\s*\((.+?)\)', line)
                if match:
                    entities.append({
                        'text': match.group(1).strip(),
                        'label': match.group(2).strip()
                    })
            elif line.startswith('-') and current_section == 'relationships':
                # Parse relationship line: "- Entity1 -> Relationship -> Entity2"
                match = re.match(r'-\s*(.+?)\s*->\s*(.+?)\s*->\s*(.+)', line)
                if match:
                    relationships.append({
                        'source': match.group(1).strip(),
                        'relationship': match.group(2).strip(),
                        'target': match.group(3).strip()
                    })
        
        return entities, relationships
    
    def _store_entities_in_graph(self, entities: List[Dict], doc: Document, doc_index: int):
        """Store entities in Neo4j graph."""
        chunk_id = self._generate_chunk_id(doc, doc_index)
        
        for entity in entities:
            query = """
            MERGE (e:Entity {name: $name, type: $type})
            ON CREATE SET e.created_at = datetime()
            WITH e
            MERGE (c:Chunk {id: $chunk_id, source_file: $source_file, text: $text})
            MERGE (e)-[:MENTIONED_IN]->(c)
            """
            
            self.graph.query(query, {
                'name': entity['text'],
                'type': entity['label'],
                'chunk_id': chunk_id,
                'source_file': doc.metadata.get('source_file', 'unknown'),
                'text': doc.page_content
            })
    
    def _extract_relationships_spacy(self, spacy_doc, entities: List[Dict], doc: Document, doc_index: int):
        """Extract relationships from spaCy dependencies."""
        # Simple relationship extraction based on sentence structure
        for sent in spacy_doc.sents:
            sent_entities = [e for e in entities if e['start'] >= sent.start_char and e['end'] <= sent.end_char]
            
            if len(sent_entities) >= 2:
                # Create relationships between entities in the same sentence
                for i in range(len(sent_entities)):
                    for j in range(i + 1, len(sent_entities)):
                        self._store_relationship_in_graph(
                            sent_entities[i]['text'],
                            'CO_OCCURS',
                            sent_entities[j]['text'],
                            doc,
                            doc_index
                        )
    
    def _store_relationships_in_graph(self, relationships: List[Dict], doc: Document, doc_index: int):
        """Store relationships in Neo4j graph."""
        for rel in relationships:
            self._store_relationship_in_graph(
                rel['source'],
                rel['relationship'],
                rel['target'],
                doc,
                doc_index
            )
    
    def _store_relationship_in_graph(self, source: str, relationship: str, target: str, doc: Document, doc_index: int):
        """Store a single relationship in Neo4j."""
        chunk_id = self._generate_chunk_id(doc, doc_index)
        
        query = """
        MATCH (s:Entity {name: $source})
        MATCH (t:Entity {name: $target})
        MERGE (c:Chunk {id: $chunk_id, source_file: $source_file, text: $text})
        MERGE (s)-[r:RELATES {type: $relationship}]->(t)
        MERGE (s)-[:MENTIONED_IN]->(c)
        MERGE (t)-[:MENTIONED_IN]->(c)
        """
        
        try:
            self.graph.query(query, {
                'source': source,
                'target': target,
                'relationship': relationship,
                'chunk_id': chunk_id,
                'source_file': doc.metadata.get('source_file', 'unknown'),
                'text': doc.page_content
            })
        except Exception as e:
            # Entities might not exist, create them first
            self._create_entity_if_not_exists(source, 'UNKNOWN')
            self._create_entity_if_not_exists(target, 'UNKNOWN')
            try:
                self.graph.query(query, {
                    'source': source,
                    'target': target,
                    'relationship': relationship,
                    'chunk_id': chunk_id,
                    'source_file': doc.metadata.get('source_file', 'unknown'),
                    'text': doc.page_content
                })
            except Exception as e2:
                self.logger.warning(f"Could not create relationship {source}->{target}: {e2}")
    
    def _create_entity_if_not_exists(self, name: str, entity_type: str):
        """Create entity if it doesn't exist."""
        query = """
        MERGE (e:Entity {name: $name})
        ON CREATE SET e.type = $type, e.created_at = datetime()
        """
        self.graph.query(query, {'name': name, 'type': entity_type})
    
    def create_or_update_index(self) -> bool:
        """Create or update the vector index with new documents."""
        try:
            # Check for new or updated files
            new_files = self._get_new_and_updated_files()
            
            if not new_files:
                self.logger.info("ℹ️ No new or updated files found")
                # Still try to connect to existing index
                return self._connect_to_existing_index()
            
            self.logger.info(f"🔄 Processing {len(new_files)} new/updated files: {[f.name for f in new_files]}")
            
            # Load and process new documents
            documents = self.load_and_split_documents(new_files)
            
            if not documents:
                self.logger.warning("⚠️ No documents were successfully processed")
                return False
            
            # Extract entities and relationships from documents
            self.extract_entities_and_relationships(documents)
            
            # Check if index exists and connect/create accordingly
            success = self._create_or_connect_vector_store(documents)
            
            if success:
                # Save processed files record
                self._save_processed_files()
                self.logger.info(f"✅ Successfully indexed {len(documents)} document chunks with entities and relationships")
            
            return success
            
        except Exception as e:
            self.logger.error(f"❌ Failed to create/update index: {e}")
            return False
    
    def _connect_to_existing_index(self) -> bool:
        """Try to connect to an existing Neo4j vector index."""
        try:
            self.vector_store = Neo4jVector.from_existing_index(
                embedding=self.embeddings,
                url=self.neo4j_uri,
                username=self.neo4j_username,
                password=self.neo4j_password,
                index_name=self.index_name
            )
            self.logger.info("✅ Connected to existing vector index")
            return True
        except Exception as e:
            self.logger.info("ℹ️ No existing index found, will create new one when documents are processed")
            return False
    
    def _create_or_connect_vector_store(self, documents: List[Document]) -> bool:
        """Create new or connect to existing vector store and add documents."""
        try:
            # Try to connect to existing index first
            try:
                self.vector_store = Neo4jVector.from_existing_index(
                    embedding=self.embeddings,
                    url=self.neo4j_uri,
                    username=self.neo4j_username,
                    password=self.neo4j_password,
                    index_name=self.index_name
                )
                
                # Add new documents to existing index
                self.vector_store.add_documents(documents)
                self.logger.info(f"➕ Added {len(documents)} documents to existing index")
                
            except Exception as connect_error:
                # Create new index if it doesn't exist
                self.logger.info("Creating new vector index...")
                try:
                    # Try with COSINE distance (Neo4j 5.15 compatible)
                    self.vector_store = Neo4jVector.from_documents(
                        documents=documents,
                        embedding=self.embeddings,
                        url=self.neo4j_uri,
                        username=self.neo4j_username,
                        password=self.neo4j_password,
                        index_name=self.index_name,
                        distance_strategy="COSINE"
                    )
                    self.logger.info(f"🆕 Created new vector index with COSINE distance and {len(documents)} documents")
                except Exception as cosine_error:
                    self.logger.warning(f"COSINE strategy failed: {cosine_error}")
                    try:
                        # Try with EUCLIDEAN_DISTANCE
                        self.vector_store = Neo4jVector.from_documents(
                            documents=documents,
                            embedding=self.embeddings,
                            url=self.neo4j_uri,
                            username=self.neo4j_username,
                            password=self.neo4j_password,
                            index_name=self.index_name,
                            distance_strategy="EUCLIDEAN_DISTANCE"
                        )
                        self.logger.info(f"🆕 Created new vector index with EUCLIDEAN_DISTANCE and {len(documents)} documents")
                    except Exception as euclidean_error:
                        self.logger.warning(f"EUCLIDEAN_DISTANCE strategy failed: {euclidean_error}")
                        # Final fallback - use simple node-based storage without vector indexes
                        try:
                            # Store documents as simple nodes with manual vector properties
                            self._store_documents_as_nodes(documents)
                            self.logger.info(f"🆕 Stored {len(documents)} documents as graph nodes")
                            # Create a simple retriever wrapper
                            self._create_manual_retriever(documents)
                            return True
                        except Exception as manual_error:
                            self.logger.error(f"Manual storage also failed: {manual_error}")
                            raise Exception(f"All Neo4j storage methods failed. Last error: {manual_error}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Failed to create/connect vector store: {e}")
            return False
    
    def initialize_graph_reasoning(self) -> bool:
        """Initialize the graph-based reasoning system."""
        try:
            # Create graph reasoning prompts
            self.query_analysis_prompt = PromptTemplate(
                input_variables=["question"],
                template="""
                Analyze this question to identify key entities and concepts that should be searched in a knowledge graph.
                Extract the main entities, relationships, and reasoning requirements.
                
                Question: {question}
                
                Return your analysis in this format:
                ENTITIES: [list the key entities to search for]
                CONCEPTS: [list the key concepts or topics]
                REASONING_TYPE: [simple_lookup, multi_hop, comparative, analytical]
                RELATIONSHIPS: [what kind of relationships are relevant]
                
                Keep it concise and focused.
                """
            )
            
            self.graph_reasoning_prompt = PromptTemplate(
                input_variables=["question", "graph_context", "entities_info"],
                template="""
                You are a Graph RAG system with access to a knowledge graph. Answer the question using the provided graph context and entity information.
                
                Question: {question}
                
                Graph Context (entities and relationships):
                {graph_context}
                
                Entity Information:
                {entities_info}
                
                Instructions:
                1. Use the graph structure to understand relationships between entities
                2. Perform multi-hop reasoning when necessary
                3. Synthesize information from multiple connected entities
                4. Provide specific examples and evidence from the graph
                5. If information is incomplete, clearly state what is missing
                
                Answer the question comprehensively using the graph knowledge:
                """
            )
            
            self.query_analyzer = self.query_analysis_prompt | self.llm | StrOutputParser()
            self.graph_reasoner = self.graph_reasoning_prompt | self.llm | StrOutputParser()
            
            self.logger.info("✅ Initialized graph-based reasoning system")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Failed to initialize graph reasoning: {e}")
            return False
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        Query the Graph RAG system using graph-based reasoning.
        
        Args:
            question: The question to ask
            
        Returns:
            Dictionary containing the answer, reasoning path, and graph information
        """
        try:
            if not hasattr(self, 'graph_reasoner'):
                self.logger.info("🔄 Initializing graph reasoning...")
                if not self.initialize_graph_reasoning():
                    return {"error": "Failed to initialize graph reasoning system."}
            
            self.logger.info(f"❓ Processing graph query: {question}")
            
            # Step 1: Analyze the query to identify key entities and reasoning type
            query_analysis = self.query_analyzer.invoke({"question": question})
            self.logger.info("🧠 Query analyzed, extracting entities from graph...")
            
            # Step 2: Extract relevant entities and subgraph from Neo4j
            entities_info = self._extract_relevant_entities(question)
            graph_context = self._get_graph_context(entities_info)
            
            # Step 3: Perform graph-based reasoning
            answer = self.graph_reasoner.invoke({
                "question": question,
                "graph_context": graph_context,
                "entities_info": entities_info
            })
            
            # Step 4: Format response with graph information
            response = {
                "question": question,
                "answer": answer,
                "query_analysis": query_analysis,
                "entities_found": len(entities_info.split('\n')) if entities_info else 0,
                "reasoning_type": "graph_based_multi_hop",
                "graph_context": graph_context[:500] + "..." if len(graph_context) > 500 else graph_context
            }
            
            self.logger.info(f"✅ Graph reasoning completed with {response['entities_found']} entities")
            
            return response
            
        except Exception as e:
            self.logger.error(f"❌ Failed to process graph query: {e}")
            return {"error": f"Graph query failed: {str(e)}"}
    
    def _extract_relevant_entities(self, question: str) -> str:
        """Extract entities relevant to the question from the graph."""
        try:
            # First, try to find entities by name matching
            words = question.lower().split()
            entity_queries = []
            
            # Look for entities that match question words
            for word in words:
                if len(word) > 3:  # Skip short words
                    query = """
                    MATCH (e:Entity)
                    WHERE toLower(e.name) CONTAINS $word
                    RETURN e.name, e.type
                    LIMIT 5
                    """
                    results = self.graph.query(query, {"word": word})
                    entity_queries.extend(results)
            
            # If no direct matches, get top entities by frequency
            if not entity_queries:
                query = """
                MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk)
                WITH e, count(c) as mentions
                ORDER BY mentions DESC
                RETURN e.name, e.type
                LIMIT 10
                """
                entity_queries = self.graph.query(query)
            
            # Format entities info
            entities_info = ""
            for result in entity_queries[:10]:  # Limit to top 10 entities
                entities_info += f"Entity: {result['e.name']} (Type: {result['e.type']})\n"
            
            return entities_info
            
        except Exception as e:
            self.logger.error(f"Failed to extract entities: {e}")
            return "No entities found"
    
    def _get_graph_context(self, entities_info: str) -> str:
        """Get graph context including relationships for the relevant entities."""
        try:
            # Extract entity names from entities_info
            entity_names = []
            for line in entities_info.split('\n'):
                if line.startswith('Entity:'):
                    # Parse "Entity: Name (Type: ...)"
                    entity_name = line.split('Entity:')[1].split('(Type:')[0].strip()
                    entity_names.append(entity_name)
            
            if not entity_names:
                return "No graph context available"
            
            # Get relationships between these entities
            graph_context = ""
            
            for entity_name in entity_names[:5]:  # Limit to avoid too much data
                # Get direct relationships
                query = """
                MATCH (e1:Entity {name: $entity_name})-[r:RELATES]->(e2:Entity)
                RETURN e1.name, r.type, e2.name, e2.type
                LIMIT 5
                """
                results = self.graph.query(query, {"entity_name": entity_name})
                
                for result in results:
                    graph_context += f"{result['e1.name']} --[{result['r.type']}]--> {result['e2.name']} ({result['e2.type']})\n"
                
                # Get chunks where this entity is mentioned
                chunk_query = """
                MATCH (e:Entity {name: $entity_name})-[:MENTIONED_IN]->(c:Chunk)
                RETURN c.text
                LIMIT 2
                """
                chunk_results = self.graph.query(chunk_query, {"entity_name": entity_name})
                
                for chunk in chunk_results:
                    text = chunk['c.text']
                    # Truncate long text
                    if len(text) > 200:
                        text = text[:200] + "..."
                    graph_context += f"Context for {entity_name}: {text}\n"
            
            return graph_context if graph_context else "No relationships found"
            
        except Exception as e:
            self.logger.error(f"Failed to get graph context: {e}")
            return f"Error retrieving graph context: {str(e)}"
    
    def multi_hop_query(self, question: str, max_hops: int = 3) -> Dict[str, Any]:
        """
        Perform multi-hop reasoning through the graph for complex questions.
        
        Args:
            question: The complex question requiring multi-hop reasoning
            max_hops: Maximum number of hops to traverse in the graph
            
        Returns:
            Dictionary with comprehensive answer using multi-hop reasoning
        """
        try:
            if not hasattr(self, 'graph_reasoner'):
                if not self.initialize_graph_reasoning():
                    return {"error": "Failed to initialize graph reasoning system."}
            
            self.logger.info(f"🔍 Starting multi-hop reasoning (max {max_hops} hops): {question}")
            
            # Step 1: Find starting entities
            starting_entities = self._find_starting_entities(question)
            if not starting_entities:
                return {"error": "No relevant starting entities found for multi-hop reasoning"}
            
            # Step 2: Perform multi-hop traversal
            reasoning_paths = []
            all_collected_info = {}
            
            for entity in starting_entities[:3]:  # Limit to top 3 starting entities
                paths = self._traverse_graph_multihop(entity, max_hops)
                reasoning_paths.extend(paths)
                
                # Collect information from each path
                for path in paths:
                    path_info = self._extract_path_information(path)
                    all_collected_info[f"path_{len(all_collected_info)}"] = path_info
            
            # Step 3: Synthesize information from all paths
            synthesis_prompt = PromptTemplate(
                input_variables=["question", "reasoning_paths", "collected_info"],
                template="""
                You are performing multi-hop reasoning through a knowledge graph. Synthesize information from multiple reasoning paths to answer the question comprehensively.
                
                Question: {question}
                
                Reasoning Paths Explored:
                {reasoning_paths}
                
                Information Collected from Paths:
                {collected_info}
                
                Instructions:
                1. Combine insights from all reasoning paths
                2. Identify connections and patterns across different paths
                3. Provide a comprehensive answer that leverages the multi-hop relationships
                4. Highlight the reasoning chain that led to your conclusions
                5. If paths contradict each other, explain the differences
                
                Multi-hop Analysis and Answer:
                """
            )
            
            synthesis_chain = synthesis_prompt | self.llm | StrOutputParser()
            
            final_answer = synthesis_chain.invoke({
                "question": question,
                "reasoning_paths": self._format_reasoning_paths(reasoning_paths),
                "collected_info": self._format_collected_info(all_collected_info)
            })
            
            response = {
                "question": question,
                "answer": final_answer,
                "reasoning_type": "multi_hop_graph_traversal",
                "hops_explored": max_hops,
                "paths_found": len(reasoning_paths),
                "starting_entities": [e['name'] for e in starting_entities],
                "reasoning_paths": reasoning_paths[:5]  # Limit for readability
            }
            
            self.logger.info(f"✅ Multi-hop reasoning completed: {len(reasoning_paths)} paths explored")
            return response
            
        except Exception as e:
            self.logger.error(f"❌ Multi-hop reasoning failed: {e}")
            return {"error": f"Multi-hop reasoning failed: {str(e)}"}
    
    def _find_starting_entities(self, question: str) -> List[Dict]:
        """Find the most relevant starting entities for multi-hop traversal."""
        words = question.lower().split()
        relevant_entities = []
        
        # Find entities mentioned in the question
        for word in words:
            if len(word) > 3:
                query = """
                MATCH (e:Entity)
                WHERE toLower(e.name) CONTAINS $word
                WITH e, count{(e)-[:MENTIONED_IN]->(:Chunk)} as mentions
                RETURN e.name, e.type, mentions
                ORDER BY mentions DESC
                LIMIT 3
                """
                results = self.graph.query(query, {"word": word})
                for result in results:
                    relevant_entities.append({
                        'name': result['e.name'],
                        'type': result['e.type'],
                        'mentions': result['mentions']
                    })
        
        # Remove duplicates and sort by mentions
        seen = set()
        unique_entities = []
        for entity in relevant_entities:
            if entity['name'] not in seen:
                seen.add(entity['name'])
                unique_entities.append(entity)
        
        return sorted(unique_entities, key=lambda x: x['mentions'], reverse=True)[:5]
    
    def _traverse_graph_multihop(self, starting_entity: Dict, max_hops: int) -> List[Dict]:
        """Traverse the graph from a starting entity up to max_hops."""
        paths = []
        
        # Multi-hop traversal using Cypher
        for hop in range(1, max_hops + 1):
            query = f"""
            MATCH path = (start:Entity {{name: $start_name}})
            {'-[:RELATES*1..' + str(hop) + ']->(end:Entity)'}
            WHERE start <> end
            RETURN [node in nodes(path) | {{name: node.name, type: node.type}}] as path_nodes,
                   [rel in relationships(path) | rel.type] as relationship_types,
                   length(path) as path_length
            ORDER BY path_length ASC
            LIMIT 10
            """
            
            results = self.graph.query(query, {"start_name": starting_entity['name']})
            
            for result in results:
                path = {
                    'starting_entity': starting_entity['name'],
                    'path_nodes': result['path_nodes'],
                    'relationships': result['relationship_types'],
                    'path_length': result['path_length'],
                    'hops': hop
                }
                paths.append(path)
        
        return paths
    
    def _extract_path_information(self, path: Dict) -> str:
        """Extract contextual information for entities in a reasoning path."""
        path_info = f"Path: {path['starting_entity']}"
        
        for i, node in enumerate(path['path_nodes'][1:], 1):
            if i <= len(path['relationships']):
                rel = path['relationships'][i-1] if i-1 < len(path['relationships']) else 'RELATES'
                path_info += f" --[{rel}]--> {node['name']} ({node['type']})"
        
        # Get textual context for key entities in the path
        key_entities = [path['path_nodes'][0]['name'], path['path_nodes'][-1]['name']]
        for entity_name in key_entities:
            context_query = """
            MATCH (e:Entity {name: $entity_name})-[:MENTIONED_IN]->(c:Chunk)
            RETURN c.text
            LIMIT 1
            """
            context_results = self.graph.query(context_query, {"entity_name": entity_name})
            
            if context_results:
                text = context_results[0]['c.text'][:150] + "..."
                path_info += f"\n  Context for {entity_name}: {text}"
        
        return path_info
    
    def _format_reasoning_paths(self, paths: List[Dict]) -> str:
        """Format reasoning paths for display."""
        formatted = ""
        for i, path in enumerate(paths[:10], 1):  # Limit to top 10 paths
            formatted += f"\nPath {i} ({path['path_length']} hops):\n"
            formatted += f"  {path['starting_entity']}"
            
            for j, node in enumerate(path['path_nodes'][1:], 1):
                if j <= len(path['relationships']):
                    rel = path['relationships'][j-1] if j-1 < len(path['relationships']) else 'RELATES'
                    formatted += f" --[{rel}]--> {node['name']}"
            formatted += "\n"
        
        return formatted
    
    def _format_collected_info(self, collected_info: Dict) -> str:
        """Format collected information from reasoning paths."""
        formatted = ""
        for path_id, info in collected_info.items():
            formatted += f"\n{path_id.upper()}:\n{info}\n"
        return formatted
    
    def _store_documents_as_nodes(self, documents: List[Document]):
        """Store documents as simple Neo4j nodes without vector indexing."""
        # Clear existing chunks only for the files being processed to avoid duplicates
        if documents:
            source_files = set(doc.metadata.get('source_file', 'unknown') for doc in documents)
            self.logger.info(f"🧹 Clearing chunks for files: {list(source_files)}")
            
            for source_file in source_files:
                clear_query = """
                MATCH (c:Chunk)
                WHERE c.source_file = $source_file
                DELETE c
                """
                self.graph.query(clear_query, {"source_file": source_file})
        
        for i, doc in enumerate(documents):
            # Create embedding for the document
            embedding = self.embeddings.embed_query(doc.page_content)
            
            # Use consistent chunk ID generation
            chunk_id = self._generate_chunk_id(doc, i)
            
            # Store as a simple node with properties
            query = """
            CREATE (c:Chunk {
                id: $chunk_id,
                text: $text,
                embedding: $embedding,
                source_file: $source_file,
                page: $page
            })
            """
            
            self.graph.query(query, {
                "chunk_id": chunk_id,
                "text": doc.page_content,
                "embedding": embedding,
                "source_file": doc.metadata.get('source_file', 'unknown'),
                "page": doc.metadata.get('page', 0)
            })
    
    def _create_manual_retriever(self, documents: List[Document]):
        """Create a manual retriever that uses Cypher queries for similarity search."""
        from langchain.schema import BaseRetriever
        from typing import Any
        
        class ManualNeo4jRetriever(BaseRetriever):
            graph: Any
            embeddings: Any  
            k: int = 5
            
            class Config:
                arbitrary_types_allowed = True
            
            def __init__(self, graph, embeddings, k=5):
                super().__init__(graph=graph, embeddings=embeddings, k=k)
            
            def _get_relevant_documents(self, query: str) -> List[Document]:
                # Get query embedding
                query_embedding = self.embeddings.embed_query(query)
                
                # Simple retrieval - get all chunks and calculate similarity manually
                cypher_query = "MATCH (c:Chunk) RETURN c.text as text, c.embedding as embedding, c.source_file as source_file, c.page as page"
                results = self.graph.query(cypher_query)
                
                # Calculate similarities and return top k
                import numpy as np
                similarities = []
                
                for result in results:
                    doc_embedding = result['embedding']
                    # Calculate cosine similarity
                    similarity = np.dot(query_embedding, doc_embedding) / (
                        np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
                    )
                    similarities.append((similarity, result))
                
                # Sort by similarity and return top k
                similarities.sort(key=lambda x: x[0], reverse=True)
                top_results = similarities[:self.k]
                
                # Convert to Documents
                docs = []
                for sim, result in top_results:
                    doc = Document(
                        page_content=result['text'],
                        metadata={'source_file': result['source_file'], 'page': result['page'], 'similarity': sim}
                    )
                    docs.append(doc)
                
                return docs
        
        # Create the manual retriever
        self.manual_retriever = ManualNeo4jRetriever(self.graph, self.embeddings)
        
        # Create a wrapper that mimics the vector store interface
        class RetrieverWrapper: 
            def __init__(self, retriever):
                self.retriever = retriever
            
            def as_retriever(self, **kwargs):
                return self.retriever
        
        self.vector_store = RetrieverWrapper(self.manual_retriever)
        
        # Also set the retriever directly for the QA chain
        self.retriever = self.manual_retriever

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the indexed documents."""
        try:
            # Query Neo4j for statistics
            stats_query = """
            MATCH (n)
            RETURN 
                count(n) as total_nodes,
                count(DISTINCT labels(n)) as node_types
            """
            result = self.graph.query(stats_query)
            
            # Count documents
            doc_query = "MATCH (d:Document) RETURN count(d) as doc_count"
            doc_result = self.graph.query(doc_query)
            
            # Count chunks
            chunk_query = "MATCH (c:Chunk) RETURN count(c) as chunk_count"
            chunk_result = self.graph.query(chunk_query)
            
            # Count entities
            entity_query = "MATCH (e:Entity) RETURN count(e) as entity_count"
            entity_result = self.graph.query(entity_query)
            
            # Count relationships
            rel_query = "MATCH ()-[r:RELATES]->() RETURN count(r) as rel_count"
            rel_result = self.graph.query(rel_query)
            
            # Get chunks by source file
            chunks_by_file_query = """
            MATCH (c:Chunk)
            RETURN c.source_file as source_file, count(c) as chunk_count
            ORDER BY chunk_count DESC
            """
            chunks_by_file = self.graph.query(chunks_by_file_query)
            
            return {
                "processed_files": len(self.processed_files),
                "processed_file_list": list(self.processed_files.keys()),
                "data_directory": str(self.data_dir),
                "index_name": self.index_name,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "documents_in_db": doc_result[0]["doc_count"] if doc_result else 0,
                "chunks_in_db": chunk_result[0]["chunk_count"] if chunk_result else 0,
                "entities_in_db": entity_result[0]["entity_count"] if entity_result else 0,
                "relationships_in_db": rel_result[0]["rel_count"] if rel_result else 0,
                "chunks_by_file": {item["source_file"]: item["chunk_count"] for item in chunks_by_file},
                "total_neo4j_nodes": result[0]["total_nodes"] if result else 0
            }
        except Exception as e:
            self.logger.error(f"Failed to get stats: {e}")
            return {"error": str(e)}


def main():
    """Example usage of the GraphRAG system."""
    print("🚀 Initializing Graph RAG System...")
    print("=" * 50)
    
    # Initialize the GraphRAG system
    # Note: Update Neo4j credentials as needed
    graph_rag = GraphRAG(
        data_dir="data",
        neo4j_uri="bolt://localhost:7687",
        neo4j_username="neo4j",
        neo4j_password="password123",  # Neo4j password (set in Docker container)
        chunk_size=1000,
        chunk_overlap=100,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        ollama_model="qwen3:8b"
    )
    
    print("📚 Checking for documents to index...")
    
    # Create or update the index
    if graph_rag.create_or_update_index():
        print("✅ Index created/updated successfully!")
        
        # Initialize graph reasoning
        if graph_rag.initialize_graph_reasoning():
            print("🧠 Graph reasoning system initialized successfully!")
            
            # Show stats
            print("\n📊 System Statistics:")
            print("-" * 30)
            stats = graph_rag.get_stats()
            for key, value in stats.items():
                if key != "error":
                    print(f"{key}: {value}")
            
            # Interactive query loop
            print("\n💬 Ready for questions! (Type 'quit' or 'exit' to stop)")
            print("💡 Type 'multihop <question>' for complex multi-hop reasoning")
            print("=" * 50)
            
            while True:
                try:
                    question = input("\n❓ Your question: ").strip()
                    
                    if question.lower() in ['quit', 'exit', '']:
                        print("👋 Goodbye!")
                        break
                    
                    # Check if it's a multi-hop query
                    if question.lower().startswith('multihop '):
                        question = question[9:]  # Remove 'multihop ' prefix
                        print("\n🧠 Starting multi-hop graph reasoning...")
                        response = graph_rag.multi_hop_query(question, max_hops=3)
                        
                        if "error" in response:
                            print(f"❌ Error: {response['error']}")
                        else:
                            print(f"\n🤖 Multi-hop Answer:")
                            print("-" * 30)
                            print(response['answer'])
                            print(f"\n📊 Reasoning Stats:")
                            print(f"   • Paths explored: {response['paths_found']}")
                            print(f"   • Starting entities: {', '.join(response['starting_entities'])}")
                            print(f"   • Max hops: {response['hops_explored']}")
                            
                            # Show reasoning paths if requested
                            show_paths = input("\n🔍 Show reasoning paths? (y/n): ").strip().lower()
                            if show_paths == 'y':
                                for i, path in enumerate(response.get('reasoning_paths', [])[:3], 1):
                                    print(f"\nPath {i}: {path.get('starting_entity', 'Unknown')}")
                                    if 'path_nodes' in path:
                                        path_str = path['starting_entity']
                                        for j, node in enumerate(path['path_nodes'][1:], 1):
                                            if j-1 < len(path.get('relationships', [])):
                                                rel = path['relationships'][j-1]
                                                path_str += f" --[{rel}]--> {node['name']}"
                                        print(f"   {path_str}")
                    
                    else:
                        print("\n🤔 Thinking with graph reasoning...")
                        response = graph_rag.query(question)
                        
                        if "error" in response:
                            print(f"❌ Error: {response['error']}")
                        else:
                            print(f"\n🤖 Answer:")
                            print("-" * 20)
                            print(response['answer'])
                            print(f"\n📊 Graph Stats:")
                            print(f"   • Entities found: {response.get('entities_found', 0)}")
                            print(f"   • Reasoning type: {response.get('reasoning_type', 'graph_based')}")
                            
                            # Show graph context if requested
                            show_context = input("\n🔍 Show graph context? (y/n): ").strip().lower()
                            if show_context == 'y':
                                context = response.get('graph_context', 'No context available')
                                print(f"\n📈 Graph Context:\n{context}")
                
                except KeyboardInterrupt:
                    print("\n👋 Goodbye!")
                    break
                except Exception as e:
                    print(f"❌ An error occurred: {e}")
        
        else:
            print("❌ Failed to initialize graph reasoning system")
    else:
        print("❌ Failed to create/update index")
        print("💡 Make sure:")
        print("   1. Neo4j is running")
        print("   2. Credentials are correct")
        print("   3. PDF files are in the data/ directory")


if __name__ == "__main__":
    main()
