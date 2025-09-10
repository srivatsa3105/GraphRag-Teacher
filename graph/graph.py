#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Graph RAG Application using LangChain, Ollama Llama/Qwen, HuggingFace embeddings, and Neo4j

- Keeps your original main() & interactive loop
- Fixes Neo4j vector index issues (5.15+ probe + fallback)
- Safe per-file cleanup (no "still has relationships" error)
"""

import os
import hashlib
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
import re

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
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.index_name = index_name

        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)

        # Ensure data directory exists
        self.data_dir.mkdir(exist_ok=True)

        # Initialize components
        self._init_embeddings(embedding_model)
        self._init_llm(ollama_model)
        self._init_text_splitter()
        self._init_graph_db(neo4j_uri, neo4j_username, neo4j_password)
        self._init_entity_extraction()

        # Track processed files
        self.processed_files_path = self.data_dir / ".processed_files.json"
        self.processed_files = self._load_processed_files()

        # lazy attrs
        self.vector_store = None
        self.manual_retriever = None
        self.graph_reasoner = None
        self.query_analyzer = None

    def _init_embeddings(self, model_name: str):
        """Initialize HuggingFace embeddings."""
        try:
            # auto-pick device
            device = "cuda" if os.getenv("CUDA_VISIBLE_DEVICES") else "cpu"
            self.embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={'device': device}
            )
            # derive dimension once
            self.embedding_dim = len(self.embeddings.embed_query("dimension probe"))
            self.logger.info(f"✅ Initialized embeddings: {model_name} (dim={self.embedding_dim}, device={device})")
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
            try:
                self.nlp = spacy.load("en_core_web_sm")
                self.use_spacy = True
                self.logger.info("✅ Initialized spaCy for entity extraction")
            except OSError:
                self.logger.warning("⚠️ spaCy model 'en_core_web_sm' not found. Using LLM-based extraction.")
                self.use_spacy = False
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
                    """
                )
                self.entity_extractor = self.entity_extraction_prompt | self.llm | StrOutputParser()

        except Exception as e:
            self.logger.error(f"❌ Failed to initialize entity extraction: {e}")
            self.use_spacy = False

    def _init_graph_db(self, uri: str, username: str, password: str):
        """Initialize Neo4j graph database connection."""
        try:
            self.neo4j_uri = uri
            self.neo4j_username = username
            self.neo4j_password = password

            self.graph = Neo4jGraph(
                url=uri,
                username=username,
                password=password
            )
            self.graph.query("MATCH (n) RETURN count(n) as count LIMIT 1")
            self.logger.info("✅ Connected to Neo4j database")

            self._setup_graph_schema()

        except Exception as e:
            self.logger.error(f"❌ Failed to connect to Neo4j: {e}")
            raise

    def _setup_graph_schema(self):
        """Setup Neo4j schema for optimal performance."""
        stmts = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            "CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)"
        ]
        for s in stmts:
            try:
                self.graph.query(s)
            except Exception:
                pass
        self.logger.info("✅ Graph schema setup completed")

    def _load_processed_files(self) -> Dict[str, str]:
        """Load the record of previously processed files."""
        if self.processed_files_path.exists():
            try:
                with open(self.processed_files_path, 'r') as f:
                    return json.load(f)
            except Exception:
                return {}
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
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def _generate_chunk_id(self, doc: Document, chunk_index: int) -> str:
        """Generate a deterministic chunk ID based on content and metadata."""
        source_file = doc.metadata.get('source_file', 'unknown')
        page = doc.metadata.get('page', 0)
        content_hash = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()[:8]
        return f"chunk_{source_file}_{page}_{chunk_index}_{content_hash}"

    def _get_new_and_updated_files(self) -> List[Path]:
        """Identify new and updated PDF files in the data directory."""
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
                for page in pages:
                    page.metadata.update({
                        'source_file': file_path.name,
                        'file_path': str(file_path),
                        'file_hash': self.processed_files[str(file_path)]
                    })
                chunks = self.text_splitter.split_documents(pages)
                documents.extend(chunks)
                self.logger.info(f"📝 Created {len(chunks)} chunks from {file_path.name}")
            except Exception as e:
                self.logger.error(f"❌ Failed to process {file_path}: {e}")
                continue
        return documents

    # ---------- Clean & extract ----------
    def _safe_clear_file(self, source_file: str):
        """Safely clear prior data for a specific file (no relationship errors)."""
        try:
            self.graph.query(
                """
                MATCH (c:Chunk {source_file: $source_file})
                OPTIONAL MATCH (e:Entity)-[r:MENTIONED_IN]->(c)
                DELETE r
                WITH c
                DETACH DELETE c
                """,
                {"source_file": source_file}
            )
            # remove orphan entities
            self.graph.query(
                """
                MATCH (e:Entity)
                WHERE NOT (e)-[:MENTIONED_IN]->()
                DELETE e
                """
            )
            self.logger.info(f"🧹 Cleared prior data for: {source_file}")
        except Exception as e:
            self.logger.warning(f"Cleanup issue for {source_file}: {e}")

    def extract_entities_and_relationships(self, documents: List[Document]) -> None:
        """Extract entities and relationships from documents and store in Neo4j."""
        self.logger.info("🔍 Extracting entities and relationships...")
        if documents:
            source_files = set(doc.metadata.get('source_file', 'unknown') for doc in documents)
            for src in source_files:
                self._safe_clear_file(src)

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
            if len(ent.text.strip()) > 2:
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char
                })
        self._store_entities_in_graph(entities, doc, doc_index)
        self._extract_relationships_spacy(spacy_doc, entities, doc, doc_index)

    def _extract_with_llm(self, doc: Document, doc_index: int):
        """Extract entities using LLM."""
        text = doc.page_content
        if len(text) > 2000:
            text = text[:2000] + "..."
        result = self.entity_extractor.invoke({"text": text})
        entities, relationships = self._parse_llm_extraction(result)
        self._store_entities_in_graph(entities, doc, doc_index)
        self._store_relationships_in_graph(relationships, doc, doc_index)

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
                match = re.match(r'-\s*(.+?)\s*\((.+?)\)', line)
                if match:
                    entities.append({
                        'text': match.group(1).strip(),
                        'label': match.group(2).strip()
                    })
            elif line.startswith('-') and current_section == 'relationships':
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
            self.graph.query(
                """
                MERGE (e:Entity {name: $name})
                ON CREATE SET e.type = $type, e.created_at = datetime()
                WITH e
                MERGE (c:Chunk {id: $chunk_id})
                ON CREATE SET c.text=$text, c.source_file=$source_file, c.page=$page
                MERGE (e)-[:MENTIONED_IN]->(c)
                """,
                {
                    'name': entity['text'],
                    'type': entity.get('label', 'UNKNOWN'),
                    'chunk_id': chunk_id,
                    'source_file': doc.metadata.get('source_file', 'unknown'),
                    'text': doc.page_content,
                    'page': doc.metadata.get('page', 0)
                }
            )

    def _extract_relationships_spacy(self, spacy_doc, entities: List[Dict], doc: Document, doc_index: int):
        """Extract relationships from spaCy dependencies (simple co-occurrence)."""
        for sent in spacy_doc.sents:
            sent_entities = [e for e in entities if e['start'] >= sent.start_char and e['end'] <= sent.end_char]
            if len(sent_entities) >= 2:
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
        self.graph.query(
            """
            MERGE (s:Entity {name: $source})
            ON CREATE SET s.type='UNKNOWN', s.created_at=datetime()
            MERGE (t:Entity {name: $target})
            ON CREATE SET t.type='UNKNOWN', t.created_at=datetime()
            MERGE (c:Chunk {id: $chunk_id})
            ON CREATE SET c.text=$text, c.source_file=$source_file, c.page=$page
            MERGE (s)-[:RELATES {type: $relationship}]->(t)
            MERGE (s)-[:MENTIONED_IN]->(c)
            MERGE (t)-[:MENTIONED_IN]->(c)
            """,
            {
                'source': source,
                'target': target,
                'relationship': relationship,
                'chunk_id': chunk_id,
                'source_file': doc.metadata.get('source_file', 'unknown'),
                'text': doc.page_content,
                'page': doc.metadata.get('page', 0)
            }
        )

    # ---------- Vector index helpers ----------
    def _neo4j_supports_vector_indexes(self) -> bool:
        """Probe server for vector index support (Neo4j 5.15+)."""
        try:
            self.graph.query(
                f"""
                CREATE VECTOR INDEX probe_vector_support IF NOT EXISTS
                FOR (n:__Probe__) ON (n.embedding)
                OPTIONS {{ indexConfig: {{ `vector.dimensions`: {self.embedding_dim}, `vector.similarity_function`: 'cosine' }} }}
                """
            )
            # Clean up (ignore errors)
            try:
                self.graph.query("DROP INDEX probe_vector_support IF EXISTS")
            except Exception:
                pass
            return True
        except Exception as e:
            self.logger.info(f"Vector index unsupported, will fallback. Reason: {e}")
            return False

    def _store_documents_as_nodes(self, documents: List[Document]):
        """Store chunks as simple nodes with embedding property (manual similarity path)."""
        for i, doc in enumerate(documents):
            emb = self.embeddings.embed_query(doc.page_content)
            cid = self._generate_chunk_id(doc, i)
            self.graph.query(
                """
                CREATE (c:Chunk {
                    id: $chunk_id,
                    text: $text,
                    embedding: $embedding,
                    source_file: $source_file,
                    page: $page
                })
                """,
                {
                    "chunk_id": cid,
                    "text": doc.page_content,
                    "embedding": emb,
                    "source_file": doc.metadata.get('source_file', 'unknown'),
                    "page": doc.metadata.get('page', 0)
                }
            )

    def _create_manual_retriever(self):
        """Create a manual retriever that uses cosine over stored vectors."""
        from langchain.schema import BaseRetriever
        from typing import Any
        import numpy as np

        class ManualNeo4jRetriever(BaseRetriever):
            graph: Any
            embeddings: Any
            k: int = 5

            class Config:
                arbitrary_types_allowed = True

            def __init__(self, graph, embeddings, k=5):
                super().__init__(graph=graph, embeddings=embeddings, k=k)

            def _get_relevant_documents(self, query: str) -> List[Document]:
                qv = self.embeddings.embed_query(query)
                results = self.graph.query(
                    "MATCH (c:Chunk) RETURN c.text AS text, c.embedding AS embedding, c.source_file AS source_file, c.page AS page"
                )
                sims = []
                for r in results:
                    dv = r["embedding"]
                    if not dv:
                        continue
                    sim = float(np.dot(qv, dv) / (np.linalg.norm(qv) * np.linalg.norm(dv)))
                    sims.append((sim, r))
                sims.sort(key=lambda x: x[0], reverse=True)
                docs = []
                for sim, r in sims[: self.k]:
                    docs.append(
                        Document(
                            page_content=r["text"],
                            metadata={"source_file": r["source_file"], "page": r["page"], "similarity": sim}
                        )
                    )
                return docs

        self.manual_retriever = ManualNeo4jRetriever(self.graph, self.embeddings)

        class RetrieverWrapper:
            def __init__(self, retriever):
                self.retriever = retriever
            def as_retriever(self, **kwargs):
                return self.retriever

        self.vector_store = RetrieverWrapper(self.manual_retriever)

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
        except Exception:
            return False

    def _create_or_connect_vector_store(self, documents: List[Document]) -> bool:
        """Create new or connect to existing vector store and add documents."""
        if not self._neo4j_supports_vector_indexes():
            # Manual fallback path
            self.logger.info("🧭 Using manual retriever (no vector indexes on server)")
            self._store_documents_as_nodes(documents)
            self._create_manual_retriever()
            return True

        # Try connecting first
        if self._connect_to_existing_index():
            try:
                self.vector_store.add_documents(documents)
                self.logger.info(f"➕ Added {len(documents)} documents to existing index")
                return True
            except Exception as e:
                self.logger.warning(f"Add to existing index failed: {e}")

        # Create a new index
        try:
            self.vector_store = Neo4jVector.from_documents(
                documents=documents,
                embedding=self.embeddings,
                url=self.neo4j_uri,
                username=self.neo4j_username,
                password=self.neo4j_password,
                index_name=self.index_name,
                distance_strategy="COSINE"
            )
            self.logger.info(f"🆕 Created new vector index '{self.index_name}' with {len(documents)} documents")
            return True
        except Exception as e:
            self.logger.error(f"Vector index create failed, falling back. Reason: {e}")
            try:
                self._store_documents_as_nodes(documents)
                self._create_manual_retriever()
                return True
            except Exception as e2:
                self.logger.error(f"Manual storage also failed: {e2}")
                return False

    def create_or_update_index(self) -> bool:
        """Create or update the vector index with new documents."""
        try:
            new_files = self._get_new_and_updated_files()
            if not new_files:
                self.logger.info("ℹ️ No new or updated files found")
                # Still try to connect to existing index
                return self._connect_to_existing_index()

            self.logger.info(f"🔄 Processing {len(new_files)} new/updated files: {[f.name for f in new_files]}")
            documents = self.load_and_split_documents(new_files)
            if not documents:
                self.logger.warning("⚠️ No documents were successfully processed")
                return False

            self.extract_entities_and_relationships(documents)
            success = self._create_or_connect_vector_store(documents)

            if success:
                self._save_processed_files()
                self.logger.info(f"✅ Successfully indexed {len(documents)} document chunks with entities and relationships")

            return success

        except Exception as e:
            self.logger.error(f"❌ Failed to create/update index: {e}")
            return False

    # ---------- Reasoning ----------
    def initialize_graph_reasoning(self) -> bool:
        """Initialize the graph-based reasoning system."""
        try:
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

    def _extract_relevant_entities(self, question: str) -> str:
        """Extract entities relevant to the question from the graph."""
        try:
            words = question.lower().split()
            entity_queries = []
            for word in words:
                if len(word) > 3:
                    results = self.graph.query(
                        """
                        MATCH (e:Entity)
                        WHERE toLower(e.name) CONTAINS $word
                        RETURN e.name AS name, e.type AS type
                        LIMIT 5
                        """,
                        {"word": word}
                    )
                    entity_queries.extend(results)

            if not entity_queries:
                entity_queries = self.graph.query(
                    """
                    MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk)
                    WITH e, count(c) as mentions
                    ORDER BY mentions DESC
                    RETURN e.name AS name, e.type AS type
                    LIMIT 10
                    """
                )

            entities_info = ""
            for result in entity_queries[:10]:
                entities_info += f"Entity: {result['name']} (Type: {result.get('type','')})\n"

            return entities_info or "No entities found"

        except Exception as e:
            self.logger.error(f"Failed to extract entities: {e}")
            return "No entities found"

    def _get_graph_context(self, entities_info: str) -> str:
        """Get graph context including relationships for the relevant entities."""
        try:
            entity_names = []
            for line in entities_info.split('\n'):
                if line.startswith('Entity:'):
                    entity_name = line.split('Entity:')[1].split('(Type:')[0].strip()
                    entity_names.append(entity_name)

            if not entity_names:
                return "No graph context available"

            graph_context = ""
            for entity_name in entity_names[:5]:
                # relationships
                results = self.graph.query(
                    """
                    MATCH (e1:Entity {name: $entity_name})-[r:RELATES]->(e2:Entity)
                    RETURN e1.name AS s, r.type AS t, e2.name AS o, e2.type AS otype
                    LIMIT 5
                    """,
                    {"entity_name": entity_name}
                )
                for result in results:
                    graph_context += f"{result['s']} --[{result['t']}]--> {result['o']} ({result.get('otype','')})\n"

                # chunk context
                chunk_results = self.graph.query(
                    """
                    MATCH (e:Entity {name: $entity_name})-[:MENTIONED_IN]->(c:Chunk)
                    RETURN c.text AS text
                    LIMIT 2
                    """,
                    {"entity_name": entity_name}
                )
                for chunk in chunk_results:
                    text = chunk['text']
                    if len(text) > 200:
                        text = text[:200] + "..."
                    graph_context += f"Context for {entity_name}: {text}\n"

            return graph_context if graph_context else "No relationships found"

        except Exception as e:
            self.logger.error(f"Failed to get graph context: {e}")
            return f"Error retrieving graph context: {str(e)}"

    def query(self, question: str) -> Dict[str, Any]:
        """Query the Graph RAG system using graph-based reasoning."""
        try:
            if self.graph_reasoner is None:
                self.logger.info("🔄 Initializing graph reasoning...")
                if not self.initialize_graph_reasoning():
                    return {"error": "Failed to initialize graph reasoning system."}

            self.logger.info(f"❓ Processing graph query: {question}")
            query_analysis = self.query_analyzer.invoke({"question": question})

            entities_info = self._extract_relevant_entities(question)
            graph_context = self._get_graph_context(entities_info)

            answer = self.graph_reasoner.invoke({
                "question": question,
                "graph_context": graph_context,
                "entities_info": entities_info
            })

            response = {
                "question": question,
                "answer": answer,
                "query_analysis": query_analysis,
                "entities_found": len([ln for ln in entities_info.split("\n") if ln.startswith("Entity:")]),
                "reasoning_type": "graph_based_multi_hop",
                "graph_context": graph_context[:500] + "..." if len(graph_context) > 500 else graph_context
            }
            self.logger.info(f"✅ Graph reasoning completed with {response['entities_found']} entities")
            return response

        except Exception as e:
            self.logger.error(f"❌ Failed to process graph query: {e}")
            return {"error": f"Graph query failed: {str(e)}"}

    # ---------- Multi-hop ----------
    def _find_starting_entities(self, question: str) -> List[Dict]:
        """Find the most relevant starting entities for multi-hop traversal."""
        words = question.lower().split()
        relevant = []
        for w in words:
            if len(w) > 3:
                results = self.graph.query(
                    """
                    MATCH (e:Entity)
                    WHERE toLower(e.name) CONTAINS $w
                    WITH e, size([(e)-[:MENTIONED_IN]->(:Chunk)]) AS mentions
                    RETURN e.name AS name, e.type AS type, mentions
                    ORDER BY mentions DESC
                    LIMIT 3
                    """,
                    {"w": w}
                )
                relevant.extend(results)
        # dedupe by name
        seen, uniq = set(), []
        for r in relevant:
            if r["name"] not in seen:
                seen.add(r["name"])
                uniq.append(r)
        return uniq[:5]

    def _traverse_graph_multihop(self, starting_entity: Dict, max_hops: int) -> List[Dict]:
        """Traverse the graph from a starting entity up to max_hops."""
        paths = []
        for hop in range(1, max_hops + 1):
            results = self.graph.query(
                f"""
                MATCH path = (start:Entity {{name: $start_name}})-[:RELATES*1..{hop}]->(end:Entity)
                WHERE start <> end
                RETURN [node in nodes(path) | {{name: node.name, type: node.type}}] as path_nodes,
                       [rel in relationships(path) | rel.type] as relationship_types,
                       length(path) as path_length
                ORDER BY path_length ASC
                LIMIT 10
                """,
                {"start_name": starting_entity['name']}
            )
            for result in results:
                paths.append({
                    'starting_entity': starting_entity['name'],
                    'path_nodes': result['path_nodes'],
                    'relationships': result['relationship_types'],
                    'path_length': result['path_length'],
                    'hops': hop
                })
        return paths

    def _extract_path_information(self, path: Dict) -> str:
        """Extract contextual information for entities in a reasoning path."""
        s = f"Path: {path['starting_entity']}"
        for i, node in enumerate(path['path_nodes'][1:], 1):
            rel = path['relationships'][i-1] if i-1 < len(path['relationships']) else 'RELATES'
            s += f" --[{rel}]--> {node['name']} ({node.get('type','')})"
        for nm in [path['path_nodes'][0]['name'], path['path_nodes'][-1]['name']]:
            ctx = self.graph.query(
                "MATCH (e:Entity {name:$n})-[:MENTIONED_IN]->(c:Chunk) RETURN c.text AS t LIMIT 1", {"n": nm}
            )
            if ctx:
                t = ctx[0]["t"]
                s += f"\n  Context for {nm}: {(t[:150] + '...') if len(t)>150 else t}"
        return s

    def _format_reasoning_paths(self, paths: List[Dict]) -> str:
        """Format reasoning paths for display."""
        out = ""
        for i, path in enumerate(paths[:10], 1):
            out += f"\nPath {i} ({path['path_length']} hops):\n"
            chain = path['starting_entity']
            for j, node in enumerate(path['path_nodes'][1:], 1):
                rel = path['relationships'][j-1] if j-1 < len(path['relationships']) else 'RELATES'
                chain += f" --[{rel}]--> {node['name']}"
            out += f"  {chain}\n"
        return out

    def _format_collected_info(self, collected_info: Dict) -> str:
        """Format collected information from reasoning paths."""
        return "\n".join(f"{k.upper()}:\n{v}\n" for k, v in collected_info.items())

    def multi_hop_query(self, question: str, max_hops: int = 3) -> Dict[str, Any]:
        """Perform multi-hop reasoning through the graph."""
        try:
            if self.graph_reasoner is None:
                if not self.initialize_graph_reasoning():
                    return {"error": "Failed to initialize graph reasoning system."}

            self.logger.info(f"🔍 Starting multi-hop reasoning (max {max_hops} hops): {question}")
            starting_entities = self._find_starting_entities(question)
            if not starting_entities:
                return {"error": "No relevant starting entities found for multi-hop reasoning"}

            reasoning_paths = []
            collected = {}

            for entity in starting_entities[:3]:
                paths = self._traverse_graph_multihop(entity, max_hops)
                reasoning_paths.extend(paths)
                for path in paths:
                    pid = f"path_{len(collected)}"
                    collected[pid] = self._extract_path_information(path)

            synthesis_prompt = PromptTemplate(
                input_variables=["question", "reasoning_paths", "collected_info"],
                template="""
                Synthesize an answer using the multi-hop paths.

                Question: {question}

                Reasoning Paths Explored:
                {reasoning_paths}

                Information Collected from Paths:
                {collected_info}

                Provide a comprehensive answer that leverages the multi-hop relationships,
                explain the reasoning chain, and note conflicts if any.

                Answer:
                """
            )
            synthesis_chain = synthesis_prompt | self.llm | StrOutputParser()
            final_answer = synthesis_chain.invoke({
                "question": question,
                "reasoning_paths": self._format_reasoning_paths(reasoning_paths),
                "collected_info": self._format_collected_info(collected)
            })

            response = {
                "question": question,
                "answer": final_answer,
                "reasoning_type": "multi_hop_graph_traversal",
                "hops_explored": max_hops,
                "paths_found": len(reasoning_paths),
                "starting_entities": [e['name'] for e in starting_entities],
                "reasoning_paths": reasoning_paths[:5]
            }
            self.logger.info(f"✅ Multi-hop reasoning completed: {len(reasoning_paths)} paths explored")
            return response

        except Exception as e:
            self.logger.error(f"❌ Multi-hop reasoning failed: {e}")
            return {"error": f"Multi-hop reasoning failed: {str(e)}"}

    # ---------- Stats ----------
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the indexed documents."""
        try:
            result = self.graph.query("MATCH (n) RETURN count(n) as total_nodes")
            chunk_result = self.graph.query("MATCH (c:Chunk) RETURN count(c) as chunk_count")
            entity_result = self.graph.query("MATCH (e:Entity) RETURN count(e) as entity_count")
            rel_result = self.graph.query("MATCH ()-[r:RELATES]->() RETURN count(r) as rel_count")
            chunks_by_file = self.graph.query(
                "MATCH (c:Chunk) RETURN c.source_file as source_file, count(c) as chunk_count ORDER BY chunk_count DESC"
            )
            return {
                "processed_files": len(self.processed_files),
                "processed_file_list": list(self.processed_files.keys()),
                "data_directory": str(self.data_dir),
                "index_name": self.index_name,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "documents_in_db": 0,  # no Document label in this schema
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
    """Your original main flow (unchanged in UX)."""
    print("🚀 Initializing Graph RAG System...")
    print("=" * 50)

    # Initialize the GraphRAG system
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
