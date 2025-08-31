import json
import chromadb
import logging
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Any
import os

# Configure logging
logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, embedding_model_name="all-MiniLM-L6-v2"):
        """
        Initialize the vector store with ChromaDB and sentence transformers
        
        Args:
            embedding_model_name: Name of the sentence transformer model to use
        """
        logger.info(f"🔧 Initializing VectorStore with embedding model: {embedding_model_name}")
        
        self.embedding_model = SentenceTransformer(embedding_model_name)
        logger.info("✅ Sentence transformer model loaded")
        
        # Initialize ChromaDB with new client
        logger.info("🗄️  Initializing ChromaDB client...")
        self.client = chromadb.PersistentClient(path="./chroma_db")
        
        # Create or get collection
        logger.info("📚 Creating/getting collection: text_to_sql_rag")
        self.collection = self.client.get_or_create_collection(
            name="text_to_sql_rag",
            metadata={"hnsw:space": "cosine"}
        )
        logger.info("✅ Vector store initialized successfully")
        
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        Add documents to the vector store
        
        Args:
            documents: List of document dictionaries with 'content_for_embedding' and metadata
        """
        if not documents:
            logger.warning("⚠️  No documents to add")
            return
        
        logger.info(f"📝 Adding {len(documents)} documents to vector store")
        
        # Prepare data for ChromaDB
        ids = []
        texts = []
        metadatas = []
        
        for i, doc in enumerate(documents):
            # Generate unique ID
            doc_id = f"doc_{doc['question_id']}_{doc['db_id']}"
            ids.append(doc_id)
            
            # Use the prepared content for embedding
            texts.append(doc['content_for_embedding'])
            
            # Store metadata
            metadata = {
                'question_id': doc['question_id'],
                'db_id': doc['db_id'],
                'question': doc['question'],
                'evidence': doc['evidence'],
                'sql': doc['sql'],
                'difficulty': doc['difficulty']
            }
            metadatas.append(metadata)
            
            if i < 3:  # Log first few documents
                logger.info(f"   Document {i+1}: {doc['question'][:50]}... (DB: {doc['db_id']})")
        
        # Add to ChromaDB
        logger.info("💾 Adding documents to ChromaDB...")
        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"✅ Successfully added {len(documents)} documents to vector store")
    
    def search_similar(self, query: str, n_results: int = 5, filter_db_id: str = None) -> List[Dict[str, Any]]:
        """
        Search for similar documents based on query
        
        Args:
            query: The search query
            n_results: Number of results to return
            filter_db_id: Optional database ID to filter results
            
        Returns:
            List of similar documents with metadata
        """
        logger.info(f"🔍 Searching for similar documents")
        logger.info(f"   Query: {query}")
        logger.info(f"   n_results: {n_results}")
        if filter_db_id:
            logger.info(f"   Filter: db_id = {filter_db_id}")
        
        # Prepare query
        where_filter = None
        if filter_db_id:
            where_filter = {"db_id": filter_db_id}
        
        # Search in ChromaDB
        logger.info("📊 Executing vector search...")
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter
        )
        
        # Format results
        similar_docs = []
        if results['metadatas'] and results['metadatas'][0]:
            logger.info(f"✅ Found {len(results['metadatas'][0])} similar documents")
            
            for i, metadata in enumerate(results['metadatas'][0]):
                doc = {
                    'metadata': metadata,
                    'distance': results['distances'][0][i] if results['distances'] else None,
                    'id': results['ids'][0][i] if results['ids'] else None
                }
                similar_docs.append(doc)
                
                # Log each result
                logger.info(f"   Result {i+1}:")
                logger.info(f"     - Question: {metadata['question'][:60]}...")
                logger.info(f"     - Database: {metadata['db_id']}")
                logger.info(f"     - Difficulty: {metadata['difficulty']}")
                if doc['distance'] is not None:
                    logger.info(f"     - Distance: {doc['distance']:.4f}")
        else:
            logger.warning("⚠️  No similar documents found")
        
        return similar_docs
    
    def get_schema_info(self, db_id: str) -> Dict[str, Any]:
        """
        Get schema information for a specific database
        
        Args:
            db_id: Database ID
            
        Returns:
            Schema information dictionary
        """
        logger.info(f"🏗️  Retrieving schema info for database: {db_id}")
        
        # Search for documents from this database to get schema info
        logger.info("🔍 Searching for schema documents...")
        results = self.collection.query(
            query_texts=["schema database table"],
            n_results=1,
            where={"db_id": db_id}
        )
        
        if results['metadatas'] and results['metadatas'][0]:
            logger.info("✅ Found schema documents, loading schema info...")
            # The first document should contain schema info
            # We'll need to load this from the original training data
            schema_info = self._load_schema_from_training_data(db_id)
            logger.info(f"📋 Loaded schema with {len(schema_info)} tables")
            return schema_info
        else:
            logger.warning(f"⚠️  No schema documents found for database: {db_id}")
        
        return {}
    
    def _load_schema_from_training_data(self, db_id: str) -> Dict[str, Any]:
        """
        Load schema information from the training data file
        
        Args:
            db_id: Database ID
            
        Returns:
            Schema information
        """
        logger.info(f"📂 Loading schema from training data for: {db_id}")
        
        try:
            with open('training_data.json', 'r', encoding='utf-8') as f:
                training_data = json.load(f)
            
            # Find a document with matching db_id
            for doc in training_data:
                if doc['db_id'] == db_id:
                    schema_info = doc.get('schema_info', {})
                    logger.info(f"✅ Found schema info with {len(schema_info)} tables")
                    return schema_info
            
            logger.warning(f"⚠️  No schema info found for database: {db_id}")
            
        except FileNotFoundError:
            logger.error("❌ Training data file not found")
        except Exception as e:
            logger.error(f"❌ Error loading schema: {str(e)}")
        
        return {}
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store collection
        
        Returns:
            Dictionary with collection statistics
        """
        logger.info("📊 Getting collection statistics...")
        
        count = self.collection.count()
        logger.info(f"   Total documents: {count}")
        
        # Get unique database IDs
        all_metadatas = self.collection.get()['metadatas']
        db_ids = set()
        difficulties = set()
        
        for metadata in all_metadatas:
            if metadata:
                db_ids.add(metadata.get('db_id', ''))
                difficulties.add(metadata.get('difficulty', ''))
        
        stats = {
            'total_documents': count,
            'unique_databases': len(db_ids),
            'database_ids': list(db_ids),
            'difficulties': list(difficulties)
        }
        
        logger.info(f"   Unique databases: {len(db_ids)}")
        logger.info(f"   Database IDs: {list(db_ids)}")
        logger.info(f"   Difficulties: {list(difficulties)}")
        
        return stats

def create_vector_store_from_training_data():
    """
    Create and populate the vector store from training data
    """
    logger.info("🚀 Creating vector store from training data")
    
    # Load training data
    try:
        logger.info("📂 Loading training data...")
        with open('training_data.json', 'r', encoding='utf-8') as f:
            training_data = json.load(f)
        logger.info(f"✅ Loaded {len(training_data)} training documents")
    except FileNotFoundError:
        logger.error("❌ Training data not found. Please run data_preprocessor.py first.")
        return None
    
    # Initialize vector store
    logger.info("🔧 Initializing vector store...")
    vector_store = VectorStore()
    
    # Add documents to vector store
    logger.info("📝 Adding documents to vector store...")
    vector_store.add_documents(training_data)
    
    # Print statistics
    logger.info("📊 Getting final statistics...")
    stats = vector_store.get_collection_stats()
    
    logger.info("🎉 Vector store creation completed!")
    logger.info(f"📈 Final stats:")
    logger.info(f"   - Total documents: {stats['total_documents']}")
    logger.info(f"   - Unique databases: {stats['unique_databases']}")
    logger.info(f"   - Database IDs: {stats['database_ids']}")
    
    return vector_store

if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Create vector store from training data
    vector_store = create_vector_store_from_training_data()
    
    if vector_store:
        # Test search functionality
        test_query = "Which driver has the fastest lap time?"
        logger.info(f"\n🧪 Testing search with query: {test_query}")
        
        results = vector_store.search_similar(test_query, n_results=3)
        
        logger.info(f"📋 Search results:")
        for i, result in enumerate(results):
            logger.info(f"   Result {i+1}:")
            logger.info(f"     - Question: {result['metadata']['question']}")
            logger.info(f"     - Database: {result['metadata']['db_id']}")
            logger.info(f"     - Difficulty: {result['metadata']['difficulty']}")
            if result['distance'] is not None:
                logger.info(f"     - Distance: {result['distance']:.4f}") 