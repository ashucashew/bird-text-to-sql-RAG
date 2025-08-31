#!/usr/bin/env python3
"""
Demo script for the Text-to-SQL RAG system
This script demonstrates the vector search and schema retrieval functionality
without requiring an OpenAI API key
"""

import json
from vector_store import VectorStore
from data_preprocessor import DataPreprocessor

def demo_vector_search():
    """Demonstrate vector search functionality"""
    print("🔍 Demo: Vector Search Functionality")
    print("=" * 50)
    
    # Initialize vector store
    print("Initializing vector store...")
    vector_store = VectorStore()
    
    # Load training data and add to vector store
    print("Loading training data...")
    with open('training_data.json', 'r', encoding='utf-8') as f:
        training_data = json.load(f)
    
    print(f"Adding {len(training_data)} documents to vector store...")
    vector_store.add_documents(training_data)
    
    # Get collection statistics
    stats = vector_store.get_collection_stats()
    print(f"\n📊 Vector Store Statistics:")
    print(f"Total documents: {stats['total_documents']}")
    print(f"Unique databases: {stats['unique_databases']}")
    print(f"Database IDs: {stats['database_ids']}")
    
    # Demo search queries
    demo_queries = [
        "Which driver has the fastest lap time?",
        "What is the average consumption of customers in SME segment?",
        "How many customers pay in EUR currency?",
        "Which superhero has the highest strength?",
        "What is the total revenue from transactions?"
    ]
    
    print(f"\n🔍 Demo Searches:")
    print("-" * 50)
    
    for i, query in enumerate(demo_queries, 1):
        print(f"\n{i}. Query: '{query}'")
        print("-" * 30)
        
        # Search for similar questions
        similar_docs = vector_store.search_similar(query, n_results=3)
        
        if similar_docs:
            for j, doc in enumerate(similar_docs, 1):
                metadata = doc['metadata']
                print(f"   Similar Question {j}:")
                print(f"   - Question: {metadata['question']}")
                print(f"   - Database: {metadata['db_id']}")
                print(f"   - Difficulty: {metadata['difficulty']}")
                print(f"   - Similarity Score: {1 - doc['distance']:.3f}")
                print()
        else:
            print("   No similar questions found.")
    
    return vector_store

def demo_schema_retrieval(vector_store):
    """Demonstrate schema retrieval functionality"""
    print("\n🗄️ Demo: Schema Retrieval Functionality")
    print("=" * 50)
    
    # Demo databases
    demo_databases = ['formula_1', 'debit_card_specializing', 'superhero']
    
    for db_id in demo_databases:
        print(f"\n📋 Schema for database: {db_id}")
        print("-" * 40)
        
        schema_info = vector_store.get_schema_info(db_id)
        
        if schema_info:
            for table_name, columns in schema_info.items():
                print(f"Table: {table_name}")
                for col in columns:
                    if 'column_name' in col and 'column_description' in col:
                        col_name = col['column_name']
                        col_desc = col['column_description']
                        data_format = col.get('data_format', '')
                        print(f"  - {col_name}: {col_desc} ({data_format})")
                print()
        else:
            print("Schema information not available.")

def demo_rag_pipeline():
    """Demonstrate the complete RAG pipeline (without SQL generation)"""
    print("\n🚀 Demo: Complete RAG Pipeline")
    print("=" * 50)
    
    # Initialize vector store
    vector_store = VectorStore()
    
    # Load training data
    with open('training_data.json', 'r', encoding='utf-8') as f:
        training_data = json.load(f)
    
    # Add documents to vector store
    vector_store.add_documents(training_data)
    
    # Demo question
    demo_question = "Which driver has the fastest lap time in Formula 1?"
    
    print(f"Question: {demo_question}")
    print("\n1️⃣ Step 1: Vector Search for Similar Questions")
    print("-" * 50)
    
    similar_docs = vector_store.search_similar(demo_question, n_results=3)
    
    if similar_docs:
        for i, doc in enumerate(similar_docs, 1):
            metadata = doc['metadata']
            print(f"Similar Question {i}:")
            print(f"  Question: {metadata['question']}")
            print(f"  Evidence: {metadata['evidence']}")
            print(f"  SQL: {metadata['sql']}")
            print(f"  Database: {metadata['db_id']}")
            print(f"  Similarity: {1 - doc['distance']:.3f}")
            print()
    
    print("2️⃣ Step 2: Schema Retrieval")
    print("-" * 50)
    
    # Identify database
    db_id = 'formula_1'  # We know this from the question
    print(f"Identified database: {db_id}")
    
    schema_info = vector_store.get_schema_info(db_id)
    if schema_info:
        print("Relevant tables and columns:")
        for table_name, columns in schema_info.items():
            print(f"  {table_name}:")
            for col in columns:
                if 'column_name' in col and 'column_description' in col:
                    print(f"    - {col['column_name']}: {col['column_description']}")
    
    print("\n3️⃣ Step 3: Context Assembly")
    print("-" * 50)
    print("The system would now combine:")
    print("- Similar questions and their SQL solutions")
    print("- Database schema information")
    print("- User's question")
    print("\nThis context would be sent to an LLM to generate SQL.")
    
    print("\n4️⃣ Step 4: SQL Generation (requires OpenAI API)")
    print("-" * 50)
    print("With an OpenAI API key, the system would:")
    print("- Send the assembled context to GPT-3.5-turbo or GPT-4")
    print("- Generate a SQL query based on the context")
    print("- Execute the query on the database")
    print("- Return the results")

def main():
    """Main demo function"""
    print("🤖 Text-to-SQL RAG System Demo")
    print("=" * 60)
    print("This demo shows the RAG system functionality without requiring an OpenAI API key.")
    print()
    
    try:
        # Demo 1: Vector Search
        vector_store = demo_vector_search()
        
        # Demo 2: Schema Retrieval
        demo_schema_retrieval(vector_store)
        
        # Demo 3: Complete RAG Pipeline
        demo_rag_pipeline()
        
        print("\n✅ Demo completed successfully!")
        print("\nTo use the full system with SQL generation:")
        print("1. Add your OpenAI API key to the .env file")
        print("2. Run: streamlit run chatbot_interface.py")
        print("3. Or run: python text_to_sql_rag.py")
        
    except Exception as e:
        print(f"❌ Demo failed: {str(e)}")
        print("Make sure you've run: python data_preprocessor.py")

if __name__ == "__main__":
    main() 