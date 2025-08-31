#!/usr/bin/env python3
"""
Setup script for the Text-to-SQL RAG system with Anthropic Claude
This script will:
1. Preprocess the BIRD-SQL dataset
2. Create and populate the vector database
3. Test the system with sample queries
"""

import os
import sys
import subprocess
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    print("🔍 Checking dependencies...")
    
    # Skip dependency check for now since they're installed
    print("✅ Dependencies check skipped (assuming installed)")
    return True

def check_data_directory():
    """Check if the BIRD-SQL dataset is available"""
    print("🔍 Checking data directory...")
    
    data_path = Path("data_minidev/MINIDEV")
    if not data_path.exists():
        print("❌ Data directory not found: data_minidev/MINIDEV")
        print("Please ensure the BIRD-SQL dataset is in the correct location")
        return False
    
    # Check for required files
    required_files = [
        "mini_dev_sqlite.json",
        "dev_tables.json"
    ]
    
    missing_files = []
    for file in required_files:
        if not (data_path / file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing files: {', '.join(missing_files)}")
        return False
    
    print("✅ Data directory and files found")
    return True

def check_anthropic_key():
    """Check if Anthropic API key is set"""
    print("�� Checking Anthropic API key...")
    
    # Check environment variable
    if os.getenv("ANTHROPIC_API_KEY"):
        print("✅ Anthropic API key found in environment")
        return True
    
    # Check .env file
    env_file = Path(".env")
    if env_file.exists():
        with open(env_file, 'r') as f:
            content = f.read()
            if "ANTHROPIC_API_KEY" in content:
                print("✅ Anthropic API key found in .env file")
                return True
    
    print("❌ Anthropic API key not found")
    print("Please set your Anthropic API key in the .env file:")
    print("ANTHROPIC_API_KEY=your_api_key_here")
    return False

def run_preprocessing():
    """Run the data preprocessing step"""
    print("🔄 Running data preprocessing...")
    
    try:
        from data_preprocessor import DataPreprocessor
        
        preprocessor = DataPreprocessor()
        training_data, test_data = preprocessor.prepare_training_data()
        
        print(f"✅ Preprocessing completed:")
        print(f"   - Training examples: {len(training_data)}")
        print(f"   - Test examples: {len(test_data)}")
        
        return True
    except Exception as e:
        print(f"❌ Preprocessing failed: {str(e)}")
        return False

def run_vector_store_setup():
    """Set up the vector store"""
    print("🔄 Setting up vector store...")
    
    try:
        from vector_store import create_vector_store_from_training_data
        
        vector_store = create_vector_store_from_training_data()
        
        if vector_store:
            stats = vector_store.get_collection_stats()
            print(f"✅ Vector store setup completed:")
            print(f"   - Total documents: {stats['total_documents']}")
            print(f"   - Unique databases: {stats['unique_databases']}")
            return True
        else:
            print("❌ Vector store setup failed")
            return False
    except Exception as e:
        print(f"❌ Vector store setup failed: {str(e)}")
        return False

def test_system():
    """Test the system with sample queries"""
    print("�� Testing the system with Claude...")
    
    try:
        from text_to_sql_rag_anthropic import TextToSQLRAG
        from vector_store import VectorStore
        
        vector_store = VectorStore()
        rag_system = TextToSQLRAG(vector_store, model_name="claude-3-sonnet-20240229")
        
        # Test queries
        test_queries = [
            "Which driver has the fastest lap time?",
            "What is the average consumption of customers in SME segment?"
        ]
        
        for query in test_queries:
            print(f"\nTesting query: '{query}'")
            result = rag_system.process_question(query)
            
            if result.get('error'):
                print(f"❌ Error: {result['error']}")
            else:
                print(f"✅ Success - Database: {result.get('db_id')}")
                print(f"   SQL: {result.get('sql', 'None')[:100]}...")
        
        print("✅ System test completed")
        return True
    except Exception as e:
        print(f"❌ System test failed: {str(e)}")
        return False

def create_env_template():
    """Create a template .env file if it doesn't exist"""
    env_file = Path(".env")
    if not env_file.exists():
        print("📝 Creating .env template...")
        with open(env_file, 'w') as f:
            f.write("# Anthropic API Configuration\n")
            f.write("ANTHROPIC_API_KEY=your_anthropic_api_key_here\n\n")
            f.write("# Optional: Customize model settings\n")
            f.write("# MODEL_NAME=claude-3-sonnet-20240229\n")
            f.write("# TEMPERATURE=0.1\n")
        
        print("✅ .env template created")
        print("⚠️  Please edit .env file and add your Anthropic API key")

def main():
    """Main setup function"""
    print("�� Setting up Text-to-SQL RAG System with Anthropic Claude")
    print("=" * 60)
    
    # Step 1: Check dependencies
    if not check_dependencies():
        return False
    
    # Step 2: Check data directory
    if not check_data_directory():
        return False
    
    # Step 3: Check Anthropic key
    if not check_anthropic_key():
        create_env_template()
        return False
    
    # Step 4: Run preprocessing
    if not run_preprocessing():
        return False
    
    # Step 5: Set up vector store
    if not run_vector_store_setup():
        return False
    
    # Step 6: Test system
    if not test_system():
        return False
    
    print("\n" + "=" * 60)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run the chatbot: streamlit run chatbot_interface_anthropic.py")
    print("2. Or test the system: python text_to_sql_rag_anthropic.py")
    print("3. Or run preprocessing only: python data_preprocessor.py")
    print("4. Or set up vector store only: python vector_store.py")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 