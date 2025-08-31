import os
import json
import logging
from typing import List, Dict, Any, Optional
from vector_store import VectorStore
from langchain_anthropic import ChatAnthropic
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage
import sqlite3
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('rag_system.log')
    ]
)
logger = logging.getLogger(__name__)

class TextToSQLRAG:
    def __init__(self, vector_store: VectorStore, model_name: str = "claude-3-5-sonnet-20241022"):
        """
        Initialize the Text-to-SQL RAG system with Anthropic's Claude
        
        Args:
            vector_store: Initialized vector store instance
            model_name: Anthropic model to use for SQL generation
        """
        logger.info(f"🚀 Initializing TextToSQL RAG system with model: {model_name}")
        self.vector_store = vector_store
        self.llm = ChatAnthropic(
            model=model_name,
            temperature=0.1,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY")
        )
        logger.info("✅ RAG system initialized successfully")
        
        # SQL generation prompt template
        self.sql_prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are an expert SQL query generator. Your task is to generate SQL queries based on natural language questions and database schema information.

Given a question and relevant context from similar questions, generate a SQL query that answers the question.

Important guidelines:
1. Use the provided schema information to understand table and column names
2. Pay attention to the evidence and reasoning from similar questions
3. Generate SQL that is compatible with SQLite syntax
4. Be precise and accurate in your query generation
5. Use proper JOINs when multiple tables are involved
6. Handle aggregations, filtering, and sorting appropriately
7. Return ONLY the SQL query, no explanations or markdown formatting

Context from similar questions:
{similar_questions_context}

Database Schema:
{schema_context}

Question: {user_question}

Generate a SQL query to answer this question:"""),
            ("human", "{user_question}")
        ])
    
    def get_similar_questions_context(self, query: str, n_results: int = 3) -> str:
        """
        Get context from similar questions in the vector store
        
        Args:
            query: User's question
            n_results: Number of similar questions to retrieve
            
        Returns:
            Formatted context string from similar questions
        """
        logger.info(f"🔍 Searching for similar questions (n={n_results})")
        logger.info(f"   Query: {query}")
        
        similar_docs = self.vector_store.search_similar(query, n_results=n_results)
        
        if not similar_docs:
            logger.warning("⚠️  No similar questions found in vector store")
            return "No similar questions found."
        
        logger.info(f"✅ Found {len(similar_docs)} similar questions")
        
        context_parts = []
        for i, doc in enumerate(similar_docs, 1):
            metadata = doc['metadata']
            logger.info(f"   Similar Question {i}:")
            logger.info(f"     - Question: {metadata['question']}")
            logger.info(f"     - Database: {metadata['db_id']}")
            logger.info(f"     - Difficulty: {metadata['difficulty']}")
            logger.info(f"     - SQL: {metadata['sql'][:100]}...")
            
            context_parts.append(f"Similar Question {i}:")
            context_parts.append(f"Question: {metadata['question']}")
            context_parts.append(f"Evidence: {metadata['evidence']}")
            context_parts.append(f"SQL: {metadata['sql']}")
            context_parts.append(f"Database: {metadata['db_id']}")
            context_parts.append(f"Difficulty: {metadata['difficulty']}")
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def get_schema_context(self, db_id: str) -> str:
        """
        Get formatted schema context for a database
        
        Args:
            db_id: Database ID
            
        Returns:
            Formatted schema context string
        """
        logger.info(f"🗄️  Retrieving schema for database: {db_id}")
        
        schema_info = self.vector_store.get_schema_info(db_id)
        
        if not schema_info:
            logger.warning(f"⚠️  Schema information not available for database: {db_id}")
            return "Schema information not available."
        
        logger.info(f"✅ Retrieved schema with {len(schema_info)} tables")
        
        schema_parts = []
        for table_name, columns in schema_info.items():
            logger.info(f"   Table: {table_name} ({len(columns)} columns)")
            schema_parts.append(f"Table: {table_name}")
            for col in columns:
                if 'column_name' in col and 'column_description' in col:
                    col_name = col['column_name']
                    col_desc = col['column_description']
                    data_format = col.get('data_format', '')
                    logger.info(f"     - {col_name}: {col_desc} ({data_format})")
                    schema_parts.append(f"  - {col_name}: {col_desc} ({data_format})")
            schema_parts.append("")
        
        return "\n".join(schema_parts)
    
    def identify_database(self, query: str) -> Optional[str]:
        """
        Identify which database the query is about based on similar questions
        
        Args:
            query: User's question
            
        Returns:
            Database ID or None if not found
        """
        logger.info(f"🎯 Identifying database for query: {query}")
        
        similar_docs = self.vector_store.search_similar(query, n_results=5)
        
        if not similar_docs:
            logger.warning("⚠️  No similar documents found for database identification")
            return None
        
        # Count database occurrences
        db_counts = {}
        for doc in similar_docs:
            db_id = doc['metadata']['db_id']
            db_counts[db_id] = db_counts.get(db_id, 0) + 1
        
        logger.info(f"📊 Database frequency analysis:")
        for db_id, count in db_counts.items():
            logger.info(f"   - {db_id}: {count} occurrences")
        
        # Return the most common database
        if db_counts:
            most_common_db = max(db_counts, key=db_counts.get)
            logger.info(f"✅ Identified database: {most_common_db}")
            return most_common_db
        
        logger.warning("⚠️  Could not identify database")
        return None
    
    def generate_sql(self, question: str, db_id: str = None) -> Dict[str, Any]:
        """
        Generate SQL query using RAG approach with Claude
        
        Args:
            question: User's natural language question
            db_id: Optional database ID (if not provided, will be inferred)
            
        Returns:
            Dictionary containing generated SQL and metadata
        """
        logger.info(f"🤖 Starting SQL generation for question: {question}")
        
        # Identify database if not provided
        if not db_id:
            logger.info("🔍 Database not provided, attempting to identify...")
            db_id = self.identify_database(question)
            if not db_id:
                logger.error("❌ Could not identify relevant database")
                return {
                    'sql': None,
                    'error': 'Could not identify relevant database for the question.',
                    'db_id': None,
                    'similar_questions': [],
                    'schema_context': ''
                }
        else:
            logger.info(f"✅ Using provided database: {db_id}")
        
        # Get similar questions context
        logger.info("📚 Retrieving similar questions context...")
        similar_questions_context = self.get_similar_questions_context(question)
        
        # Get schema context
        logger.info("🏗️  Retrieving schema context...")
        schema_context = self.get_schema_context(db_id)
        
        # Generate SQL using Claude
        logger.info("🧠 Generating SQL with Claude...")
        try:
            messages = self.sql_prompt_template.format_messages(
                similar_questions_context=similar_questions_context,
                schema_context=schema_context,
                user_question=question
            )
            
            logger.info("📤 Sending request to Claude...")
            response = self.llm.invoke(messages)
            generated_sql = response.content.strip()
            
            logger.info("📥 Received response from Claude")
            logger.info(f"🔧 Raw SQL: {generated_sql}")
            
            # Clean up the SQL (remove markdown formatting if present)
            if generated_sql.startswith('```sql'):
                generated_sql = generated_sql[6:]
            if generated_sql.endswith('```'):
                generated_sql = generated_sql[:-3]
            generated_sql = generated_sql.strip()
            
            logger.info(f"✅ Final SQL: {generated_sql}")
            
            return {
                'sql': generated_sql,
                'db_id': db_id,
                'similar_questions_context': similar_questions_context,
                'schema_context': schema_context,
                'error': None
            }
            
        except Exception as e:
            logger.error(f"❌ Error generating SQL: {str(e)}")
            return {
                'sql': None,
                'error': f'Error generating SQL: {str(e)}',
                'db_id': db_id,
                'similar_questions_context': similar_questions_context,
                'schema_context': schema_context
            }
    
    def execute_sql(self, sql: str, db_id: str) -> Dict[str, Any]:
        """
        Execute SQL query on the database
        
        Args:
            sql: SQL query to execute
            db_id: Database ID
            
        Returns:
            Dictionary containing query results and metadata
        """
        db_path = f"data_minidev/MINIDEV/dev_databases/{db_id}/{db_id}.sqlite"
        
        logger.info(f"💾 Executing SQL on database: {db_path}")
        logger.info(f"🔧 SQL Query: {sql}")
        
        if not os.path.exists(db_path):
            logger.error(f"❌ Database file not found: {db_path}")
            return {
                'results': None,
                'error': f'Database file not found: {db_path}',
                'row_count': 0
            }
        
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            logger.info("📊 Executing query...")
            # Execute query
            cursor.execute(sql)
            
            # Get results
            if sql.strip().upper().startswith('SELECT'):
                results = cursor.fetchall()
                column_names = [description[0] for description in cursor.description]
                
                logger.info(f"✅ Query executed successfully")
                logger.info(f"   - Columns: {column_names}")
                logger.info(f"   - Rows returned: {len(results)}")
                
                # Format results as list of dictionaries
                formatted_results = []
                for row in results:
                    formatted_results.append(dict(zip(column_names, row)))
                
                # Log first few results
                if formatted_results:
                    logger.info("📋 First few results:")
                    for i, row in enumerate(formatted_results[:3]):
                        logger.info(f"   Row {i+1}: {row}")
                
                return {
                    'results': formatted_results,
                    'column_names': column_names,
                    'row_count': len(results),
                    'error': None
                }
            else:
                # For non-SELECT queries
                conn.commit()
                logger.info(f"✅ Non-SELECT query executed successfully")
                logger.info(f"   - Rows affected: {cursor.rowcount}")
                return {
                    'results': None,
                    'row_count': cursor.rowcount,
                    'error': None
                }
                
        except sqlite3.Error as e:
            logger.error(f"❌ SQL execution error: {str(e)}")
            return {
                'results': None,
                'error': f'SQL execution error: {str(e)}',
                'row_count': 0
            }
        finally:
            if 'conn' in locals():
                conn.close()
                logger.info("🔒 Database connection closed")
    
    def process_question(self, question: str) -> Dict[str, Any]:
        """
        Complete pipeline: question -> SQL -> execution -> results
        
        Args:
            question: User's natural language question
            
        Returns:
            Complete response with SQL generation and execution results
        """
        logger.info("=" * 80)
        logger.info(f"🚀 PROCESSING NEW QUESTION: {question}")
        logger.info("=" * 80)
        
        # Generate SQL
        logger.info("📝 STEP 1: SQL Generation")
        sql_result = self.generate_sql(question)
        
        if sql_result['error']:
            logger.error(f"❌ SQL generation failed: {sql_result['error']}")
            return sql_result
        
        logger.info("✅ SQL generation completed successfully")
        
        # Execute SQL if generation was successful
        if sql_result['sql']:
            logger.info("⚡ STEP 2: SQL Execution")
            execution_result = self.execute_sql(sql_result['sql'], sql_result['db_id'])
            sql_result.update(execution_result)
            
            if execution_result.get('error'):
                logger.error(f"❌ SQL execution failed: {execution_result['error']}")
            else:
                logger.info("✅ SQL execution completed successfully")
        
        logger.info("=" * 80)
        logger.info("🎉 QUESTION PROCESSING COMPLETED")
        logger.info("=" * 80)
        
        return sql_result

def main():
    """
    Main function for testing the Text-to-SQL RAG system with Claude
    """
    logger.info("🧪 Starting RAG system test")
    
    # Initialize vector store
    logger.info("📚 Initializing vector store...")
    vector_store = VectorStore()
    
    # Initialize RAG system with Claude
    logger.info("🤖 Initializing RAG system...")
    rag_system = TextToSQLRAG(vector_store, model_name="claude-3-5-sonnet-20241022")
    
    # Test questions
    test_questions = [
        "Which driver has the fastest lap time?",
        "What is the average consumption of customers in SME segment?",
        "How many customers pay in EUR currency?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        logger.info(f"\n🧪 TEST {i}/{len(test_questions)}")
        result = rag_system.process_question(question)
        
        logger.info(f"📊 Test {i} Results:")
        logger.info(f"   - Database: {result.get('db_id', 'Unknown')}")
        logger.info(f"   - SQL: {result.get('sql', 'None')}")
        
        if result.get('error'):
            logger.error(f"   - Error: {result['error']}")
        else:
            logger.info(f"   - Results: {result.get('row_count', 0)} rows")

if __name__ == "__main__":
    main() 