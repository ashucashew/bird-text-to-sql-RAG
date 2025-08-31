#!/usr/bin/env python3
"""
Evaluation script for the Text-to-SQL RAG system
Tests the system on the held-out test set and provides performance metrics
"""

import json
import os
from typing import List, Dict, Any
from text_to_sql_rag import TextToSQLRAG
from vector_store import VectorStore
import time
from collections import defaultdict

class TextToSQLEvaluator:
    def __init__(self):
        """Initialize the evaluator"""
        self.vector_store = VectorStore()
        self.rag_system = TextToSQLRAG(self.vector_store)
        self.results = []
        
    def load_test_data(self) -> List[Dict[str, Any]]:
        """Load the test dataset"""
        try:
            with open('test_data.json', 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print("❌ Test data not found. Please run data_preprocessor.py first.")
            return []
    
    def evaluate_single_query(self, test_item: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a single test query"""
        start_time = time.time()
        
        try:
            # Process the question
            result = self.rag_system.process_question(test_item['question'])
            
            evaluation = {
                'question_id': test_item['question_id'],
                'db_id': test_item['db_id'],
                'question': test_item['question'],
                'expected_sql': test_item['SQL'],
                'generated_sql': result.get('sql'),
                'database_identified': result.get('db_id') == test_item['db_id'],
                'sql_generated': result.get('sql') is not None,
                'execution_successful': result.get('error') is None,
                'execution_time': time.time() - start_time,
                'error': result.get('error'),
                'row_count': result.get('row_count', 0)
            }
            
            return evaluation
            
        except Exception as e:
            return {
                'question_id': test_item['question_id'],
                'db_id': test_item['db_id'],
                'question': test_item['question'],
                'expected_sql': test_item['SQL'],
                'generated_sql': None,
                'database_identified': False,
                'sql_generated': False,
                'execution_successful': False,
                'execution_time': time.time() - start_time,
                'error': str(e),
                'row_count': 0
            }
    
    def evaluate_all(self, max_queries: int = None) -> Dict[str, Any]:
        """Evaluate all test queries"""
        test_data = self.load_test_data()
        
        if not test_data:
            return {}
        
        if max_queries:
            test_data = test_data[:max_queries]
        
        print(f"🧪 Evaluating {len(test_data)} test queries...")
        
        for i, test_item in enumerate(test_data, 1):
            print(f"Processing query {i}/{len(test_data)}: {test_item['question'][:50]}...")
            result = self.evaluate_single_query(test_item)
            self.results.append(result)
        
        return self.calculate_metrics()
    
    def calculate_metrics(self) -> Dict[str, Any]:
        """Calculate evaluation metrics"""
        if not self.results:
            return {}
        
        total_queries = len(self.results)
        
        # Basic metrics
        database_identified = sum(1 for r in self.results if r['database_identified'])
        sql_generated = sum(1 for r in self.results if r['sql_generated'])
        execution_successful = sum(1 for r in self.results if r['execution_successful'])
        
        # Per-database metrics
        db_metrics = defaultdict(lambda: {'total': 0, 'identified': 0, 'generated': 0, 'executed': 0})
        
        for result in self.results:
            db_id = result['db_id']
            db_metrics[db_id]['total'] += 1
            if result['database_identified']:
                db_metrics[db_id]['identified'] += 1
            if result['sql_generated']:
                db_metrics[db_id]['generated'] += 1
            if result['execution_successful']:
                db_metrics[db_id]['executed'] += 1
        
        # Average execution time
        avg_execution_time = sum(r['execution_time'] for r in self.results) / total_queries
        
        metrics = {
            'total_queries': total_queries,
            'database_identification_rate': database_identified / total_queries,
            'sql_generation_rate': sql_generated / total_queries,
            'execution_success_rate': execution_successful / total_queries,
            'avg_execution_time': avg_execution_time,
            'per_database_metrics': dict(db_metrics),
            'results': self.results
        }
        
        return metrics
    
    def print_summary(self, metrics: Dict[str, Any]):
        """Print evaluation summary"""
        if not metrics:
            print("❌ No metrics to display")
            return
        
        print("\n" + "="*60)
        print("📊 EVALUATION SUMMARY")
        print("="*60)
        
        print(f"Total Queries: {metrics['total_queries']}")
        print(f"Database Identification Rate: {metrics['database_identification_rate']:.2%}")
        print(f"SQL Generation Rate: {metrics['sql_generation_rate']:.2%}")
        print(f"Execution Success Rate: {metrics['execution_success_rate']:.2%}")
        print(f"Average Execution Time: {metrics['avg_execution_time']:.2f}s")
        
        print("\n📈 Per-Database Performance:")
        print("-" * 40)
        for db_id, db_metric in metrics['per_database_metrics'].items():
            total = db_metric['total']
            identified = db_metric['identified']
            generated = db_metric['generated']
            executed = db_metric['executed']
            
            print(f"{db_id:25} | {identified:2}/{total} | {generated:2}/{total} | {executed:2}/{total}")
            print(f"{'':25} | {identified/total:6.1%} | {generated/total:6.1%} | {executed/total:6.1%}")
            print()
    
    def save_results(self, metrics: Dict[str, Any], filename: str = "evaluation_results.json"):
        """Save evaluation results to file"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"💾 Results saved to {filename}")
    
    def show_sample_results(self, n_samples: int = 5):
        """Show sample results for analysis"""
        if not self.results:
            print("❌ No results to display")
            return
        
        print(f"\n📋 Sample Results (showing {min(n_samples, len(self.results))} examples):")
        print("="*80)
        
        for i, result in enumerate(self.results[:n_samples], 1):
            print(f"\nExample {i}:")
            print(f"Question: {result['question']}")
            print(f"Database: {result['db_id']}")
            print(f"Database Identified: {'✅' if result['database_identified'] else '❌'}")
            print(f"SQL Generated: {'✅' if result['sql_generated'] else '❌'}")
            print(f"Execution Successful: {'✅' if result['execution_successful'] else '❌'}")
            
            if result['generated_sql']:
                print(f"Generated SQL: {result['generated_sql'][:100]}...")
            
            if result['error']:
                print(f"Error: {result['error']}")
            
            print("-" * 40)

def main():
    """Main evaluation function"""
    print("🚀 Starting Text-to-SQL RAG System Evaluation")
    print("="*60)
    
    # Initialize evaluator
    evaluator = TextToSQLEvaluator()
    
    # Check if test data exists
    if not os.path.exists('test_data.json'):
        print("❌ Test data not found. Please run data_preprocessor.py first.")
        return
    
    # Run evaluation
    print("🔍 Running evaluation...")
    metrics = evaluator.evaluate_all(max_queries=50)  # Limit to 50 queries for demo
    
    if metrics:
        # Print summary
        evaluator.print_summary(metrics)
        
        # Show sample results
        evaluator.show_sample_results(n_samples=3)
        
        # Save results
        evaluator.save_results(metrics)
        
        print("\n✅ Evaluation completed!")
    else:
        print("❌ Evaluation failed!")

if __name__ == "__main__":
    main() 