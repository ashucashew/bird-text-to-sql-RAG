import json
import pandas as pd
import os
from collections import defaultdict
import random

class DataPreprocessor:
    def __init__(self, data_dir="data_minidev/MINIDEV"):
        self.data_dir = data_dir
        self.training_data = []
        self.test_data = []
        
    def load_json_data(self, file_path):
        """Load JSON data from file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def load_schema_info(self, db_id):
        """Load schema information from CSV files"""
        schema_dir = os.path.join(self.data_dir, "dev_databases", db_id, "database_description")
        schema_info = {}
        
        if os.path.exists(schema_dir):
            for csv_file in os.listdir(schema_dir):
                if csv_file.endswith('.csv'):
                    table_name = csv_file.replace('.csv', '')
                    csv_path = os.path.join(schema_dir, csv_file)
                    try:
                        df = pd.read_csv(csv_path)
                        schema_info[table_name] = df.to_dict('records')
                    except Exception as e:
                        print(f"Error loading {csv_path}: {e}")
        
        return schema_info
    
    def split_data_by_db(self, data, test_size=15):
        """Split data by database ID, keeping test_size questions per db for testing"""
        db_groups = defaultdict(list)
        
        # Group data by db_id
        for item in data:
            db_groups[item['db_id']].append(item)
        
        training_data = []
        test_data = []
        
        for db_id, items in db_groups.items():
            # Shuffle items for random selection
            random.shuffle(items)
            
            # Take first test_size items for testing
            test_items = items[:test_size]
            training_items = items[test_size:]
            
            test_data.extend(test_items)
            training_data.extend(training_items)
            
            print(f"Database {db_id}: {len(training_items)} training, {len(test_items)} test")
        
        return training_data, test_data
    
    def remove_duplicates(self, data):
        """Remove duplicate question IDs from data"""
        seen_ids = set()
        unique_data = []
        
        for item in data:
            if item['question_id'] not in seen_ids:
                seen_ids.add(item['question_id'])
                unique_data.append(item)
            else:
                print(f"Removing duplicate question ID: {item['question_id']}")
        
        print(f"Removed {len(data) - len(unique_data)} duplicates")
        return unique_data
    
    def prepare_training_data(self):
        """Prepare training data with schema information"""
        # Load the main dataset
        json_file = os.path.join(self.data_dir, "mini_dev_sqlite.json")
        data = self.load_json_data(json_file)
        
        # Split data into training and test sets
        training_data, test_data = self.split_data_by_db(data)
        
        # Remove duplicates from training data
        training_data = self.remove_duplicates(training_data)
        
        # Prepare training data with schema information
        prepared_training_data = []
        
        for item in training_data:
            db_id = item['db_id']
            schema_info = self.load_schema_info(db_id)
            
            # Create a comprehensive document for vector storage
            document = {
                'question_id': item['question_id'],
                'db_id': db_id,
                'question': item['question'],
                'evidence': item['evidence'],
                'sql': item['SQL'],
                'difficulty': item['difficulty'],
                'schema_info': schema_info,
                'content_for_embedding': self.create_embedding_content(item, schema_info)
            }
            
            prepared_training_data.append(document)
        
        # Save the prepared data
        with open('training_data.json', 'w', encoding='utf-8') as f:
            json.dump(prepared_training_data, f, indent=2, ensure_ascii=False)
        
        with open('test_data.json', 'w', encoding='utf-8') as f:
            json.dump(test_data, f, indent=2, ensure_ascii=False)
        
        print(f"Prepared {len(prepared_training_data)} training examples")
        print(f"Prepared {len(test_data)} test examples")
        
        return prepared_training_data, test_data
    
    def create_embedding_content(self, item, schema_info):
        """Create content for embedding that includes question, evidence, and schema context"""
        content_parts = []
        
        # Add question and evidence
        content_parts.append(f"Question: {item['question']}")
        if item['evidence']:
            content_parts.append(f"Evidence: {item['evidence']}")
        
        # Add schema information
        if schema_info:
            content_parts.append("Database Schema:")
            for table_name, columns in schema_info.items():
                content_parts.append(f"Table: {table_name}")
                for col in columns:
                    if 'column_name' in col and 'column_description' in col:
                        content_parts.append(f"  - {col['column_name']}: {col['column_description']}")
        
        return "\n".join(content_parts)

if __name__ == "__main__":
    # Set random seed for reproducible splits
    random.seed(42)
    
    preprocessor = DataPreprocessor()
    training_data, test_data = preprocessor.prepare_training_data()
    
    print("Data preprocessing completed!")
    print(f"Training data saved to: training_data.json")
    print(f"Test data saved to: test_data.json") 