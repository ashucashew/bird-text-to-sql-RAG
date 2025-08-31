# Text-to-SQL RAG System with Anthropic Claude

A Retrieval-Augmented Generation (RAG) system that converts natural language questions to SQL queries using Anthropic's Claude models and vector similarity search.

## 🚀 Features

- **RAG-powered SQL generation**: Uses vector similarity to find similar questions and schema information
- **Anthropic Claude integration**: Leverages Claude models for high-quality SQL generation
- **Comprehensive logging**: Detailed console logs for debugging and understanding the RAG process
- **Interactive UI**: Streamlit-based chatbot interface with real-time feedback
- **Multiple database support**: Works with various SQLite databases from the BIRD-SQL dataset
- **Train/test split**: Proper separation of training and test data

## 📋 Prerequisites

- Python 3.8+
- Anthropic API key
- BIRD-SQL mini dev dataset

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd text-to-sql-rag-system
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env and add your Anthropic API key
   ```

4. **Download the BIRD-SQL dataset:**
   - Download the BIRD-SQL mini dev dataset
   - Extract it to the `data_minidev/` directory
   - The structure should be: `data_minidev/MINIDEV/dev_databases/...`

5. **Preprocess the data:**
   ```bash
   python data_preprocessor.py
   ```

6. **Create the vector store:**
   ```bash
   python vector_store.py
   ```

## 🎯 Usage

### Interactive Chatbot Interface
```bash
streamlit run chatbot_interface_anthropic.py
```

### Command Line Testing
```bash
python text_to_sql_rag_anthropic.py
```

### Setup and Evaluation
```bash
python setup_anthropic.py
python evaluate.py
```

## 📁 Project Structure

```
├── chatbot_interface_anthropic.py    # Streamlit UI
├── text_to_sql_rag_anthropic.py      # Main RAG system
├── vector_store.py                   # Vector database operations
├── data_preprocessor.py              # Data preprocessing
├── setup_anthropic.py                # Setup script
├── evaluate.py                       # Evaluation script
├── demo.py                          # Demo script
├── requirements.txt                  # Python dependencies
├── .env                             # Environment variables
├── .gitignore                       # Git ignore rules
├── README.md                        # This file
└── data_minidev/                    # BIRD-SQL dataset (not in repo)
    └── MINIDEV/
        ├── dev_databases/           # SQLite databases
        ├── dev_tables.json          # Schema information
        └── mini_dev_sqlite.json     # Question-SQL pairs
```

## 🔧 Configuration

### Environment Variables
- `ANTHROPIC_API_KEY`: Your Anthropic API key
- `MODEL_NAME`: Claude model to use (default: claude-3-5-sonnet-20241022)

### Model Selection
The system supports various Claude models:
- `claude-3-5-sonnet-20241022` (recommended)
- `claude-3-5-haiku-20241022`
- `claude-3-sonnet-20240229`
- `claude-3-haiku-20240307`
- `claude-3-opus-20240229`

## 📊 Dataset Information

This system uses the **BIRD-SQL mini dev dataset**, which includes:
- Multiple SQLite databases (Formula 1, Financial, Superhero, etc.)
- Natural language questions with corresponding SQL queries
- Database schema descriptions in CSV format
- Train/test split (15 questions per database reserved for testing)

### Getting the Dataset
1. Download the BIRD-SQL mini dev dataset
2. Extract to `data_minidev/` directory
3. Run `python data_preprocessor.py` to prepare the data

## 🔍 How It Works

1. **Question Input**: User asks a natural language question
2. **Vector Search**: System finds similar questions from the training data
3. **Schema Retrieval**: Relevant database schema information is loaded
4. **Context Building**: Similar questions and schema are combined into context
5. **SQL Generation**: Claude generates SQL using the context
6. **Query Execution**: SQL is executed on the appropriate database
7. **Results Display**: Results are formatted and displayed to the user

## 🐛 Troubleshooting

### Common Issues

1. **404 Model Error**: Try a different Claude model name in the UI
2. **Missing Dataset**: Ensure the BIRD-SQL dataset is in `data_minidev/`
3. **API Key Issues**: Verify your Anthropic API key in `.env`
4. **Large File Push**: Dataset files are excluded from git (see `.gitignore`)

### Debug Mode
Enable debug logging in the UI to see detailed RAG process information.

## 📈 Performance

The system achieves good performance by:
- Using semantic similarity for question retrieval
- Providing rich context with similar questions and schema
- Leveraging Claude's strong SQL generation capabilities
- Implementing proper train/test separation

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- BIRD-SQL dataset creators
- Anthropic for Claude models
- ChromaDB for vector storage
- Streamlit for the UI framework 