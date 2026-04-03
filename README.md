# 🧠 Enterprise Data Analyst AI

Complete production-ready AI-powered data analysis platform with RAG, multi-user support, and interactive visualizations.

## ✨ Features

### 🤖 AI-Powered Analysis
- Natural language questions in Roman Urdu/English
- RAG-based context retrieval using ChromaDB
- Automatic insights generation
- Multi-language support

### 📊 Data Processing
- Automatic data cleaning
- Support for CSV, Excel, PDF, TXT, DOCX
- Large dataset handling (Pandas/Polars/Dask)
- Memory optimization

### 📈 Visualizations
- Interactive Plotly charts
- Correlation heatmaps
- Distribution analysis
- Custom dashboards

### 🔒 Enterprise Features
- Multi-user authentication
- PostgreSQL database
- Query history
- Admin panel
- Docker support

## 🚀 Quick Start

### Option 1: Docker (Recommended)
```bash
# Clone repository
git clone <repository-url>
cd enterprise-data-analyst

# Create .env file
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# Start services
docker-compose up -d

# Access application
# http://localhost:8501
```

### Option 2: Local Installation
```bash
# Clone repository
git clone <repository-url>
cd enterprise-data-analyst

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup database
createdb dataanalyst
python -c "from config.database import init_db; init_db()"

# Run application
streamlit run app/main.py
```

## 📝 Configuration

### Environment Variables

Create `.env` file:
```env
# API Keys
GROQ_API_KEY=your_groq_api_key

# Database
DATABASE_URL=postgresql://user:password@localhost:5432/dataanalyst
REDIS_URL=redis://localhost:6379/0

# App Settings
SECRET_KEY=your-secret-key
DEBUG=False

# File Upload
MAX_FILE_SIZE_MB=500

# AI Settings
MODEL_NAME=llama-3.3-70b-versatile
TEMPERATURE=0
```

## 🧪 Testing
```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_data_processing.py -v
```

## 📦 Project Structure
```
enterprise-data-analyst/
├── app/                    # Streamlit application
│   ├── main.py
│   └── pages/
├── src/                    # Core modules
│   ├── data_processing/
│   ├── ai/
│   ├── visualization/
│   └── database/
├── config/                 # Configuration
├── tests/                  # Test suite
├── data/                   # Data storage
├── docker-compose.yml
└── requirements.txt
```

## 🔧 Development

### Adding New Features

1. Create feature branch
2. Add code to appropriate module
3. Write tests
4. Update documentation
5. Submit PR

### Database Migrations
```bash
# Create migration
alembic revision --autogenerate -m "description"

# Apply migration
alembic upgrade head
```

## 🐛 Troubleshooting

### Common Issues

**Database Connection Error:**
```bash
# Check PostgreSQL is running
sudo service postgresql status

# Verify connection string in .env
```

**GROQ API Errors:**
```bash
# Verify API key
echo $GROQ_API_KEY

# Check rate limits
```

**Memory Issues:**
```bash
# Use Dask for large files (>100MB)
# Increase Docker memory limit
```

## 📚 Documentation

- [API Documentation](docs/api.md)
- [User Guide](docs/user-guide.md)
- [Developer Guide](docs/developer-guide.md)

## 🤝 Contributing

Contributions welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md)

## 📄 License

MIT License - see [LICENSE](LICENSE)

## 🙏 Acknowledgments

- Groq for fast LLM inference
- Streamlit for amazing framework
- ChromaDB for vector store
- Community contributors

## 📞 Support

- Documentation: [docs](docs/)
- Issues: [GitHub Issues](issues/)
- Email: support@example.com