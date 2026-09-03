# E-Commerce Assistant

An intelligent e-commerce operations assistant built with **Streamlit**, combining conversational AI, sales and inventory analysis, forecasting, and operational workflows in a single application.

## Overview

E-Commerce Assistant is designed to help store operators turn sales and inventory data into actionable decisions. The application works with product inventory and sales datasets and provides an interactive interface for analysis, recommendations, and operational assistance.

The current implementation is a Python/Streamlit application with optional integrations for **Groq**, **MongoDB**, and **Twilio**.

## Key Capabilities

- **Conversational assistance** for e-commerce and operational queries
- **Sales and inventory analysis** using pandas and NumPy
- **Demand-oriented forecasting** using machine-learning models
- **Inventory monitoring** and restock-oriented workflows
- **Discount recommendations** based on inventory and sales signals
- **Persistent data support** through local files with optional MongoDB integration
- **Notifications and messaging** through optional Twilio integration
- **Secure password handling** using bcrypt
- **Environment-based configuration** for external services and credentials

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Application | Python, Streamlit |
| Data | Pandas, NumPy, CSV/JSON |
| Machine Learning | Scikit-learn, Random Forest |
| AI Integration | Groq API |
| Database | MongoDB / local persistence |
| Notifications | Twilio |
| Authentication | bcrypt |
| Configuration | python-dotenv |

## Project Structure

```text
E-Commerce-Assistant/
├── project/
│   ├── app.py                  # Main Streamlit application
│   ├── persist_inventory.csv   # Persistent inventory data
│   ├── persist_sales.csv       # Persistent sales data
│   └── users.json              # Local user data fallback
├── inventory.csv               # Inventory dataset
├── sales.csv                   # Sales dataset
├── requirements.txt            # Python dependencies
├── EQREV_Hackathon_Agentic_AI.docx
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- pip
- Optional: Groq API credentials
- Optional: MongoDB connection
- Optional: Twilio account for messaging features

### 1. Clone the repository

```bash
git clone https://github.com/Alwin1605-lab/E-Commerce-Assistant.git
cd E-Commerce-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the application directory used by the project and configure only the services you intend to use. Typical configuration includes:

```env
GROQ_API_KEY=your_groq_api_key
MONGO_URI=your_mongodb_connection_string
MONGO_DB=your_database_name
TWILIO_ACCOUNT_SID=your_account_sid
TWILIO_AUTH_TOKEN=your_auth_token
TWILIO_FROM_NUMBER=your_twilio_number
```

Never commit real API keys, database credentials, or authentication tokens.

### 5. Run the application

```bash
streamlit run project/app.py
```

Streamlit will provide a local URL for the application in the terminal.

## Data

The repository currently includes inventory and sales datasets used by the application. The application also maintains persistent inventory/sales data under `project/` and supports local JSON persistence for user data.

For production deployments, sensitive or user-specific data should be moved to an appropriate managed data store rather than committed to source control.

## Configuration Notes

External integrations are optional. The application contains fallback behavior for local persistence and checks whether optional services are configured before using them.

Keep credentials in environment variables and use `.env` only for local development.

## Development

The main application is currently implemented in `project/app.py`. Changes to business logic, data processing, integrations, and UI can be developed and tested through the Streamlit application.

## Project Status

**Active development.** The repository is being maintained as an intelligent e-commerce assistant project, with the architecture and feature set evolving over time.

## Author

**Alwin Dharsan A M**  
GitHub: [@Alwin1605-lab](https://github.com/Alwin1605-lab)
