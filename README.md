# Control Intelligence Engine

An AI-powered control matching system that uses advanced NLP techniques to find the best matching controls from your inventory.

## Features

- 🎯 **Intelligent Matching**: Uses TF-IDF vectorization and cosine similarity for accurate control matching
- 📊 **Excel/CSV Support**: Upload control inventory files in Excel (.xlsx, .xls) or CSV format
- 💾 **Database Storage**: All control records are stored in the database for persistent access
- 📋 **Complete Tab 2 Support**: Automatically parses and stores all columns from your control inventory
- 🎨 **Elegant UI**: Modern, single-page application with beautiful design
- ⚡ **Real-time Processing**: Fast matching results with similarity scores
- 📈 **Multiple Matches**: Get top 5 best matches ranked by similarity
- 🔍 **Admin Interface**: Full Django admin interface for viewing and managing controls

## Installation

1. **Activate your virtual environment** (if not already activated):
   ```bash
   source venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run migrations**:
   ```bash
   python manage.py makemigrations
   python manage.py migrate
   ```

4. **Create a superuser** (optional, for admin access):
   ```bash
   python manage.py createsuperuser
   ```

5. **Run the development server**:
   ```bash
   python manage.py runserver
   ```

6. **Access the application**:
   Open your browser and navigate to `http://127.0.0.1:8000/`

## Usage

### Step 1: Upload Control Inventory File
- Drag and drop your Excel/CSV file or click to browse
- For Excel files, specify:
  - **Sheet Name**: The name of the sheet containing controls (default: "Sheet1")
- The system will automatically:
  - Parse all columns from Tab 2 (Control Inventory)
  - Store all control records in the database
  - Index control descriptions for matching
- Expected columns include:
  - Control ID, Control Name, Control Description
  - Product, Risk Category, Risk ID
  - Control Owner, Control Type, Frequency
  - And all other Tab 2 columns

### Step 2: Enter Control Description
- Paste the control description you want to match
- Click "Find Best Match" to search

### Step 3: Review Results
- View the top 5 matching controls ranked by similarity score
- The best match is highlighted with a badge
- Each match shows:
  - Similarity percentage
  - Control ID
  - Control Name
  - Full Control Description

## How It Works

The system uses **Natural Language Processing (NLP)** techniques:

1. **TF-IDF Vectorization**: Converts control descriptions into numerical vectors that capture the importance of words
2. **N-gram Analysis**: Uses unigrams, bigrams, and trigrams to capture context
3. **Cosine Similarity**: Measures the similarity between the input description and all controls in the inventory
4. **Ranking**: Returns the top matches sorted by similarity score

## Technical Details

### NLP Techniques Used
- **TF-IDF (Term Frequency-Inverse Document Frequency)**: Weights words based on their importance
- **N-grams (1-3)**: Captures phrases and context, not just individual words
- **Cosine Similarity**: Measures the angle between vectors (0-1 scale, where 1 is identical)

### File Format Requirements
- **Excel files**: Must have a sheet with Tab 2 control inventory data
- **CSV files**: Must have control inventory data with standard column headers
- **Required Column**: "Control ID" (must be present for records to be stored)
- **Key Column**: "Control Description" (used for matching)
- **Column Headers**: The system automatically detects and maps standard column names:
  - Product, Operational Process, Risk ID, Risk Category
  - Control ID, Control Name, Control Description
  - Control Owner, Control Type, Frequency, etc.

## API Endpoints

- `POST /api/upload/` - Upload a control inventory file
- `POST /api/match/` - Find matching controls for a description
- `GET /api/files/` - List all uploaded files
- `GET /api/files/<id>/` - Get information about a specific file

## Admin Interface

Access the Django admin at `http://127.0.0.1:8000/admin/` to:
- View uploaded control files
- Review matching history
- Manage control data

## Requirements

- Python 3.8+
- Django 6.0+
- pandas
- scikit-learn
- openpyxl (for Excel support)
- numpy

## Notes

- The system processes files in memory for fast matching
- Similarity scores below 10% are filtered out
- All matches are stored in the database for audit purposes
- The system handles large control inventories efficiently

## Troubleshooting

**File upload fails:**
- Ensure the file is in .xlsx, .xls, or .csv format
- Check that the sheet name and column letter are correct
- Verify the file is not corrupted

**No matches found:**
- The similarity threshold might be too high
- Try rephrasing the control description
- Ensure the uploaded file contains valid control descriptions

**Low similarity scores:**
- The control description might be significantly different from those in the inventory
- Consider expanding your control inventory
- Check that the description column is correctly specified

