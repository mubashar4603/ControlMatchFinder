# Setup Guide - Control Intelligence Engine

## Quick Start

1. **Navigate to the project directory:**
   ```bash
   cd control_intelligence_engine
   ```

2. **Activate virtual environment:**
   ```bash
   source ../venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Create database migrations:**
   ```bash
   python manage.py makemigrations
   python manage.py migrate
   ```

5. **Create superuser (optional):**
   ```bash
   python manage.py createsuperuser
   ```

6. **Run the development server:**
   ```bash
   python manage.py runserver
   ```

7. **Access the application:**
   - Main app: http://127.0.0.1:8000/
   - Admin panel: http://127.0.0.1:8000/admin/

## Database Schema

The system stores control data in three main models:

### 1. ControlFile
Stores metadata about uploaded files:
- File name and location
- Sheet name (for Excel files)
- Upload timestamp

### 2. ControlRecord
Stores individual control records from Tab 2 with all columns:
- **Control Info**: Control ID, Control Name, Control Description, Control Owner
- **Risk Info**: Product, Risk ID, Risk Category, Risk Statement, Inherent Risk, Residual Risk
- **Control Details**: Control Type, Frequency, Level of Automation, Control State
- **Regulations**: Federal & State regulations
- **Flags**: Key Control, SOX Flag, Partner Risk, Merged Control

### 3. ControlMatch
Stores matching results:
- Input description
- Matched control details
- Similarity score
- Match timestamp

## File Format

Your Excel/CSV file should have Tab 2 (Control Inventory) format with these columns:

| Column Name | Description | Required |
|------------|-------------|----------|
| Control ID | Unique identifier | Yes |
| Control Name | Name of the control | No |
| Control Description | Detailed description | Recommended |
| Product | Product name | No |
| Risk Category | Risk category | No |
| Control Owner | Owner name | No |
| ... | Other Tab 2 columns | No |

The system automatically detects and maps column names (handles variations like "Control ID", "ControlID", "control_id").

## Usage

1. **Upload File**: Drag and drop or select your control inventory file
2. **Enter Description**: Paste the control description you want to match
3. **View Results**: See top 5 matches with similarity scores

## Troubleshooting

**Migration errors:**
- If you get migration errors, try: `python manage.py migrate --run-syncdb`

**File upload fails:**
- Ensure the file has a "Control ID" column
- Check that the sheet name is correct (default: "Sheet1")
- Verify the file is not corrupted

**No matches found:**
- Try rephrasing the control description
- Check that control descriptions in your file are not empty
- Lower similarity threshold if needed (currently 10%)

