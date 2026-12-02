import json
from pathlib import Path

nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
nb_dir.mkdir(parents=True, exist_ok=True)

def create_notebook(cells, filepath):
    nb = {
        "cells": [
            {
                "cell_type": c_type,
                "metadata": {},
                "source": [line + "\n" for line in content.splitlines()],
                "execution_count": None,
                "outputs": []
            }
            if c_type == "code" else
            {
                "cell_type": c_type,
                "metadata": {},
                "source": [line + "\n" for line in content.splitlines()]
            }
            for c_type, content in cells
        ],
        "metadata": {
            "language_info": {"name": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Created {filepath.name}")

# 01_EDA.ipynb
eda_cells = [
    ("markdown", "# EvalAI - Week 1: Dataset Inspection & EDA\nDataset: ASAG2024 (Meyerger/ASAG2024)"),
    ("code", "import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport warnings\n\nwarnings.filterwarnings('ignore')\nsns.set_theme(style='whitegrid')"),
    ("code", "# Load datasets (reads local raw parquet if available, otherwise HuggingFace)\nimport os\nfrom pathlib import Path\n\nbase_path = 'hf://datasets/Meyerger/ASAG2024/'\nraw_dir = Path('../dataset/raw')\n\nif (raw_dir / 'train.parquet').exists():\n    print('Loading from local dataset/raw/...')\n    train_df = pd.read_parquet(raw_dir / 'train.parquet')\n    validation_df = pd.read_parquet(raw_dir / 'validation.parquet')\n    test_df = pd.read_parquet(raw_dir / 'test.parquet')\nelse:\n    print('Loading from Hugging Face...')\n    train_df = pd.read_parquet(base_path + 'train.parquet')\n    validation_df = pd.read_parquet(base_path + 'validation.parquet')\n    test_df = pd.read_parquet(base_path + 'test.parquet')\n\nprint('All datasets loaded successfully!')"),
    ("code", "print('TRAIN DATA:', train_df.shape)\nprint('VALIDATION DATA:', validation_df.shape)\nprint('TEST DATA:', test_df.shape)\nprint('\\nTotal records:', len(train_df) + len(validation_df) + len(test_df))"),
    ("code", "print('Column Names:')\nprint(train_df.columns.tolist())\n\nprint('\\nData Types:')\nprint(train_df.dtypes)\n\nprint('\\nDataset Information:')\ntrain_df.info()"),
    ("code", "pd.set_option('display.max_columns', None)\npd.set_option('display.max_colwidth', 100)\ndisplay(train_df.head(10))"),
    ("code", "missing_df = pd.DataFrame({\n    'Missing Values': train_df.isnull().sum(),\n    'Missing Percentage': (train_df.isnull().mean() * 100).round(2)\n})\ndisplay(missing_df)\n\nmissing_df['Missing Percentage'].plot(kind='bar', figsize=(10, 5), color='teal')\nplt.title('Missing Values Analysis (%)')\nplt.xlabel('Columns')\nplt.ylabel('Missing Percentage (%)')\nplt.xticks(rotation=45)\nplt.tight_layout()\nplt.show()"),
    ("code", "print('Total Duplicate Rows:', train_df.duplicated().sum())\nprint('Unique Rows:', train_df.drop_duplicates().shape[0])"),
    ("code", "display(train_df.describe(include='all').T)"),
    ("code", "text_columns = train_df.select_dtypes(include=['object', 'string']).columns.tolist()\nprint('Text Columns:', text_columns)\n\nfor col in text_columns:\n    print(f'\\nColumn: {col}')\n    lengths = train_df[col].astype('string').str.len()\n    print('Average Character Length:', round(lengths.mean(), 2))\n    print('Minimum Character Length:', lengths.min())\n    print('Maximum Character Length:', lengths.max())"),
    ("code", "split_summary = pd.DataFrame({\n    'Dataset': ['Train', 'Validation', 'Test'],\n    'Records': [len(train_df), len(validation_df), len(test_df)]\n})\ndisplay(split_summary)\n\nplt.figure(figsize=(8, 5))\nsns.barplot(data=split_summary, x='Dataset', y='Records', palette='viridis')\nplt.title('Dataset Split Distribution')\nplt.tight_layout()\nplt.show()"),
    ("code", "os.makedirs('../reports', exist_ok=True)\nmissing_df.to_csv('../reports/missing_values.csv')\nsplit_summary.to_csv('../reports/dataset_split.csv', index=False)\nprint('EDA reports saved successfully in ../reports/')")
]
create_notebook(eda_cells, nb_dir / "01_EDA.ipynb")

# 02_Data_Cleaning.ipynb
clean_cells = [
    ("markdown", "# EvalAI - Week 1: Data Cleaning & Quality Assurance\nStandardizing text fields, handling missing values, and generating processed splits."),
    ("code", "import pandas as pd\nimport numpy as np\nimport os\nimport re\n\npd.set_option('display.max_columns', None)\npd.set_option('display.max_colwidth', 150)"),
    ("code", "from pathlib import Path\nraw_dir = Path('../dataset/raw')\nif (raw_dir / 'train.parquet').exists():\n    train_df = pd.read_parquet(raw_dir / 'train.parquet')\n    validation_df = pd.read_parquet(raw_dir / 'validation.parquet')\n    test_df = pd.read_parquet(raw_dir / 'test.parquet')\nelse:\n    base_path = 'hf://datasets/Meyerger/ASAG2024/'\n    train_df = pd.read_parquet(base_path + 'train.parquet')\n    validation_df = pd.read_parquet(base_path + 'validation.parquet')\n    test_df = pd.read_parquet(base_path + 'test.parquet')\nprint('Datasets loaded successfully')"),
    ("code", "def data_quality_report(df, name):\n    report = pd.DataFrame({\n        'Data Type': df.dtypes.astype(str),\n        'Missing Values': df.isnull().sum(),\n        'Missing %': (df.isnull().mean() * 100).round(2),\n        'Unique Values': df.nunique()\n    })\n    print(f'\\n{name} DATA QUALITY REPORT')\n    print('=' * 50)\n    display(report)\n    print('Total Rows:', len(df))\n    print('Total Columns:', len(df.columns))\n    print('Duplicate Rows:', df.duplicated().sum())\n\ndata_quality_report(train_df, 'TRAIN')\ndata_quality_report(validation_df, 'VALIDATION')\ndata_quality_report(test_df, 'TEST')"),
    ("code", "def check_empty_strings(df):\n    for col in df.select_dtypes(include=['object', 'string']).columns:\n        empty_count = df[col].astype('string').str.strip().eq('').sum()\n        print(f'{col}: {empty_count} empty strings')\n\ncheck_empty_strings(train_df)"),
    ("code", "def clean_text_columns(df):\n    df = df.copy()\n    text_cols = df.select_dtypes(include=['object', 'string']).columns\n    for col in text_cols:\n        df[col] = df[col].astype('string').str.strip().replace('', pd.NA)\n    return df\n\ntrain_clean = clean_text_columns(train_df)\nvalidation_clean = clean_text_columns(validation_df)\ntest_clean = clean_text_columns(test_df)\nprint('Text cleaning completed!')"),
    ("code", "print('TRAIN MISSING:')\ndisplay(train_clean.isnull().sum())\nprint('VALIDATION MISSING:')\ndisplay(validation_clean.isnull().sum())\nprint('TEST MISSING:')\ndisplay(test_clean.isnull().sum())"),
    ("code", "duplicate_train = train_clean[train_clean.duplicated(keep=False)]\nprint('Duplicate records:', len(duplicate_train))\nif len(duplicate_train) > 0:\n    display(duplicate_train.head(10))"),
    ("code", "os.makedirs('../dataset/processed', exist_ok=True)\ntrain_clean.to_parquet('../dataset/processed/train_clean.parquet', index=False)\nvalidation_clean.to_parquet('../dataset/processed/validation_clean.parquet', index=False)\ntest_clean.to_parquet('../dataset/processed/test_clean.parquet', index=False)\nprint('Cleaned datasets saved successfully to ../dataset/processed/')"),
    ("code", "print('train_clean.columns.tolist():')\nprint(train_clean.columns.tolist())\nprint('\\ntrain_clean.dtypes:')\nprint(train_clean.dtypes)\nprint('\\ntrain_clean.head(3):')\nprint(train_clean.head(3).to_string())")
]
create_notebook(clean_cells, nb_dir / "02_Data_Cleaning.ipynb")

# 03_Text_Analysis.ipynb
analysis_cells = [
    ("markdown", "# EvalAI - Week 1: Text Feature Analysis\nWord counts, length distributions, and token patterns across questions, student answers, and reference answers."),
    ("code", "import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\ntrain_df = pd.read_parquet('../dataset/processed/train_clean.parquet')\nprint('Cleaned training dataset loaded. Shape:', train_df.shape)"),
    ("code", "text_columns = train_df.select_dtypes(include=['object', 'string']).columns.tolist()\nprint('Text columns:', text_columns)"),
    ("code", "for col in text_columns:\n    lengths = train_df[col].dropna().astype(str).str.split().str.len()\n    print(f'\\nColumn: {col}')\n    print('Average words:', round(lengths.mean(), 2))\n    print('Minimum words:', lengths.min())\n    print('Maximum words:', lengths.max())\n    print('Median words:', lengths.median())"),
    ("code", "for col in ['provided_answer', 'reference_answer', 'question']:\n    if col in train_df.columns:\n        word_lengths = train_df[col].dropna().astype(str).str.split().str.len()\n        plt.figure(figsize=(9, 4))\n        sns.histplot(word_lengths, bins=40, kde=True, color='royalblue')\n        plt.title(f'Word Length Distribution - {col}')\n        plt.xlabel('Number of Words')\n        plt.ylabel('Frequency')\n        plt.tight_layout()\n        plt.show()")
]
create_notebook(analysis_cells, nb_dir / "03_Text_Analysis.ipynb")
print("All notebooks created successfully!")
