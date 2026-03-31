# Install first
# pip install CHAID pandas

import pandas as pd
from CHAID import Tree

# Load dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
# Select relevant columns (categorical)
df = df[['Survived', 'Sex', 'Pclass', 'Embarked']].dropna()
# Convert numeric to categorical (important for CHAID)
df['Pclass'] = df['Pclass'].astype(str)
df['Survived'] = df['Survived'].astype(str)
# Build CHAID tree
tree = Tree.from_pandas_df(
    df,
    {   'Sex': 'nominal',
        'Pclass': 'nominal',
        'Embarked': 'nominal'
    },
    'Survived'
)

# Print tree
tree.print_tree()