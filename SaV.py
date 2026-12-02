import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
# Load the Titanic dataset
# Note: Fetching from a public URL to prevent FileNotFoundError
file_path = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(file_path)

# Display the first few rows of the dataset
print(df.head())

from google.colab import drive
drive.mount('/content/drive')

df['Survived'] = df['Survived'].replace({0: 'Did not survive', 1: 'Survived'})

print(df['Age'].describe())
print(df.groupby('Sex')['Age'].describe())

crosstab = pd.crosstab(df['Pclass'], df['Survived'])
print(crosstab)

crosstab_row_pct = pd.crosstab(df['Pclass'], df['Survived'], normalize='index') * 100
print(crosstab_row_pct)

# Plot a histogram of Age
sns.histplot(df['Age'], bins=20, kde=False, color='blue')

# Add labels and title
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.title('Frequency Histogram of Age')
# Show the plot
plt.show()

sns.histplot(df[df['Sex'] == 'male']['Age'], bins=20, color='blue', label='Male', alpha=0.7)
sns.histplot(df[df['Sex'] == 'female']['Age'], bins=20, color='red', label='Female', alpha=0.7)
plt.legend()
plt.show()

# Create a boxplot of Age split by Gender
sns.boxplot(x='Sex', y='Age', data=df)

# Add labels and title
plt.xlabel("Sex")
plt.ylabel("Age")
plt.title("Boxplot of Age by Sex")
# Show the plot
plt.show()
