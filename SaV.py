import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the Titanic dataset
file_path = "titanic.csv"
df = pd.read_csv(file_path)

# Display the first few rows of the dataset
print(df.head())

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


# Plot a countplot for Survived
sns.countplot(x='Survived', data=df)

# Add labels and title
plt.xticks(ticks=[0, 1], labels=['Did not survive', 'Survived'])  # Custom labels for the x-axis
plt.xlabel('Survival Status')
plt.ylabel('Count')
plt.title('Bar Chart of Survival Status')

# Show the plot
plt.show()

# Create a clustered bar chart for Survived by Gender
sns.countplot(x='Survived', hue='Sex', data=df, palette='Set2')

# Add labels and title
plt.xticks(ticks=[0, 1], labels=['Did not survive', 'Survived'])  # Custom labels for Survived
plt.xlabel('Survival Status')
plt.ylabel('Count')
plt.title('Survival Status by Gender')

# Show the plot
plt.show()

# Create a scatter plot
sns.scatterplot(x='Age', y='Fare', data=df, alpha=0.7)

# Add labels and title
plt.xlabel('Age')
plt.ylabel('Fare')
plt.title('Scatter Plot of Age vs Fare')

# Show the plot
plt.show()

