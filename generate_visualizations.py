import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_visualizations():
    """Generates visualizations for spam/ham distribution and message lengths."""
    df = pd.read_csv('SMSSpamCollection', sep='\t', header=None, names=['label', 'text'])

    # Chart 1: Spam vs Ham Counts
    plt.figure(figsize=(8, 6))
    sns.countplot(
        data=df, 
        x='label', 
        hue='label', 
        palette={'ham': '#2ecc71', 'spam': '#e74c3c'}, 
        legend=False
    )
    plt.title('Total Counts of Spam vs. Ham Messages')
    plt.xlabel('Message Type')
    plt.ylabel('Number of Messages')
    plt.savefig('label_counts.png', bbox_inches='tight')
    plt.show()

    # Chart 2: Message Length Distribution
    df['length'] = df['text'].apply(len)
    plt.figure(figsize=(12, 6))
    sns.histplot(
        data=df, 
        x='length', 
        hue='label', 
        kde=True, 
        bins=50, 
        palette={'ham': '#2ecc71', 'spam': '#e74c3c'}
    )
    plt.xlim(0, 250)
    plt.title('Message Length Distribution (Spam vs. Ham)')
    plt.xlabel('Message Length (Characters)')
    plt.ylabel('Frequency')
    plt.savefig('length_distribution.png', bbox_inches='tight')
    plt.show()
