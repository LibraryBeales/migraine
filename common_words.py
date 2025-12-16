import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import re
from nltk.corpus import stopwords
import nltk

# Download stopwords if not already present
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Read the CSV file
df = pd.read_csv('migraine.csv')

# Get English stopwords
stop_words = set(stopwords.words('english'))

# Add common social media words to stopwords
additional_stopwords = {'like', 'get', 'go', 'would', 'could', 'one', 'two', 'also', 
                       'said', 'say', 'see', 'know', 'think', 'really', 'much', 
                       'well', 'good', 'great', 'best', 'new', 'first', 'last',
                       'im', 'dont', 'cant', 'wont', 'isnt', 'arent', 'wasnt', 'werent'}
stop_words.update(additional_stopwords)

def clean_and_tokenize(text):
    """Clean text and return list of words"""
    if pd.isna(text):
        return []
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove URLs, mentions, hashtags
    text = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', text)
    
    # Keep only alphabetic characters and spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Split into words and filter out stopwords
    words = [word for word in text.split() if word and len(word) > 2 and word not in stop_words]
    
    return words

# Process all text
all_words = []
for text in df['text']:
    all_words.extend(clean_and_tokenize(text))

# Count words
word_counts = Counter(all_words)
top_20_words = word_counts.most_common(20)

# Create DataFrame for plotting
words_df = pd.DataFrame(top_20_words, columns=['word', 'count'])

# Create horizontal bar chart
fig = px.bar(words_df, 
             x='count', 
             y='word', 
             orientation='h',
             title='<b>Top 20 Most Common Words (Excluding Stopwords)</b>',
             labels={'count': 'Frequency', 'word': 'Words'},
             color='count',
             color_continuous_scale='Blues')

'''# Update layout
fig.update_layout(
    height=600,
    width=1000,
    title_x=0.5,
    yaxis={'categoryorder': 'total ascending'},
    template="plotly_white",
    showlegend=False
)

# Add count labels on bars
fig.update_traces(texttemplate='%{x}', textposition='outside')

# Save as HTML and PNG
fig.write_html("top_words_analysis.html")
fig.write_image("top_words_analysis.png", width=1000, height=600)
'''
# Print results
print("Top 20 Most Common Words:")
print("-" * 30)
for i, (word, count) in enumerate(top_20_words, 1):
    print(f"{i:2d}. {word:<15} : {count:>4d}")

print(f"\nTotal unique words: {len(word_counts)}")
print(f"Total words processed: {sum(word_counts.values())}")

print("\nFiles saved:")
print("- top_words_analysis.html")
print("- top_words_analysis.png")