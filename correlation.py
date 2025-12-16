import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from scipy import stats
from collections import Counter
import re
from nltk.corpus import stopwords
import nltk

# Download stopwords if needed
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Read the CSV file (assuming it has sentiment scores from previous script)
df = pd.read_csv('your_file_with_sentiment.csv')

# Clean data
df['diggCount'] = pd.to_numeric(df['diggCount'], errors='coerce')
df = df.dropna(subset=['diggCount', 'sentiment_compound'])

# 1. CORRELATION BETWEEN SENTIMENT AND DIG COUNT
print("Analyzing Sentiment vs Dig Count Correlation...")

# Calculate correlation
correlation_coef, p_value = stats.pearsonr(df['sentiment_compound'], df['diggCount'])

# Create main correlation visualization
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Sentiment vs Dig Count Scatter', 'Dig Count by Sentiment Category',
                   'Words Associated with Higher Dig Counts', 'Words Associated with Lower Dig Counts'),
    specs=[[{"secondary_y": False}, {"secondary_y": False}],
           [{"secondary_y": False}, {"secondary_y": False}]]
)

# Scatter plot with trend line
fig.add_trace(
    go.Scatter(x=df['sentiment_compound'], y=df['diggCount'], 
               mode='markers', name='Posts', 
               marker=dict(color='blue', opacity=0.6, size=4)),
    row=1, col=1
)

# Add trend line
z = np.polyfit(df['sentiment_compound'], df['diggCount'], 1)
p_trend = np.poly1d(z)
x_trend = np.linspace(df['sentiment_compound'].min(), df['sentiment_compound'].max(), 100)
fig.add_trace(
    go.Scatter(x=x_trend, y=p_trend(x_trend), 
               mode='lines', name='Trend Line',
               line=dict(color='red', dash='dash')),
    row=1, col=1
)

# Box plot by sentiment category
df['sentiment_category'] = pd.cut(df['sentiment_compound'], 
                                 bins=[-1, -0.05, 0.05, 1], 
                                 labels=['Negative', 'Neutral', 'Positive'])

for category in ['Negative', 'Neutral', 'Positive']:
    if category in df['sentiment_category'].values:
        category_data = df[df['sentiment_category'] == category]['diggCount']
        fig.add_trace(
            go.Box(y=category_data, name=category, 
                   marker_color=['lightcoral', 'lightgray', 'lightgreen'][['Negative', 'Neutral', 'Positive'].index(category)]),
            row=1, col=2
        )

# 2. WORD ANALYSIS AND CORRELATION
print("Analyzing Word Usage vs Dig Count...")

# Get stopwords
stop_words = set(stopwords.words('english'))
additional_stopwords = {'like', 'get', 'go', 'would', 'could', 'one', 'two', 'also'}
stop_words.update(additional_stopwords)

def extract_words(text):
    """Extract clean words from text"""
    if pd.isna(text):
        return []
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = [word for word in text.split() if word and len(word) > 2 and word not in stop_words]
    return words

# Get all words and their frequencies
all_words = []
for text in df['text']:
    all_words.extend(extract_words(text))

word_counts = Counter(all_words)
top_words = [word for word, count in word_counts.most_common(50)]

# Calculate average dig count for posts containing each top word
word_dig_correlations = []
for word in top_words:
    posts_with_word = df[df['text'].str.contains(word, case=False, na=False)]
    posts_without_word = df[~df['text'].str.contains(word, case=False, na=False)]
    
    if len(posts_with_word) >= 5:  # Only consider words that appear in at least 5 posts
        avg_digs_with = posts_with_word['diggCount'].mean()
        avg_digs_without = posts_without_word['diggCount'].mean()
        difference = avg_digs_with - avg_digs_without
        
        # Statistical test
        try:
            t_stat, p_val = stats.ttest_ind(posts_with_word['diggCount'], 
                                          posts_without_word['diggCount'])
            word_dig_correlations.append({
                'word': word,
                'avg_digs_with': avg_digs_with,
                'avg_digs_without': avg_digs_without,
                'difference': difference,
                'posts_count': len(posts_with_word),
                'p_value': p_val
            })
        except:
            continue

# Sort by difference in average dig count
word_correlations_df = pd.DataFrame(word_dig_correlations)
if not word_correlations_df.empty:
    word_correlations_df = word_correlations_df.sort_values('difference', ascending=False)
    
    # Plot top words that correlate with higher dig counts
    top_positive_words = word_correlations_df.head(10)
    fig.add_trace(
        go.Bar(y=top_positive_words['word'], x=top_positive_words['difference'],
               orientation='h', name='Higher Digs', marker_color='green',
               text=top_positive_words['difference'].round(1), textposition='outside'),
        row=2, col=1
    )
    
    # Plot words associated with lower dig counts
    bottom_words = word_correlations_df.tail(10)
    fig.add_trace(
        go.Bar(y=bottom_words['word'], x=bottom_words['difference'],
               orientation='h', name='Lower Digs', marker_color='red',
               text=bottom_words['difference'].round(1), textposition='outside'),
        row=2, col=2
    )

# Update layout
fig.update_layout(
    height=1000,
    width=1400,
    title_text=f"<b>Correlation Analysis (r = {correlation_coef:.3f}, p = {p_value:.3f})</b>",
    title_x=0.5,
    showlegend=True,
    template="plotly_white"
)

# Update axes labels
fig.update_xaxes(title_text="Sentiment Score", row=1, col=1)
fig.update_yaxes(title_text="Dig Count", row=1, col=1)
fig.update_yaxes(title_text="Dig Count", row=1, col=2)
fig.update_xaxes(title_text="Average Dig Count Difference", row=2, col=1)
fig.update_yaxes(title_text="Words", row=2, col=1)
fig.update_xaxes(title_text="Average Dig Count Difference", row=2, col=2)
fig.update_yaxes(title_text="Words", row=2, col=2)

# Save as HTML and PNG
fig.write_html("correlation_analysis.html")
fig.write_image("correlation_analysis.png", width=1400, height=1000)

# Create additional sentiment vs dig count scatter plot
sentiment_scatter = px.scatter(
    df, x='sentiment_compound', y='diggCount',
    title='<b>Detailed Sentiment vs Dig Count Analysis</b>',
    labels={'sentiment_compound': 'Sentiment Score', 'diggCount': 'Dig Count'},
    trendline='ols',
    template='plotly_white'
)

sentiment_scatter.update_layout(
    title_x=0.5,
    width=800,
    height=600
)

sentiment_scatter.write_html("sentiment_dig_scatter.html")
sentiment_scatter.write_image("sentiment_dig_scatter.png", width=800, height=600)

# Print detailed results
print("\n" + "="*60)
print("CORRELATION ANALYSIS RESULTS")
print("="*60)

print(f"\n1. SENTIMENT vs DIG COUNT CORRELATION:")
print(f"   Pearson correlation coefficient: {correlation_coef:.4f}")
print(f"   P-value: {p_value:.4f}")
if p_value < 0.05:
    print(f"   Result: Statistically significant correlation")
else:
    print(f"   Result: No statistically significant correlation")

# Sentiment category analysis
print(f"\n2. AVERAGE DIG COUNT BY SENTIMENT CATEGORY:")
for category in ['Negative', 'Neutral', 'Positive']:
    if category in df['sentiment_category'].values:
        avg_digs = df[df['sentiment_category'] == category]['diggCount'].mean()
        count = len(df[df['sentiment_category'] == category])
        print(f"   {category}: {avg_digs:.2f} average digs ({count} posts)")

# Word correlation results
if not word_correlations_df.empty:
    print(f"\n3. WORDS MOST ASSOCIATED WITH HIGH DIG COUNTS:")
    for i, row in word_correlations_df.head(10).iterrows():
        significance = "*" if row['p_value'] < 0.05 else ""
        print(f"   '{row['word']}': +{row['difference']:.1f} avg digs ({row['posts_count']} posts){significance}")
    
    print(f"\n4. WORDS MOST ASSOCIATED WITH LOW DIG COUNTS:")
    for i, row in word_correlations_df.tail(10).iterrows():
        significance = "*" if row['p_value'] < 0.05 else ""
        print(f"   '{row['word']}': {row['difference']:.1f} avg digs ({row['posts_count']} posts){significance}")
    
    print(f"\n   * = statistically significant (p < 0.05)")

# Additional correlation analysis
print(f"\n5. ADDITIONAL CORRELATIONS:")
if 'replyCommentTotal' in df.columns:
    df['replyCommentTotal'] = pd.to_numeric(df['replyCommentTotal'], errors='coerce')
    reply_corr, reply_p = stats.pearsonr(df['diggCount'].fillna(0), df['replyCommentTotal'].fillna(0))
    print(f"   Dig Count vs Reply Count: r = {reply_corr:.3f}, p = {reply_p:.3f}")

# Text length correlation
df['text_length'] = df['text'].astype(str).str.len()
length_corr, length_p = stats.pearsonr(df['diggCount'], df['text_length'])
print(f"   Dig Count vs Text Length: r = {length_corr:.3f}, p = {length_p:.3f}")

print("\nFiles saved:")
print("- correlation_analysis.html")
print("- correlation_analysis.png")
print("- sentiment_dig_scatter.html")
print("- sentiment_dig_scatter.png")